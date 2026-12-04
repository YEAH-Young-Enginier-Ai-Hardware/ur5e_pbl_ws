"""Run one MuJoCo instance and expose its arm and gripper to MoveIt.

Layout feed: plays the operator too. Each time an object leaves the staging
table and comes to rest elsewhere (bin, buffer), the next waiting object is
put on a free spot of the table, until the 18-object set is used up.
"""
import argparse
import math
import random
import sys
import time

import mujoco
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory as FJT
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.task import Future
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Float64, String
from trajectory_msgs.msg import JointTrajectoryPoint

sys.path.insert(0,get_package_share_directory('pbl_cell'))
from scene import (build, ROOT, ET, D435_CAMERA, FRONT_CAMERA, STAGING, feed_plan, footprint,
                   object_dimensions, staging_spot, CELL, TOP_CAMERA, TABLE_CAMERA, NERO, NERO_CAMERA, compile_spec)
from rgbd import RgbdCamera


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


GRIPPER = [6]  # actuator index of the gripper drive
TICK = .01      # simulated seconds per control tick
MAX_TICKS = 50  # ticks run in one callback to catch up with the wall clock (0.5 s;
                # physics is ~0.3 ms per tick, renders and a busy PC are not)
TCP_LINK = 'ag95_grasp_link'
GRIPPER_LINKS = [TCP_LINK, 'ag95_ag95_base_link', 'ag95_ag95_body'] + [
    f'ag95_{side}_{part}' for side in ('left', 'right')
    for part in ('inner_knuckle', 'outer_knuckle', 'finger', 'finger_pad')]


class Bridge(Node):
    def __init__(self, graphical, layout, seed, rgbd, feed_set='all'):
        super().__init__('pbl_mujoco')
        tree = build(layout, seed, feed_set)
        self.objects = [body.get('name') for body in tree.findall('worldbody/body[freejoint]')]
        self.model = compile_spec(tree).compile()   # with NERO attached in the NERO cell
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key('scan').id)
        mujoco.mj_forward(self.model,self.data)
        self.ids = self.model.actuator_trnid[:,0]
        self.names = [self.model.joint(i).name for i in self.ids]
        self.measured = [i for i in range(self.model.njnt) if self.model.jnt_type[i]==mujoco.mjtJoint.mjJNT_HINGE]
        self.joints = self.create_publisher(JointState,'joint_states',10)
        # Pad-to-pad opening from the finger geometry, as a gripper driver would report it.
        self.opening = self.create_publisher(Float64,'/gripper/opening',10)
        self.pad_half = float(self.model.geom('ag95_left_finger_pad_collision_0').size[0])
        self.scene_pub = self.create_publisher(PlanningScene,'planning_scene',1)
        self.surfaces = tree.findall("worldbody/geom[@type='box']")
        self.object_ids = {self.model.body(name).id: name for name in self.objects}
        self.finger_ids = {side: {self.model.body(f'ag95_{side}_{part}').id for part in ('finger', 'finger_pad')}
                           for side in ('left', 'right')}
        # Gripper drives (actuator index -> dof) that report success when they stall on an object.
        self.gripper_dofs = {GRIPPER[0]: self.model.jnt_dofadr[self.ids[GRIPPER[0]]]}
        self.nero_fingers = {}
        if NERO:
            nero_grip = self.names.index('nero_ag95_left_outer_knuckle_joint')
            self.gripper_dofs[nero_grip] = self.model.jnt_dofadr[self.ids[nero_grip]]
            self.nero_fingers = {side: {self.model.body(f'nero_ag95_{side}_{part}').id for part in ('finger', 'finger_pad')}
                                 for side in ('left', 'right')}
            self.nero_opening = self.create_publisher(Float64, '/nero/gripper/opening', 10)
            # Bodies of each arm, to report any contact between them (they must never touch).
            self.nero_bodies = {i for i in range(self.model.nbody) if self.model.body(i).name.startswith('nero_')}
            ur_root = self.model.body('base').id
            self.ur_bodies = {i for i in range(self.model.nbody)
                              if i not in self.nero_bodies and self.model.body_rootid[i] == ur_root}
            self.arm_contacts = 0
        self.attached = set()
        self.nero_held_before = set()
        self.grip_pose, self.grip_warned = {}, {}   # held object in the TCP frame when attached
        self.sent = {}            # object name -> (position, quaternion) last sent to MoveIt
        self.last_full = -1e9     # time of the last full planning-scene refresh
        self.active = {}
        self.servers = []
        controllers = [('arm_controller',list(range(6))),('gripper_controller',[6])]
        if NERO:
            first = self.names.index('nero_joint1')
            controllers += [('nero_arm_controller', list(range(first, first + 7))),
                            ('nero_gripper_controller', [self.names.index('nero_ag95_left_outer_knuckle_joint')])]
        for controller,indices in controllers:
            group = ReentrantCallbackGroup()
            async def execute(handle, indices=indices):
                return await self.execute(handle,indices)
            self.servers.append(ActionServer(self,FJT,controller+'/follow_joint_trajectory',execute,
                goal_callback=lambda goal,idx=indices:self.accept(goal,idx),
                cancel_callback=lambda _:CancelResponse.ACCEPT,callback_group=group))
        self.viewer = None
        if graphical:
            from mujoco import viewer
            self.viewer = viewer.launch_passive(self.model,self.data)
            self.viewer.cam.lookat[:]=(.33,0,-.20)
            self.viewer.cam.distance=2.35
            self.viewer.cam.elevation=-42
        if TABLE_CAMERA:
            # The fixed camera above the table takes the wrist camera's topics, so perception
            # and the label readers work unchanged (static TF instead of the arm's).
            self.rgbd = (RgbdCamera(self, self.model, self.data, TOP_CAMERA, '/camera/camera',
                                    'top_camera_color_optical_frame') if rgbd else None)
        else:
            self.rgbd = RgbdCamera(self, self.model, self.data, D435_CAMERA) if rgbd else None
        # The UR5e's wrist D435 when the fixed camera has its topics: /wrist_camera/camera/...
        # (shown in camera_view; rendered only while someone subscribes).
        self.wrist = (RgbdCamera(self, self.model, self.data, D435_CAMERA, '/wrist_camera/camera', boxes=None)
                      if rgbd and TABLE_CAMERA else None)
        # Fixed D435i on the front mast, for reading labels: /front_camera/camera/...
        self.nero_camera = (RgbdCamera(self, self.model, self.data, NERO_CAMERA, '/nero_camera/camera',
                                       'nero_camera_color_optical_frame', boxes='/nero_camera/detections_2d')
                            if rgbd and NERO else None)
        self.front = (RgbdCamera(self, self.model, self.data, FRONT_CAMERA, '/front_camera/camera',
                                 'front_camera_color_optical_frame', boxes='/front_camera/detections_2d')
                      if rgbd else None)
        self.frames=0
        self.wall=None  # wall-clock time (monotonic) the simulation has reached
        self.published=0  # frame of the last joint state
        self.timer=self.create_timer(TICK,self.step)
        self.create_timer(.5,self.publish_world)
        self.parked=set()  # feed: objects still waiting off the table (not in MoveIt's scene)
        if layout=='feed':
            initial,queue=feed_plan(seed,feed_set)
            self.queue=[name for name,code,label in queue]
            self.parked=set(self.queue)
            self.in_play=len(initial)  # objects kept on the table (or in the gripper) while any wait
            self.arrivals=random.Random(f'{seed}:arrivals')
            self.feed_due=None
            self.feed_pub=self.create_publisher(String,'/pbl/sim/feed',10)
            self.create_timer(.5,self.feed_step)
            self.get_logger().info(f'feed: {len(initial)} objects on the table, {len(self.queue)} waiting')

    def accept(self,goal,idx):
        tr=goal.trajectory
        names=[self.names[i] for i in idx]
        if sorted(tr.joint_names)!=sorted(names) or not tr.points:
            return GoalResponse.REJECT
        prev=-1
        limits=self.model.actuator_ctrlrange[[self.names.index(n) for n in tr.joint_names]]
        for p in tr.points:
            t=seconds(p.time_from_start)
            pos=np.asarray(p.positions)
            if (t<0 or t<=prev or len(pos)!=len(idx) or not np.isfinite(pos).all()
                or (pos<limits[:,0]-.0001).any() or (pos>limits[:,1]+.0001).any()):
                return GoalResponse.REJECT
            prev=t
        return GoalResponse.ACCEPT

    async def execute(self,handle,idx):
        old=self.active.pop(idx[0],None)
        if old is not None:
            # A new goal replaces the running one, as in ros2_control's trajectory
            # controller. Rejecting it instead can leave MoveIt stuck after a cancel.
            old_handle,old_done=old[0],old[-1]
            if old_handle.is_active:
                old_handle.abort()
            old_done.set_result(FJT.Result(error_code=FJT.Result.INVALID_GOAL,
                                           error_string='preempted by a newer goal'))
        tr=handle.request.trajectory
        indices=[self.names.index(n) for n in tr.joint_names]
        addresses=self.model.jnt_qposadr[self.ids[indices]]
        times=np.array([seconds(p.time_from_start) for p in tr.points])
        positions=np.array([p.positions for p in tr.points])
        if times[0]>0:
            times=np.insert(times,0,0.)
            positions=np.vstack((self.data.qpos[addresses],positions))
        done=Future()
        self.active[idx[0]]=(handle,indices,addresses,times,positions,self.data.time,done)
        return await done

    def step(self):
        # Keep simulated time in step with the wall clock. Rendering the camera
        # takes about 50 ms (colour) + 15 ms (depth) with software EGL, far more
        # than one 10 ms tick. Stepping once per callback then ran the
        # simulation slower than real time, and MoveIt aborted trajectories
        # that did not finish on time (error -6). Physics is cheap (0.3 ms per
        # tick), so the ticks missed during a slow callback are run here.
        now=time.monotonic()
        if self.wall is None:
            self.wall=now-TICK
        ticks=int((now-self.wall)/TICK)
        if ticks<1:
            return
        if ticks>MAX_TICKS:
            # Far behind (machine stalled for over 0.5 s): drop the lost time.
            ticks=MAX_TICKS
            self.wall=now-MAX_TICKS*TICK
        self.wall+=ticks*TICK
        camera_due=front_due=nero_due=wrist_due=False
        for _ in range(ticks):
            self.control()
            mujoco.mj_step(self.model,self.data,nstep=max(1,round(TICK/self.model.opt.timestep)))
            self.frames+=1
            camera_due|=self.frames%10==0
            # 5 Hz (labels are read from still frames), offset so the two cameras
            # never render in the same callback.
            front_due|=self.frames%20==5
            nero_due|=self.frames%20==15
            wrist_due|=self.frames%20==13   # wrist camera (fixed-camera cells), 5 Hz
        # The camera image is stamped like this joint state, so publish both together.
        if self.frames-self.published>=2 or camera_due or front_due:
            self.published=self.frames
            ids=self.measured
            msg=JointState(name=[self.model.joint(i).name for i in ids],
                position=self.data.qpos[self.model.jnt_qposadr[ids]].tolist(),
                velocity=self.data.qvel[self.model.jnt_dofadr[ids]].tolist())
            msg.header.stamp=self.get_clock().now().to_msg()
            self.joints.publish(msg)
            self.opening.publish(Float64(data=self.pad_gap()))
            if self.rgbd and camera_due:
                self.rgbd.publish(msg.header.stamp)
            if self.front and front_due:
                self.front.publish(msg.header.stamp)
            if self.wrist and wrist_due:
                self.wrist.publish(msg.header.stamp)
            if self.nero_camera and nero_due:
                self.nero_camera.publish(msg.header.stamp)
            if NERO:
                self.nero_opening.publish(Float64(data=self.pad_gap('nero_')))
                self.check_arm_contacts()
        if self.viewer and self.frames%4<ticks and self.viewer.is_running():
            self.viewer.sync()

    def control(self):
        """One control tick: follow the active trajectories and finish the goals that are done."""
        for slot,(goal,idx,addr,ts,qs,start,done) in list(self.active.items()):
            elapsed=self.data.time-start
            cmd=[np.interp(elapsed,ts,q) for q in qs.T]
            self.data.ctrl[idx]=cmd
            actual=self.data.qpos[addr]
            result=FJT.Result()
            if goal.is_cancel_requested:
                self.data.ctrl[idx]=actual
                goal.canceled()
            elif elapsed>=ts[-1] and max(abs(actual-qs[-1]))<.03:
                goal.succeed()
            elif (len(idx)==1 and idx[0] in self.gripper_dofs and elapsed>=ts[-1]+.3
                  and abs(self.data.qvel[self.gripper_dofs[idx[0]]])<.02):
                # The fingers stopped on an object. Keep squeezing (ctrl stays at
                # the target) and report success, like a gripper's stall detection.
                result.error_string='gripper stalled on an object'
                goal.succeed()
            elif elapsed>ts[-1]+2:
                result.error_code=FJT.Result.GOAL_TOLERANCE_VIOLATED
                result.error_string='MuJoCo joints did not reach target'
                if not (len(idx)==1 and idx[0] in self.gripper_dofs):
                    self.data.ctrl[idx]=actual
                goal.abort()
            else:
                if self.frames%5==0:
                    f=FJT.Feedback(joint_names=[self.names[i] for i in idx])
                    f.actual=JointTrajectoryPoint(positions=actual.tolist())
                    f.desired=JointTrajectoryPoint(positions=cmd)
                    goal.publish_feedback(f)
                continue
            del self.active[slot]
            done.set_result(result)

    def feed_step(self):
        """Bring the next waiting object in once one has left the table for good."""
        if not self.queue:
            return
        x0,x1,y0,y1=STAGING
        held=self.held_objects()
        outside=0
        table=[]
        for name in self.objects:
            if name in self.parked:
                continue
            body=self.data.body(name)
            x,y,z=body.xpos
            if x0-.02<=x<=x1+.02 and y0-.02<=y<=y1+.02:
                yaw=2*math.atan2(body.xquat[3],body.xquat[0])
                table.append(footprint(name.split('_',1)[0],x,y,yaw))
                continue
            dof=self.model.jnt_dofadr[self.model.joint(name+'_free').id]
            if name not in held and np.linalg.norm(self.data.qvel[dof:dof+3])<.01:
                outside+=1  # at rest in the bin, a buffer or on the floor
        active=len(self.objects)-len(self.parked)
        if active-outside>=self.in_play:
            self.feed_due=None
            return
        now=time.monotonic()
        if self.feed_due is None:
            self.feed_due=now+1.  # the operator takes a moment
            return
        if now<self.feed_due:
            return
        name=self.queue[0]
        code=name.split('_',1)[0]
        spot=staging_spot(self.arrivals,code,table,min_gap=.03)
        if spot is None:
            self.get_logger().warning(f'feed: no free spot on the table for {name} yet',throttle_duration_sec=10.)
            return
        x,y,yaw=spot
        adr=self.model.jnt_qposadr[self.model.joint(name+'_free').id]
        dof=self.model.jnt_dofadr[self.model.joint(name+'_free').id]
        self.data.qpos[adr:adr+7]=(x,y,object_dimensions(code)[-1]/2+.001,math.cos(yaw/2),0,0,math.sin(yaw/2))
        self.data.qvel[dof:dof+6]=0
        mujoco.mj_forward(self.model,self.data)
        self.queue.pop(0)
        self.parked.discard(name)
        self.feed_due=None
        line=f'feed: {name} put on the table at ({x:.3f}, {y:.3f}), {len(self.queue)} still waiting'
        self.get_logger().info(line)
        self.feed_pub.publish(String(data=line))

    def held_objects(self):
        """Objects touched by both fingers, i.e. grasped."""
        sides = {}
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            bodies = (int(self.model.geom_bodyid[contact.geom1]), int(self.model.geom_bodyid[contact.geom2]))
            for body, other in (bodies, bodies[::-1]):
                if body in self.object_ids:
                    for side, fingers in self.finger_ids.items():
                        if other in fingers:
                            sides.setdefault(self.object_ids[body], set()).add(side)
        return {name for name, touched in sides.items() if len(touched) == 2}

    def held_by_nero(self):
        """Objects touched by both of NERO's fingers."""
        sides = {}
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            bodies = (int(self.model.geom_bodyid[contact.geom1]), int(self.model.geom_bodyid[contact.geom2]))
            for body, other in (bodies, bodies[::-1]):
                if body in self.object_ids:
                    for side, fingers in self.nero_fingers.items():
                        if other in fingers:
                            sides.setdefault(self.object_ids[body], set()).add(side)
        return {name for name, touched in sides.items() if len(touched) == 2}

    def check_arm_contacts(self):
        """Warn on any contact between a UR5e body and a NERO body (the two arms must not touch)."""
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            a, b = int(self.model.geom_bodyid[c.geom1]), int(self.model.geom_bodyid[c.geom2])
            if (a in self.nero_bodies and b in self.ur_bodies) or (b in self.nero_bodies and a in self.ur_bodies):
                self.arm_contacts += 1
                if self.arm_contacts % 50 == 1:
                    self.get_logger().error(f'ARM CONTACT: {self.model.body(a).name} touches {self.model.body(b).name} '
                                            f'({self.arm_contacts} contact steps so far)')
                return

    def pad_gap(self, prefix=''):
        left = self.data.site(f'{prefix}ag95_left_finger_pad_center').xpos
        right = self.data.site(f'{prefix}ag95_right_finger_pad_center').xpos
        return float(np.linalg.norm(right - left) - 2 * self.pad_half)

    def grasp_report(self, name):
        """Ground truth of a grasp for debugging: pad gap and object yaw in the gripper."""
        gap = self.pad_gap()
        tcp = self.data.body(TCP_LINK).xmat.reshape(3, 3)
        obj = self.data.body(name).xmat.reshape(3, 3)
        closing = tcp[:, 1]
        yaw = np.degrees(np.arctan2(closing[1], closing[0]) - np.arctan2(obj[1, 0], obj[0, 0]))
        return f'True pad gap {gap * 1000:.1f} mm, closing axis at {yaw % 180:.1f} deg from the object X axis.'

    def publish_world(self):
        scene=PlanningScene(is_diff=True)
        scene.robot_state.is_diff=True
        def shape(name,kind,dimensions,xyz,quat):
            obj=CollisionObject(id=name,operation=CollisionObject.ADD)
            obj.header.frame_id='world'
            p=Pose()
            p.position.x,p.position.y,p.position.z=map(float,xyz)
            p.orientation.w,p.orientation.x,p.orientation.y,p.orientation.z=map(float,quat)
            obj.primitives=[SolidPrimitive(type=kind,dimensions=list(dimensions))]
            obj.primitive_poses=[p]
            return obj
        def add(*args):
            scene.world.collision_objects.append(shape(*args))
        # Send only what changed. MoveIt re-checks the path it is executing on
        # every scene update, and re-sending a held object every cycle made it
        # stop the arm mid-motion. A full refresh every 10 s covers restarts.
        full=time.monotonic()-self.last_full>10.
        if full:
            self.last_full=time.monotonic()
            for g in self.surfaces:
                add(g.get('name'),SolidPrimitive.BOX,2*np.fromstring(g.get('size'),sep=' '),np.fromstring(g.get('pos'),sep=' '),(1,0,0,0))
        held=self.held_objects()
        nero_held=self.held_by_nero() if NERO else set()
        for name in nero_held - self.nero_held_before:
            self.get_logger().info(f'{name} is held by NERO')
        # One more cycle of grace after NERO lets go: the object settles where it was put.
        nero_held, self.nero_held_before = nero_held | self.nero_held_before, nero_held
        for name in self.objects:
            if name in self.parked:
                continue
            k=name[0]
            dims=object_dimensions(name.split('_', 1)[0])
            body=self.data.body(name)
            # The circumscribed cylinder conservatively encloses each hexagon.
            if k=='B': typ,size=SolidPrimitive.BOX,dims
            else:typ,size=SolidPrimitive.CYLINDER,[dims[1],dims[0]/(2 if k=='C' else np.sqrt(3))]
            if name in held:
                # Diagnostics: the held object's pose in the TCP frame, against the one
                # MoveIt got when it was attached (slipping or pivoting in the grasp).
                tcp = self.data.body(TCP_LINK)
                rel_pos = tcp.xmat.reshape(3, 3).T @ (body.xpos - tcp.xpos)
                rel_rot = tcp.xmat.reshape(3, 3).T @ body.xmat.reshape(3, 3)
                if name not in self.attached:
                    self.grip_pose[name] = (rel_pos.copy(), rel_rot.copy())
                else:
                    p0, r0 = self.grip_pose.get(name, (rel_pos, rel_rot))
                    shift = float(np.linalg.norm(rel_pos - p0)) * 1000
                    turn = float(np.degrees(np.arccos(np.clip((np.trace(r0.T @ rel_rot) - 1) / 2, -1, 1))))
                    if (shift > 5 or turn > 5) and (shift, turn) > self.grip_warned.get(name, (0., 0.)):
                        self.grip_warned[name] = (shift + 5, turn + 5)
                        self.get_logger().warning(f'{name} moved in the grasp: {shift:.0f} mm, {turn:.0f} deg '
                                                  '(MoveIt still has it where it was attached)')
                if name not in self.attached:
                    # A grasped object moves with the gripper; MoveIt must plan with
                    # it attached and allow it to touch the fingers. Sent once.
                    scene.robot_state.attached_collision_objects.append(AttachedCollisionObject(
                        link_name=TCP_LINK,object=shape(name,typ,size,body.xpos,body.xquat),
                        touch_links=GRIPPER_LINKS))
                continue
            released=name in self.attached
            if released:
                self.grip_warned.pop(name, None)
            if released:
                scene.robot_state.attached_collision_objects.append(AttachedCollisionObject(
                    link_name=TCP_LINK,object=CollisionObject(id=name,operation=CollisionObject.REMOVE)))
            previous=self.sent.get(name)
            moved=(previous is None or np.linalg.norm(body.xpos-previous[0])>.001
                   or abs(abs(float(np.dot(body.xquat,previous[1])))-1)>1e-5)
            # Diagnostics: an object nobody holds that moves by more than 1 cm was knocked
            # (or is falling). Released objects settle in place, so they rarely trip this.
            if (previous is not None and not released and np.linalg.norm(body.xpos-previous[0])>.01
                    and name not in nero_held):
                self.get_logger().warning(f'{name} moved without being held: '
                                          f'({previous[0][0]:.3f}, {previous[0][1]:.3f}, {previous[0][2]:.3f}) -> '
                                          f'({body.xpos[0]:.3f}, {body.xpos[1]:.3f}, {body.xpos[2]:.3f})')
            if full or released or moved:
                add(name,typ,size,body.xpos,body.xquat)
                self.sent[name]=(body.xpos.copy(),body.xquat.copy())
        for name in held-self.attached:
            self.get_logger().info(f'{name} is held by both fingers: attached in MoveIt. {self.grasp_report(name)}')
        for name in self.attached-held:
            self.get_logger().info(f'{name} released: back in the MoveIt world')
        self.attached=held
        if scene.world.collision_objects or scene.robot_state.attached_collision_objects:
            self.scene_pub.publish(scene)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--viewer',action='store_true')
    parser.add_argument('--layout', choices=('basic', 'table', 'random', 'feed'), default='basic')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-rgbd', action='store_true')
    parser.add_argument('--feed-set', choices=('all', 'ag95'), default='all',
                        help='feed layout: all 18 objects, or those the AG95 can grasp (all 18 with the STL sizes)')
    args=parser.parse_args()
    rclpy.init(args=[])
    node=Bridge(args.viewer, args.layout, args.seed, not args.no_rgbd, args.feed_set)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        if node.rgbd:node.rgbd.close()
        if node.front:node.front.close()
        if node.viewer:node.viewer.close()
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
