#!/usr/bin/env python3
"""MuJoCo in place of the UR driver and the DH AG95 driver of real.launch.py (hardware:=virtual).

Offers exactly the interfaces the real task checks and uses, so real_feed, the panel,
ag95_bridge.py and move_group run unchanged:

  /joint_states (arm), /scaled_joint_trajectory_controller/follow_joint_trajectory
  /io_and_status_controller/robot_program_running
  /gripper/joint_states, /gripper/forward_position_controller/commands (DH register angle)
  /gripper/dynamic_joint_states (grip_state and grip_sample, the object-caught feedback)
  /controller_manager and /gripper/controller_manager list services

It also plays the operator who refills the supply area:

  /virtual_cell/supply     the next parts of the 22-part set (up to 4)
  /virtual_cell/shuffle    new poses for the parts now in the supply area
  /virtual_cell/clear      take the supply parts back (they come again first)
  /virtual_cell/reset      every part back to the start, pallet and buffers empty
  /virtual_cell/truth      std_msgs/String, JSON with the true pose of every part in play
  /virtual_cell/state      sensor_msgs/JointState, all MuJoCo positions for virtual_cameras.py

Never run this next to the real drivers. It refuses to start outside an isolated domain.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory as FJT
from control_msgs.msg import DynamicJointState, InterfaceValue
from controller_manager_msgs.msg import ControllerState, HardwareComponentState
from controller_manager_msgs.srv import ListControllers, ListHardwareComponents
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.task import Future
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import Trigger

sys.path.insert(0, get_package_share_directory('pbl_cell'))
import virtual_cell as vc  # noqa: E402

from pbl_task import ba_tip, gripper  # noqa: E402

ARM = 'scaled_joint_trajectory_controller'
TICK, SUBSTEPS = .01, 5
MAX_TICKS = 15              # per publication: a busy computer slows the cell, never silences its feedback
CAMERA_TICKS = 10           # 10 Hz, both cameras expose the same instant
DH_JOINT, DH_CLOSED, STROKE = 'left_outer_knuckle_joint', .93, .095
GRIPPER_SPEED = 1.4         # rad/s of the drive joint, about 0.7 s for the full stroke
GRIP_POLL = .04             # s between two readings of the DH grip state register
MOVING, REACHED, CAUGHT, DROPPED = range(4)     # register 0x0201
BATCH = 4
GOAL_TOLERANCE, SETTLE_TIME = .004, 2.


def seconds(stamp):
    return stamp.sec + stamp.nanosec*1e-9


def isolated():
    domain = os.getenv('ROS_DOMAIN_ID', '0')
    return domain not in ('', '0') and os.getenv('ROS_LOCALHOST_ONLY') == '1' \
        and os.getenv('PBL_VIRTUAL_CELL') == domain


class Spline:
    """Cubic between trajectory points, as the ros2_control trajectory controller does."""

    def __init__(self, times, positions, velocities):
        self.t, self.q, self.v = times, positions, velocities

    def __call__(self, now):
        if now >= self.t[-1]:
            return self.q[-1], np.zeros(self.q.shape[1])
        i = max(0, int(np.searchsorted(self.t, now, side='right')) - 1)
        h = self.t[i+1] - self.t[i]
        s = min(max((now - self.t[i])/h, 0.), 1.)
        a, b = self.q[i], self.q[i+1]
        if self.v is None:
            return a + s*(b-a), (b-a)/h
        va, vb = self.v[i]*h, self.v[i+1]*h
        c2, c3 = 3*(b-a) - 2*va - vb, 2*(a-b) + va + vb
        return a + s*(va + s*(c2 + s*c3)), (va + s*(2*c2 + 3*s*c3))/h


class VirtualHardware(Node):
    def __init__(self, args, home):
        super().__init__('virtual_hardware')
        cameras = yaml.safe_load(Path(args.cameras).read_text())['cameras']
        self.model, self.stickers = vc.build(Path(args.urdf).read_text(), cameras, args.front_preview, args.seed)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, self.data)
        joints = [self.model.joint(n) for n in vc.ARM_JOINTS]
        self.arm_q = [self.model.jnt_qposadr[j.id] for j in joints]
        self.arm_v = [self.model.jnt_dofadr[j.id] for j in joints]
        trn = {self.model.joint(int(self.model.actuator_trnid[i, 0])).name: i for i in range(self.model.nu)}
        self.arm_u = [trn[n] for n in vc.ARM_JOINTS]
        self.hand_u = trn[gripper.JOINT]
        # Stiffer than the original simulation: the real arm tracks within 0.1 mm.
        self.model.actuator_gainprm[self.arm_u, 0] *= 4
        self.model.actuator_biasprm[self.arm_u, 1] *= 4
        self.model.actuator_biasprm[self.arm_u, 2] *= 1.6
        self.lead = (-self.model.actuator_biasprm[self.arm_u, 2]/self.model.actuator_gainprm[self.arm_u, 0])
        self.target = np.array(home)
        self.trim = np.zeros(6)
        self.data.qpos[self.arm_q] = home
        self.data.ctrl[self.arm_u] = home
        self.hand_goal = self.hand_command = 0.
        self.grip, self.grip_sample, self.grip_gap, self.grip_time = REACHED, 0, None, -math.inf
        self.pads = [self.data.site(f'ag95_{s}_finger_pad_center') for s in ('left', 'right')]
        self.pad_half = .006034408569     # stock pads: the DH register is relative to them
        self.part_q = {n: self.model.jnt_qposadr[self.model.joint(n+'_free').id] for n in vc.NAMES}
        self.part_v = {n: self.model.jnt_dofadr[self.model.joint(n+'_free').id] for n in vc.NAMES}
        self.start = self.data.qpos.copy()
        mujoco.mj_forward(self.model, self.data)

        self.lying, self.auto = args.lying, args.auto_supply
        self.rng = random.Random(f'{args.seed}:supply')
        self.stand = {}
        self.queue = list(vc.NAMES)
        for name in vc.NAMES:
            self.solid(name, False)
        self.empty_since = None

        self.states = self.create_publisher(JointState, '/joint_states', 10)
        self.hand_states = self.create_publisher(JointState, '/gripper/joint_states', 10)
        self.grip_states = self.create_publisher(DynamicJointState, '/gripper/dynamic_joint_states', 10)
        self.frames = self.create_publisher(JointState, '/virtual_cell/state', 2)
        self.truth = self.create_publisher(String, '/virtual_cell/truth', 2)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.program = self.create_publisher(Bool, '/io_and_status_controller/robot_program_running', latched)
        self.program.publish(Bool(data=True))
        self.create_subscription(Float64MultiArray, '/gripper/forward_position_controller/commands', self.on_hand, 10)
        for manager, plugin, controller in (
                ('/controller_manager', 'ur_robot_driver/URPositionHardwareInterface', ARM),
                ('/gripper/controller_manager', 'dh_gripper_driver/DHGripperHardwareInterface',
                 'forward_position_controller')):
            self.create_service(ListHardwareComponents, manager+'/list_hardware_components',
                                lambda q, r, plugin=plugin: self.list_hardware(r, plugin))
            self.create_service(ListControllers, manager+'/list_controllers',
                                lambda q, r, name=controller: self.list_controllers(r, name))
        for name, action in (('supply', self.supply), ('shuffle', self.shuffle), ('clear', self.clear),
                             ('reset', self.reset)):
            self.create_service(Trigger, '/virtual_cell/'+name, lambda q, r, action=action: self.answer(r, action))
        self.goal = None
        self.action = ActionServer(self, FJT, f'/{ARM}/follow_joint_trajectory', self.execute,
                                   goal_callback=self.accept, cancel_callback=lambda _: CancelResponse.ACCEPT,
                                   callback_group=ReentrantCallbackGroup())
        self.viewer = None
        if args.viewer:
            from mujoco import viewer
            self.viewer = viewer.launch_passive(self.model, self.data, show_left_ui=False, show_right_ui=False)
            self.viewer.cam.lookat[:] = (.45, .15, 0.)
            self.viewer.cam.distance, self.viewer.cam.azimuth, self.viewer.cam.elevation = 2.1, -140, -32
        self.wall, self.ticks, self.behind = None, 0, 0.
        if args.supply:
            self.get_logger().info(self.supply())
        self.create_timer(TICK, self.step)
        self.create_timer(.5, self.operator)
        self.get_logger().info(f'virtual cell up, domain {os.getenv("ROS_DOMAIN_ID")}, seed {args.seed}. '
                               'No real robot is connected.')

    # ---- driver interfaces ----------------------------------------------------
    @staticmethod
    def list_hardware(response, plugin):
        component = HardwareComponentState(name='virtual', type='system')
        component.class_type = plugin
        component.state.id, component.state.label = 3, 'active'
        response.component = [component]
        return response

    @staticmethod
    def list_controllers(response, name):
        response.controller = [ControllerState(name=name, state='active')]
        return response

    def on_hand(self, msg):
        gap = STROKE*(1. - min(max(msg.data[0], 0.), DH_CLOSED)/DH_CLOSED)
        self.hand_goal = min(gripper.angle_for_gap(gap), ba_tip.CLOSED_ANGLE)

    def pad_gap(self):
        return float(np.linalg.norm(self.pads[0].xpos - self.pads[1].xpos)) - 2*self.pad_half

    def poll_grip(self):
        """The gripper's own judgement: stopped short of its closing target means caught."""
        if self.data.time - self.grip_time < GRIP_POLL:
            return
        gap, short = self.pad_gap(), None
        if self.grip_gap is not None:
            still = abs(gap - self.grip_gap) < .0002 and self.hand_command == self.hand_goal
            short = gap - gripper.gap_for_angle(self.hand_goal) > .002
            if not still:
                self.grip = DROPPED if self.grip in (CAUGHT, DROPPED) and self.hand_goal > 0 and not short else (
                    self.grip if self.grip == CAUGHT and self.hand_goal > 0 else MOVING)
            else:
                self.grip = CAUGHT if short else DROPPED if self.grip == DROPPED else REACHED
        self.grip_gap, self.grip_time = gap, self.data.time
        self.grip_sample += 1

    def accept(self, request):
        trajectory = request.trajectory
        if sorted(trajectory.joint_names) != sorted(vc.ARM_JOINTS) or not trajectory.points:
            return GoalResponse.REJECT
        times = [seconds(p.time_from_start) for p in trajectory.points]
        values = np.array([p.positions for p in trajectory.points])
        if values.shape != (len(times), 6) or not np.isfinite(values).all() or np.any(np.diff(times) <= 0) or times[0] < 0:
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    async def execute(self, handle):
        if self.goal is not None:
            old, _, _, done = self.goal
            self.goal = None
            if old.is_active:
                old.abort()
            done.set_result(FJT.Result(error_code=FJT.Result.INVALID_GOAL, error_string='preempted by a newer goal'))
        trajectory = handle.request.trajectory
        order = [trajectory.joint_names.index(n) for n in vc.ARM_JOINTS]
        times = np.array([seconds(p.time_from_start) for p in trajectory.points])
        positions = np.array([p.positions for p in trajectory.points])[:, order]
        velocities = (np.array([p.velocities for p in trajectory.points])[:, order]
                      if all(len(p.velocities) == 6 for p in trajectory.points) else None)
        if times[0] > 0:
            times = np.insert(times, 0, 0.)
            positions = np.vstack((self.target, positions))
            velocities = None if velocities is None else np.vstack((np.zeros(6), velocities))
        done = Future()
        if len(times) == 1:
            times, positions = np.array([0., TICK]), np.vstack((positions, positions))
            velocities = None
        self.goal = (handle, Spline(times, positions, velocities), self.data.time, done)
        return await done

    # ---- control --------------------------------------------------------------
    def control(self):
        speed = np.zeros(6)
        if self.goal is not None:
            handle, spline, started, done = self.goal
            now = self.data.time - started
            result = FJT.Result()
            if handle.is_cancel_requested:
                self.target = self.data.qpos[self.arm_q].copy()
                handle.canceled()
            else:
                self.target, speed = spline(now)
                error = np.abs(self.data.qpos[self.arm_q] - spline.q[-1]).max()
                still = np.abs(self.data.qvel[self.arm_v]).max() < .005
                if now >= spline.t[-1] and error < GOAL_TOLERANCE and still:
                    handle.succeed()
                elif now > spline.t[-1] + SETTLE_TIME:
                    result.error_code = FJT.Result.GOAL_TOLERANCE_VIOLATED
                    result.error_string = f'joints {math.degrees(error):.2f} deg from the goal (contact?)'
                    self.target = self.data.qpos[self.arm_q].copy()
                    handle.abort()
                else:
                    result = None
            if result is not None:
                self.goal = None
                done.set_result(result)
        # The payload is not in the model of the controller: trim the remaining offset at rest.
        if not speed.any():
            self.trim = np.clip(self.trim + 4.*TICK*(self.target - self.data.qpos[self.arm_q]), -.02, .02)
        self.data.ctrl[self.arm_u] = self.target + self.lead*speed + self.trim
        step = GRIPPER_SPEED*TICK
        self.hand_command += min(max(self.hand_goal - self.hand_command, -step), step)
        self.data.ctrl[self.hand_u] = self.hand_command

    def step(self):
        now = time.monotonic()
        if self.wall is None:
            self.wall = now - TICK
        count = int((now - self.wall)/TICK)
        if count < 1:
            return
        if count > MAX_TICKS:
            self.behind += (count-MAX_TICKS)*TICK
            if self.behind > .5:
                self.get_logger().warning(f'이 PC의 부하로 가상 셀이 {self.behind:.1f}초 느려졌습니다.')
                self.behind = 0.
            count, self.wall = MAX_TICKS, now - MAX_TICKS*TICK
        self.wall += count*TICK
        exposure = False
        for _ in range(count):
            self.control()
            mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
            self.ticks += 1
            exposure |= self.ticks % CAMERA_TICKS == 0
        stamp = self.get_clock().now().to_msg()
        msg = JointState(name=list(vc.ARM_JOINTS), position=self.data.qpos[self.arm_q].tolist(),
                         velocity=self.data.qvel[self.arm_v].tolist(), effort=[0.]*6)
        msg.header.stamp = stamp
        self.states.publish(msg)
        hand = JointState(name=[DH_JOINT], position=[
            min(max(DH_CLOSED*(1. - self.pad_gap()/STROKE), 0.), DH_CLOSED)])
        hand.header.stamp = stamp
        self.hand_states.publish(hand)
        self.poll_grip()
        grip = DynamicJointState(joint_names=[DH_JOINT], interface_values=[InterfaceValue(
            interface_names=['position', 'grip_state', 'grip_sample'],
            values=[hand.position[0], float(self.grip), float(self.grip_sample)])])
        grip.header.stamp = stamp
        self.grip_states.publish(grip)
        if exposure:
            frame = JointState(position=self.data.qpos.tolist())
            frame.header.stamp = stamp
            self.frames.publish(frame)
        if self.viewer and self.viewer.is_running() and self.ticks % 4 < count:
            self.viewer.sync()

    # ---- operator -------------------------------------------------------------
    def answer(self, response, action):
        try:
            response.message = action()
            response.success = True
        except RuntimeError as error:
            response.message = str(error)
        self.get_logger().info(response.message)
        return response

    def position(self, name):
        return self.data.qpos[self.part_q[name]:self.part_q[name]+3]

    def on_supply(self, margin=.03):
        x0, x1, y0, y1 = vc.SUPPLY
        out = []
        for name in vc.NAMES:
            x, y, z = self.position(name)
            if name not in self.queue and x0-margin < x < x1+margin and y0-margin < y < y1+margin and -.05 < z < .09:
                out.append(name)
        return out

    def solid(self, name, on):
        """Parts waiting under the deck float without contacts. That halves the physics load."""
        geom = self.model.geom(name+'_shape').id
        self.model.geom_contype[geom] = self.model.geom_conaffinity[geom] = int(on)
        self.model.body_gravcomp[self.model.body(name).id] = 0. if on else 1.

    def put(self, name, pose):
        q, v = self.part_q[name], self.part_v[name]
        self.data.qpos[q:q+7] = pose
        self.data.qvel[v:v+6] = 0

    def place(self, names, others=()):
        """Set parts down like an operator: apart from each other, some boxes on their side."""
        outlines = []
        for name in others:
            q = self.data.qpos[self.part_q[name]:self.part_q[name]+7]
            radius = math.hypot(*vc.dimensions(vc.code_of(name))[:2])/2 + .01
            outlines.append([(q[0]+radius*math.cos(a), q[1]+radius*math.sin(a))
                             for a in np.linspace(0, 2*math.pi, 12, endpoint=False)])
        done = []
        for name in names:
            code = vc.code_of(name)
            stands = list(vc.lying_axes(code))
            stand = self.rng.choice(stands) if stands and self.rng.random() < self.lying else 'upright'
            spot = vc.free_spot(self.rng, code, stand, outlines)
            if spot is None:
                break
            outlines.append(vc.outline(code, stand, *spot))
            turn, _, height = vc.resting(code, stand, spot[2])
            self.solid(name, True)
            self.put(name, (*spot[:2], vc.CLOTH_TOP + height/2 + .0005, *turn))
            self.stand[name] = stand
            done.append(name)
        mujoco.mj_forward(self.model, self.data)
        return done

    def guard(self):
        """An operator only reaches in while the arm stands still with an empty hand."""
        if self.goal is not None or self.pad_gap() < .085:
            raise RuntimeError('로봇이 움직이거나 물체를 잡고 있어 공급하지 않았습니다.')

    def supply(self):
        self.guard()
        present = self.on_supply()
        count = min(BATCH - len(present), len(self.queue))
        if count <= 0:
            raise RuntimeError('공급 영역이 이미 찼습니다.' if self.queue else '남은 물체가 없습니다.')
        done = self.place(self.queue[:count], present)
        self.queue = self.queue[len(done):]
        return f'공급 {", ".join(done)} · 대기 {len(self.queue)}개'

    def shuffle(self):
        self.guard()
        present = self.on_supply()
        if not present:
            raise RuntimeError('공급 영역에 물체가 없습니다.')
        return '다시 배치 ' + ', '.join(self.place(present))

    def park(self, name):
        q = self.part_q[name]
        self.put(name, self.start[q:q+7])
        self.solid(name, False)

    def clear(self):
        self.guard()
        present = self.on_supply()
        for name in present:
            self.park(name)
        self.queue = present + self.queue
        mujoco.mj_forward(self.model, self.data)
        return f'공급 영역 비움 · 대기 {len(self.queue)}개'

    def reset(self):
        self.guard()
        for name in vc.NAMES:
            self.park(name)
        self.queue = list(vc.NAMES)
        self.stand.clear()
        mujoco.mj_forward(self.model, self.data)
        return '모든 물체를 처음 상태로 되돌림 · 패널에서 팔레트 초기화도 누르세요.'

    def operator(self):
        parts = []
        for index, name in enumerate(vc.NAMES):
            if name in self.queue:
                continue
            q = self.data.qpos[self.part_q[name]:self.part_q[name]+7]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, q[3:])
            up = rotation.reshape(3, 3)[2]
            dims = vc.dimensions(vc.code_of(name))
            half = np.array(dims)/2 if len(dims) == 3 else np.array([dims[0]/2, dims[0]/2, dims[1]/2])
            parts.append(dict(name=name, code=vc.code_of(name), label=vc.PARTS[index][1], sticker=self.stickers[name],
                              x=float(q[0]), y=float(q[1]), top=float(q[2] + np.abs(up) @ half),
                              rotation=np.round(rotation, 6).tolist(), stand=self.stand.get(name, 'upright')))
        supply = self.on_supply()
        self.truth.publish(String(data=json.dumps(dict(parts=parts, supply=supply, waiting=len(self.queue)))))
        if not self.auto or not self.queue:
            return
        idle = not supply and self.goal is None and self.pad_gap() > .085 \
            and np.allclose(self.data.qpos[self.arm_q], self.home_reference, atol=.01)
        if not idle:
            self.empty_since = None
        elif self.empty_since is None:
            self.empty_since = time.monotonic()
        elif time.monotonic() - self.empty_since > 4.:
            self.empty_since = None
            self.get_logger().info(self.supply())


def home_joints():
    from pbl_task import wrist_scan
    return wrist_scan.target_joints('vertical_compact')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--urdf', required=True)
    parser.add_argument('--cameras', required=True)
    parser.add_argument('--front-preview', required=True)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--lying', type=float, default=0.)
    parser.add_argument('--supply', action='store_true', help='put the first parts down at the start')
    parser.add_argument('--auto-supply', action='store_true', help='refill an empty supply while the arm waits at the scan pose')
    parser.add_argument('--viewer', action='store_true')
    args, ros_args = parser.parse_known_args()
    if not isolated():
        raise SystemExit('virtual_hardware needs the isolated domain of virtual_cell.launch.py')
    rclpy.init(args=ros_args)
    home = home_joints()
    VirtualHardware.home_reference = np.array(home)
    node = VirtualHardware(args, home)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.viewer:
            node.viewer.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
