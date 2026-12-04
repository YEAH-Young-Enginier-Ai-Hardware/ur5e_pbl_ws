"""NERO helper for the two-arm cell (cell opt3n, branch sim-nero).

The pick demo (UR5e) is the one brain: it chooses NERO's jobs and owns the zones. NERO takes an
object whose label is not known yet from the table, shows it to its own camera, then stores an N
in the N buffer (the spot the demo reserved) or puts anything else back where it was (label known
now, so the UR5e picks it without inspecting it).

Messages (std_msgs/String, JSON):
  /nero/job    demo -> NERO  {"id", "code", "x", "y", "yaw", "tcp_z", "open_angle", "width",
                              "store": {"x", "y", "yaws": [...], "place_tcp_z"} or null}
  /nero/event  NERO -> demo  {"type": "request"|"release", "zone": "table"|"nbuf"}
                             {"type": "result", "id", "label", "outcome": "stored"|"returned"|"failed",
                              "x", "y", "yaw", "why", "seconds"}
  /nero/grant  demo -> NERO  {"zone"}

Kinematics and collision checks run on MuJoCo models: NERO alone for IK, the whole cell (tables,
buffers, objects from the simulator's planning scene, the UR5e at its current joints) for checking
every joint-space line NERO drives. Runs with the MuJoCo Python (like the simulator bridge).
"""
import json
import math
import os
import sys
import time

import mujoco
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from moveit_msgs.msg import PlanningScene
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

sys.path.insert(0, get_package_share_directory('pbl_cell'))
import scene  # noqa: E402  (NERO_BASE, NERO_YAW, NERO_STATION, build, compile_spec)

from pbl_perception.catalog import CATALOG  # noqa: E402
from pbl_task import gripper  # noqa: E402
from pbl_task.labels import LabelCamera, held_box  # noqa: E402

JOINTS = [f'nero_joint{i}' for i in range(1, 8)]
GRIP_JOINT = 'nero_' + gripper.JOINT
APPROACH = .10            # pre-grasp height above the grasp pose (as the UR5e)
TOP_BAND = .245           # highest TCP (world Z) NERO reaches pointing straight down from its pedestal
GAP_TOLERANCE = .008
SPEED, CARRY, SLOW = .6, .4, .35   # speed scalings of 1 rad/s, 2 rad/s^2 (assumed: the URDF gives none)


def down(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[0., c, s], [0., s, -c], [-1., 0., 0.]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


TILT = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])   # approach -> +X, as the UR5e's inspection


class Kin:
    """NERO + AG95 alone, base at NERO_BASE / NERO_YAW: FK and 6D IK of the TCP (ag95_grasp_link)."""

    def __init__(self):
        share = get_package_share_directory('pbl_cell')
        spec = mujoco.MjSpec.from_file(os.path.join(share, 'nero_ag95.xml'))
        spec.meshdir = os.path.join(share, 'assets')
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site('urdf_tcp').id
        self.lo, self.hi = self.m.jnt_range[:7, 0].copy(), self.m.jnt_range[:7, 1].copy()
        self.Rb = rot_z(scene.NERO_YAW)
        self.pb = np.array(scene.NERO_BASE)

    def fk(self, q):
        self.d.qpos[:7] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.pb + self.Rb @ self.d.site_xpos[self.site], self.Rb @ self.d.site_xmat[self.site].reshape(3, 3)

    def ik(self, p, R, seed, iters=300):
        q = np.clip(np.array(seed, float), self.lo + 1e-4, self.hi - 1e-4)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mid = (self.lo + self.hi) / 2
        for _ in range(iters):
            pos, Rq = self.fk(q)
            ep = p - pos
            eo = .5 * sum(np.cross(Rq[:, i], R[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(eo) < 4e-3:
                return q
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([self.Rb @ jp[:, :7], self.Rb @ jr[:, :7]])
            e = np.concatenate([ep, eo])
            lam = 1e-4 + 1e-2 * np.linalg.norm(e)
            JJ = J @ J.T + lam * np.eye(6)
            dq = J.T @ np.linalg.solve(JJ, e)
            N = np.eye(7) - J.T @ np.linalg.solve(JJ, J)
            dq += .1 * N @ (mid - q)
            n = np.linalg.norm(dq)
            if n > .25:
                dq *= .25 / n
            q = np.clip(q + dq, self.lo + 1e-4, self.hi - 1e-4)
        return None

    def ik_any(self, p, R, seeds, tries=24):
        """Solution nearest the first seed among those found from each seed; random seeds
        (joint 1 turned towards the target) if none of them converges."""
        best = None
        for s in seeds:
            if s is None:
                continue
            q = self.ik(p, R, s)
            if q is not None:
                d = float(np.abs(q - seeds[0]).max()) if seeds[0] is not None else 0.
                if best is None or d < best[0]:
                    best = (d, q)
        if best is None:
            rng = np.random.default_rng(int(1000 * (p[0] + 3 * p[1])) % 100000)
            local = self.Rb.T @ (np.asarray(p) - self.pb)
            for _ in range(tries):
                s = rng.uniform(self.lo, self.hi)
                s[0] = np.clip(math.atan2(local[1], local[0]) + rng.uniform(-.4, .4), self.lo[0], self.hi[0])
                q = self.ik(p, R, s, 200)
                if q is not None:
                    return q
        return None if best is None else best[1]


class World:
    """The whole cell for collision checks: objects follow the simulator's planning scene."""

    def __init__(self, layout, seed, feed_set):
        self.m = scene.compile_spec(scene.build(layout, seed, feed_set)).compile()
        self.d = mujoco.MjData(self.m)
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key('scan').id)
        self.joint_adr = {self.m.joint(i).name: self.m.jnt_qposadr[i] for i in range(self.m.njnt)
                          if self.m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE}
        self.objects = {}
        for j in range(self.m.njnt):
            if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                self.objects[self.m.body(int(self.m.jnt_bodyid[j])).name] = self.m.jnt_qposadr[j]
        self.nero_bodies = {i for i in range(self.m.nbody) if self.m.body(i).name.startswith('nero_')}
        self.finger_bodies = {i for i in self.nero_bodies if 'finger' in self.m.body(i).name}
        self.body_of = {self.m.body(i).name: i for i in range(self.m.nbody)}

    def set_joints(self, names, values):
        for n, v in zip(names, values):
            if n in self.joint_adr:
                self.d.qpos[self.joint_adr[n]] = v

    def set_object(self, name, pos, quat):
        if name in self.objects:
            a = self.objects[name]
            self.d.qpos[a:a + 3] = pos
            self.d.qpos[a + 3:a + 7] = quat

    def blocked(self, q, held=None, ignore_held_below=None):
        """First contact of NERO (or the object it holds) with anything else, or None."""
        self.set_joints(JOINTS, q)
        held_body = None
        if held is not None:
            name, offset_pos, offset_rot, kin = held
            p, R = kin.fk(q)
            Ro = R @ offset_rot
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, Ro.flatten())
            self.set_object(name, p + R @ offset_pos, quat)
            held_body = self.body_of[name]
        mujoco.mj_forward(self.m, self.d)
        mine = self.nero_bodies | ({held_body} if held_body is not None else set())
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.dist > -.001:
                continue
            a, b = int(self.m.geom_bodyid[c.geom1]), int(self.m.geom_bodyid[c.geom2])
            if a not in mine and b not in mine:
                continue
            if a in self.nero_bodies and b in self.nero_bodies:
                continue                      # NERO with itself (the gripper's own links touch)
            if held_body in (a, b):
                other = b if a == held_body else a
                if other in self.nero_bodies:
                    continue                  # the held object in the fingers
                if ignore_held_below is not None and c.pos[2] < ignore_held_below:
                    continue                  # the held object on the surface it stands on
            return f'{self.m.body(a).name}/{self.m.body(b).name}'
        return None


class Nero(Node):
    def __init__(self):
        super().__init__('nero_helper')
        layout = self.declare_parameter('layout', 'feed').value
        seed = int(self.declare_parameter('seed', 7).value)
        feed_set = self.declare_parameter('feed_set', 'all').value
        self.kin = Kin()
        self.world = World(layout, seed, feed_set)
        self.joints = {}
        self.opening = None
        self.granted = set()
        self.held = set()
        self.jobs = []
        self.create_subscription(JointState, '/joint_states', self.on_joints, 20)
        self.create_subscription(Float64, '/nero/gripper/opening', lambda m: setattr(self, 'opening', m.data), 10)
        self.create_subscription(PlanningScene, '/planning_scene', self.on_scene, 10)
        self.create_subscription(String, '/nero/job', lambda m: self.jobs.append(json.loads(m.data)), 10)
        self.create_subscription(String, '/nero/grant', self.on_grant, 10)
        self.events = self.create_publisher(String, '/nero/event', 10)
        self.arm = ActionClient(self, FollowJointTrajectory, '/nero_arm_controller/follow_joint_trajectory')
        self.hand = ActionClient(self, FollowJointTrajectory, '/nero_gripper_controller/follow_joint_trajectory')
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.camera = LabelCamera(self, self.tf, namespace='/nero_camera/camera', detections='/nero_camera/detections_2d')
        sd = math.atan2(scene.NERO_STATION[1] - scene.NERO_BASE[1], scene.NERO_STATION[0] - scene.NERO_BASE[0])
        self.station_dir = sd
        self.R_station = rot_z(sd) @ TILT @ down(math.pi / 2)
        self.home = self.seed_home = None

    # ---- plumbing ----
    def on_joints(self, m):
        self.joints.update(zip(m.name, m.position))

    def on_scene(self, m):
        for o in m.world.collision_objects:
            if o.id in self.world.objects and o.primitive_poses:
                p = o.primitive_poses[0]
                self.world.set_object(o.id, (p.position.x, p.position.y, p.position.z),
                                      (p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z))

    def on_grant(self, m):
        self.granted.add(json.loads(m.data)['zone'])

    def send(self, payload):
        self.events.publish(String(data=json.dumps(payload)))

    def q(self):
        return np.array([self.joints.get(n, 0.) for n in JOINTS])

    def sync_world(self):
        names = list(self.joints)
        self.world.set_joints(names, [self.joints[n] for n in names])

    def pause(self, seconds):   # LabelCamera.snapshot() waits through its node's pause()
        self.spin_for(seconds)

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=.02)

    ORDER = ('table', 'front', 'nbuf')   # always taken in this order (the demo's UR5e does the same)

    def zone(self, name):
        if name in self.held:
            return
        assert all(self.ORDER.index(h) < self.ORDER.index(name) for h in self.held), (self.held, name)
        self.granted.discard(name)
        self.send({'type': 'request', 'zone': name})
        asked, last = time.monotonic(), time.monotonic()
        while name not in self.granted:
            rclpy.spin_once(self, timeout_sec=.02)
            if time.monotonic() - last > 20.:
                last = time.monotonic()
                self.get_logger().warning(f'waiting {last - asked:.0f} s for zone {name} (holding {sorted(self.held)}); '
                                          'asking again')
                self.send({'type': 'request', 'zone': name})
        self.held.add(name)

    def leave(self, name):
        if name not in self.held:
            return
        self.held.discard(name)
        self.granted.discard(name)
        self.send({'type': 'release', 'zone': name})

    def leave_all(self):
        for z in list(self.held):
            self.leave(z)

    # ---- motion ----
    def clear_line(self, a, b, held=None, skip_end=0., skip_start=0., ignore_below=None):
        self.sync_world()
        n = max(6, int(math.ceil(float(np.abs(b - a).max()) / .04)))
        for k in range(n + 1):
            f = k / n
            if f < skip_start or f > 1 - skip_end:
                continue
            hit = self.world.blocked(a + (b - a) * f, held, ignore_below)
            if hit:
                return hit
        return None

    @staticmethod
    def ur5_in(pair):
        return any(not b.startswith('nero_') and b.endswith(('_link', 'ag95_body', 'mount')) and
                   not b.startswith(('pallet', 'table', 'side_table')) for b in pair.split('/'))

    def run(self, client, names, points, what):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = names
        for q, t in points:
            p = JointTrajectoryPoint(positions=[float(v) for v in q])
            p.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
            goal.trajectory.points.append(p)
        for attempt in range(3):
            future = client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, future, timeout_sec=10.)
            handle = future.result()
            if handle is not None and handle.accepted:
                break
            self.get_logger().warning(f'{what}: goal not accepted ({"no answer" if handle is None else "rejected"}), '
                                      f'attempt {attempt + 1}/3')
            self.spin_for(.5)
            # The trajectory starts where the arm was; it may have moved a little meanwhile.
            goal.trajectory.points[0].positions = [float(v) for v in self.q()] if names == JOINTS else \
                goal.trajectory.points[0].positions
        else:
            raise RuntimeError(f'{what}: goal rejected')
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result, timeout_sec=points[-1][1] + 10.)
        if result.result() is None or result.result().result.error_code != 0:
            why = '' if result.result() is None else result.result().result.error_string
            raise RuntimeError(f'{what}: controller error ({why or "no result"})')
        self.spin_for(.1)

    def line(self, target, scaling, what, held=None, check=True, **check_args):
        self.get_logger().debug(f'{what}: line')
        start = self.q()
        target = np.asarray(target, float)
        if check:
            # Blocked by the UR5e (it moves on): wait for it up to 15 s; by anything else: give up.
            deadline = time.monotonic() + 15.
            while True:
                hit = self.clear_line(start, target, held, **check_args)
                if not hit or not self.ur5_in(hit) or time.monotonic() > deadline:
                    break
                self.spin_for(.5)
            if hit:
                raise RuntimeError(f'{what}: blocked ({hit})')
        v, a = scaling, 2. * scaling
        dist = float(np.abs(target - start).max())
        if dist < 1e-3:
            return
        ta = v / a
        if dist < v * ta:
            ta = math.sqrt(dist / a)
            total, vp = 2 * ta, a * ta
        else:
            total, vp = dist / v + ta, v

        def frac(t):
            if t < ta:
                d = .5 * a * t * t
            elif t < total - ta:
                d = .5 * a * ta * ta + vp * (t - ta)
            else:
                d = dist - .5 * a * (total - t) ** 2
            return min(max(d / dist, 0.), 1.)
        pts = [(start + (target - start) * frac(total * k / 25), total * k / 25) for k in range(26)]
        self.run(self.arm, JOINTS, pts, what)

    def vertical(self, z, R, scaling, what, held=None, check=True, partial=False):
        """Straight up or down to TCP height z (keeping x, y and the rotation), by IK every 1 cm.
        partial: going up, stop where the arm can no longer point straight down (top of its band)."""
        q0 = self.q()
        p0, _ = self.kin.fk(q0)
        steps = max(2, int(abs(z - p0[2]) / .01))
        qs, q = [q0], q0
        for k in range(1, steps + 1):
            p = p0.copy()
            p[2] = p0[2] + (z - p0[2]) * k / steps
            q = self.kin.ik(p, R, q)
            if q is None:
                if partial and len(qs) > 1:
                    break
                raise RuntimeError(f'{what}: no IK at z {p[2]:.3f}')
            qs.append(q)
        if len(qs) < 2:
            return
        if check:
            for k, q in enumerate(qs[1:-2], 1):   # the last 2 cm next to the surface are not checked
                hit = self.world.blocked(q, held)
                if hit:
                    raise RuntimeError(f'{what}: blocked ({hit})')
        cart = .1 * scaling / SLOW                 # 0.1 m/s along the line at SLOW
        t, pts = .1, [(qs[0], 0.)]
        for a, b in zip(qs, qs[1:]):
            t += max(.01 / cart, float(np.abs(b - a).max()) / scaling)
            pts.append((b, t))
        self.run(self.arm, JOINTS, pts, what)

    def grip(self, angle, what):
        self.run(self.hand, [GRIP_JOINT], [(np.array([angle]), .6)], what)
        self.spin_for(.3)

    def solve_down(self, x, y, z, yaws):
        """Joints with the TCP straight down at (x, y, z) for one of the closing yaws; (q, yaw) or None."""
        seeds = [self.q(), self.seed_home]
        best = None
        for yaw in yaws:
            q = self.kin.ik_any(np.array([x, y, z]), down(yaw), seeds)
            if q is not None:
                d = float(np.abs(q - self.q()).max())
                if best is None or d < best[0]:
                    best = (d, q, yaw)
        return None if best is None else (best[1], best[2])

    @staticmethod
    def up_pose(q1):
        """Straight up with joint 1 at q1 (the same pose for any q1)."""
        return np.array([q1, 0., 0., 0., 0., 0., 0.])

    def go(self, target, scaling, what, held=None):
        """Between zones through straight-up poses: up where it is, turn the base there (the upright
        arm sweeps nothing), then down to the target. Turning while low swept NERO across the table's
        +Y edge, into the UR5e (two contacts and a blocked carry, CN seed 13, 2026-12-05)."""
        target = np.asarray(target, float)
        for t in (self.up_pose(self.q()[0]), self.up_pose(target[0]), target):
            if float(np.abs(t - self.q()).max()) > 1e-3:
                self.line(t, scaling, what, held)

    def go_home(self, held=None):
        """Straight up where it is. Never gives up while the UR5e is in the way: NERO keeps its zones
        until it is up (releasing them with the arm still down let the UR5e run into it)."""
        started = time.monotonic()
        while True:
            try:
                self.line(self.up_pose(self.q()[0]), SPEED, 'home', held)
                return
            except RuntimeError as error:
                if time.monotonic() - started > 60.:
                    self.get_logger().error(f'{error}; going up unchecked')
                    self.line(self.up_pose(self.q()[0]), SLOW, 'home', held, check=False)
                    return
                self.get_logger().warning(f'{error}; waiting')
                self.spin_for(1.)

    # ---- the job ----
    def look(self, grasp_item, tcp_above_centre):
        try:
            stickers = self.camera.snapshot()
        except TimeoutError:
            return None
        p, R = self.kin.fk(self.q())
        return LabelCamera.labels_of(stickers, held_box(R, p, grasp_item, tcp_above_centre))

    def do(self, job):
        started = time.monotonic()
        code = job['code']
        item = CATALOG[code]
        x, y, tcp_z, yaw = job['x'], job['y'], job['tcp_z'], job['yaw']
        above_z = min(tcp_z + APPROACH, TOP_BAND)
        lift_z = min(TOP_BAND, max(tcp_z + .14, above_z))
        up = tcp_z - item.height / 2                   # TCP above the object's centre
        result = {'type': 'result', 'id': job['id'], 'label': None, 'outcome': 'failed', 'x': x, 'y': y, 'yaw': yaw}
        holding = False
        try:
            self.zone('table')
            sol = self.solve_down(x, y, above_z, [yaw, yaw + math.pi])
            if sol is None:
                raise RuntimeError('no IK above the object')
            q_above, yaw = sol
            result['yaw'] = yaw
            self.grip(job['open_angle'], 'open')
            self.go(q_above, SPEED, f'above {code}')
            self.vertical(tcp_z, down(yaw), SLOW, f'down to {code}', check=False)
            self.grip(gripper.CLOSED_ANGLE, f'close on {code}')
            if self.opening is None or abs(self.opening - job['width']) > GAP_TOLERANCE:
                self.grip(job['open_angle'], 'release')
                self.vertical(above_z, down(yaw), SLOW, 'retreat', check=False, partial=True)
                raise RuntimeError(f'finger gap {1000 * (self.opening or 0):.0f} mm, expected {1000 * job["width"]:.0f} mm')
            holding = True
            self.get_logger().info(f'{code}: holding it, lifting')
            p_tcp, R_tcp = self.kin.fk(self.q())
            name = self.world_name(code, x, y)
            adr = self.world.objects[name]
            obj_pos = self.world.d.qpos[adr:adr + 3].copy()
            obj_rot = np.empty(9)
            mujoco.mju_quat2Mat(obj_rot, self.world.d.qpos[adr + 3:adr + 7])
            held = (name, R_tcp.T @ (obj_pos - p_tcp), R_tcp.T @ obj_rot.reshape(3, 3), self.kin)
            self.vertical(lift_z, down(yaw), SLOW, f'lift {code}', held=None, check=False, partial=True)
            # Show it to the camera: the object's bottom towards the camera.
            centre = np.array(scene.NERO_STATION)
            R_view = self.R_station
            q_view = self.kin.ik_any(centre - R_view[:, 0] * up, R_view, [self.q(), self.seed_home])
            if q_view is None:
                raise RuntimeError('no IK at the camera')
            self.get_logger().info(f'{code}: to the camera')
            self.zone('front')     # the way to the camera passes near the UR5e's inspection
            self.line(self.up_pose(self.q()[0]), CARRY, f'up with {code}', held)
            self.leave('table')    # upright: off the table, the UR5e may use it already
            self.go(q_view, CARRY, f'show {code}', held=held)
            labels = []
            for turn in (0., math.pi / 2, -math.pi / 2, math.pi):
                if turn:
                    R_t = R_view @ rot_x(turn)
                    q_t = self.kin.ik(centre - R_t[:, 0] * up, R_t, self.q())
                    if q_t is None:
                        continue
                    self.line(q_t, SPEED, 'turn', held=held, check=False)
                self.spin_for(.4)
                labels.append(self.look(item, up))
                if labels[-1] in ('H', 'F'):
                    break
            label = next((w for w in ('H', 'F', '?') if w in labels), 'N')
            result['label'] = label
            self.get_logger().info(f'{code}: label {label} ({labels})')
            store = job.get('store')
            if label == 'N' and store:
                self.zone('nbuf')
                place_z = store['place_tcp_z']
                sol = self.solve_down(store['x'], store['y'], min(place_z + APPROACH, TOP_BAND), store['yaws'])
                if sol is None:
                    raise RuntimeError('no IK above the N buffer spot')
                q_spot, yaw_s = sol
                self.go(q_spot, CARRY, f'carry {code} to the N buffer', held=held)
                self.leave('front')
                self.vertical(place_z, down(yaw_s), SLOW, f'lower {code}', check=False)
                self.grip(job['open_angle'], f'release {code}')
                holding = False
                result.update(outcome='stored', x=store['x'], y=store['y'], yaw=yaw_s)   # it is there now
                # Up as high as it reaches pointing down before swinging away: clear of what it let go.
                self.vertical(TOP_BAND, down(yaw_s), SLOW, 'retreat', check=False, partial=True)
                self.go_home()             # upright where it is: out of the N buffer
                self.leave('nbuf')
            else:
                self.put_back(code, x, y, tcp_z, yaw, above_z, held, job)
                holding = False
                result['outcome'] = 'returned'
        except RuntimeError as error:
            result['why'] = str(error)
            self.get_logger().warning(f'{code}: {error}')
            if result['outcome'] == 'stored':
                self.get_logger().warning(f'{code} is in the N buffer; NERO goes home from there')
            try:
                if holding:
                    self.put_back(code, x, y, tcp_z, yaw, above_z, None, job)
                else:
                    self.go_home()
            except RuntimeError as again:
                self.get_logger().error(f'{code}: recovery failed: {again}')
            self.leave_all()
        result['seconds'] = round(time.monotonic() - started, 1)
        self.send(result)
        self.get_logger().info(f'{code}: {result["outcome"]} (label {result["label"]}) in {result["seconds"]} s')

    def put_back(self, code, x, y, tcp_z, yaw, above_z, held, job):
        # table -> front order: let go of the later zones first, then take them again in order.
        for z in ('nbuf', 'front'):
            self.leave(z)
        self.zone('table')
        self.zone('front')
        sol = self.solve_down(x, y, above_z, [yaw, yaw + math.pi])
        if sol is None:
            raise RuntimeError('no IK to put it back')
        self.go(sol[0], CARRY, f'carry {code} back', held=held)
        self.leave('front')
        self.vertical(tcp_z + .003, down(sol[1]), SLOW, f'put {code} down', check=False)
        self.grip(job['open_angle'], f'release {code}')
        self.vertical(TOP_BAND, down(sol[1]), SLOW, 'retreat', check=False, partial=True)
        self.go_home()
        self.leave('table')

    def world_name(self, code, x, y):
        """The simulator body of the object at (x, y): the nearest with this code."""
        best = None
        for name, adr in self.world.objects.items():
            if name.split('_')[0] != code:
                continue
            p = self.world.d.qpos[adr:adr + 3]
            d = math.hypot(p[0] - x, p[1] - y)
            if best is None or d < best[0]:
                best = (d, name)
        return best[1]

    def startup(self):
        while not (all(n in self.joints for n in JOINTS) and self.arm.wait_for_server(timeout_sec=.5)
                   and self.hand.wait_for_server(timeout_sec=.5)):
            rclpy.spin_once(self, timeout_sec=.2)
        # Home: tool down 0.28 m out from the base towards the camera, at the top of the band.
        sd = self.station_dir
        p = np.array([scene.NERO_BASE[0] + .28 * math.cos(sd), scene.NERO_BASE[1] + .28 * math.sin(sd), TOP_BAND - .02])
        rng = np.random.default_rng(0)
        for _ in range(200):
            seed = rng.uniform(self.kin.lo, self.kin.hi)
            seed[0] = 0.
            q = self.kin.ik(p, down(sd + math.pi / 2), seed)
            if q is not None:
                self.home = q
                break
        if self.home is None:
            raise RuntimeError('no home pose')
        # The bent pose is only an IK seed. NERO waits straight up: there it is in nobody's way
        # (resting out at the front it stood where the UR5e inspects labels).
        self.seed_home, self.home = self.home, np.zeros(7)
        for attempt in range(4):
            try:
                self.line(self.home, SLOW if attempt else SPEED, 'home')
                break
            except RuntimeError as error:
                self.get_logger().warning(f'{error}; trying again ({attempt + 1}/4)')
                self.spin_for(2.)
        else:
            raise RuntimeError('could not reach the home pose')
        self.get_logger().info('NERO ready at home')
        self.send({'type': 'ready'})

    def loop(self):
        self.startup()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=.05)
            if self.jobs:
                self.do(self.jobs.pop(0))


def main():
    rclpy.init()
    node = Nero()
    try:
        node.loop()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
