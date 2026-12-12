"""Pick demo: find objects from depth alone, read their labels, sort them and load the pallet.

Works through MoveIt, so the same node can drive the simulator or the real
robot. It needs move_group, the perception node (/pbl/perception/detect and
/pbl/objects) and a gripper FollowJointTrajectory action.

Each cycle
  1. scan    go to the scan pose, let the camera settle, detect objects
  2. choose  an accepted object the gripper can open around, with room for the
             fingers next to its neighbours (tallest first)
  3. pick    open to the object width + margin, move above it, descend straight
             down, close until the fingers stop, and check that the finger gap
             matches the expected object width
  4. place   lift, carry above a free spot on the pallet or a buffer (or back to where it
             was), lower, release, retreat
  label      before picking, the fixed mast camera reads the stickers it can
             see. If the picked object's label is still unknown: tilt it 90 deg
             in front of that camera (bottom facing it, the side facing up is
             seen too), look, turn the wrist a quarter turn at a time (up to 4
             views, stop when found), go back the way it came. A sticker that only shows a strip beside a pad: put a
             cylinder or hexagon back, grasp it turned and look again; a box
             keeps '?' (H or F). No sticker anywhere: N.

flow:=sort (default, needs read_labels) runs in two phases:
  1. sort  every object that arrives on the table is picked and labelled:
           H goes straight onto the pallet (H must touch the deck, so it
           comes first), N into the N buffer, F and '?' into the F buffer.
           A full buffer sends the object straight onto the pallet instead
           (the packing rules still hold, it only packs less tightly).
           Objects whose sticker is already seen as H from the scan pose (wrist
           camera or fixed camera) are picked first.
           New objects keep arriving while the table is being cleared; the
           phase ends when the table stays empty for feed_wait seconds (or
           total_objects have been sorted).
  2. load  '?' first (on the deck, nothing on top), then the N buffer, then
           the F buffer, so nothing is ever put on top of an F. The order
           within each group and whether to stack early is planned on a copy
           of the pallet first (packing.plan).
flow:=direct puts every object onto the pallet as it comes.

Refill signal (/pbl/refill, std_msgs/Bool, latched; team rule 2026-12-11, docs/PROJECT_RULES.md):
  True   "REFILL OK": an object picked from the table has just been carried over
         the pallet or a buffer. The operator puts one new object anywhere on the
         table now, while the robot is at the far side.
  False  "WAIT": the robot is heading back to the table (scan pose, putting an
         object back) or has not left it yet. Hands off the table.
  The table stays free for at least refill_window seconds after each True.

Pallet (packing.py): the team's 300 x 200 mm deck without walls, no height
limit, up to three layers (max_layers). A height map gives each object the lowest free spot that keeps the
rules (H and '?' on the deck, nothing on F or '?', 80 % support, room for the
fingers).

An object that fails is tried again after the others and left after two
failures; a held object is put back, never dropped. What does not fit on
the pallet stays in its buffer and is listed in the summary.
"""
from collections import Counter
import copy
from dataclasses import dataclass
import math
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, PlanningSceneComponents
from moveit_msgs.srv import GetCartesianPath, GetPlanningScene, GetPositionIK
from pbl_interfaces.msg import DetectedObjectArray
from pbl_perception.catalog import CATALOG
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String
from rclpy.time import Time
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from . import gripper
from .labels import LabelCamera, held_box, rotation_matrix, standing_box
from .packing import Item, Pallet, place_item, plan

ARM_JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
              'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
SCAN_JOINTS = [-2.772574489, -1.941409139, -0.471920462, 0.842533276, -1.570796330, 3.510610822]
GROUP, TCP, WORLD = 'ur_manipulator', 'ag95_grasp_link', 'world'
SUCCESS = 1

TABLE_Z = 0.0          # staging surface (m)
TIP_CLEARANCE = .004   # lowest pad point above the surface it grasps from
OPEN_MARGIN = .008     # finger opening beyond the object on each side
MIN_MARGIN = .0025     # smallest acceptable opening margin on each side
FINGER_CLEARANCE = .004  # pads to neighbouring objects
GAP_TOLERANCE = .008   # measured finger gap vs. expected object width
APPROACH = .10         # pre-grasp height above the grasp pose
PLAN_ATTEMPTS = 3
RISE_LIMIT = .30       # recovery rises straight up to at most this TCP height (m)
MAX_ATTEMPTS = 2       # failed attempts before an object is left alone
# Pallet from scene.py (PALLET, PALLET_TOP): the team's 300 x 200 x 40 mm pallet,
# deck X -0.18..0.02, Y 0.30..0.60 (left table, turned 90 deg), top at Z 0.025;
# parameters `pallet`, `pallet_top`.
PALLET = (-.180, .020, .300, .600)
PALLET_TOP = .025
BUFFER_TALLEST = .110  # tallest object that may stand in a buffer (m)


class Failure(Exception):
    """A step failed; the current object is put back and tried again later."""


def quaternion(rotation):
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2 * math.sqrt(trace + 1)
        return ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4)
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2 * math.sqrt(1 + m[i, i] - m[j, j] - m[k, k])
    q = [0., 0., 0., 0.]
    q[i] = s / 4
    q[j] = (m[j, i] + m[i, j]) / s
    q[k] = (m[k, i] + m[i, k]) / s
    q[3] = (m[k, j] - m[j, k]) / s
    return tuple(q)


def down(closing_yaw):
    """TCP rotation pointing straight down; columns: approach, closing, third."""
    c, s = math.cos(closing_yaw), math.sin(closing_yaw)
    return np.array([[0., c, s], [0., s, -c], [-1., 0., 0.]])


# Turns a held object 90 deg about world Y: its bottom then faces +X, the fixed camera.
TILT = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])


def pose_of(rotation, position):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = map(float, position)
    o = pose.orientation
    o.x, o.y, o.z, o.w = quaternion(rotation)
    return pose


def tool_pose(x, y, z, closing_yaw):
    """TCP pose pointing straight down with the fingers closing along closing_yaw."""
    return pose_of(down(closing_yaw), (x, y, z))


def outline(obj):
    """Top-view polygon of a detected object (catalog size, conservative for rejects)."""
    x, y = obj.pose.position.x, obj.pose.position.y
    yaw = 2 * math.atan2(obj.pose.orientation.z, obj.pose.orientation.w)
    if obj.accepted and obj.code in CATALOG:
        item = CATALOG[obj.code]
        if item.shape == 'box':
            u = np.array([math.cos(yaw), math.sin(yaw)]) * item.width / 2
            v = np.array([-math.sin(yaw), math.cos(yaw)]) * item.length / 2
            return [np.array([x, y]) + a * u + b * v for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        radius, phase, sides = item.length / 2, (yaw + math.pi / 6 if item.shape == 'hex' else 0.), \
            (6 if item.shape == 'hex' else 16)
    else:
        radius, phase, sides = max(obj.length, obj.width) / 2 + .01, 0., 16
    return [np.array([x + radius * math.cos(phase + 2 * math.pi * k / sides),
                      y + radius * math.sin(phase + 2 * math.pi * k / sides)]) for k in range(sides)]


def rectangle(centre, yaw, along, across):
    u = np.array([math.cos(yaw), math.sin(yaw)]) * along / 2
    v = np.array([-math.sin(yaw), math.cos(yaw)]) * across / 2
    return [centre + a * u + b * v for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]


def separated(p, q, gap):
    """True if convex polygons p and q are at least gap apart along some edge normal."""
    for poly in (p, q):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            normal = np.array([edge[1], -edge[0]]) / np.linalg.norm(edge)
            a, b = [n @ normal for n in p], [n @ normal for n in q]
            if min(b) - max(a) >= gap or min(a) - max(b) >= gap:
                return True
    return False


@dataclass
class Grasp:
    obj: object
    yaw: float           # closing direction
    open_angle: float
    tcp_z: float
    above_joints: list


# Where each label goes in the sort flow; '?' (H or F) waits with F and is
# loaded first of them, on the floor.
DESTINATION = {'H': 'pallet', 'N': 'N', 'F': 'F', '?': 'F'}
AREA_NAMES = {'pallet': 'the pallet', 'N': 'the N buffer', 'F': 'the F buffer'}


@dataclass
class Stored:
    """An object waiting in a buffer."""
    obj: object      # DetectedObject moved to the buffer spot (yaw = closing)
    label: str
    grasp: Grasp
    name: str        # its entry in the buffers' height map


class PickDemo(Node):
    def __init__(self):
        super().__init__(getattr(self, 'NODE_NAME', 'pbl_pick_demo'))
        # Surface the objects (and the buffers) stand on. Simulation: the 15 mm staging
        # board at 0. Real cell: the bare deck, -0.015 (pass table_z:=-0.015).
        global TABLE_Z
        TABLE_Z = float(self.declare_parameter('table_z', TABLE_Z).value)
        self.max_picks = int(self.declare_parameter('max_picks', 30).value)
        self.place_mode = self.declare_parameter('place', 'pallet').value
        if self.place_mode == 'bin':   # older name
            self.place_mode = 'pallet'
        pallet = self.declare_parameter('pallet', list(PALLET)).value
        self.pallet_area = tuple(float(v) for v in pallet)   # x_min, x_max, y_min, y_max
        pallet_top = float(self.declare_parameter('pallet_top', PALLET_TOP).value)
        max_layers = int(self.declare_parameter('max_layers', 3).value)
        self.wrist_labels = bool(self.declare_parameter('wrist_labels', True).value)
        self.flow = self.declare_parameter('flow', 'sort').value
        self.direct_n = bool(self.declare_parameter('direct_n', True).value)   # N on top of others: no buffer
        if self.flow not in ('sort', 'direct'):
            raise ValueError(f"flow must be 'sort' or 'direct', not {self.flow!r}")
        # The sort phase ends when the table has been empty this long, or after total_objects (0: unknown).
        self.feed_wait = float(self.declare_parameter('feed_wait', 8.).value)
        self.total_objects = int(self.declare_parameter('total_objects', 0).value)
        # Buffers (world X min, X max, Y min, Y max), surface at Z 0, see pbl_cell/scene.py.
        # On the left table next to the pallet since 2026-12-09 (scene.py BUFFERS).
        n_buffer = self.declare_parameter('n_buffer', [.050, .330, .300, .550]).value
        f_buffer = self.declare_parameter('f_buffer', [.330, .490, .300, .440]).value
        self.disturbed = set()    # pallet objects already reported as moved
        self.timing = Counter()   # seconds per step kind (first word of the step name), for the summary
        # 2026-12-03: 0.3 / 0.15 / 0.08 took 37 min for 18 objects (carry 745 s, the short
        # straight moves 626 s); see HANDOVER 3.5.
        # 0.9 / 0.7 (same day) made the simulated controller abort carries (-4) and
        # cost more in retries than it saved.
        self.speed = float(self.declare_parameter('velocity_scaling', .6).value)
        self.carry_speed = float(self.declare_parameter('carry_scaling', .4).value)
        self.slow = float(self.declare_parameter('cartesian_scaling', .35).value)
        self.startup_timeout = float(self.declare_parameter('startup_timeout', 180.).value)
        self.read_labels = bool(self.declare_parameter('read_labels', True).value)
        # Object centre while it is shown to the fixed camera, tilted (see README).
        self.inspection_centre = np.array(self.declare_parameter('inspection_centre', [.84, 0., .30]).value)
        # Views in front of the fixed camera: the bottom, then each quarter turn of the wrist
        # brings another side up (4: up to 270 deg of wrist_3; fewer spares the wrist cables).
        self.inspect_views = max(0, min(4, int(self.declare_parameter('inspect_views', 4).value)))   # 0: no inspection
        self.wrist_speed = float(self.declare_parameter('wrist_speed', 3.).value)   # rad/s, inspection turns
        arm_action = self.declare_parameter('arm_action', '/arm_controller/follow_joint_trajectory').value
        self.joints = {}
        self.opening = None  # measured pad gap (m), if the gripper publishes it
        self.gripper_target = gripper.OPEN_ANGLE
        self.objects, self.object_count = None, 0
        self.create_subscription(JointState, '/joint_states', self.on_joints, 20)
        self.create_subscription(Float64, gripper.OPENING_TOPIC, self.on_opening, 20)
        self.create_subscription(DetectedObjectArray, '/pbl/objects', self.on_objects, 5)
        self.detect = self.create_client(Trigger, '/pbl/perception/detect')
        self.ik = self.create_client(GetPositionIK, '/compute_ik')
        self.cartesian = self.create_client(GetCartesianPath, '/compute_cartesian_path')
        self.scene = self.create_client(GetPlanningScene, '/get_planning_scene')
        self.move = ActionClient(self, MoveGroup, '/move_action')
        self.execute = ActionClient(self, ExecuteTrajectory, '/execute_trajectory')
        self.hand = ActionClient(self, FollowJointTrajectory, '/gripper_controller/follow_joint_trajectory')
        self.arm_direct = ActionClient(self, FollowJointTrajectory, arm_action)  # quick wrist turns
        self.pallet = Pallet(*pallet, top=pallet_top, max_layers=max_layers)
        # Both buffers share one height map (one layer), so the gripper's
        # fingers keep clear of objects in the neighbouring buffer too, at
        # the real height of each part (the AG95 links only spread wide high up).
        # Optional cut of the N buffer's low-X end. With the old buffers (beside the robot,
        # -Y) X < -0.25 was a 135 deg swing whose carries kept failing to plan (2026-12-02/03),
        # so -0.25 was used. The left-table buffers (2026-12-09) are all in reach: no cut.
        n_reach = float(self.declare_parameter('n_buffer_x_min_used', -1.).value)
        self.areas = {'N': (max(n_buffer[0], n_reach),) + tuple(n_buffer[1:]), 'F': tuple(f_buffer)}
        corners = list(n_buffer) + list(f_buffer)
        self.buffers = Pallet(min(corners[0:2] + corners[4:6]), max(corners[0:2] + corners[4:6]),
                              min(corners[2:4] + corners[6:8]), max(corners[2:4] + corners[6:8]),
                              top=TABLE_Z, max_layers=1, keep_grip=True, fill='rows')
        self.buffered = 0   # names of the buffer entries
        self.stored = {'N': [], 'F': []}  # Stored per buffer, in the order they came
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.failures = []  # [x, y, count, reason] per object position
        self.label_camera = LabelCamera(self, self.tf) if self.read_labels else None
        # The wrist camera sees the top faces from the scan pose (stickers on /pbl/detections_2d).
        self.wrist_camera = (LabelCamera(self, self.tf, namespace='/camera/camera', detections='/pbl/detections_2d')
                             if self.read_labels and self.wrist_labels else None)
        self.prelabels = []  # [x, y, label] read before picking
        self.known = []      # [x, y, label] read by inspection of objects that were put back
        # One line per step of the label reading, shown in the camera window.
        self.label_status = self.create_publisher(String, '/pbl/labels/status', 10)
        # Refill signal for the operator (see the module docstring). Latched, so a window
        # started later still shows the current state.
        self.refill_window = float(self.declare_parameter('refill_window', 3.).value)
        self.refill_pub = self.create_publisher(
            Bool, '/pbl/refill', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.refill_since = None     # monotonic time of the last REFILL OK while it holds
        self.refill_pending = False  # the held object came off the table and has not been signalled yet
        self.refill_pub.publish(Bool(data=False))

    # ---- plumbing -------------------------------------------------------
    def on_joints(self, message):
        self.joints.update(zip(message.name, message.position))

    def on_opening(self, message):
        self.opening = message.data

    def on_objects(self, message):
        self.objects, self.object_count = message, self.object_count + 1

    def wait(self, future, timeout, what):
        started = time.monotonic()
        try:
            rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        finally:
            self.timing['wait ' + what.split()[0]] += time.monotonic() - started
        if not future.done() or future.result() is None:
            raise Failure(f'{what}: no answer within {timeout:.0f} s')
        return future.result()

    def pause(self, seconds):
        self.timing['pause'] += seconds
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=.05)

    def run_action(self, client, goal, timeout, what):
        handle = self.wait(client.send_goal_async(goal), 10., what)
        if not handle.accepted:
            raise Failure(f'{what}: goal rejected')
        result = handle.get_result_async()
        started = time.monotonic()
        rclpy.spin_until_future_complete(self, result, timeout_sec=timeout)
        self.timing[what.split()[0]] += time.monotonic() - started   # plan + motion
        if not result.done():
            # Cancel, or the controller stays busy and every later motion is refused.
            self.wait(handle.cancel_goal_async(), 5., f'cancel {what}')
            raise Failure(f'{what}: no result within {timeout:.0f} s (cancelled)')
        return result.result().result

    def arm(self):
        return [self.joints[name] for name in ARM_JOINTS]

    def wait_for_servers(self):
        """Wait for move_group, the simulator (or robot) and perception.

        Started from one launch file they come up in any order, and the
        simulator plus move_group can take a minute on a cold start.
        """
        checks = [(client.srv_name, client.service_is_ready)
                  for client in (self.detect, self.ik, self.cartesian, self.scene)]
        checks += [(client._action_name, client.server_is_ready)
                   for client in (self.move, self.execute, self.hand, self.arm_direct)]
        checks.append(('/joint_states', lambda: all(
            name in self.joints for name in ARM_JOINTS + [gripper.JOINT])))
        started = time.monotonic()
        logged = started
        while True:
            missing = [name for name, ready in checks if not ready()]
            if not missing:
                break
            waited = time.monotonic() - started
            if waited > self.startup_timeout:
                raise RuntimeError(f'not available after {self.startup_timeout:.0f} s: {", ".join(missing)}')
            if time.monotonic() - logged > 10.:
                self.get_logger().info(f'waiting {waited:.0f} s for {", ".join(missing)}')
                logged = time.monotonic()
            rclpy.spin_once(self, timeout_sec=.1)

    # ---- motion ---------------------------------------------------------
    def solve_ik(self, pose, avoid_collisions, seed=None):
        request = GetPositionIK.Request()
        r = request.ik_request
        r.group_name, r.ik_link_name, r.avoid_collisions = GROUP, TCP, avoid_collisions
        r.robot_state.is_diff = True
        r.robot_state.joint_state = JointState(name=ARM_JOINTS, position=seed or self.arm())
        r.pose_stamped = PoseStamped(pose=pose)
        r.pose_stamped.header.frame_id = WORLD
        r.timeout = Duration(sec=0, nanosec=200_000_000)
        response = self.wait(self.ik.call_async(request), 5., 'IK')
        if response.error_code.val != SUCCESS:
            return None
        solution = dict(zip(response.solution.joint_state.name, response.solution.joint_state.position))
        return [solution[name] for name in ARM_JOINTS]

    def move_to(self, joints, what, scaling=None, attempts=PLAN_ATTEMPTS, planning_time=10.):
        if list(joints) == SCAN_JOINTS:   # the scan pose is above the table
            self.refill_off()
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = GROUP
        request.num_planning_attempts = 5
        request.allowed_planning_time = planning_time
        request.max_velocity_scaling_factor = request.max_acceleration_scaling_factor = scaling or self.speed
        request.start_state.is_diff = True
        request.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=name, position=float(value), tolerance_above=.001,
                            tolerance_below=.001, weight=1.) for name, value in zip(ARM_JOINTS, joints)])]
        goal.planning_options.plan_only = False
        # If the scene changes mid-motion and the path becomes invalid, MoveIt
        # replans from where the arm is instead of giving up.
        goal.planning_options.replan = True
        goal.planning_options.replan_attempts = 3
        goal.planning_options.replan_delay = .5
        for attempt in range(attempts):
            result = self.run_action(self.move, goal, 90., what)
            if result.error_code.val == SUCCESS:
                return
            # -1 no plan, -2 plan invalid after smoothing, 99999 planner gave up:
            # a new random plan often works.
            if result.error_code.val not in (-1, -2, 99999):
                break
            self.get_logger().warning(f'{what}: MoveIt error {result.error_code.val}, '
                                      f'replanning ({attempt + 1}/{attempts})')
        raise Failure(f'{what}: MoveIt error {result.error_code.val}')

    def straight(self, pose, avoid_collisions, what, scaling=None, max_duration=30., expect=None):
        """Straight TCP line to pose. expect: joints the line must end at (else Failure, nothing moves)."""
        request = GetCartesianPath.Request()
        request.header.frame_id = WORLD
        request.start_state.is_diff = True
        request.group_name, request.link_name = GROUP, TCP
        request.waypoints = [pose]
        request.max_step = .005
        request.revolute_jump_threshold = .5  # a wrist flip mid-path counts as failure
        request.avoid_collisions = avoid_collisions
        request.max_velocity_scaling_factor = request.max_acceleration_scaling_factor = scaling or self.slow
        response = self.wait(self.cartesian.call_async(request), 10., what)
        if response.fraction < .999:
            raise Failure(f'{what}: straight path only {100 * response.fraction:.0f}% feasible')
        last = response.solution.joint_trajectory.points[-1]
        if expect is not None:
            ends = dict(zip(response.solution.joint_trajectory.joint_names, last.positions))
            off = max(abs((ends[name] - want + math.pi) % (2 * math.pi) - math.pi)
                      for name, want in zip(ARM_JOINTS, expect))
            if off > .3:
                raise Failure(f'{what}: straight path ends in another arm configuration ({off:.1f} rad off)')
        end = last.time_from_start
        duration = end.sec + end.nanosec * 1e-9
        if duration > max_duration:
            # Near a singularity the time scaling crawls; better to plan in joint space.
            raise Failure(f'{what}: straight path would take {duration:.0f} s')
        result = self.run_action(self.execute, ExecuteTrajectory.Goal(trajectory=response.solution), 60., what)
        if result.error_code.val != SUCCESS:
            raise Failure(f'{what}: execution error {result.error_code.val}')

    def set_gripper(self, angle, what):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [gripper.JOINT]
        # 0.6 s (was 1 s): open / close / release took 116 s of a run.
        goal.trajectory.points = [JointTrajectoryPoint(positions=[float(angle)], time_from_start=Duration(nanosec=600_000_000))]
        self.gripper_target = float(angle)
        result = self.run_action(self.hand, goal, 15., what)
        if result.error_code != 0:
            raise Failure(f'{what}: {result.error_string or result.error_code}')
        self.pause(.2)

    def measured_opening(self):
        if self.opening is not None:
            return self.opening
        return gripper.gap_for_angle(self.joints[gripper.JOINT])  # less accurate under load

    def settled_opening(self, timeout=2.):
        """Finger opening (m) once the fingers have stopped moving."""
        previous, end = self.measured_opening(), time.monotonic() + timeout
        while time.monotonic() < end:
            self.pause(.25)
            current = self.measured_opening()
            if abs(current - previous) < .0005:
                return current
            previous = current
        return previous

    def attached(self):
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
        response = self.wait(self.scene.call_async(request), 5., 'planning scene')
        return {a.object.id for a in response.scene.robot_state.attached_collision_objects}

    def wait_attached(self, expect, timeout=3.):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if bool(self.attached()) == expect:
                return True
            self.pause(.2)
        return False

    # ---- task -----------------------------------------------------------
    def scan(self, settle=1., retry_for=5.):
        """Detect from the scan pose.

        retry_for: keep trying while the other nodes warm up. Right after a
        launch move_group may not have a joint state yet (MoveIt error -4) and
        the camera may not have sent a frame.
        """
        deadline = time.monotonic() + retry_for
        while True:
            try:
                self.move_to(SCAN_JOINTS, 'go to scan pose')
                break
            except Failure as error:
                if time.monotonic() > deadline:
                    raise
                self.get_logger().info(f'{error}; retrying')
                self.pause(2.)
        objects = self.detect_here(settle, deadline)
        if self.label_camera is not None:
            self.read_staging_labels(objects)
        return objects

    def detect_here(self, settle=1., deadline=None):
        """Detect from the wrist camera where it is now (the arm must stay still)."""
        if deadline is None:
            deadline = time.monotonic()
        self.pause(settle)  # the perception node fuses frames taken at one camera pose
        while True:
            count = self.object_count
            response = self.wait(self.detect.call_async(Trigger.Request()), 10., 'detect')
            if response.success:
                break
            if time.monotonic() > deadline:
                raise Failure(f'detect: {response.message}')
            self.get_logger().info(f'perception not ready yet ({response.message}); retrying')
            self.pause(2.)
        end = time.monotonic() + 3.
        while self.object_count == count and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=.05)
        self.get_logger().info(response.message)
        return list(self.objects.objects)

    # ---- labels ---------------------------------------------------------
    def read_staging_labels(self, objects):
        """Stickers the fixed camera sees on the objects still on the table."""
        self.prelabels = []
        views = {}
        for name, camera in (('fixed', self.label_camera), ('wrist', self.wrist_camera)):
            if camera is None:
                continue
            try:
                views[name] = camera.snapshot()
            except TimeoutError as error:
                self.get_logger().warning(f'labels before picking ({name} camera): {error}')
        if not views:
            self.status('before picking: no frame from the label cameras')
            return
        for obj in objects:
            if obj.accepted and obj.code in CATALOG:
                box = standing_box(obj, CATALOG[obj.code])
                seen = {name: LabelCamera.labels_of(stickers, box) for name, stickers in views.items()}
                # A readable letter from either camera wins over '?' (a partial view).
                found = next((v for v in seen.values() if v in ('H', 'F')), None) or \
                    next((v for v in seen.values() if v), None)
                if found:
                    cameras = '+'.join(name for name, v in seen.items() if v == found)
                    self.prelabels.append((obj.pose.position.x, obj.pose.position.y, found, cameras))
        if self.prelabels:
            self.get_logger().info('labels seen before picking: ' + ', '.join(
                f'({x:.3f}, {y:.3f}) {label} [{cameras}]' for x, y, label, cameras in self.prelabels))
        self.status(f'before picking: {len(self.prelabels)} sticker(s) read on the table')

    def status(self, line):
        self.label_status.publish(String(data=line))

    # ---- refill signal --------------------------------------------------
    def refill_on(self, code):
        """The object taken from the table is over the pallet or a buffer: the operator may refill."""
        self.refill_pending = False
        self.refill_since = time.monotonic()
        self.refill_pub.publish(Bool(data=True))
        self.get_logger().info(f'REFILL OK: {code} has left the table, put one new object on it')
        self.status(f'REFILL OK ({code} left the table)')

    def refill_off(self, why='going back to the table'):
        """Before the arm heads for the table: keep it free refill_window s after REFILL OK, then WAIT."""
        if self.refill_since is None:
            return
        left = self.refill_window - (time.monotonic() - self.refill_since)
        if left > 0:
            self.pause(left)
        self.refill_since = None
        self.refill_pub.publish(Bool(data=False))
        self.get_logger().info(f'REFILL WAIT: {why}, hands off the table')

    def prelabel(self, obj):
        for x, y, label, *_ in self.prelabels + self.known:
            if math.hypot(obj.pose.position.x - x, obj.pose.position.y - y) < .02:
                return label
        return None

    def direct_joints(self, target, duration, what):
        """Smooth joint move sent straight to the arm controller (no planning, no collision check).

        Only for short moves between poses known to be clear.
        """
        start = np.array(self.arm())
        target = np.array(target)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        for k in range(11):
            f = k / 10
            smooth = (1 - math.cos(math.pi * f)) / 2  # starts and stops gently: an object may be held
            point = JointTrajectoryPoint(positions=[float(v) for v in start + (target - start) * smooth])
            t = duration * f
            point.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
            goal.trajectory.points.append(point)
        result = self.run_action(self.arm_direct, goal, duration + 5., what)
        if result.error_code != 0:
            raise Failure(f'{what}: controller error {result.error_code}')
        self.pause(.15)

    def turn_wrist(self, angle, speed=None):
        """Turn the last wrist joint only, sent straight to the arm controller (no planning).

        3 rad/s: 2 before 2026-12-03, 5 tried that day. A knocked neighbour and a lost object
        seen at 5 turned out to have other causes (the way back from inspection, a long
        straight carry); 3 keeps a margin for the held, tilted object.
        """
        # Simulation 3 rad/s. The real wrist lags behind such a fast direct trajectory: a
        # 270 deg turn back at 2.4 rad/s mean broke the 0.2 rad path tolerance (2026-12-11).
        speed = speed or self.wrist_speed
        target = self.arm()
        target[5] += angle
        self.direct_joints(target, abs(angle) / speed + .4, 'turn wrist')

    def look_at_held(self, grasp):
        """Label of the held object in the newest fixed-camera frame."""
        item = CATALOG[grasp.obj.code]
        try:
            stickers = self.label_camera.snapshot()
        except TimeoutError:
            self.get_logger().warning('fixed camera: no fresh frame within 3 s; waiting once more')
            try:
                stickers = self.label_camera.snapshot(5.)
            except TimeoutError as error:
                raise Failure(f'label reading: {error}') from None
        now = self.tf.lookup_transform(WORLD, TCP, Time()).transform
        rotation = rotation_matrix(now.rotation)
        position = (now.translation.x, now.translation.y, now.translation.z)
        return LabelCamera.labels_of(stickers, held_box(rotation, position, item, grasp.tcp_z - item.height / 2))

    def inspect_held(self, grasp):
        """Tilt the held object in front of the fixed camera: bottom first, then the sides.

        Returns 'H', 'F', '?' (a sticker that cannot be read) or None. Always
        comes back to the pose it started from (upright, lifted).
        """
        item = CATALOG[grasp.obj.code]
        up = grasp.tcp_z - item.height / 2              # TCP above the object centre
        # Fingers closing along world Y stay horizontal when tilted.
        yaw = math.pi / 2 if math.cos(grasp.yaw - math.pi / 2) >= 0 else -math.pi / 2
        before = self.arm()
        here = self.tf.lookup_transform(WORLD, TCP, Time()).transform
        before_pose = Pose()
        before_pose.position.x, before_pose.position.y, before_pose.position.z = (
            here.translation.x, here.translation.y, here.translation.z)
        before_pose.orientation = here.rotation
        target = pose_of(TILT @ down(yaw), self.inspection_centre + TILT @ np.array([0., 0., up]))
        try:
            self.straight(target, True, 'tilt for inspection', self.speed, max_duration=8.)
        except Failure as error:
            self.get_logger().info(f'{error}; planning instead')
            joints = self.solve_ik(target, True)
            if joints is None:
                raise Failure('tilt for inspection: no IK solution')
            self.move_to(joints, 'tilt for inspection', self.speed)
        turned, labels = 0., []
        step = math.pi / 2 if self.arm()[5] < 0 else -math.pi / 2   # stay inside the joint limits
        try:
            # The bottom faces the camera in every view; each quarter turn brings
            # another side up. At 90 and 270 deg that side is under a pad, but the
            # pads (near the object's bottom) cover only part of it: a sticker
            # higher up still shows.
            for view in range(self.inspect_views):
                if view:
                    self.turn_wrist(step)
                    turned += step
                labels.append(self.look_at_held(grasp))
                self.status(f'{grasp.obj.code} view {view + 1}/{self.inspect_views}: {labels[-1] or "no sticker"}')
                if labels[-1] in ('H', 'F'):
                    break
        finally:
            if turned:
                self.turn_wrist(-turned)
            # Back along the same straight line (it is known to be clear): a planned way
            # back passed low over the table and knocked C1 off it (seed 42, 2026-12-03).
            try:
                self.straight(before_pose, True, 'back from inspection', self.speed, max_duration=8.,
                              expect=before)
            except Failure as error:
                self.get_logger().info(f'{error}; planning instead')
                self.move_to(before, 'back from inspection', self.speed)
        for wanted in ('H', 'F', '?'):
            if wanted in labels:
                return wanted
        return None

    def turned_grasp(self, grasp, objects):
        """(yaw, joints above) for grasping the object turned, clear of its neighbours, or None."""
        obj = grasp.obj
        turn = math.pi / 2 if obj.shape == 'cylinder' else math.pi / 3
        x, y = obj.pose.position.x, obj.pose.position.y
        for yaw in (grasp.yaw + turn, grasp.yaw - turn):
            # Checked like the first grasp: without it the turned fingers knocked a
            # neighbour (C1 next to C3, seed 42, 2026-12-03) off the table.
            if not self.fingers_free(obj, objects, yaw, grasp.open_angle, grasp.tcp_z):
                continue
            above = self.solve_ik(tool_pose(x, y, grasp.tcp_z + APPROACH, yaw), True)
            if above is not None:
                return yaw, above
        return None

    def regrasp_turned(self, grasp, turned_yaw):
        """Put the object back and grasp it turned, so the faces under the pads show."""
        obj = grasp.obj
        self.place(grasp, 'back')
        yaw, above = turned_yaw
        turned = Grasp(obj, yaw, grasp.open_angle, grasp.tcp_z, above)
        self.pick(turned)
        return turned

    def read_label(self, grasp, objects):
        """Label of the held object -> (label, how, grasp). label: H, F, ? or N."""
        label = self.prelabel(grasp.obj)
        if label in ('H', 'F') or (label in ('N', '?') and any(
                math.hypot(grasp.obj.pose.position.x - x, grasp.obj.pose.position.y - y) < .02
                for x, y, _ in self.known)):
            return label, 'seen before picking' if label in ('H', 'F') else 'read on an earlier attempt', grasp
        seen = self.inspect_held(grasp)
        if seen in ('H', 'F'):
            return seen, 'inspection', grasp
        turned = None
        if (seen == '?' or label == '?') and grasp.obj.shape in ('cylinder', 'hex'):
            turned = self.turned_grasp(grasp, objects)
            if turned is None:
                self.get_logger().info(f'{grasp.obj.code}: a sticker shows only beside a pad; '
                                       'no clear way to grasp it turned, keeping ?')
        if turned is not None:
            self.get_logger().info(f'{grasp.obj.code}: a sticker shows only beside a pad; grasping it turned')
            grasp = self.regrasp_turned(grasp, turned)
            again = self.inspect_held(grasp)
            if again in ('H', 'F'):
                return again, 'inspection after regrasp', grasp
            seen = again or seen
        if seen == '?' or label == '?':
            return '?', 'sticker unreadable (H or F: floor, nothing on top)', grasp
        return 'N', 'no sticker on any face seen', grasp

    def failure(self, obj):
        for entry in self.failures:
            if math.hypot(obj.pose.position.x - entry[0], obj.pose.position.y - entry[1]) < .02:
                return entry
        return None

    def attempts(self, obj):
        entry = self.failure(obj)
        return entry[2] if entry else 0

    def is_skipped(self, obj):
        return self.attempts(obj) >= MAX_ATTEMPTS

    def skip(self, obj, reason, permanent=False):
        """Count a failed attempt; after MAX_ATTEMPTS (or a permanent reason) leave it."""
        entry = self.failure(obj)
        if entry is None:
            entry = [obj.pose.position.x, obj.pose.position.y, 0, '']
            self.failures.append(entry)
        entry[2] = MAX_ATTEMPTS if permanent else entry[2] + 1
        entry[3] = f'{obj.code or obj.shape}: {reason}'
        later = 'leaving it' if entry[2] >= MAX_ATTEMPTS else 'will try again after the others'
        self.get_logger().warning(f'{obj.code or obj.shape}: {reason} ({later})')

    @staticmethod
    def fingers_free(obj, objects, closing, open_angle, tcp_z):
        """The open gripper, closing along `closing` at TCP height tcp_z, clears every neighbour.

        For each neighbour only the part of the gripper low enough to touch it counts:
        the AG95 linkage reaches well past the pad faces, but only higher up.
        """
        centre = np.array([obj.pose.position.x, obj.pose.position.y])
        for other in objects:
            if other is obj or (abs(other.pose.position.x - centre[0]) < .005 and
                                abs(other.pose.position.y - centre[1]) < .005):
                continue
            height = other.height + FINGER_CLEARANCE - tcp_z  # neighbour top above the TCP
            if height <= -.002:
                continue
            reach = 2 * gripper.reach(open_angle, max(height, 0.))
            if reach > 0 and not separated(rectangle(centre, closing, reach, 2 * gripper.SIDE_HALF_WIDTH),
                                           outline(other), FINGER_CLEARANCE):
                return False
        return True

    def open_gap(self, width):
        """Finger opening (m) to approach and release an object this wide."""
        return min(width + 2 * OPEN_MARGIN, gripper.MAX_GAP)

    def plan_grasp(self, obj, objects):
        """Closing direction, opening and IK for one object, or a reason it is not possible."""
        width = obj.grasp_width
        if width + 2 * MIN_MARGIN > gripper.MAX_GAP:
            return None, (f'needs {1000 * (width + 2 * MIN_MARGIN):.0f} mm opening, '
                          f'gripper opens {1000 * gripper.MAX_GAP:.0f} mm (new gripper needed)')
        open_angle = gripper.angle_for_gap(self.open_gap(width))
        grip_angle = gripper.angle_for_gap(width)
        top = obj.pose.position.z
        tip_z = max(TABLE_Z + TIP_CLEARANCE, top - .003 - gripper.PAD_LENGTH)
        tcp_z = tip_z + gripper.tip_for_angle(grip_angle)
        yaw = 2 * math.atan2(obj.pose.orientation.z, obj.pose.orientation.w)
        period = obj.yaw_symmetry if obj.yaw_symmetry > 0 else math.pi / 6
        steps = max(1, round(math.pi / period))
        yaws = [yaw + k * period + flip for k in range(steps) for flip in (0., math.pi)]
        centre = np.array([obj.pose.position.x, obj.pose.position.y])
        best, best_cost, reason = None, math.inf, 'the gripper would hit a neighbour in every direction'
        for closing in yaws:
            closing = math.atan2(math.sin(closing), math.cos(closing))
            if not self.fingers_free(obj, objects, closing, open_angle, tcp_z):
                continue
            above = tool_pose(*centre, tcp_z + APPROACH, closing)
            joints = self.solve_ik(above, avoid_collisions=True)
            if joints is None or self.solve_ik(tool_pose(*centre, tcp_z, closing), False, joints) is None:
                reason = 'no IK solution above or at the object'
                continue
            cost = float(np.abs(np.array(joints) - np.array(self.arm())).sum())
            if cost < best_cost:
                best, best_cost = Grasp(obj, closing, open_angle, tcp_z, joints), cost
        return best, reason

    def choose(self, objects):
        reasons = []
        # Heavy objects already seen from the scan pose come first: they go straight
        # onto the pallet deck. Then as before: fewest failures, tallest first.
        for obj in sorted(objects, key=lambda o: (self.attempts(o), self.prelabel(o) != 'H', -o.height)):
            if not obj.accepted or self.is_skipped(obj):
                continue
            grasp, reason = self.plan_grasp(obj, objects)
            if grasp is not None and self.place_mode == 'pallet':
                # Check before picking: otherwise it is picked only to be put back.
                label = self.prelabel(obj)
                if self.flow != 'sort':
                    if self.spot(grasp, 'pallet', label=label) is None:
                        grasp, reason = None, 'no room left on the pallet'
                elif self.destination(label) is None:   # label not known yet: it goes to one of them
                    if not any(self.spot(grasp, name) for name in ('N', 'F')) and \
                            self.spot(grasp, 'pallet', label='?') is None:
                        grasp, reason = None, 'no room left on the pallet or in the buffers'
                else:
                    where, note = self.where_to(grasp, label)
                    if where is None:
                        grasp, reason = None, note
            if grasp is not None:
                return grasp
            reasons.append((obj, reason))
        for obj, reason in reasons:
            self.skip(obj, reason, permanent=True)
        return None

    def pick(self, grasp):
        obj = grasp.obj
        x, y = obj.pose.position.x, obj.pose.position.y
        self.set_gripper(grasp.open_angle, 'open gripper')
        # From the scan pose the way above the object is short: a straight line is
        # deterministic. The planner is the fallback (KDL's IK can land in another
        # arm configuration that the planner then struggles to reach).
        try:
            self.straight(tool_pose(x, y, grasp.tcp_z + APPROACH, grasp.yaw), True,
                          f'move above {obj.code}', self.speed, max_duration=20.)
        except Failure as error:
            self.get_logger().info(f'{error}; planning instead')
            self.move_to(grasp.above_joints, f'move above {obj.code}')
        self.straight(tool_pose(x, y, grasp.tcp_z, grasp.yaw), False, f'descend to {obj.code}')
        self.set_gripper(gripper.CLOSED_ANGLE, f'close on {obj.code}')
        gap = self.settled_opening()
        if abs(gap - obj.grasp_width) > GAP_TOLERANCE:
            self.set_gripper(grasp.open_angle, 'release')
            self.straight(tool_pose(x, y, grasp.tcp_z + APPROACH, grasp.yaw), False, 'retreat')
            raise Failure(f'finger gap {1000 * gap:.0f} mm, expected {1000 * obj.grasp_width:.0f} mm '
                          '(missed or not this object)')
        self.get_logger().info(f'holding {obj.code}: finger gap {1000 * gap:.0f} mm '
                               f'(expected {1000 * obj.grasp_width:.0f})')
        if not self.wait_attached(True):
            self.get_logger().warning('MoveIt does not show the object attached; planning may treat it as an obstacle')
        # Lift until the object's bottom clears everything placed so far, so the carry path
        # does not have to squeeze the object past them.
        self.straight(tool_pose(x, y, self.carry_height(grasp), grasp.yaw), False, 'lift')

    def carry_height(self, grasp, where=None):
        """TCP height that carries the held object's bottom 3 cm over what is in the way.

        Only a carry onto the pallet has to clear the pallet stacks. Counting them
        for every move (2026-12-03, N stacked early) lifted each object 15 cm
        higher; the tilt to the label camera then started from a pose it could
        not plan from, and the demo stopped holding C1.
        """
        highest = TABLE_Z + BUFFER_TALLEST
        if where == 'pallet':
            highest = max(self.pallet.max_height, highest)
        return max(grasp.tcp_z + APPROACH, highest + .03 + grasp.tcp_z - TABLE_Z)

    def item(self, grasp, label):
        """The held object as packing sees it."""
        it = CATALOG[grasp.obj.code]
        return Item(f'{grasp.obj.code}#{len(self.pallet.placed) + 1}', label, it.width, it.length, it.height,
                    grasp.open_angle, grasp.tcp_z - TABLE_Z, it.shape)

    def spot(self, grasp, area, label=None, prefer='low', upper=False, min_layer=1, skip=()):
        """Free spot for the held object on the pallet or in buffer 'N' / 'F' (a Placement, not taken yet)."""
        it = self.item(grasp, label)
        if area == 'pallet':
            return self.pallet.find(it.along_closing, it.along_other, it.height, label, it.open_angle,
                                    it.tcp_above_bottom, it.shape, prefer, upper=upper, min_layer=min_layer, skip=skip)
        return self.buffers.find(it.along_closing, it.along_other, it.height, 'N', it.open_angle,
                                 it.tcp_above_bottom, it.shape, region=self.areas[area], skip=skip)

    def where_to(self, grasp, label):
        """Destination in the current flow; a full buffer sends the object onto the pallet.

        Returns (where, note): where is 'pallet', 'N', 'F' or None (no room
        anywhere, or the label is unknown and no area has room).
        """
        where = self.destination(label)
        if where is None:
            return None, None
        if where in ('N', 'F') and self.spot(grasp, where) is None:
            if self.spot(grasp, 'pallet', label=label) is None:
                return None, f'no room left on {AREA_NAMES[where]} or the pallet'
            return 'pallet', f'{AREA_NAMES[where]} is full: it goes straight onto the pallet'
        if where == 'pallet' and self.spot(grasp, 'pallet', label=label) is None:
            return None, 'no room left on the pallet'
        return where, None

    def destination(self, label):
        """Destination for a label in the current flow: 'pallet', 'N' or 'F' (None: label unknown)."""
        if self.flow == 'direct' or self.label_camera is None:
            return 'pallet'
        return DESTINATION.get(label)

    def place(self, grasp, where=None, label=None, prefer='low', upper=False, min_layer=1):
        """Put the held object down: where = 'back' (where it was), 'pallet', 'N' or 'F'.

        label: the object's label (pallet rules; None = unknown: deck only, nothing on top).
        Returns (x, y, closing yaw, Placement or None).
        """
        obj = grasp.obj
        where = where or ('back' if self.place_mode == 'back' else 'pallet')
        found = None
        if where == 'back':
            spot, yaws, floor = (obj.pose.position.x, obj.pose.position.y), [grasp.yaw], TABLE_Z
        else:
            found = self.spot(grasp, where, label=label, prefer=prefer, upper=upper, min_layer=min_layer)
            if found is None:
                raise Failure(f'no free spot left on {AREA_NAMES[where]}')
        skip = []
        while True:
            if found is not None:
                spot = (found.x, found.y)
                yaws = [math.pi / 2, -math.pi / 2] if found.closing == 'y' else [0., math.pi]
                floor = found.base
            try:
                result = self.put_down(grasp, spot, yaws, floor, where) + (found,)
                break
            except Failure as error:
                # Some spots the planner cannot reach holding the object (the far corner of
                # the N buffer, H1 at the pallet's left front edge; 2026-12-03, even through
                # the scan pose). The object is still held above everything: try the next
                # best spot instead of putting it back on the table.
                text = str(error)
                if found is None or len(skip) >= 2 or not (text.startswith(('carry', 'lower')) or 'IK solution' in text):
                    raise
                skip.append((found.x, found.y, found.closing))
                found = self.spot(grasp, where, label=label, prefer=prefer, upper=upper, min_layer=min_layer,
                                  skip=skip)
                if found is None:
                    raise
                self.get_logger().warning(f'{obj.code}: {text}; trying the next spot ({found.x:.3f}, {found.y:.3f})')
        if where in ('N', 'F'):
            it = self.item(grasp, label)
            self.buffered += 1
            self.buffers.add(f'{obj.code}@{where}{self.buffered}', 'N', found, it.height, it.shape)
        elif where == 'pallet':
            it = self.item(grasp, label)
            self.pallet.add(it.name, label, found, it.height, it.shape)
            self.report_disturbed(it.name)
            if found.layer > 1:
                self.get_logger().info(f'{obj.code} stacked on {", ".join(found.on)} '
                                       f'({found.support:.0%} supported, layer {found.layer})')
        return result

    def put_down(self, grasp, spot, yaws, floor, where=None):
        obj = grasp.obj
        if where == 'back':
            self.refill_off(f'putting {obj.code} back on the table')
        # The object's bottom sits grasp.tcp_z below the TCP (it stood on the table at Z 0).
        place_z = floor + .003 + grasp.tcp_z - TABLE_Z
        above_z = max(place_z + APPROACH, self.carry_height(grasp, where))
        # Seeded from the current arm, KDL often returned a flipped elbow or wrist for
        # spots far to the side of the scan direction (the pallet, the buffers); OMPL
        # then found no path holding the object (2 of 4 carries from the buffers
        # failed). Seeded from the scan pose turned towards the spot, every spot
        # gets the same arm configuration (12/12 planned in a test, old seed 10/12).
        seed = self.seed_towards(*spot)
        best = None
        for yaw in yaws:
            joints = self.solve_ik(tool_pose(*spot, above_z, yaw), True, seed)
            if joints is not None:
                cost = float(np.abs(np.array(joints) - np.array(seed)).sum())
                if best is None or cost < best[0]:
                    best = (cost, yaw, joints)
        if best is None:
            raise Failure('no IK solution above the place spot')
        _, yaw, joints = best
        here = self.tf.lookup_transform(WORLD, TCP, Time()).transform
        if where == 'pallet' and here.translation.z < above_z - .01:
            # Up first, then across: carried at the table height, the object rose along
            # the way and crossed the pallet's near edge still low, knocking C1 off a stack
            # there (seed 42, 2026-12-03).
            up = Pose()
            up.position.x, up.position.y, up.position.z = here.translation.x, here.translation.y, above_z
            up.orientation = here.rotation
            try:
                self.straight(up, True, f'lift {obj.code} to the pallet height', self.slow)
            except Failure as error:
                self.get_logger().warning(f'{error}; carrying from here')
        try:
            # A straight carry normally takes 4-5 s. One that takes longer passes close to
            # the robot base (singularity), where the wrist whips round: both objects lost
            # while carrying (H1, B3, 2026-12-03) fell during such a carry (23 s, limit was
            # 25 s). Joint space only as the fallback: OMPL often finds no path holding an
            # object to spots the straight line reaches (tried 2026-12-03).
            # It must also end in the planned arm configuration: a straight carry that ended
            # with the wrist flipped put the camera mount against the forearm (MoveIt then
            # refused every plan) or, moved back, swept the buffer (seed 42, 2026-12-03).
            self.straight(tool_pose(*spot, above_z, yaw), True, f'carry {obj.code}', self.carry_speed,
                          max_duration=8., expect=joints)
        except Failure as error:
            self.get_logger().info(f'{error}; planning instead')
            try:
                # One short try (5 s) only: failing it three times at 10 s each stalled
                # the arm for 30 s (H2, 2026-12-03) before the scan-pose detour.
                self.move_to(joints, f'carry {obj.code}', self.carry_speed, attempts=1, planning_time=5.)
            except Failure as error:
                # Never into the wrist-flipped configuration by a straight line: there the
                # camera mount sits next to the forearm / wrist 1, and twice the run ended in
                # a pose MoveIt counted as self-collision and refused every plan (2026-12-03).
                # Through the scan pose; then the IK solution nearest the current arm (a
                # collision-checked goal, planned); else the next spot (place()).
                try:
                    self.carry_via_scan(obj, joints, error)
                except Failure as error:
                    other = self.solve_ik(tool_pose(*spot, above_z, yaw), True, self.arm())
                    if other is None or float(np.abs(np.array(other) - np.array(joints)).max()) < .1:
                        raise
                    self.get_logger().warning(f'{error}; trying the arm configuration nearest the current one')
                    self.move_to(other, f'carry {obj.code} (other arm configuration)', self.carry_speed)
        gap = self.settled_opening()
        if abs(gap - obj.grasp_width) > GAP_TOLERANCE:
            raise Failure(f'{obj.code} was lost while carrying it (finger gap {1000 * gap:.0f} mm)')
        if self.refill_pending and where in ('pallet', 'N', 'F'):
            self.refill_on(obj.code)
        # Collision-checked down to 2 cm above the spot: the gripper body or the wrist camera
        # bracket must not touch the stacks beside it (finger clearance alone does not cover
        # them). The last 2 cm are not: there the held object comes within 3 mm of what it
        # stands on, which MoveIt counts as a collision.
        if above_z > place_z + .02:
            self.straight(tool_pose(*spot, place_z + .02, yaw), True, f'lower {obj.code}')
        self.straight(tool_pose(*spot, place_z, yaw), False, f'lower {obj.code} the last 2 cm')
        self.set_gripper(grasp.open_angle, f'release {obj.code}')
        if not self.wait_attached(False, timeout=2.):
            raise Failure(f'{obj.code} still sticks to the fingers after release')
        # Back up like the way down: the first 2 cm unchecked (the open fingers are still
        # around the object), the rest collision-checked so the arm cannot end in a pose
        # where the camera mount touches the forearm (seed 42, 2026-12-03: MoveIt then
        # refused every plan and the run stopped).
        self.straight(tool_pose(*spot, place_z + .02, yaw), False, 'retreat the first 2 cm')
        if above_z > place_z + .02:
            try:
                self.straight(tool_pose(*spot, above_z, yaw), True, 'retreat')
            except Failure as error:
                self.get_logger().warning(f'{error}; going up unchecked')
                self.straight(tool_pose(*spot, above_z, yaw), False, 'retreat')
        return spot[0], spot[1], yaw

    def carry_via_scan(self, obj, joints, error):
        """Fallback carry through the scan pose (above the table).

        Seed 13 (2026-12-02): H3 from its pick spot to the N buffer, OMPL found no path 6
        times in a row; the recovery then put H3 back and it fell over. From the scan pose
        the same goal plans like the buffer -> pallet moves, which always go that way.
        """
        self.get_logger().warning(f'{error}; going through the scan pose')
        self.move_to(SCAN_JOINTS, f'carry {obj.code} to the scan pose', self.carry_speed)
        self.move_to(joints, f'carry {obj.code} from the scan pose', self.carry_speed)

    def holding(self, obj):
        closed = self.gripper_target >= gripper.CLOSED_ANGLE - 1e-3
        return closed and abs(self.measured_opening() - obj.grasp_width) <= GAP_TOLERANCE

    def recover(self, grasp):
        """After a failure: never drop a held object, rise, go back to the scan pose.

        Rising first matters: an object left between the fingers puts the start
        state in collision, and MoveIt then refuses every planned path.
        """
        if self.holding(grasp.obj):
            self.get_logger().warning(f'still holding {grasp.obj.code}: putting it back where it was')
            try:
                try:
                    self.rise()
                except Failure as error:
                    # Usually the object is already lifted (a failed carry); putting
                    # it back plans its own way down, so go on from here.
                    self.get_logger().warning(f'{error}; putting it back from here')
                self.place(grasp, 'back')
            except Failure as error:
                raise RuntimeError(f'could not put {grasp.obj.code} down safely ({error}); '
                                   'stopping with it in the gripper') from error
        else:
            try:
                self.set_gripper(gripper.OPEN_ANGLE, 'open gripper')
            except Failure as error:
                self.get_logger().warning(str(error))
        try:
            self.rise()
        except Exception as error:  # noqa: BLE001 - recovery tries its best and goes on
            self.get_logger().warning(f'rise before recovery failed: {error}')
        try:
            self.move_to(SCAN_JOINTS, 'return to scan pose')
        except Failure as error:
            self.get_logger().error(f'recovery failed: {error}')

    def rise(self):
        """Straight up from a low TCP, ignoring collisions. High poses are left alone:
        rising further from there runs into the arm's reach limit."""
        now = self.tf.lookup_transform(WORLD, TCP, Time())
        t, r = now.transform.translation, now.transform.rotation
        if t.z > RISE_LIMIT - .02:
            return
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = t.x, t.y, min(t.z + APPROACH, RISE_LIMIT)
        pose.orientation = r
        self.straight(pose, False, 'rise')

    def run(self):
        self.wait_for_servers()
        if self.flow == 'sort' and (self.label_camera is None or self.place_mode == 'back'):
            self.get_logger().warning('flow sort needs read_labels:=true and place:=bin; using flow direct')
            self.flow = 'direct'
        self.get_logger().info(f'move_group, gripper and perception are up; starting (flow {self.flow})')
        started = time.monotonic()
        done = self.sort()
        sorted_at = time.monotonic()
        if self.flow == 'sort':
            done += self.load()
        try:
            self.move_to(SCAN_JOINTS, 'return to scan pose')
        except Failure as error:
            self.get_logger().error(str(error))
        total = time.monotonic() - started
        layers = [p.placement.layer for p in self.pallet.placed]
        per_layer = ', '.join(f'{layers.count(k)} in layer {k}' for k in range(2, max(layers, default=1) + 1))
        lines = [f'on the pallet {len(done)} ({layers.count(1)} on the deck{", " + per_layer if per_layer else ""}): '
                 f'{" ".join(done) or "-"}']
        if self.flow == 'sort':
            lines.append(f'time: sorting {sorted_at - started:.0f} s, loading the buffers {total - (sorted_at - started):.0f} s, '
                         f'total {total:.0f} s')
            for name in ('N', 'F'):
                if self.stored[name]:
                    lines.append(f'left in {AREA_NAMES[name]} (no room on the pallet): '
                                 + ' '.join(f'{s.obj.code}:{s.label}' for s in self.stored[name]))
        else:
            lines.append(f'time: {total:.0f} s')
        lines += [f'left at ({x:.3f}, {y:.3f}) {reason}' for x, y, count, reason in self.failures
                  if count >= MAX_ATTEMPTS]
        lines.append(self.check_pallet())
        # Action waits include the goal hand-over ('wait <step>'); pauses overlap nothing.
        lines.append('time by step: ' + ', '.join(f'{k} {v:.0f} s' for k, v in self.timing.most_common(14)))
        self.get_logger().info('summary\n  ' + '\n  '.join(lines))

    def pallet_off(self):
        """Names of pallet objects not where they were planned (MoveIt world: simulator or a scene node)."""
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        response = self.wait(self.scene.call_async(request), 5., 'planning scene')
        centres = []
        for obj in response.scene.world.collision_objects:
            if obj.primitives and obj.primitive_poses:   # objects are single primitives; the table parts too
                o, q = obj.pose, obj.primitive_poses[0].position
                rotation = rotation_matrix(o.orientation) if any((o.orientation.x, o.orientation.y, o.orientation.z,
                                                                  o.orientation.w)) else np.eye(3)
                centres.append(np.array([o.position.x, o.position.y, o.position.z]) + rotation @ np.array([q.x, q.y, q.z]))
        off = []
        for placed in self.pallet.placed:
            q = placed.placement
            want = np.array([q.x, q.y, q.base + placed.height / 2])
            if not centres or min(np.linalg.norm(c - want) for c in centres) > .015:
                off.append(placed.name)
        return off

    def check_pallet(self):
        """Summary line: are the pallet objects where they were planned?"""
        try:
            off = self.pallet_off()
        except Failure as error:
            return f'pallet check: {error}'
        return (f'pallet check: all {len(self.pallet.placed)} objects within 15 mm of their planned place' if not off
                else f'pallet check: {len(off)} of {len(self.pallet.placed)} not where planned (moved or fell): '
                     + ' '.join(off))

    def report_disturbed(self, placed):
        """After a pallet placement: warn about objects that are no longer where they were put."""
        self.pause(.5)   # the simulator sends the scene twice a second
        try:
            moved = [name for name in self.pallet_off() if name not in self.disturbed]
        except Failure:
            return
        if moved:
            self.disturbed.update(moved)
            self.get_logger().warning(f'after placing {placed}: {" ".join(moved)} moved or fell')

    def sort(self):
        """Phase 1: clear the table as objects arrive. Returns 'code:label' of those put onto the pallet."""
        done, picks, first, idle_since = [], 0, True, None
        while picks < self.max_picks:
            try:
                # The first scan waits longer: the camera stream may have just started.
                objects = self.scan(3., self.startup_timeout) if first else self.scan()
                first = False
            except Failure as error:
                self.get_logger().error(str(error))
                break
            grasp = self.choose(objects)
            if grasp is None:
                sorted_count = picks
                if self.total_objects and sorted_count >= self.total_objects:
                    self.get_logger().info(f'all {self.total_objects} objects sorted')
                    break
                idle_since = idle_since or time.monotonic()
                if time.monotonic() - idle_since >= self.feed_wait:
                    self.get_logger().info(f'nothing new on the table for {self.feed_wait:.0f} s: sorting done')
                    break
                self.get_logger().info('nothing to pick right now; waiting for the next object')
                self.pause(2.)
                continue
            idle_since = None
            obj = grasp.obj
            started = time.monotonic()
            label, how = '-', 'labels off'
            try:
                self.pick(grasp)
                self.refill_pending = True   # off the table: REFILL OK once it is carried away
                if self.label_camera is not None:
                    label, how, grasp = self.read_label(grasp, objects)
                    self.status(f'{obj.code}: label {label} ({how})')
                    self.get_logger().info(f'{obj.code} at ({obj.pose.position.x:.3f}, {obj.pose.position.y:.3f}) '
                                           f'label {label} ({how}, '
                                           f'{time.monotonic() - started:.1f} s since the pick started)')
                where = 'back'
                if self.place_mode == 'pallet':
                    where, note = self.where_to(grasp, label)
                    if note:
                        self.get_logger().warning(f'{obj.code} ({label}): {note}')
                    if where is None:
                        raise Failure(note or 'no place for it')
                upper = False
                if where == 'N' and self.direct_n and self.spot(grasp, 'pallet', label='N', upper=True) is not None:
                    # On top of something already on the pallet: it skips the buffer (one
                    # carry instead of two) and leaves the deck to H. Offline this put 3.7
                    # of 10 N straight on and left the same number of objects over.
                    where, upper = 'pallet', True
                    self.get_logger().info(f'{obj.code} (N): straight onto the pallet, on top of others')
                top = 1
                if where == 'F' and label == 'F' and self.direct_n and self.spot(
                        grasp, 'pallet', label='F', min_layer=self.pallet.max_layers) is not None:
                    # The top layer: nothing can ever go on it, so F may go there now.
                    where, top = 'pallet', self.pallet.max_layers
                    self.get_logger().info(f'{obj.code} (F): straight onto the top layer of the pallet')
                x, y, yaw, spot = self.place(grasp, where, label if label != '-' else None, upper=upper, min_layer=top)
            except Failure as error:
                self.refill_pending = False
                self.skip(obj, str(error))
                if label not in ('-', None):   # put back where it was: no need to inspect it again
                    self.known.append((obj.pose.position.x, obj.pose.position.y, label))
                try:
                    self.recover(grasp)
                except RuntimeError as fatal:
                    self.get_logger().error(str(fatal))
                    break
                continue
            picks += 1
            if where in ('N', 'F'):
                self.stored[where].append(self.stored_at(grasp, label, x, y, yaw, self.buffers.placed[-1].name))
            elif where == 'pallet':
                done.append(f'{obj.code}:{label}')
            self.get_logger().info(f'placed {obj.code} ({label}) in {AREA_NAMES.get(where, "its old spot")} '
                                   f'at ({x:.3f}, {y:.3f}) in {time.monotonic() - started:.1f} s')
        self.refill_off('sorting is over')
        return done

    def stored_at(self, grasp, label, x, y, yaw, name):
        """Remember an object put into a buffer: where it stands and how to grasp it again."""
        obj = copy.deepcopy(grasp.obj)
        obj.pose.position.x, obj.pose.position.y = float(x), float(y)   # same surface height (Z 0)
        obj.pose.orientation.x = obj.pose.orientation.y = 0.
        obj.pose.orientation.z, obj.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)  # +X = closing
        return Stored(obj, label, Grasp(obj, yaw, grasp.open_angle, grasp.tcp_z, None), name)

    @staticmethod
    def seed_towards(x, y):
        """IK seed: the scan pose's arm configuration, base turned towards (x, y)."""
        seed = list(SCAN_JOINTS)
        seed[0] += math.atan2(y, x)   # the scan pose looks at the table, straight ahead (+X)
        return seed

    def aim(self, grasp):
        """Arm joints above a buffered object, in the same arm configuration as the scan pose."""
        x, y = grasp.obj.pose.position.x, grasp.obj.pose.position.y
        seed = self.seed_towards(x, y)
        for yaw in (grasp.yaw, grasp.yaw + math.pi):   # the fingers are symmetric
            above = self.solve_ik(tool_pose(x, y, grasp.tcp_z + APPROACH, yaw), True, seed)
            if above is not None:
                grasp.yaw, grasp.above_joints = math.atan2(math.sin(yaw), math.cos(yaw)), above
                return
        raise Failure('no IK solution above it')

    def load(self):
        """Phase 2: '?' first, then the N buffer, then the F buffer onto the pallet. Returns 'code:label'."""
        waiting = {}
        for buffer in ('N', 'F'):
            for stored in self.stored[buffer]:
                waiting[f'{buffer}{id(stored)}'] = (buffer, stored)
        if not waiting:
            return []
        items = []
        for key, (buffer, stored) in waiting.items():
            it = self.item(stored.grasp, stored.label)
            it.name = key
            items.append(it)
        started = time.monotonic()
        sequence, count, how = plan(self.pallet, items)
        self.get_logger().info(f'loading plan ({how}): {count} of {len(items)} fit, planned in '
                               f'{time.monotonic() - started:.1f} s: ' + ' '.join(
                                   f'{waiting[it.name][1].obj.code}:{it.label}' for it, _ in sequence))
        done = []
        for it, prefer in sequence:
            buffer, stored = waiting[it.name]
            line = self.unload(buffer, stored, prefer)
            if line:
                done.append(line)
        return done

    def unload(self, buffer, item, prefer):
        """Move one object from a buffer onto the pallet. Returns 'code:label' or None."""
        obj, grasp = item.obj, item.grasp
        if self.spot(grasp, 'pallet', label=item.label, prefer=prefer) is None:
            self.get_logger().warning(f'{obj.code} ({item.label}): no room left on the pallet; '
                                      f'it stays in {AREA_NAMES[buffer]}')
            return None
        started = time.monotonic()
        self.status(f'loading {obj.code} ({item.label}) from {AREA_NAMES[buffer]}')
        for attempt in range(MAX_ATTEMPTS):
            try:
                # Through the scan pose (above the table), the same way objects travel
                # while sorting. Needed when the buffers were across from the pallet
                # (a 200+ deg swing); since 2026-12-09 they are beside it on the left
                # table, so this detour could go (not yet tested without it).
                self.move_to(SCAN_JOINTS, f'towards {AREA_NAMES[buffer]}')
                self.aim(grasp)
                self.pick(grasp)
                self.move_to(SCAN_JOINTS, f'carry {obj.code} past the table', self.carry_speed)
                x, y, yaw, spot = self.place(grasp, 'pallet', item.label, prefer)
                break
            except Failure as error:
                self.get_logger().warning(f'{obj.code} from {AREA_NAMES[buffer]}: {error}')
                try:
                    self.recover(grasp)   # puts it back on its buffer spot
                except RuntimeError as fatal:
                    self.get_logger().error(str(fatal))
                    return None
        else:
            self.get_logger().warning(f'{obj.code} ({item.label}) stays in {AREA_NAMES[buffer]}')
            return None
        self.buffers.remove(item.name)
        self.stored[buffer].remove(item)
        self.get_logger().info(f'loaded {obj.code} ({item.label}) from {AREA_NAMES[buffer]} onto the pallet at '
                               f'({x:.3f}, {y:.3f}, layer {spot.layer}) in {time.monotonic() - started:.1f} s')
        return f'{obj.code}:{item.label}'


def main():
    rclpy.init()
    node = PickDemo()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
