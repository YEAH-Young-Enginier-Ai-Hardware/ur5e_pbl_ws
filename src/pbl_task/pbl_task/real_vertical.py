"""Commission and run upright pallet loading with the real UR5e and DH AG95."""
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import math
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np
import rclpy
from controller_manager_msgs.srv import ListControllers, ListHardwareComponents
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool

from pbl_cell.cell_layouts import FORWARD_PALLETS
from pbl_interfaces.srv import VerifyTop
from pbl_perception import side_box
from pbl_perception.cad import MIN_TOP_IOU
from pbl_perception.catalog import CATALOG, HEIGHT_TOLERANCE, RESIDUAL_BOX
from pbl_perception.fragments import FRAGMENT_REASONS, obstacle_groups
from pbl_perception.object_node import colour_bgr

from . import ba_tip, gripper, pick_demo as pd, vertical_packing, wrist_scan
from .labels import LabelCamera
from .pick_demo import Failure, tool_pose
from .real_pick import RealPick, WRIST_CAMERA

ARM = 'scaled_joint_trajectory_controller'
# Joint, Cartesian/carry, front90. Never override controller or pendant limits.
SPEEDS = {'standard': (.10, .08, .08), 'fast': (.15, .10, .08)}
HELD = 'real_vertical_held'
SUPPLY = 'real_vertical_supply_'
LAYOUTS = (*FORWARD_PALLETS, 'vertical_compact')
# Same centre and azimuth for both views. The forward simulation's 90 degree
# pose needs J4 ~= -230 deg for C3. Never import its simulation-only bounds.
FRONT_CENTRE = (.840, 0., .300)
FRONT_TILT = 52.
FRONT90_SEED = (-14., -51., 99., -228., -76., 0.)
# Keep the C3 axis horizontal and present the bottom from the -Y side of
# the field of view. The opposite finger yaw keeps wrist_3 near zero.
BOTTOM_CENTRE = (.675, -.190, .260)
BOTTOM_AZIMUTH = 56.
BOTTOM_SEED = (-53., -48., 65., -16., -19., -1.)
HORIZONTAL_VIEWS = ('front90', 'bottom90')
INSPECTION_CHOICES = ('front', *HORIZONTAL_VIEWS, 'oblique')
# Closing yaws in the tilted frame. Keep each wrist sweep at most 90 deg.
FRONT_YAWS = {0: (), 1: (90.,), 2: (90., 180.), 3: (180., 90., 0.), 4: (225., 135., 45., -45.)}
HARDWARE = (
    ('/controller_manager', ARM, 'ur_robot_driver/URPositionHardwareInterface'),
    ('/gripper/controller_manager', 'forward_position_controller', 'dh_gripper_driver/DHGripperHardwareInterface'),
)


def drop_region(text, deck):
    """Optional first-layer footprint bounds in world metres, within the registered pallet."""
    if not text:
        return None
    x0, x1, y0, y1 = map(float, text.split(','))
    if not (deck[0] <= x0 < x1 <= deck[1] and deck[2] <= y0 < y1 <= deck[3]):
        raise ValueError('drop_region must lie within the registered pallet')
    return x0, x1, y0, y1


def attachment(grasp):
    """TCP axes are approach, closing, transverse. Hexagons use a bounding cylinder."""
    part = side_box.envelope(grasp.obj.code)
    obj = CollisionObject(id=HELD, operation=CollisionObject.ADD)
    obj.header.frame_id = pd.TCP
    centre = [grasp.tcp_z - pd.TABLE_Z - part.height/2, 0., 0.]
    if part.shape == 'box':
        primitive = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[part.height, part.width, part.length])
        rotation = np.eye(3)
    else:
        primitive = SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[part.height, part.length/2])
        rotation = pd.tilt(90.)  # local cylinder Z parallel to TCP X
    obj.primitives, obj.primitive_poses = [primitive], [pd.pose_of(rotation, centre)]
    return AttachedCollisionObject(link_name=pd.TCP, object=obj, touch_links=[
        f'ag95_{side}_{link}' for side in ('left', 'right') for link in ('finger', 'finger_pad')])


def supply_object(index, obj):
    """Keep neighbours in MoveIt during approach and carry, including rejected detections."""
    side = getattr(obj, 'shape', '') in side_box.SHAPES
    part = side_box.envelope(obj.code) if obj.accepted and not side and obj.code in CATALOG else None
    p = obj.pose.position
    height = max(obj.height, p.z - pd.TABLE_Z, part.height if part else 0.)
    if getattr(obj, 'shape', '') == 'hex_side' and obj.code in CATALOG:
        height = max(height, CATALOG[obj.code].width)
    if side and obj.code in CATALOG:
        height = max(height, side_box.dimensions(obj.code, obj.shape)[2])
    if not all(math.isfinite(v) for v in (p.x, p.y, p.z, height, obj.width, obj.length)) or height <= 0:
        raise Failure('invalid supply geometry')
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = p.x, p.y, pd.TABLE_Z + height/2
    if obj.shape == RESIDUAL_BOX:
        if obj.code or obj.accepted or min(obj.width, obj.length) <= 0:
            raise Failure('invalid residual obstacle')
        pose.orientation.w = 1.
        shape = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[obj.length, obj.width, height])
    elif part and part.shape == 'box':
        pose.orientation = obj.pose.orientation
        shape = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[part.width, part.length, height])
    else:
        pose.orientation.w = 1.
        radius = part.length/2 if part else math.hypot(obj.width, obj.length)/2 + .01
        shape = SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[height, radius])
    body = CollisionObject(id=SUPPLY + str(index), operation=CollisionObject.ADD)
    body.header.frame_id = pd.WORLD
    body.primitives, body.primitive_poses = [shape], [pose]
    return body


def distinct_supply(objects):
    """Keep the original indices and the union of all occupied residual columns.

    Columns start at the table and use world X/Y axes. Only another persistent
    column can cover one. A part can leave the scene during pickup, so it can
    never serve as the covering volume. Use only this observation, with no
    distance allowance for partial overlaps.
    """
    indexed = list(enumerate(objects))
    bounds = []
    for i, obj in indexed:
        if getattr(obj, 'shape', '') != RESIDUAL_BOX or obj.accepted or obj.code:
            continue
        p = obj.pose.position
        if not (min(obj.length, obj.width, obj.height) > 0. and all(map(math.isfinite, (
                p.x, p.y, p.z, obj.length, obj.width, obj.height)))):
            continue  # Leave invalid geometry to the normal scene validation.
        dx, dy = obj.length/2, obj.width/2
        # Ordering by lower bounds and *negative* upper bounds puts a
        # containing column first. Keep the first ID on exact ties.
        bounds.append((p.x-dx, p.y-dy, -(p.x+dx), -(p.y+dy), -p.z, -obj.height, i))
    if len(bounds) < 2:
        return indexed
    bounds.sort()
    limits = np.array([b[:-1] for b in bounds])
    covered = {b[-1] for j, b in enumerate(bounds) if j and
               np.any(np.all(limits[:j] <= limits[j], axis=1))}
    return [(i, obj) for i, obj in indexed if i not in covered]


def supply_bodies(objects):
    """Bundle neighbouring fragments, preserving their combined occupied volume.

    Index-based IDs of grasp targets stay unchanged even when earlier
    fragments are folded into a different collision object.
    """
    indexed = distinct_supply(objects)
    bodies = {i: supply_object(original, obj) for i, (original, obj) in enumerate(indexed)}
    for owner, children in obstacle_groups([obj for _, obj in indexed]).items():
        body = bodies[owner]
        body.pose.orientation.w = 1.
        for index in children:
            child = bodies.pop(index)
            body.primitives.extend(child.primitives)
            body.primitive_poses.extend(child.primitive_poses)
    return list(bodies.values())


def lift_blocked(obj, objects):
    """Check the payload footprint at the scan pose and again at the refined pose.

    Even a column lower than the open fingertips can intersect the payload
    as it leaves the table. Use the same bounding cylinder as attachment().
    """
    p = obj.pose.position
    part = CATALOG[obj.code]
    for other in objects:
        if getattr(other, 'shape', '') != RESIDUAL_BOX:
            continue
        q = other.pose.position
        if part.shape == 'box':
            cell = pd.rectangle(np.array([q.x, q.y]), 0., other.length, other.width)
            if not pd.separated(pd.outline(obj), cell, 0.):
                return True
        else:
            dx = max(abs(q.x-p.x)-other.length/2, 0.)
            dy = max(abs(q.y-p.y)-other.width/2, 0.)
            if math.hypot(dx, dy) <= part.length/2:
                return True
    return False


def close_match(scan, seen, entries, radius):
    """Return the candidate index even on rejection, so the UI can show the evidence."""
    checks = [(i, entry['close']) for i, entry in enumerate(entries or ())
              if (entry.get('close') or {}).get('method') == 'top_iou']
    if checks:
        if len(checks) != 1 or len(entries) != len(seen):
            return None, '근접 윗면 대조 결과가 일치하지 않습니다.'
        i, info = checks[0]
        obj = seen[i]
        if (not info.get('targeted') or not scan.accepted or scan.code != obj.code
                or obj.shape != scan.shape or scan.code not in CATALOG):
            return i, '스캔 대상과 근접 대조 대상이 다릅니다.'
        score = info.get('top_iou', {}).get(scan.code)
        if not isinstance(score, (int, float)) or not MIN_TOP_IOU <= score <= 1. or not obj.accepted:
            return i, obj.reason or '스캔 대상의 근접 윗면 겹침률 부족'
        return i, ''
    p = scan.pose.position
    distances = [math.hypot(o.pose.position.x-p.x, o.pose.position.y-p.y) for o in seen]
    # Background returns have geometry for clearance, but no part identity.
    # Keep them in seen so the planner still checks the original obstacles.
    near = [i for i, d in enumerate(distances) if d <= min(.020, radius)
            and seen[i].shape != RESIDUAL_BOX
            and not (not seen[i].code and not seen[i].accepted and seen[i].reason in FRAGMENT_REASONS)]
    if len(near) != 1:
        return None, '근접 후보가 없습니다.' if not near else '근접 후보가 여러 개입니다.'
    i = near[0]
    obj = seen[i]
    if not obj.accepted and not obj.code and obj.reason:
        return i, obj.reason
    if not scan.accepted or obj.code != scan.code:
        return i, f'물체 코드 변경 {scan.code} → {obj.code or "미분류"}'
    if not obj.accepted:
        return i, obj.reason or '근접 형상 검증 실패'
    if [j for j, e in enumerate(entries) if e.get('close')] != [i]:
        return i, '카메라 중심의 근접 검증 대상이 일치하지 않습니다.'
    info = entries[i]['close']
    if info.get('method') == 'top':
        if obj.shape != scan.shape or obj.shape != CATALOG[scan.code].shape:
            return i, '스캔과 근접 윗면 형상이 다릅니다.'
        if not MIN_TOP_IOU <= info.get('top_iou', {}).get(scan.code, 0.) <= 1.:
            return i, '스캔 대상의 근접 윗면 겹침률 부족'
    bias = info.get('offset_mm')
    if (not isinstance(bias, (float, int)) or not abs(bias) <= 5.
            or info.get('floor_mm') != bias or not 0 <= info.get('rim_error_mm', -1) <= 2.5):
        return i, '근접 보정 근거를 확인할 수 없습니다.'
    if distances[i] > .006:
        return i, f'스캔 대비 XY 중심 이동 {distances[i]*1000:.1f} mm > 6 mm'
    if not (abs(scan.pose.position.z-obj.pose.position.z) <= HEIGHT_TOLERANCE
            and (side_box.size_matches(scan.code, obj.length, obj.width, obj.height)
                 if scan.code in side_box.ANY_FACE
                 else abs(obj.height-CATALOG[scan.code].height) <= HEIGHT_TOLERANCE)):
        return i, '보정 후 높이가 스캔 또는 규격과 6 mm 넘게 차이납니다.'
    return i, ''


class RealVertical(RealPick):
    NODE_NAME = 'pbl_real_vertical'
    MANUAL_FEED = False
    INSPECTION_PREVIEWS = ('inspection_preview', 'inspection_path_preview')
    STATIONARY = ('check', 'preview', *INSPECTION_PREVIEWS)
    MODES = (*STATIONARY, 'scan', 'pallet_check', 'pallet_view', 'approach', 'pick', 'inspect', 'load')

    def validate_arm_trajectory(self, trajectory, what):
        super().validate_arm_trajectory(trajectory, what)
        if getattr(self, 'scan_leg', None) is not None:
            wrist_scan.check_leg(trajectory, *self.scan_leg)

    def inspection_defaults(self):
        self.inspection_pose = self.declare_parameter('inspection_pose', 'front').value
        if self.inspection_pose == 'oblique':
            return super().inspection_defaults()
        if self.inspection_pose == 'bottom90':
            return list(BOTTOM_CENTRE), 90., BOTTOM_AZIMUTH
        if self.inspection_pose not in INSPECTION_CHOICES:
            raise ValueError(f'inspection_pose must be one of {INSPECTION_CHOICES}')
        return list(FRONT_CENTRE), 90. if self.inspection_pose == 'front90' else FRONT_TILT, 0.

    def inspection_views(self, grasp, closing):
        if self.inspection_pose == 'oblique':
            return super().inspection_views(grasp, closing)
        if self.inspection_pose in HORIZONTAL_VIEWS:
            # Reproduce the first, bottom-facing view only. The simulation's
            # additional wrist sweep also depends on a larger J6 range.
            if self.inspection_count(grasp.obj.code) != 1:
                raise Failure(f'{self.inspection_pose} requires a single view')
            if self.inspection_pose == 'bottom90':
                return np.array([-math.pi/2]), np.radians(BOTTOM_SEED).tolist()
            return np.array([math.pi/2]), np.radians(FRONT90_SEED).tolist()
        angles = np.radians(FRONT_YAWS[self.inspection_count(grasp.obj.code)])
        if not len(angles):
            return angles, None
        seed = np.radians([-13., -69., 91., -163., -80., 82.]).tolist()
        seed[5] -= angles[0]
        return angles, seed

    def __init__(self):
        super().__init__()
        self.inspection_scaling = self.declare_parameter('inspection_scaling', SPEEDS['standard'][2]).value
        if not 0 < self.inspection_scaling <= .08:
            raise ValueError('inspection_scaling must be greater than 0 and at most 0.08')
        if not math.isfinite(self.view_hold) or self.view_hold <= 0:
            raise ValueError('view_hold must be positive and finite')
        self.enabled = self.declare_parameter('execute', False).value
        self.observation_pose = self.declare_parameter('observation_pose', 'auto').value
        if self.observation_pose != 'auto' and (
                self.mode != 'scan' or self.observation_pose not in wrist_scan.VIEWS):
            raise ValueError('scan_pose is only for mode:=scan with a named wrist view')
        self.detector = self.declare_parameter('detector', False).value
        self.show_before_load = self.declare_parameter('show_before_load', False).value
        self.drop_region = drop_region(self.declare_parameter('drop_region', '').value,
                                       self.pallet_area)
        if self.drop_region and self.mode != 'load':
            raise ValueError('drop_region only applies to load')
        if self.cell_layout not in LAYOUTS or self.scan_pose != self.cell_layout:
            raise ValueError('use real_vertical.launch.py with a matching upright layout')
        # The real wrist centre and camera mount differ from the simulator.
        # Use one calibrated target for capture, return, preview and the panel.
        if self.cell_layout in ('vertical_x340', 'vertical_compact'):
            self.scan_joints = wrist_scan.target_joints('vertical_compact')
        if self.mode in ('preview', *self.INSPECTION_PREVIEWS) and self.enabled:
            raise ValueError('preview only checks geometry, remove execute:=true')
        if not self.MANUAL_FEED and self.mode not in self.STATIONARY and self.enabled is not True:
            raise ValueError('motion requires execute:=true')
        if self.reset_pallet and self.mode != 'check':
            raise ValueError('reset_pallet is only available in stationary check mode')
        if self.target and self.target not in CATALOG:
            raise ValueError(f'unknown target {self.target}')
        if self.count < 1 or not self.pallet.max_layers:
            raise ValueError('count and max_layers must be positive')
        if not (0 < self.speed <= .15 and 0 < self.slow <= .10 and 0 < self.carry_speed <= .10
                and 0 < self.wrist_speed <= .8):
            raise ValueError('invalid speed or above real cell defaults')
        if (self.cable_centre_name != 'vertical' or self.cable_travel > 180.
                or np.any(self.cable_bounds > np.radians([float(v) for v in self.DEFAULT_CABLE_RANGE.split(',')]))):
            raise ValueError('use the original vertical cable limits')
        if self.arm_direct._action_name != f'/{ARM}/follow_joint_trajectory' or self.get_parameter('use_sim_time').value:
            raise ValueError('real UR controller and wall clock required')
        if self.default_label not in ('N', 'H', 'F', '?') or any(
                code not in CATALOG or label not in ('N', 'H', 'F', '?') for code, label in self.code_labels.items()):
            raise ValueError('use catalog codes and labels H, N, F or ?')
        if self.detector:
            if self.mode != 'load' or not self.inspect_views:
                raise ValueError('detector:=true requires load with inspection enabled')
            self.label_camera = self.inspect_camera
            self.wrist_camera = LabelCamera(self, self.tf, namespace='/camera/camera', detections='/pbl/detections_2d')
        if self.show_before_load:
            if (self.mode != 'load' or self.detector or not self.inspect_views or
                    self.default_label != '?' or self.code_labels):
                raise ValueError('show_before_load requires load, detector:=false and unknown label (?)')
        if self.show_before_load or self.mode == 'inspect' or self.MANUAL_FEED:
            self.front_image = None
            self.create_subscription(Image, '/front_camera/camera/color/image_raw',
                                     self.on_front_image, qos_profile_sensor_data)
        if self.MANUAL_FEED and (self.mode != 'load' or self.inspection_pose != 'front90' or
                                 self.target or self.count != 1 or self.pallet.max_layers != 1 or
                                 self.default_label != '?' or self.code_labels or self.inspect_views != 1 or
                                 not self.refine or not self.full_open or self.drop_region):
            raise ValueError('manual feed requires single-part front90 loading on the deck')
        if self.mode in self.INSPECTION_PREVIEWS and self.inspection_pose not in HORIZONTAL_VIEWS:
            raise ValueError('inspection previews require front90 or bottom90')
        if self.inspection_pose in HORIZONTAL_VIEWS:
            if (not self.target and not self.MANUAL_FEED) or self.mode not in (*self.INSPECTION_PREVIEWS, 'inspect', 'load'):
                raise ValueError('90 degree inspection requires a target and an inspection mode')
            if self.mode == 'load' and not (self.show_before_load or self.detector):
                raise ValueError('90 degree load requires show_before_load or detector')
            bottom = self.inspection_pose == 'bottom90'
            if bottom and self.target != 'C3':
                raise ValueError('bottom90 is for C3 only')
            centre = BOTTOM_CENTRE if bottom else FRONT_CENTRE
            if (not np.allclose(self.inspection_centre, centre, rtol=0., atol=1e-9)
                    or self.get_parameter('inspection_tilt').value != 90.
                    or self.get_parameter('inspection_azimuth').value != (BOTTOM_AZIMUTH if bottom else 0.)):
                raise ValueError('90 degree inspection requires its fixed centre and orientation')
        if self.show_before_load or self.mode in ('inspect', *self.INSPECTION_PREVIEWS) or self.detector:
            self.get_logger().info(
                f'Inspection {self.inspection_pose}, object centre {self.inspection_centre} m, '
                f'azimuth {self.get_parameter("inspection_azimuth").value} deg, '
                f'tilt {self.get_parameter("inspection_tilt").value} deg')
        self.pallet.GAP = .010  # two whole 5 mm grid cells
        self.pallet.MARGIN = .006
        self.pallet.carry_support = .85
        self.program_running = False
        self.last_arm = self.last_gap = -math.inf
        self.create_subscription(Bool, '/io_and_status_controller/robot_program_running', self.on_program,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pending = Path(self.state_path).with_name('real_vertical.pending')

    def on_program(self, msg):
        self.program_running = msg.data

    def on_front_image(self, msg):
        self.front_image = msg

    def front_ready(self, since=None):
        if self.front_image is None or self.front_image.encoding not in ('rgb8', 'bgr8'):
            return False
        stamp = Time.from_msg(self.front_image.header.stamp)
        age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
        return -.1 <= age <= .5 and (since is None or stamp > since)

    def on_joints(self, msg):
        super().on_joints(msg)
        if len(msg.name) == len(msg.position) and all(j in msg.name for j in pd.ARM_JOINTS):
            self.last_arm = time.monotonic()

    def on_opening(self, msg):
        super().on_opening(msg)
        self.last_gap = time.monotonic()

    def check_signals(self):
        now = time.monotonic()
        if not self.program_running or now - self.last_arm > .5:
            raise Failure('UR program not running or stale arm feedback')
        if now - self.last_gap > .5 or not 0 <= self.opening <= gripper.MAX_GAP:
            raise Failure('missing or invalid AG95 feedback')
        if not np.isfinite(self.arm()).all():
            raise Failure('invalid arm feedback')

    def posture_issues(self, q):
        """Diagnose unwrapped joint readings with the same limits as check_arm_path."""
        issues = []
        if q[2] <= 0.:
            issues.append(f'J3 {math.degrees(q[2]):+.1f}° (requires positive elbow)')
        if not -math.pi < q[4] < 0.:
            issues.append(f'J5 {math.degrees(q[4]):+.1f}° (requires -180° < J5 < 0°)')
        excess = np.abs(q - self.cable_centre) - self.cable_bounds
        for i in np.flatnonzero(excess > 0.):
            issues.append(f'J{i+1} {math.degrees(q[i]):+.1f}° (cable limit exceeded by {math.degrees(excess[i]):.1f}°)')
        return issues

    def check_feedback(self):
        self.check_signals()
        issues = self.posture_issues(np.asarray(self.arm()))
        if issues:
            raise Failure('outside vertical posture or cable limits: ' + ', '.join(issues)
                          + '. Use mode:=preview for a stationary geometry check only')

    def require_empty(self):
        self.check_feedback()
        if self.pending.exists() or self.attached() or self.opening < .090:
            raise Failure('requires empty open gripper, no interrupted cycle or attachment')

    def check_drivers(self):
        for manager, controller, plugin in HARDWARE:
            def query(service, suffix):
                client = self.create_client(service, manager + '/' + suffix)
                try:
                    if not client.wait_for_service(timeout_sec=3.):
                        raise Failure(f'{client.srv_name} unavailable')
                    return self.wait(client.call_async(service.Request()), 3., suffix)
                finally:
                    self.destroy_client(client)

            devices = query(ListHardwareComponents, 'list_hardware_components').component
            if not any(d.class_type == plugin and d.state.label == 'active' for d in devices):
                raise Failure(f'{manager} requires active {plugin}')
            controllers = query(ListControllers, 'list_controllers').controller
            if not any(c.name == controller and c.state == 'active' for c in controllers):
                raise Failure(f'{controller} is not active')

    def run_action(self, client, goal, timeout, what):
        # Execution errors must escape all planning fallbacks in the shared code.
        if self.mode in self.STATIONARY or not self.enabled:
            raise RuntimeError(f'motion disabled: {what}')
        try:
            self.check_feedback()
            result = super().run_action(client, goal, timeout, what)
        except Failure as error:
            raise RuntimeError(f'{what}: {error}') from error
        if client is self.execute and result.error_code.val != pd.SUCCESS:
            raise RuntimeError(f'{what}: execution failed ({result.error_code.val})')
        if client in (self.hand, self.arm_direct) and result.error_code != 0:
            raise RuntimeError(f'{what}: {result.error_string}')
        return result

    def plan_straight(self, pose, avoid_collisions, what, *args, **kwargs):
        # Include the final descent and retreat in MoveIt collision checks.
        return super().plan_straight(pose, True, what, *args, **kwargs)

    def detect_here(self, *args, **kwargs):
        objects = super().detect_here(*args, **kwargs)
        header = self.objects.header
        age = (self.get_clock().now() - Time.from_msg(header.stamp)).nanoseconds * 1e-9
        if header.frame_id != pd.WORLD:
            raise Failure(f'인식 좌표계 오류 · {header.frame_id!r} · 필요 좌표계 {pd.WORLD}')
        history = getattr(self, 'capture_history', None)
        if not -.1 <= age <= 1.5:
            message = f'인식 시각 오류 · 촬영 후 {age:.3f}초 · 허용 −0.100~1.500초'
            if age > 1.5 and history and history[0] == 'finish':
                self.report_delayed(objects, message)
            raise Failure(message)
        return objects

    def report_delayed(self, objects, message):
        """Display a late final frame without returning it to the motion planner."""

    @contextmanager
    def close_detector(self, *, targeted=False):
        service = 'verify_top' if targeted else 'detect_close_top'
        client = self.create_client(VerifyTop if targeted else pd.Trigger, '/pbl/perception/'+service)
        try:
            if not client.wait_for_service(timeout_sec=2.):
                raise Failure(f'{service} 서비스 없음 · 업데이트한 손목 인식 노드를 다시 시작하세요.')
            yield client
        finally:
            self.destroy_client(client)

    def observe_close(self, grasp):
        if '3D cad_wrist' not in self.detection_report.splitlines():
            return super().observe_close(grasp)
        # Discover the upgraded estimator before sending the approach move.
        with self.close_detector(targeted=True) as client:
            if not .26 <= self.refine_height <= .34:
                raise Failure('손목 근접 보정 촬영 거리는 260~340 mm입니다.')
            self.move_for_close(grasp)
            seen = self.detect_here(settle=1., close_client=client,
                                    close_request=VerifyTop.Request(target=grasp.obj))
        index, problem = close_match(grasp.obj, seen, self.close_entries, self.refine_match)
        self.report_close(seen, index, problem)
        if problem:
            raise Failure(f'{grasp.obj.code} 근접 재검증 실패 · {problem}')
        check = self.close_entries[index]['close']
        if check.get('method') != 'top_iou' or not check.get('targeted'):
            raise Failure('근접 윗면 인식기 버전 불일치 · 실물 런치와 패널을 다시 시작하세요.')
        if check.get('clearance_error'):
            raise Failure(check['clearance_error'])
        return seen

    def report_close(self, seen, index, problem):
        """Hook for the operator panel, before either grasp planning or abort."""

    def grasp_tcp_z(self, code, top, width):
        z = super().grasp_tcp_z(code, top, width)
        # C1 at 54 mm above the deck intersected both closed AG95 knuckles.
        # Physically grasp higher. Keep the full cylinder and all collision checks.
        return max(z, pd.TABLE_Z + .060) if code == 'C1' else z

    def check_closed_grasp(self, grasp):
        code = grasp.obj.code
        nominal = self.expected_gap(grasp.obj)
        if not self.validity.wait_for_service(timeout_sec=2.):
            raise Failure(f'{code} requires /check_state_validity before pickup')
        # The real source is still in the world during preflight. At the
        # 100 mm approach pose the bottom of a simulated held C3 or B6 would
        # overlap its own source. Check closed fingers at the approach and
        # the full attachment above that source, without changing any motion.
        joints = grasp.above_joints
        height = CATALOG[code].height
        if height >= pd.APPROACH:
            self._check_closed_state(code, nominal, joints, [])
            p = grasp.obj.pose.position
            test_pose = tool_pose(p.x, p.y, grasp.tcp_z + height + .020, grasp.yaw)
            joints = self.solve_ik(test_pose, avoid_collisions=True, seed=joints)
            if joints is None or self.posture_issues(np.asarray(joints)):
                raise Failure(f'{code} no valid raised pose for closed-gripper preflight')
        self._check_closed_state(code, nominal, joints, [attachment(grasp)])

    def _check_closed_state(self, code, nominal, joints, attached):
        request = pd.GetStateValidity.Request()
        state = request.robot_state
        state.is_diff = True
        state.attached_collision_objects = attached
        state.joint_state.name = [*pd.ARM_JOINTS, gripper.JOINT]
        for offset in (0., -.002, .002, -pd.GAP_TOLERANCE, pd.GAP_TOLERANCE):
            angle = gripper.angle_for_gap(nominal + offset)
            state.joint_state.position = [*joints, angle]
            result = self.wait(self.validity.call_async(request), 3., f'closed {code} clearance')
            if not result.valid:
                pairs = ', '.join(f'{c.contact_body_1}/{c.contact_body_2}' for c in result.contacts)
                raise Failure(f'{code} closed-gripper preflight failed before pickup: {pairs or "invalid state"}')

    def plan_grasp(self, obj, objects):
        if getattr(obj, 'shape', '') in side_box.SHAPES:
            return None, 'side-lying box is an obstacle only'
        if getattr(obj, 'shape', '') == 'hex_side':
            return None, 'side-lying hexagon is an obstacle only'
        x0, x1, y0, y1 = pd.CELL_LAYOUTS[self.cell_layout]['staging']
        part = CATALOG.get(obj.code)
        if not part or not obj.accepted or not all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in pd.outline(obj)):
            return None, 'outside supply or unknown part'
        if not (abs(obj.pose.position.z - pd.TABLE_Z - part.height) <= .010
                and abs(obj.grasp_width - part.grip) <= .001):
            return None, 'unexpected height or finger width'
        # This also handles the union of scan and close-view observations.
        objects = [other for _, other in distinct_supply(objects)]
        if lift_blocked(obj, objects):
            return None, '상승 시 물체와 잔여 장애물이 겹칩니다'
        # A positive floor residual could be actual cloth height. Preserve the
        # existing fingertip clearance above both raw and nominal supports.
        minimum = ba_tip.min_tcp_z(max(pd.TABLE_Z, obj.pose.position.z-obj.height))
        if getattr(self, 'close_entries', None):
            for candidate, entry in zip(self.detected_frame.objects, self.close_entries):
                if candidate is obj and entry['close'] and 'offset_mm' in entry['close']:
                    offset = max(0., entry['close']['offset_mm']/1000)
                    minimum = max(minimum, ba_tip.min_tcp_z(pd.TABLE_Z + offset))
                    break
        return super().plan_grasp(obj, objects, minimum_tcp_z=minimum)

    def check_gap(self, expected, tolerance=pd.GAP_TOLERANCE):
        gap = self.settled_opening()
        self.check_feedback()
        if not abs(gap - expected) <= tolerance:
            raise Failure(f'AG95 stroke {gap*1000:.1f} mm, expected {expected*1000:.1f} mm')
        return gap

    def supply_scene(self):
        request = pd.GetPlanningScene.Request()
        request.components.components = pd.PlanningSceneComponents.WORLD_OBJECT_NAMES
        scene = self.wait(self.scene.call_async(request), 5., 'supply scene').scene
        if self.MANUAL_FEED or self.mode == 'scan':
            # A restarted MoveIt may have only the deck after a refill pause.
            expected = {entry['scene_id'] for entry in self.saved}
            actual = {o.id for o in scene.world.collision_objects
                      if o.id.startswith('pallet_') and o.id != 'pallet_deck'}
            if expected != actual:
                raise Failure(f'pallet scene mismatch: missing {sorted(expected-actual)}, '
                              f'unexpected {sorted(actual-expected)}. Check deck and restart task.')
        return scene

    def sync_supply(self, objects):
        scene = self.supply_scene()
        current = supply_bodies(objects)
        keep = {o.id for o in current}
        stale = [CollisionObject(id=o.id, operation=CollisionObject.REMOVE)
                 for o in scene.world.collision_objects if o.id.startswith(SUPPLY) and o.id not in keep]
        self.apply_objects(stale + current)

    def pick(self, grasp):
        obj = grasp.obj
        x, y = obj.pose.position.x, obj.pose.position.y
        clearance = grasp.tcp_z - pd.TABLE_Z - ba_tip.TIP_SWEEP
        if not clearance >= ba_tip.FLOOR_CLEARANCE - 1e-9:
            raise Failure('B_A fingertip sweep too low above supply')
        if CATALOG[obj.code].shape == 'hex':
            self.get_logger().info(ba_tip.hex_grasp_summary(grasp))
        self.get_logger().info(
            f'{obj.code} B_A TCP above supply {1000*(grasp.tcp_z-pd.TABLE_Z):.1f} mm, '
            f'min tip above nominal supply {1000*clearance:.1f} mm, '
            f'expected AG95 stroke {1000*self.expected_gap(obj):.1f} mm')
        self.set_gripper(grasp.open_angle, 'open')
        stroke = self.check_gap(gripper.gap_for_angle(grasp.open_angle), .002)
        if stroke - 2*ba_tip.LIP_INSET < max(ba_tip.approach_span(obj), obj.width) + 2*pd.MIN_MARGIN:
            raise Failure('insufficient measured B_A opening before descent')
        self.move_to(grasp.above_joints, f'above {obj.code}')
        self.apply_objects([CollisionObject(id=SUPPLY + str(self.source_index), operation=CollisionObject.REMOVE)])
        self.straight(tool_pose(x, y, grasp.tcp_z, grasp.yaw), True, 'descend')
        # Leave evidence of an interrupted cycle even if the task or MoveIt restarts.
        self.pending.write_text(obj.code + '\n')
        self.set_gripper(self.FINGERS.CLOSED_ANGLE, 'grasp')
        self.check_gap(self.expected_gap(obj))
        # Separate from the support before introducing the part as collision geometry.
        self.straight(tool_pose(x, y, grasp.tcp_z + .005, grasp.yaw), True, 'break contact')
        self.apply_objects([], [attachment(grasp)])
        if self.attached() != {HELD}:
            raise Failure('MoveIt did not attach the held part')
        self.straight(tool_pose(x, y, self.carry_height(grasp), grasp.yaw), True, 'lift')
        self.check_gap(self.expected_gap(obj))

    def transfer_plan(self, grasp, spot):
        """Check both the carry and the complete upright descent before moving."""
        if spot is None:
            x, y, base = grasp.obj.pose.position.x, grasp.obj.pose.position.y, pd.TABLE_Z
            yaws = [grasp.yaw]
        else:
            x, y, base = spot.x, spot.y, spot.base
            yaws = [math.pi/2, -math.pi/2] if spot.closing == 'y' else [0., math.pi]
        z = base + .003 + grasp.tcp_z - pd.TABLE_Z
        high = max(z + pd.APPROACH, self.carry_height(grasp, 'pallet' if spot else None))
        if self.mode == 'pick':
            # Already directly above the source after the test lift.
            return None, tool_pose(x, y, z, grasp.yaw), tool_pose(x, y, high, grasp.yaw)
        here = self.tf.lookup_transform(pd.WORLD, pd.TCP, Time()).transform
        via = []
        if here.translation.z < high - .005:
            up = Pose(orientation=here.rotation)
            up.position.x, up.position.y, up.position.z = here.translation.x, here.translation.y, high
            via.append(up)
        reason = 'no upright IK solution'
        for yaw in yaws:
            above, release = tool_pose(x, y, high, yaw), tool_pose(x, y, z, yaw)
            joints = self.solve_ik(above, True, self.seed_towards(x, y))
            if joints is None:
                continue
            try:
                path = self.plan_straight(above, True, 'carry', self.carry_speed, expect=joints, via=via)
                trajectory = path.joint_trajectory
                self.check_arm_path(trajectory, 'carry', self.arm())
                end = dict(zip(trajectory.joint_names, trajectory.points[-1].positions))
                start = [end[n] for n in pd.ARM_JOINTS]
                descent = self.plan_straight(release, True, 'preview release', start=start)
                self.check_arm_path(descent.joint_trajectory, 'preview release', start)
                return path, release, above
            except Failure as error:
                reason = str(error)
        raise pd.BlockedDescent(reason)

    def deliver(self, grasp, label=None):
        """A None label means a pick or inspection trial, returned to its source."""
        item = self.item(grasp, label)
        skip = []
        for attempt in range(7):
            spot = self.placement(item, skip) if label else None
            if label and spot is None:
                raise Failure(f'no usable position for {item.name} ({label})')
            try:
                path, release, above = self.transfer_plan(grasp, spot)
                break
            except pd.BlockedDescent as error:
                if spot is None or attempt == 6:
                    raise
                self.get_logger().warning(f'blocked placement ({spot.x:.3f}, {spot.y:.3f}): {error}')
                skip.append((spot.x, spot.y, spot.closing))

        self.check_gap(self.expected_gap(grasp.obj))
        if self.attached() != {HELD}:
            raise Failure('held part missing before transfer')
        if path is not None:
            self.execute_straight(path, 'carry')
        self.check_gap(self.expected_gap(grasp.obj))
        self.straight(release, True, 'vertical release approach')
        self.check_gap(self.expected_gap(grasp.obj))
        self.set_gripper(grasp.open_angle, 'release')
        self.check_gap(gripper.gap_for_angle(grasp.open_angle), .002)

        # Detach first. MoveIt returns the detached body to the world, so
        # replace that transient body by the standing part before retreat.
        remove = CollisionObject(id=HELD, operation=CollisionObject.REMOVE)
        self.apply_objects([], [AttachedCollisionObject(link_name=pd.TCP, object=remove)])
        if self.attached():
            raise Failure('MoveIt did not detach the part')
        world = [remove]
        if spot:
            name = 'pallet_' + item.name.replace('#', '_')
            world.append(self.scene_object(name, item.shape, spot, item.height))
            self.pallet.add(item.name, label, spot, item.height, item.shape)
            self.saved.append(dict(name=item.name, label=label, height=item.height, shape=item.shape,
                                   scene_id=name, placement=asdict(spot)))
            if self.MANUAL_FEED:
                self.saved[-1]['inspection_file'] = self.inspection_file
            self.save_pallet(self.saved)
            self.get_logger().info(f'{item.name} {label} layer {spot.layer}, '
                                   f'({spot.x:.3f}, {spot.y:.3f}), base {spot.base:.3f} m')
        else:
            world.append(supply_object(self.source_index, grasp.obj))
        self.apply_objects(world)
        self.straight(above, True, 'vertical retreat')
        self.pending.unlink()

    def placement(self, item, skip=()):
        if not self.drop_region:
            return vertical_packing.choose(self.pallet, item, skip)
        # Constrain the whole footprint, including retries after a blocked descent.
        spot = vertical_packing.find(self.pallet, item, region=self.drop_region, skip=skip,
                                     skip_distance=.015)
        if (spot is None or spot.layer != 1 or not vertical_packing.supported(self.pallet, item, spot)
                or vertical_packing.descent_gap(self.pallet, item, spot) < self.pallet.GAP-1e-9):
            return None
        return spot

    def choose_part(self, objects):
        order = {'H': 0, 'N': 1, '?': 2, 'F': 3}
        candidates = [o for o in objects if o.accepted and (not self.target or o.code == self.target)]
        for obj in sorted(candidates, key=lambda o: (order[self.label_for(o.code)], -o.height)):
            grasp, reason = self.plan_grasp(obj, objects)
            if grasp and (self.mode != 'load' or self.placement(self.item(grasp, self.label_for(obj.code)))):
                return grasp
            self.get_logger().warning(f'{obj.code}: {reason or "no placement"}')
        raise Failure('no eligible part or placement')

    def inspect_label(self, grasp):
        top = self.prelabel(grasp.obj)
        if top in ('H', 'F'):
            return top
        seen = self.inspect_held(grasp)
        if seen in ('H', 'F'):
            return seen
        # No automatic N classification until label coverage has been validated.
        if self.inspection_pose != 'oblique':
            return '?'
        if (seen == '?' or top == '?' or not self.top_checked
                or self.inspection_count(grasp.obj.code) < pd.views_after_top(grasp.obj.code)):
            return '?'
        return 'N'

    def inspection_count(self, code=None):
        if self.auto_views and self.inspection_pose in HORIZONTAL_VIEWS:
            return 1
        if self.auto_views and (self.show_before_load or (self.mode == 'inspect' and self.inspection_pose == 'front')):
            return 1
        if self.detector and self.auto_views:
            return pd.views_after_top(code) if self.top_checked else 3
        return super().inspection_count(code)

    def look_at_held(self, grasp):
        if self.MANUAL_FEED or self.show_before_load or (
                self.mode == 'inspect' and not self.count_publishers(self.label_topic)):
            self.check_gap(self.expected_gap(grasp.obj))
            since = self.get_clock().now()
            self.status(f'{grasp.obj.code} presented for visual inspection')
            self.pause(self.view_hold)
            self.check_gap(self.expected_gap(grasp.obj))
            if not self.front_ready(since):
                self.presentation_ok = False
                self.get_logger().warning('No new front image at the inspection pose')
                return '?'
            frame = self.front_image
            stamp = Time.from_msg(frame.header.stamp).nanoseconds
            path = Path(self.state_path).parent / f'inspect_{grasp.obj.code}_{stamp}.png'
            try:
                saved = cv2.imwrite(str(path), colour_bgr(frame))
            except (ValueError, cv2.error, OSError):
                saved = False
            if not saved:
                self.presentation_ok = False
                self.get_logger().error(f'Could not save fixed camera view: {path}')
                return '?'
            self.inspection_file = path.name
            self.get_logger().info(f'Fixed camera view: {path}')
            if self.MANUAL_FEED and self.detector:
                try:
                    return pd.PickDemo.look_at_held(self, grasp)
                except Failure as error:
                    self.get_logger().warning(f'No sticker result ({error}), label unknown')
                    return '?'
            return '?'
        if self.detector:
            # A missing publisher or stale frame must never be read as "no sticker".
            self.pause(self.view_hold)
            return pd.PickDemo.look_at_held(self, grasp)
        return super().look_at_held(grasp)

    def cycle(self, objects, grasp=None):
        if grasp is None:
            grasp = self.choose_part(objects)
        self.source_index = next(i for i, obj in enumerate(objects) if obj is grasp.obj)
        code = grasp.obj.code
        if self.refine:
            grasp = self.refine_grasp(grasp, objects)
            if grasp.obj.code != code:
                raise Failure(f'close view changed {code} to {grasp.obj.code}')
        # grasp_width is copied from the catalog. Check the actual measured
        # sides separately, after giving the close view a chance to improve them.
        obj, part = grasp.obj, CATALOG[code]
        if not side_box.size_matches(code, obj.length, obj.width, getattr(obj, 'height', math.nan)):
            raise Failure(f'{code} top measured {obj.length*1000:.0f} x {obj.width*1000:.0f} mm, '
                          f'expected {part.length*1000:.0f} x {part.width*1000:.0f} mm. Check the part and depth image')
        if self.mode == 'approach':
            self.move_to(grasp.above_joints, f'above {code}')
            self.pause(self.hold_seconds)
            return
        label = self.label_for(code) if self.mode == 'load' else None
        if label and not self.placement(self.item(grasp, label)):
            raise Failure('no placement after refinement')
        present = self.MANUAL_FEED or self.show_before_load or self.mode == 'inspect'
        if present and not self.front_ready():
            raise Failure('fixed camera image unavailable before pick')
        if self.inspection_pose != 'oblique' and (
                present or (self.detector and self.prelabel(obj) not in ('H', 'F'))):
            # Check feasibility before gripping. Repeat with the part attached in vertical_inspection.
            self.inspection_plan(grasp)
        self.check_closed_grasp(grasp)
        self.presentation_ok = True
        self.inspection_file = None
        self.pick(grasp)
        if self.mode == 'inspect':
            self.get_logger().info(f'inspection result: {self.inspect_held(grasp) or "unconfirmed"}')
        elif self.mode == 'pick':
            self.pause(self.hold_seconds)
        elif self.MANUAL_FEED:
            seen = self.inspect_held(grasp)
            if not self.presentation_ok:
                self.deliver(grasp)
                raise Failure('front image unavailable, returned to supply')
            label = self.feed_label(obj, seen)
            if not self.placement(self.item(grasp, label)):
                self.deliver(grasp)
                raise Failure('no placement after inspection, returned to supply')
        elif self.show_before_load:
            seen = self.inspect_held(grasp)
            if not self.presentation_ok or seen != '?':
                self.deliver(grasp)
                raise Failure('inspection view unavailable, returned to supply')
            label = '?'
        elif self.detector:
            label = self.inspect_label(grasp)
            if not self.placement(self.item(grasp, label)):
                self.deliver(grasp)
                raise Failure(f'no position for detected label {label}, returned to supply')
        self.deliver(grasp, label)
        if self.mode == 'inspect' and not self.presentation_ok:
            raise Failure('inspection view unavailable, returned to supply')

    def inspection_ik(self, target, seed):
        if self.inspection_pose != 'front90':
            return super().inspection_ik(target, seed)
        return self.solve_ik(target, True, seed, j4_reference=seed[3])

    def plan_inspection_leg(self, pose, name, start, goal):
        limit = self.inspection_scaling if self.inspection_pose == 'front90' else .05
        speed = min(self.carry_speed, self.slow, limit)
        accel = min(speed, .05)
        path = self.plan_straight(pose, True, name, speed, start=start, expect=goal,
                                  max_duration=60., acceleration_scaling=accel)
        duration = path.joint_trajectory.points[-1].time_from_start
        seconds = duration.sec + duration.nanosec * 1e-9
        self.get_logger().info(f'{name}: velocity scale {speed:.3f}, acceleration scale {accel:.3f}, '
                               f'planned {seconds:.2f} s')
        return path

    def check_inspection_leg(self, traj, name, start, *, returning):
        self.check_arm_path(traj, name, start)
        if self.inspection_pose == 'front90':
            index = traj.joint_names.index(pd.ARM_JOINTS[3])
            j4 = np.array([start[3]] + [pt.positions[index] for pt in traj.points])
            travel = np.diff(j4) * (1 if returning else -1)
            if travel.sum() <= 0 or np.any(travel < -1e-8):
                raise Failure(f'{name}: expected J4 to {"increase" if returning else "decrease"}')

    def vertical_inspection(self, grasp, closing):
        view = self.inspection_pose
        if view not in HORIZONTAL_VIEWS:
            return super().vertical_inspection(grasp, closing)
        # For a horizontal presentation, plan the entire round trip before
        # leaving the lift pose. Never fall back to a different wrist path.
        from .vertical_preview import tcp_pose
        if self.attached() != {HELD}:
            raise Failure(f'{view} requires the held part in MoveIt')
        self.check_gap(self.expected_gap(grasp.obj))
        start = np.asarray(self.arm())
        home = tcp_pose(self, start)
        target, joints, _ = self.inspection_plan(grasp, closing)
        legs = []
        q = start.tolist()
        for name, pose, goal in [(f'{view} entry', target, joints), (f'{view} return', home, start)]:
            path = self.plan_inspection_leg(pose, name, q, goal)
            traj = path.joint_trajectory
            self.check_inspection_leg(traj, name, q, returning=bool(legs))
            legs.append((name, path, q, goal))
            q = [traj.points[-1].positions[traj.joint_names.index(j)] for j in pd.ARM_JOINTS]
            if not np.allclose(q, goal, atol=.005, rtol=0.):
                raise Failure(f'{name}: endpoint mismatch')
        for i, (name, path, expected, goal) in enumerate(legs):
            self.check_gap(self.expected_gap(grasp.obj))
            if self.attached() != {HELD} or not np.allclose(self.arm(), expected, atol=.005, rtol=0.):
                raise Failure(f'{name}: start state changed')
            self.execute_straight(path, name)
            self.pause(.3)
            self.check_feedback()
            if not np.allclose(self.arm(), goal, atol=.005, rtol=0.):
                raise Failure(f'{name}: measured endpoint mismatch')
            if i == 0:
                seen = self.look_at_held(grasp)
        self.check_gap(self.expected_gap(grasp.obj))
        return seen

    def check_front90(self, code=None):
        """Check the nominal part before even scanning. Never command the raw IK result."""
        if not self.ik.wait_for_service(timeout_sec=5.):
            raise Failure('90 degree inspection requires MoveIt /compute_ik')
        code = code or self.target
        part = CATALOG[code]
        z = self.grasp_tcp_z(code, pd.TABLE_Z + part.height, part.grip)
        grasp = SimpleNamespace(obj=SimpleNamespace(code=code), tcp_z=z)
        target, seed, _ = self.inspection_entry(grasp)
        raw = self.request_ik(target, True, seed)
        if raw is None or not np.isfinite(raw).all():
            raise Failure(f'{self.inspection_pose}: no collision-free nominal IK from MoveIt')
        # Report the same winding as the simulation, including when the IK
        # service returns its equivalent positive angle. Never use it to move.
        q = np.asarray(raw) + 2*math.pi*np.rint((np.asarray(seed) - raw)/(2*math.pi))
        self.get_logger().info(
            f'{self.inspection_pose} {code} nominal joints {np.degrees(q).round(1).tolist()} deg, '
            f'J4 lower bound {math.degrees(self.cable_centre[3]-self.cable_bounds[3]):.1f} deg')
        if self.mode == 'inspection_path_preview':
            from .vertical_preview import preview_inspection_path
            preview_inspection_path(self, target, q)
        issues = self.posture_issues(q)
        if issues:
            raise Failure(f'{self.inspection_pose} blocked before scan: ' + ', '.join(issues))
        if self.mode != 'inspection_path_preview':
            self.get_logger().info('Nominal endpoint only. No path, payload or physical cable clearance verified.')

    def run(self):
        if self.inspection_pose in HORIZONTAL_VIEWS and not self.MANUAL_FEED:
            if self.mode == 'inspection_path_preview':
                self.check_drivers()
                self.check_layout()
                self.pause(.3)
            elif self.mode == 'inspection_preview':
                self.check_moveit_tip()
            self.check_front90()
            if self.mode in self.INSPECTION_PREVIEWS:
                return True
        self.check_drivers()
        pd.PickDemo.wait_for_servers(self)
        self.check_layout()
        self.pause(.25)
        if self.mode == 'preview':
            self.check_signals()
        else:
            self.check_feedback()
        if self.attached() or self.opening < .090:
            raise Failure('start with empty, fully open AG95 and no attached collision objects')
        if self.pending.exists() and not self.reset_pallet:
            raise Failure(f'interrupted cycle: inspect gripper and pallet before reset ({self.pending})')
        if self.mode == 'preview':
            from .vertical_preview import preview_entry
            preview_entry(self)
            return True
        if not self.tf.can_transform(pd.TCP, WRIST_CAMERA, Time()):
            raise Failure('wrist camera TF unavailable')
        if self.mode == 'check':
            objects = self.detect_here()
            self.load_pallet()
            if self.reset_pallet:
                self.pending.unlink(missing_ok=True)
            self.get_logger().info(f'stationary check passed: {self.cell_layout}, '
                                   f'{len(objects)} detections, {len(self.saved)} saved placements, '
                                   f'AG95 {self.opening*1000:.1f} mm. '
                                   'Check physical geometry and cables before motion.')
            return True
        self.load_pallet()
        if self.mode == 'pallet_view':
            from .pallet_view import view_empty_deck
            return view_empty_deck(self)
        if self.mode == 'pallet_check':
            if self.saved:
                raise Failure('pallet_check requires an empty pallet')
            return self.pallet_check()
        if self.detector and not all(self.count_publishers(t) for t in (self.label_topic, '/pbl/detections_2d')):
            raise Failure('requires wrist and mast sticker publishers')
        if self.MANUAL_FEED:
            return self.run_feed()
        if self.mode == 'scan' and self.observation_pose != 'auto':
            wrist_scan.observe(self, self.observation_pose)
            return True
        for _ in range(self.count if self.mode == 'load' else 1):
            objects = self.scan()
            self.sync_supply(objects)
            if self.mode == 'scan':
                return True
            self.cycle(objects)
        self.go_to_scan()
        return True


def main(node_type=RealVertical, args=None, *, on_error=None):
    rclpy.init(args=args)
    node = None
    try:
        node = node_type()
        folder = Path(node.state_path).parent
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / '.real_vertical.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not node.run():
                raise SystemExit(1)
            if node.enabled and node.mode not in node.STATIONARY:
                node.get_logger().info(node.travel_summary())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (Failure, RuntimeError, OSError, ValueError) as error:
        if on_error:
            on_error('다른 작업이 실행 중입니다. 대기 상태에서 기존 패널을 닫거나 터미널에서 Q로 종료하세요.'
                     if isinstance(error, BlockingIOError) else str(error))
        rclpy.logging.get_logger('real_vertical').error(f'Stopped: {error}. Check cell before restarting.')
        raise SystemExit(1) from error
    finally:
        if node:
            node.destroy_node()
        rclpy.try_shutdown()
