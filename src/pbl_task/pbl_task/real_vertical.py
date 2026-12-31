"""Commission and run upright pallet loading with the real UR5e and DH AG95."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import fcntl
import math
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np
import rclpy
from control_msgs.msg import DynamicJointState
from controller_manager_msgs.srv import ListControllers, ListHardwareComponents
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool

from pbl_cell.cell_layouts import FORWARD_PALLETS
from pbl_interfaces.srv import PreviewLift, VerifyTop
from pbl_perception import side_box, side_hex
from pbl_perception.cad import MIN_TOP_IOU, top_iou_min
from pbl_perception.close_top import (
    FLAT_BAND, HEX_HEIGHT_TOLERANCE, HEX_MIN_SECTION_POINTS, HEX_SECTIONS,
    BUFFER_SHIFT, MAX_SHIFT as CLOSE_SHIFT, MAX_TURN as CLOSE_TURN,
)
from pbl_perception.catalog import CATALOG, HEIGHT_TOLERANCE, RESIDUAL_BOX, yaw_symmetry
from pbl_perception.fragments import FRAGMENT_REASONS, obstacle_groups
from pbl_perception.object_node import colour_bgr

from . import ba_tip, gripper, pick_demo as pd, vertical_packing, wrist_scan
from .labels import LabelCamera
from .pick_demo import Failure, tool_pose
from .real_pick import RealPick, WRIST_CAMERA, placed_scene_id

ARM = 'scaled_joint_trajectory_controller'
# Joint, Cartesian/carry, front90. Never override controller or pendant limits.
SPEEDS = {'standard': (.10, .08, .08), 'fast': (.15, .10, .08)}
HELD = 'real_vertical_held'
SUPPLY = 'real_vertical_supply_'
SEPARATION = .005
# Newest frame to the result in hand (s). Only the multi-view finish may take longer.
DETECTION_AGE = 2.5
RELEASE_TOLERANCE = .002  # m, measured against commanded stroke after the release
FINISH_AGE = 3.
WRIST_FRAME_RETRIES = 5
STILL_SECONDS = 1.
STILL_POSITION = .0005  # rad, maximum drift from the beginning of a stationary interval
STILL_SPEED = .01       # rad/s, when the driver supplies joint velocities
# Scan rejections where the code is still the best upright catalog fit. The
# operator accepts that identity (2026-12-18): the part becomes a grasp
# candidate and the reason is only logged. Height, close top verification,
# fingers, IK and MoveIt still apply. Side-lying, truncated, unsupported or
# height-less detections stay excluded.
RELAXED_REASONS = (
    'measured dimensions outside catalog tolerance',
    'ambiguous 3D fit',
    'poor 3D surface agreement',
    'inconsistent multi-view top',
    'inconsistent fixed surface',
    'missing fixed view support',
    'missing 30 degree top support',
    'inconsistent supplementary surface',
    'conflicting independent wrist detections',
)
CENTRE_OUTSIDE_REASON = 'centre outside the supply area'
LIFT_COLLISION_REASON = '상승 시 물체와 잔여 장애물이 겹칩니다'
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
    part = side_box.envelope_of(grasp.obj)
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
    # An accepted side-lying box is a grasp target of its posed size.
    part = side_box.envelope_of(obj) if obj.accepted and obj.code in CATALOG else None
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


def relaxable(obj):
    """A rejected upright detection whose identity the operator accepts."""
    part = CATALOG.get(obj.code)
    return (not obj.accepted and part is not None and getattr(obj, 'shape', '') == part.shape
            and obj.reason in RELAXED_REASONS)


def relaxed(obj):
    """An accepted candidate that carries the scan's original rejection reason."""
    return bool(getattr(obj, 'accepted', False)) and getattr(obj, 'reason', '') in (
        *RELAXED_REASONS, *LYING_REASONS, RECLASSIFIED_REASON)


# A box or hexagonal prism on a side face with a known face. An ambiguous
# box face stays excluded.
LYING_REASONS = (side_box.UNCERTAIN, side_box.CONFIRMED, side_hex.UNCERTAIN, side_hex.CONFIRMED)
# A search stopped by its bound ends within 1 mm of it, depending on the direction of its grid.
CLOSE_LIMIT = CLOSE_SHIFT - .001
CLOSE_RECAPTURES = 2
CLOSE_TOTAL = .020     # from the scan, over all captures
# The close top outline replaced the scan's identity (close_top reclassified).
RECLASSIFIED_REASON = 'identity from the close top outline'


def lying_box(obj):
    """A rejected box or hexagonal prism on a side face, graspable as it stands."""
    if obj.accepted or obj.code not in CATALOG or getattr(obj, 'reason', '') not in LYING_REASONS:
        return False
    shape, kind = getattr(obj, 'shape', ''), CATALOG[obj.code].shape
    return (kind == 'box' and shape in side_box.SHAPES) or (kind == 'hex' and shape == side_box.HEX_SIDE)


def pose_lying_box(obj):
    """Turn a side-box estimate into a grasp target of its posed size, in place.

    The side estimate's yaw follows the former vertical axis, its length and
    width are measured along and across it. A grasp target needs the closing
    yaw and, like an upright box, width along it.
    """
    pose = obj.shape
    part = side_box.posed(obj.code, pose)
    # Raw length is along the prism axis. H1/H2 close on the end faces,
    # H3 closes across its ridges. Keep measured width on the closing axis.
    if pose == side_box.HEX_SIDE:
        axial = not side_box.transverse_hex(obj.code, pose)
    else:
        along, across = side_box.dimensions(obj.code, pose)[:2]
        axial = along <= across
    closing = side_box.closing_yaw(obj.code, pose, yaw_of(obj))
    if axial:
        obj.width, obj.length = obj.length, obj.width
    obj.pose.orientation.z, obj.pose.orientation.w = math.sin(closing/2), math.cos(closing/2)
    obj.grasp_width = part.grip
    obj.yaw_symmetry = side_box.symmetry_of(obj)
    obj.accepted = True


def supply_overhang(obj, area):
    """How far (m) the grasp outline reaches beyond the supply area. 0 inside. Display only."""
    x0, x1, y0, y1 = area
    xs, ys = zip(*pd.outline(obj))
    return max(0., x0-min(xs), max(xs)-x1, y0-min(ys), max(ys)-y1)


def residual(obj):
    """A depth leftover without part identity: a residual column or surface fragment."""
    return (not obj.code and not obj.accepted
            and (getattr(obj, 'shape', '') == RESIDUAL_BOX or getattr(obj, 'reason', '') in FRAGMENT_REASONS))


# Top Z agreement for one part seen twice, e.g. rejected at 585 mm and
# verified by the multi-view reconstruction.
DUPLICATE_TOP = .010


def verified_parts(objects):
    """Accepted upright catalog parts. Their CAD footprint is the reference surface."""
    # Lying parts are accepted only once posed (pose_lying_box).
    return [o for o in objects if o.accepted and o.code in CATALOG]


def duplicate(obj, parts):
    """A rejected detection whose centre lies on a verified part with the same top.

    On a flat supply two parts cannot share a centre at the same height, so
    this is the verified part seen again. A higher top (stacked) is kept.
    """
    if obj.accepted or residual(obj):
        return False
    p = obj.pose.position
    centre = pd.rectangle(np.array([p.x, p.y]), 0., 1e-4, 1e-4)
    top = max(p.z, pd.TABLE_Z + obj.height)
    return any(abs(top - max(q.pose.position.z, pd.TABLE_Z + q.height)) <= DUPLICATE_TOP
               and not pd.separated(pd.outline(q), centre, 0.) for q in parts)


def closed_world_excluded(objects):
    """(residual count, duplicate count) left out of collision checks."""
    parts = verified_parts(objects)
    return sum(map(residual, objects)), sum(duplicate(o, parts) for o in objects)


def collision_supply(objects, closed_world):
    """The one indexed obstacle list for MoveIt, the finger sweep and the lift check.

    Closed world: the supply holds only catalog parts, so residual columns and
    unidentified surface fragments are perception leftovers, not obstacles.
    Perception still reports them. A rejected detection lying on a verified
    part with the same top is that part seen again (duplicate()), so it goes
    too. Every other part with a catalog code, including rejected and
    side-lying ones, and every other unidentified detection (e.g. 'wide scan
    obstacle') stays. Table, pallet and loaded parts live in the planning
    scene outside this list and are never affected.
    """
    indexed = distinct_supply(objects)
    if closed_world:
        parts = verified_parts(objects)
        indexed = [(i, obj) for i, obj in indexed if not residual(obj) and not duplicate(obj, parts)]
    return indexed


def supply_bodies(objects, closed_world=False):
    """Bundle neighbouring fragments, preserving their combined occupied volume.

    Index-based IDs of grasp targets stay unchanged even when earlier
    fragments are folded into a different collision object.
    """
    indexed = collision_supply(objects, closed_world)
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
    part = side_box.part_of(obj)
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


def yaw_of(obj):
    q = obj.pose.orientation
    return 2*math.atan2(q.z, q.w)


def wrap(angle, period):
    """Smallest equivalent angle for a yaw period. A period of 0 (cylinder) gives 0."""
    if period <= 0:
        return 0.
    return (angle+period/2) % period - period/2


def planar(a, b):
    """Horizontal distance between two detected tops (m)."""
    p, q = a.pose.position, b.pose.position
    return math.hypot(q.x-p.x, q.y-p.y)


def moved_target(scan, close):
    """The scan target at the corrected position. Its identity is judged again there."""
    target = deepcopy(scan)
    target.pose.position.x, target.pose.position.y = close.pose.position.x, close.pose.position.y
    if (close.code, close.shape) == (scan.code, scan.shape):
        target.pose.orientation = deepcopy(close.pose.orientation)
    return target


def close_match(scan, seen, entries, radius, *, buffer=False):
    """Return the candidate index even on rejection, so the UI can show the evidence."""
    checks = [(i, entry['close']) for i, entry in enumerate(entries or ())
              if (entry.get('close') or {}).get('method') == 'top_iou']
    if checks:
        if len(checks) != 1 or len(entries) != len(seen):
            return None, '근접 윗면 대조 결과가 일치하지 않습니다.'
        i, info = checks[0]
        obj = seen[i]
        # A close outline may change identity, never the selected target.
        changed = info.get('reclassified')
        if (not info.get('targeted') or not scan.accepted or scan.code not in CATALOG
                or obj.code not in CATALOG
                or (not changed and (scan.code != obj.code or obj.shape != scan.shape))):
            return i, '스캔 대상과 근접 대조 대상이 다릅니다.'
        score = info.get('top_iou', {}).get(info.get('identity', scan.code))
        if not isinstance(score, (int, float)) or not top_iou_min(obj.shape, changed) <= score <= 1. or not obj.accepted:
            return i, obj.reason or '스캔 대상의 근접 윗면 겹침률 부족'
        if (side_box.transverse_hex(obj.code, obj.shape)
                and not abs(obj.grasp_width - side_box.part_of(obj).grip) <= .001):
            return i, 'H3 누움 파지 방향 불일치 · 인식 노드와 패널 버전을 확인하세요.'
        # Recheck the alignment bound here from the published poses. A
        # reidentified part has a new yaw: its scan yaw belonged to another shape.
        p, q = scan.pose.position, obj.pose.position
        shift = math.hypot(q.x-p.x, q.y-p.y)
        turn = 0. if changed else abs(wrap(yaw_of(obj)-yaw_of(scan), side_box.symmetry_of(scan)))
        limit = BUFFER_SHIFT if buffer else CLOSE_SHIFT
        if shift > limit+1e-6 or turn > CLOSE_TURN+1e-6:
            return i, (f'근접 정렬 이동 {shift*1000:.1f} mm · 회전 {math.degrees(turn):.1f}° · '
                       f'한도 {limit*1000:.0f} mm · {math.degrees(CLOSE_TURN):.0f}° 초과')
        if obj.shape == side_box.HEX_SIDE and not buffer and changed:
            # Bind the diagnostic to both poses and the planner's table frame.
            measured = info.get('hex_height')
            if not (isinstance(measured, dict) and info.get('aligned')
                    and all(isinstance(measured.get(k), (int, float)) for k in ('points', 'scan_z', 'top_z'))):
                return i, f'{obj.code} 누움 근접 높이 확인 실패 · 인식 노드와 패널 버전을 확인하세요.'
            if not (measured['points'] >= HEX_SECTIONS * HEX_MIN_SECTION_POINTS
                    and abs(measured['scan_z'] - p.z) <= 1e-6
                    and abs(measured['top_z'] - q.z) <= 1e-6
                    and abs(q.z - pd.TABLE_Z - obj.height) <= 1e-6
                    and abs(q.z - pd.TABLE_Z - side_box.part_of(obj).height) <= HEX_HEIGHT_TOLERANCE):
                return i, f'{obj.code} 누움 근접 높이 확인 실패 · 실측점 또는 스캔·근접 높이 불일치'
            if 'slope_z' in measured or 'slope_points' in measured:
                tops, counts = measured.get('slope_z'), measured.get('slope_points')
                if not (isinstance(tops, list) and isinstance(counts, list) and len(tops) == len(counts) == 2
                        and all(isinstance(z, (float, int)) and math.isfinite(z) for z in tops)
                        and all(isinstance(n, int) and n >= 2*HEX_MIN_SECTION_POINTS for n in counts)
                        and sum(counts) == measured['points'] and abs(tops[0]-tops[1]) <= FLAT_BAND
                        and abs(sum(tops)/2-q.z) <= 1e-6):
                    return i, f'{obj.code} 누움 양쪽 경사면 높이 확인 실패'
        elif not abs(q.z-p.z) <= 1e-6:
            return i, '근접 정렬이 스캔 윗면 높이를 바꿨습니다.'
        if not buffer and side_box.transverse_hex(obj.code, obj.shape):
            width_info = info.get('h3_width') or {}
            widths = width_info.get('sections', [])
            offset = width_info.get('offset', math.inf)
            if not (isinstance(offset, (int, float)) and 0 <= offset
                    and len(widths) == HEX_SECTIONS and all(isinstance(w, (float, int))
                    and math.isfinite(w) for w in widths) and max(widths)-min(widths) <= .004
                    and abs(max(widths)-obj.width) <= 1e-6
                    and abs(obj.width-obj.grasp_width) <= .006001
                    and max(obj.width, obj.grasp_width) + 2*(pd.MIN_MARGIN + offset) <= ba_tip.MAX_OPENING):
                return i, 'H3 누움 근접 폭 확인 실패 · 윤곽 또는 팁 개방 여유 부족'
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


class NoSlotBeforePick(Failure):
    """The verified part has no destination. The gripper is still empty."""


class DescentRejected(Failure):
    """Only the open approach was rejected. No descent command has been sent."""


class LiftRejected(Failure):
    """The predicted lift is blocked and the hand has not descended."""


class NoDescentBeforePick(Failure):
    """All verified directions failed before descending. The source is still in the scene."""


class GripContact:
    """Latch the settled stroke of this close and monitor independent AG95 polls."""
    MAX_AGE_NS = 200_000_000
    TOLERANCE = .001

    def __init__(self, start_ns, baseline):
        self.baseline = baseline
        self.start = start_ns
        self.last = self.first = 0
        self.sequence = None
        self.count = 0
        self.failure = ''
        self.stroke = None

    @staticmethod
    def possible(gap):
        # Reject the empty close stop and the open state independently of part ID.
        return gripper.gap_for_angle(ba_tip.CLOSED_ANGLE) + .001 < gap < .090

    def in_range(self, gap):
        return self.possible(gap) and abs(gap - self.baseline) <= self.TOLERANCE + 1e-9

    def observe(self, msg, now_ns):
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        if stamp <= self.start or stamp <= self.last or not 0 <= now_ns - stamp <= self.MAX_AGE_NS:
            return
        try:
            joint = msg.interface_values[msg.joint_names.index('left_outer_knuckle_joint')]
            data = dict(zip(joint.interface_names, joint.values, strict=True))
            state, sequence = data['grip_state'], data['grip_sample']
            # The DH joint is linear in nominal stroke, unlike the MoveIt joint.
            stroke = .095 * (1. - data['position'] / .93)
        except (IndexError, KeyError, ValueError):
            self.failure = 'AG95 드라이버 grip_state 또는 grip_sample 확인 필요'
            return
        # 0x0201 == 2 means object caught. A repeated controller broadcast
        # must not count as another poll or refresh the last good timestamp.
        if self.failure:
            return
        if state != 2:
            self.failure = f'AG95 물체 감지 실패 (상태 {state:g})'
            return
        if not self.in_range(stroke):
            self.failure = f'파지 폭 변화 {stroke*1000:.1f} mm'
            return
        if (not math.isfinite(sequence) or sequence <= 0
                or (self.sequence is not None and sequence < self.sequence)):
            self.failure = 'AG95 응답 순번 오류'
            return
        if sequence == self.sequence:
            return
        if not self.count or stamp - self.last > self.MAX_AGE_NS:
            self.first, self.count = stamp, 0
        self.sequence, self.last, self.stroke = sequence, stamp, stroke
        self.count += 1

    def confirmed(self, gap, now_ns):
        return (not self.failure and self.count >= 3 and self.last - self.first >= 100_000_000
                and 0 <= now_ns - self.last <= self.MAX_AGE_NS and self.in_range(gap)
                and abs(gap - self.stroke) <= .0005)


class CaptureInterrupted(Failure):
    """The exposure lost its stationary interval after capture had started."""

    def __init__(self, reference):
        super().__init__('촬영 중 관절 이동 또는 피드백 중단 · 판정 폐기')
        self.reference = reference


class ArmStillness:
    """Track uninterrupted joint feedback, including motion between camera calls."""

    def __init__(self):
        self.anchor = None
        self.last_ns = None
        self.last_received = -math.inf

    def update(self, positions, speeds, stamp_ns, received):
        if self.last_ns is not None and stamp_ns <= self.last_ns:
            return  # a duplicate joint state cannot extend a stationary interval
        if (received - self.last_received > .5 or
                (self.last_ns is not None and stamp_ns - self.last_ns > 500_000_000)):
            self.anchor = None
        self.last_ns, self.last_received = stamp_ns, received
        if (any(not math.isfinite(q) for q in positions)
                or any(not abs(v) <= STILL_SPEED for v in speeds)):
            self.anchor = None
        elif self.anchor is None or any(abs(q-a) > STILL_POSITION for q, a in zip(positions, self.anchor)):
            self.anchor = list(positions)
            self.since_ns, self.since = stamp_ns, received

    def ready(self, now_ns):
        return (self.anchor is not None and 0 <= now_ns - self.last_ns <= 500_000_000
                and self.last_ns - self.since_ns >= STILL_SECONDS * 1e9
                and self.last_received - self.since >= STILL_SECONDS)


def carry_routes(here, high):
    """Rise clear of the source first. Only the subsequent climb may move inward."""
    x, y, z = here.position.x, here.position.y, here.position.z
    if high <= z + .005:
        yield 'direct', []
        return
    radius = math.hypot(x, y)
    for inward in (0., .080, .150, .220):
        if inward and radius - inward < .320:
            continue
        factor = 1. - inward / radius if inward else 1.
        via = Pose(orientation=here.orientation)
        via.position.x, via.position.y, via.position.z = x*factor, y*factor, high
        yield (f'대각선 상승 {inward*1000:.0f} mm 안쪽' if inward else '수직 상승'), [via]


class RealVertical(RealPick):
    SERIES_PANEL = False
    NODE_NAME = 'pbl_real_vertical'
    MANUAL_FEED = False
    INSPECTION_PREVIEWS = ('inspection_preview', 'inspection_path_preview')
    STATIONARY = ('check', 'preview', *INSPECTION_PREVIEWS)
    MODES = (*STATIONARY, 'scan', 'pallet_check', 'pallet_view', 'approach', 'pick', 'inspect', 'load')
    # Real cell, 2026-12-19: the J6 cable allows -181 deg (was -164 deg from
    # the symmetric +-150 deg about -14.1 deg). The upper J6 limit stays 136 deg.
    DEFAULT_J6_MIN = -181.
    # Overridden by the closed_world parameter. See collision_supply().
    closed_world = True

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
        self.lift_preview = self.create_client(PreviewLift, '/pbl/preview_lift')
        self.inspection_scaling = self.declare_parameter('inspection_scaling', SPEEDS['standard'][2]).value
        if not 0 < self.inspection_scaling <= .08:
            raise ValueError('inspection_scaling must be greater than 0 and at most 0.08')
        if not math.isfinite(self.view_hold) or self.view_hold <= 0:
            raise ValueError('view_hold must be positive and finite')
        self.enabled = self.declare_parameter('execute', False).value
        self.closed_world = bool(self.declare_parameter('closed_world', True).value)
        self.get_logger().info('closed world: residual columns and fragments are not obstacles'
                               if self.closed_world else 'open world: residual columns and fragments are obstacles')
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
        series_board = self.MANUAL_FEED and self.SERIES_PANEL and self.pallet.max_layers == 0
        if self.count < 1 or (not self.pallet.max_layers and not series_board):
            raise ValueError('count and max_layers must be positive')
        if not (0 < self.speed <= .15 and 0 < self.slow <= .10 and 0 < self.carry_speed <= .10
                and 0 < self.wrist_speed <= .8):
            raise ValueError('invalid speed or above real cell defaults')
        if (self.cable_centre_name != 'vertical' or self.cable_travel > 180.
                or np.any(self.cable_bounds > np.radians([float(v) for v in self.DEFAULT_CABLE_RANGE.split(',')]))
                or self.cable_centre[5] + self.cable_limits()[0][5] < math.radians(self.DEFAULT_J6_MIN) - 1e-9):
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
                                 self.target or self.count != 1 or
                                 (not series_board and not 1 <= self.pallet.max_layers <= 2) or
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
        self.stillness = ArmStillness()
        self.begin_capture = self.create_client(pd.Trigger, '/pbl/perception/begin_capture')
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
            speeds = ([msg.velocity[msg.name.index(j)] for j in pd.ARM_JOINTS]
                      if len(msg.velocity) == len(msg.name) else ())
            self.stillness.update(self.arm(), speeds, Time.from_msg(msg.header.stamp).nanoseconds, self.last_arm)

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
        excess = self.cable_excess(np.asarray(q, float) - self.cable_centre).max(axis=-1)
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
        if self.attached() or self.opening < .090:
            raise Failure('requires empty open gripper, no interrupted cycle or attachment')
        self.clear_interrupted()

    def clear_interrupted(self):
        """Clear the interrupted-cycle marker on restart once the cell allows it.

        The marker is written before closing and removed after the retreat. Every
        start already requires an empty, fully open AG95 and no attached part, so a
        marker left with that state means the held part was taken out by hand: it is
        cleared with a warning. Saved pallet records are kept unchanged.
        """
        if not self.pending.exists():
            return
        code = str(self.pending.read_text()).strip() or '?'
        if self.attached() or self.opening < .090:
            raise Failure(f'interrupted cycle ({code}): empty and fully open the AG95 '
                          f'and restart the real launch if a part is still attached ({self.pending})')
        self.pending.unlink(missing_ok=True)
        self.get_logger().warning(
            f'interrupted cycle ({code}) cleared automatically: AG95 empty and open, no attached part. '
            'Pallet records are kept: check them against the real pallet and buffers.')

    def check_drivers(self):
        for manager, controller, plugin in HARDWARE:
            def query(service, suffix):
                # Read-only status. Right after a client appears, Humble can drop
                # the first response while discovery completes: ask up to 3 times.
                client = self.create_client(service, manager + '/' + suffix)
                try:
                    if not client.wait_for_service(timeout_sec=3.):
                        raise Failure(f'{client.srv_name} unavailable')
                    for attempt in range(3):
                        try:
                            return self.wait(client.call_async(service.Request()), 3., f'{manager}/{suffix}')
                        except Failure:
                            if attempt == 2:
                                raise
                            self.get_logger().warning(f'{manager}/{suffix}: no answer within 3 s, asking again')
                finally:
                    self.destroy_client(client)

            devices = query(ListHardwareComponents, 'list_hardware_components').component
            if not any(d.class_type == plugin and d.state.label == 'active' for d in devices):
                raise Failure(f'{manager} requires active {plugin}')
            controllers = query(ListControllers, 'list_controllers').controller
            if not any(c.name == controller and c.state == 'active' for c in controllers):
                raise Failure(f'{controller} is not active')
        if self.mode in ('check', 'pick', 'inspect', 'load'):
            self.require_lift_preview()

    def require_lift_preview(self):
        if not self.lift_preview.wait_for_service(timeout_sec=2.):
            raise Failure('/pbl/preview_lift 미연결 · 실물 런치와 빌드 버전 확인 필요')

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

    @contextmanager
    def stationary_capture(self):
        """Require fresh feedback after arrival, then reject motion during exposure."""
        watch = self.stillness
        start = time.monotonic()
        while True:
            self.pause(.05)
            now = self.get_clock().now()
            if watch.last_received >= start and watch.ready(now.nanoseconds):
                self.check_feedback()
                break
            if time.monotonic() - start >= pd.patience(6.):
                raise Failure('촬영 전 1초 연속 정지 확인 실패 · 관절 피드백 확인 필요')
        reference = watch.anchor
        yield now
        self.check_feedback()
        if watch.anchor is not reference or not watch.ready(self.get_clock().now().nanoseconds):
            raise CaptureInterrupted(reference)

    def capture_with_retry(self, read, *, held=None, repeatable=True):
        """Repeat only the exposure, never the approach or handling motion."""
        try:
            with self.stationary_capture() as since:
                return read(since)
        except CaptureInterrupted as error:
            if not repeatable:
                raise
            reference = error.reference
            message = f'{error} · 현재 자세 유지 · 1초 연속 정지 후 재촬영 1/1'
            self.get_logger().warning(message)
            self.status(message)

        def check_source():
            self.check_capture_pose(reference)
            if held is not None:
                self.check_held_gap(held.obj)
                if self.attached() != {HELD}:
                    raise Failure('재촬영 중 파지 물체 확인 실패')
            elif self.attached() or self.opening < .090:
                raise Failure('재촬영 중 빈 그리퍼 열림 확인 실패')

        check_source()
        # Require a full, new interval even if feedback recovered while
        # inference was running. The second interruption must propagate.
        self.stillness.anchor = None
        with self.stationary_capture() as since:
            check_source()
            result = read(since)
            check_source()
        return result

    def begin_depth_capture(self, since):
        if not self.begin_capture.wait_for_service(timeout_sec=2.):
            raise Failure('begin_capture 서비스 없음 · 갱신한 3D 인식 노드를 다시 시작하세요.')
        result = self.wait(self.begin_capture.call_async(pd.Trigger.Request()), 2., 'begin capture')
        if not result.success or not result.message.isdecimal() or int(result.message) < since.nanoseconds:
            raise Failure('정지 이후 새 3D 촬영 시작 시각 확인 실패')

    def detect_here(self, *args, **kwargs):
        def read(since):
            self.begin_depth_capture(since)
            return since, super(RealVertical, self).detect_here(*args, **kwargs)

        # A multi-view service commits an ordered stage before returning.
        # Repeating it here would append a duplicate or lose the earlier views.
        single = kwargs.get('close_client') is None or kwargs.get('close_request') is not None
        since, objects = self.capture_with_retry(read, repeatable=single)
        header = self.objects.header
        stamp = Time.from_msg(header.stamp)
        if stamp <= since:
            raise Failure('정지 확인 후 1초가 지나기 전에 촬영된 3D 결과 · 판정 폐기')
        age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
        if header.frame_id != pd.WORLD:
            raise Failure(f'인식 좌표계 오류 · {header.frame_id!r} · 필요 좌표계 {pd.WORLD}')
        history = getattr(self, 'capture_history', None)
        # The multi-view finish fuses every view and fits each part, which takes
        # longer with many parts. The arm stays at the scan pose meanwhile.
        finish = bool(history) and history[0] == 'finish'
        limit = FINISH_AGE if finish else DETECTION_AGE
        if not -.1 <= age <= limit:
            message = f'인식 시각 오류 · 촬영 후 {age:.3f}초 · 허용 −0.100~{limit:.3f}초'
            if age > limit and finish:
                self.report_delayed(objects, message)
            raise Failure(message)
        return objects

    def report_delayed(self, objects, message):
        """Display a late final frame without returning it to the motion planner."""

    @contextmanager
    def close_detector(self, *, targeted=False, buffer=False):
        service = 'verify_top' if targeted else 'detect_close_top'
        if buffer:
            service = 'verify_buffer_top'
            targeted = True
        client = self.create_client(VerifyTop if targeted else pd.Trigger, '/pbl/perception/'+service)
        try:
            if not client.wait_for_service(timeout_sec=2.):
                raise Failure(f'{service} 서비스 없음 · 업데이트한 손목 인식 노드를 다시 시작하세요.')
            yield client
        finally:
            self.destroy_client(client)

    def capture_at_rest(self, *, client=None, target=None):
        """Retry only missing camera data, without repeating the approach or pick."""
        request = VerifyTop.Request(target=target) if target is not None else None
        stage = f'{target.code} 근접' if target is not None else '수직'
        reference = None
        for attempt in range(WRIST_FRAME_RETRIES + 1):
            try:
                # Each call spins ROS for 1 s and sets a new close exposure cutoff.
                seen = self.detect_here(settle=1., close_client=client, close_request=request,
                                        raise_on_frame_loss=True)
            except pd.WristFramesUnavailable as error:
                if attempt == WRIST_FRAME_RETRIES:
                    raise Failure(f'{stage} 촬영 {attempt}회 재시도 후에도 프레임 부족 · '
                                  f'파지 중단 · {error}') from error
                if attempt == 0:
                    reference = list(self.arm())
                self.check_capture_pose(reference)
                reason = '정지 프레임 부족' if str(error) == pd.STILL_BURST else '최신 영상·깊이·TF 부족'
                message = (f'{stage} 촬영 · {reason} · 현재 자세 유지 · '
                           f'1초 후 재촬영 {attempt+1}/{WRIST_FRAME_RETRIES}')
                self.get_logger().warning(f'{message} ({error})')
                self.status(message)
                continue
            if attempt:
                self.check_capture_pose(reference)
                message = f'{stage} 재촬영 {attempt}회 만에 수신 복구 · 검증 계속'
                self.get_logger().info(message)
                self.status(message)
            return seen

    def check_capture_pose(self, reference):
        self.check_feedback()
        if not np.allclose(self.arm(), reference, atol=.005, rtol=0.):
            raise Failure('재촬영 중 관절 위치 변경 · 파지 중단')

    def observe_close(self, grasp):
        if '3D cad_wrist' not in self.detection_report.splitlines():
            return super().observe_close(grasp)
        # Discover the upgraded estimator before sending the approach move.
        with self.close_detector(targeted=True) as client:
            if not .26 <= self.refine_height <= .34:
                raise Failure('손목 근접 보정 촬영 거리는 260~340 mm입니다.')
            target = grasp.obj
            for attempt in range(CLOSE_RECAPTURES + 1):
                self.move_for_close(SimpleNamespace(obj=target, yaw=grasp.yaw) if attempt else grasp)
                seen = self.capture_at_rest(client=client, target=target)
                index, problem = close_match(target, seen, self.close_entries, self.refine_match)
                if problem or not self.close_entries[index]['close'].get('aligned'):
                    break
                shift, total = planar(target, seen[index]), planar(grasp.obj, seen[index])
                if total > CLOSE_TOTAL:
                    problem = (f'근접 재촬영 총 이동 {total*1000:.1f} mm · '
                               f'스캔 대비 한도 {CLOSE_TOTAL*1000:.0f} mm 초과')
                    break
                if shift < CLOSE_LIMIT:
                    if attempt:
                        self.status(f'{seen[index].code} 근접 재촬영 정렬 완료 · '
                                    f'스캔 대비 총 이동 {total*1000:.1f} mm')
                    break
                # The outline may lie beyond the search. Its overlap passes, its pose is not measured.
                if attempt == CLOSE_RECAPTURES:
                    problem = f'재촬영 {attempt}회 후에도 근접 정렬 이동 한도 {CLOSE_SHIFT*1000:.0f} mm 도달'
                    break
                message = (f'{grasp.obj.code} 근접 정렬 이동 {shift*1000:.1f} mm · 한도 {CLOSE_SHIFT*1000:.0f} mm 도달 · '
                           f'보정 위치에서 재촬영 {attempt+1}/{CLOSE_RECAPTURES}')
                self.get_logger().warning(message)
                self.status(message)
                target = moved_target(grasp.obj, seen[index])
        self.report_close(seen, index, problem)
        if problem:
            raise Failure(f'{grasp.obj.code} 근접 재검증 실패 · {problem}')
        check = self.close_entries[index]['close']
        if check.get('method') != 'top_iou' or not check.get('targeted') or not check.get('aligned'):
            raise Failure('근접 윗면 인식기 버전 불일치 · 실물 런치와 패널을 다시 시작하세요.')
        if check.get('clearance_error'):
            raise Failure(check['clearance_error'])
        return seen

    def report_close(self, seen, index, problem):
        """Hook for the operator panel, before either grasp planning or abort."""

    def refine_grasp(self, grasp, objects):
        refined = super().refine_grasp(grasp, objects)
        if refined.obj is not grasp.obj and getattr(self, 'source_index', None) is not None:
            # Keep the source body at the pose the grasp now uses, so the
            # closed-gripper preflight checks the same geometry as the planner.
            self.apply_objects([supply_object(self.source_index, refined.obj)])
        return refined

    def grasp_tcp_z(self, code, top, width, part=None):
        z = super().grasp_tcp_z(code, top, width, part=part)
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
        height = side_box.part_of(grasp.obj).height
        if height >= pd.APPROACH:
            self._check_closed_state(code, nominal, joints, [])
            p = grasp.obj.pose.position
            test_pose = tool_pose(p.x, p.y, grasp.tcp_z + height + .020, grasp.yaw)
            joints = self.solve_ik(test_pose, avoid_collisions=True, seed=joints)
            if joints is None or self.posture_issues(np.asarray(joints)):
                raise pd.PathRejected(f'{code} no valid raised pose for closed-gripper preflight')
        extra = (.068, .069, .070) if side_box.transverse_hex(code, getattr(grasp.obj, 'shape', '')) else ()
        self._check_closed_state(code, nominal, joints, [attachment(grasp)], extra)

    def _check_closed_state(self, code, nominal, joints, attached, extra=()):
        strokes = [nominal + offset for offset in (0., -.002, .002, -pd.GAP_TOLERANCE, pd.GAP_TOLERANCE)]
        self._check_strokes(code, joints, attached, (*strokes, *extra))

    def _check_strokes(self, code, joints, attached, strokes):
        request = pd.GetStateValidity.Request()
        state = request.robot_state
        state.is_diff = True
        state.attached_collision_objects = attached
        state.joint_state.name = [*pd.ARM_JOINTS, gripper.JOINT]
        for stroke in strokes:
            angle = gripper.angle_for_gap(stroke)
            state.joint_state.position = [*joints, angle]
            result = self.wait(self.validity.call_async(request), 3., f'closed {code} clearance')
            if not result.valid:
                pairs = ', '.join(f'{c.contact_body_1}/{c.contact_body_2}' for c in result.contacts)
                raise pd.PathRejected(f'{code} closed-gripper preflight failed before pickup: {pairs or "invalid state"}')

    def grasp_minimum_z(self, obj):
        # A raised floor or cloth can be real. Keep the fingertips above it.
        minimum = ba_tip.min_tcp_z(max(pd.TABLE_Z, obj.pose.position.z-obj.height))
        if getattr(self, 'close_entries', None):
            for candidate, entry in zip(self.detected_frame.objects, self.close_entries):
                if candidate is obj and entry['close'] and 'offset_mm' in entry['close']:
                    offset = max(0., entry['close']['offset_mm']/1000)
                    minimum = max(minimum, ba_tip.min_tcp_z(pd.TABLE_Z + offset))
                    break
        return minimum

    def plan_grasp(self, obj, objects):
        if getattr(obj, 'shape', '') in side_box.SHAPES and not obj.accepted:
            return None, 'side-lying box is an obstacle only'
        if getattr(obj, 'shape', '') == 'hex_side' and not obj.accepted:
            return None, 'side-lying hexagon is an obstacle only'
        x0, x1, y0, y1 = pd.CELL_LAYOUTS[self.cell_layout]['staging']
        part = side_box.part_of(obj) if obj.code in CATALOG else None
        if not part or not obj.accepted:
            return None, 'unknown or rejected part'
        # The supply boundary is shown, not enforced: a part may overhang it
        # (supply_overhang). Only a centre beyond it is not a supply part, e.g.
        # one standing on the neighbouring pallet. Reach, fingers and MoveIt
        # collisions are checked below as for any other part.
        p = obj.pose.position
        if not (x0 <= p.x <= x1 and y0 <= p.y <= y1):
            return None, CENTRE_OUTSIDE_REASON
        if not (abs(obj.pose.position.z - pd.TABLE_Z - part.height) <= .010
                and abs(obj.grasp_width - part.grip) <= .001):
            return None, 'unexpected height or finger width'
        # This also handles the union of scan and close-view observations.
        # Same list as sync_supply, so MoveIt and these checks agree.
        objects = [other for _, other in collision_supply(objects, self.closed_world)]
        if lift_blocked(obj, objects):
            return None, LIFT_COLLISION_REASON
        return super().plan_grasp(obj, objects, minimum_tcp_z=self.grasp_minimum_z(obj))

    def grasp_cost(self, joints, *, start=None):
        """Prefer short J6 travel from the actual scan or close-view pose."""
        start = self.arm() if start is None else start
        travel = abs(joints[5] - start[5])
        centre = getattr(self, 'cable_centre', None)
        if centre is None or getattr(self, 'buffer_source', None) is not None:
            return travel
        # Supply grips may still need front90. For nearly equal travel
        # (e.g. 89.9 vs 90.1 deg), favour slack for the inspection turn.
        return travel + .01 * abs(joints[5] - centre[5])

    def check_gap(self, expected, tolerance=pd.GAP_TOLERANCE):
        gap = self.settled_opening()
        self.check_feedback()
        if not abs(gap - expected) <= tolerance:
            raise Failure(f'AG95 stroke {gap*1000:.1f} mm, expected {expected*1000:.1f} mm')
        return gap

    _grip_contact = None
    _grip_subscription = None

    def end_grip_contact(self):
        if self._grip_subscription is not None:
            self.destroy_subscription(self._grip_subscription)
        self._grip_subscription = self._grip_contact = None

    def check_held_gap(self, obj, *, initial=False):
        gap = self.settled_opening()
        self.check_feedback()
        if initial:
            self.end_grip_contact()
            if not GripContact.possible(gap):
                raise Failure(f'{obj.code} AG95 실측 {gap*1000:.1f} mm · 빈 닫힘 또는 개방 범위')
            contact = self._grip_contact = GripContact(self.get_clock().now().nanoseconds, gap)
            self._grip_subscription = self.create_subscription(
                DynamicJointState, '/gripper/dynamic_joint_states',
                lambda msg: contact.observe(msg, self.get_clock().now().nanoseconds), qos_profile_sensor_data)
            self.pause(.4)
            self.check_feedback()
            gap = self.opening
        contact = self._grip_contact
        if contact is None:
            raise Failure(f'{obj.code} AG95 최초 파지 확인 기록 없음')
        if not contact.confirmed(gap, self.get_clock().now().nanoseconds):
            reason = contact.failure or 'AG95 새 응답 부족 또는 파지 폭 변화'
            raise Failure(f'{obj.code} AG95 {gap*1000:.1f} mm · {reason}')
        if initial:
            message = f'{obj.code} · AG95 물체 감지 확인 · 실측 {gap*1000:.1f} mm 기준 유지 검사'
            self.status(message)
            self.get_logger().info(message)
        return gap

    def supply_scene(self):
        request = pd.GetPlanningScene.Request()
        request.components.components = pd.PlanningSceneComponents.WORLD_OBJECT_NAMES
        scene = self.wait(self.scene.call_async(request), 5., 'supply scene').scene
        if self.MANUAL_FEED or self.mode == 'scan':
            # A restarted MoveIt may have only the deck after a refill pause.
            expected = {entry['scene_id'] for entry in self.saved}
            actual = {o.id for o in scene.world.collision_objects if placed_scene_id(o.id)}
            if expected != actual:
                raise Failure(f'pallet scene mismatch: missing {sorted(expected-actual)}, '
                              f'unexpected {sorted(actual-expected)}. Check deck and restart task.')
        return scene

    def sync_supply(self, objects):
        scene = self.supply_scene()
        current = supply_bodies(objects, self.closed_world)
        if self.closed_world:
            skipped, repeated = closed_world_excluded(objects)
            if skipped or repeated:
                self.get_logger().info(f'closed world: {skipped} residual columns/fragments and '
                                       f'{repeated} duplicates of verified parts left out of MoveIt')
        keep = {o.id for o in current}
        stale = [CollisionObject(id=o.id, operation=CollisionObject.REMOVE)
                 for o in scene.world.collision_objects if o.id.startswith(SUPPLY) and o.id not in keep]
        self.apply_objects(stale + current)

    def pick_with_fallback(self, grasp, prepare, *, buffer_id=None):
        """Only retry a plan rejection with an empty hand, never an execution failure."""
        candidates = (grasp, *getattr(grasp, 'alternatives', ()))
        pickup_blocked = False
        for i, candidate in enumerate(candidates, 1):
            # Skipped delivery sites are specific to a single yaw and payload.
            self._preview_grasp = None
            self._preview_skips = {}
            if i > 1:
                self.status(f'{grasp.obj.code} 다른 방향 검토 {i}/{len(candidates)} · '
                            f'닫힘 {math.degrees(candidate.yaw):+.1f}°')
            try:
                prepare(candidate)
            except (NoSlotBeforePick, pd.PathRejected) as error:
                # An alternative can change both the inspection pose and the release yaw.
                # Only skip geometric failures here, outside the execution boundary.
                if i == len(candidates) and not pickup_blocked:
                    if i > 1 or (self.COMPETITION_POLICY and buffer_id is not None
                                 and isinstance(error, pd.PathRejected)):
                        raise NoSlotBeforePick(
                            f'{grasp.obj.code} 파지 전 경로 검증 {i}방향 모두 보류 · {error}') from error
                    raise
                self.require_empty()
                self.status(f'{candidate.obj.code} 닫힘 {math.degrees(candidate.yaw):+.1f}° · '
                            f'사전 검증 보류 · {error}')
                continue
            try:
                if buffer_id is None:
                    self.pick(candidate)
                else:
                    self.pick(candidate, buffer_id=buffer_id)
                return candidate
            except (DescentRejected, LiftRejected) as error:
                pickup_blocked = True
                self.require_empty()
                message = f'{candidate.obj.code} 닫힘 {math.degrees(candidate.yaw):+.1f}° · {error}'
                self.status(message)
                self.get_logger().warning(message)
        raise NoDescentBeforePick(f'{grasp.obj.code} 하강·상승·운반 가능한 파지 방향 없음 · {len(candidates)}방향 검토')

    @staticmethod
    def path_arm(path, index=-1):
        trajectory = path.joint_trajectory
        point = trajectory.points[index]
        by_name = dict(zip(trajectory.joint_names, point.positions))
        return [by_name[n] for n in pd.ARM_JOINTS]

    def plan_buffer_joints(self, start, target, angle, what, *, future=(), bounded=False):
        """Plan only. A future release changes only this request's collision world."""
        goal = self.joint_goal(target, planning_time=3.)
        goal.planning_options.plan_only = True
        state = goal.request.start_state.joint_state
        state.name = [*pd.ARM_JOINTS, gripper.JOINT]
        state.position = [*start, angle]
        if bounded:
            # On an empty return, keep OMPL near the direct joint ranges.
            # The measured start and the raw (unwrapped) goal must both fit.
            limits = []
            for i, (name, a, b) in enumerate(zip(pd.ARM_JOINTS, start, target, strict=True)):
                low, high = min(a, b) - .25, max(a, b) + .25
                if i == 2:
                    low = max(0., low)
                elif i == 4:
                    low, high = max(-math.pi, low), min(0., high)
                limits.append(pd.JointConstraint(joint_name=name, position=(low+high)/2,
                                                 tolerance_above=(high-low)/2, tolerance_below=(high-low)/2,
                                                 weight=1.))
            goal.request.path_constraints.joint_constraints = limits
        if future:
            scene = goal.planning_options.planning_scene_diff
            scene.is_diff = scene.robot_state.is_diff = True
            scene.world.collision_objects = list(future)
        codes = pd.MoveItErrorCodes
        for _ in range(pd.PLAN_ATTEMPTS):
            result = self.run_action(self.move, goal, 30., what)
            code = result.error_code.val
            if code != pd.SUCCESS:
                if future and code == codes.FAILURE:
                    # OMPL may report generic FAILURE for an obstructed goal.
                    # Check the same query without the hypothetical change.
                    # A persistent planner fault must still abort the cycle.
                    self.plan_buffer_joints(start, target, angle, what + ' (current world)')
                    raise pd.PathRejected(f'{what}: MoveIt failed with proposed placement ({code})')
                if code not in (codes.PLANNING_FAILED, codes.INVALID_MOTION_PLAN,
                                codes.GOAL_IN_COLLISION, codes.GOAL_VIOLATES_PATH_CONSTRAINTS):
                    if future and code == codes.START_STATE_IN_COLLISION:
                        raise pd.PathRejected(f'{what}: hypothetical retreat in collision')
                    raise Failure(f'{what}: MoveIt error {code}')
                problem = f'{what}: MoveIt error {code}'
                continue
            path = result.planned_trajectory
            try:
                self.check_arm_path(path.joint_trajectory, what, start)
                if not (np.allclose(self.path_arm(path, 0), start, atol=.002, rtol=0.)
                        and np.allclose(self.path_arm(path), target, atol=.002, rtol=0.)):
                    raise pd.PathRejected(f'{what}: joint endpoints differ from requested path')
                return path
            except pd.PathRejected as error:
                problem = str(error)
        raise pd.PathRejected(problem)

    def buffer_empty_path(self, pose, joints, angle, what):
        """Prefer a short Cartesian path. Check both planners before sending any motion."""
        start = self.arm()
        try:
            path = self.plan_straight(pose, True, what, self.speed, expect=joints,
                                      start=start, open_angle=angle)
            self.check_arm_path(path.joint_trajectory, what, start)
            if not (np.allclose(self.path_arm(path, 0), start, atol=.002, rtol=0.)
                    and np.allclose(self.path_arm(path), joints, atol=.003, rtol=0.)):
                raise pd.PathRejected(f'{what}: Cartesian endpoint mismatch')
            return path
        except pd.PathRejected as error:
            self.get_logger().info(f'{error}; checking buffer joint path')
        return self.plan_buffer_joints(start, joints, angle, what)

    def go_to_scan(self, what='return to scan pose'):
        if not self.COMPETITION_POLICY or not getattr(self, 'buffer_source', None):
            return super().go_to_scan(what)
        from .vertical_preview import tcp_pose
        self.require_empty()
        self.refill_off()
        if wrist_scan.at_target(self, self.scan_joints):
            return
        # Never replay the hypothetical plan. Use the released part and the
        # measured joints in the live scene, including on an empty deferral.
        pose = tcp_pose(self, np.asarray(self.scan_joints))
        try:
            path = self.buffer_empty_path(pose, self.scan_joints, gripper.angle_for_gap(self.opening), what)
        except pd.PathRejected as error:
            self.require_empty()
            self.status(f'버퍼 빈손 복귀 · 관절 경로 범위를 좁혀 재계획 · {error}')
            path = self.plan_buffer_joints(self.arm(), self.scan_joints, gripper.angle_for_gap(self.opening),
                                           what, bounded=True)
        self.execute_straight(path, what)

    def plan_pick_descent(self, grasp, start, open_angle, stage):
        p = grasp.obj.pose.position
        target = tool_pose(p.x, p.y, grasp.tcp_z, grasp.yaw)
        try:
            path = self.plan_straight(target, True, stage, start=list(start), open_angle=open_angle)
            self.check_arm_path(path.joint_trajectory, stage, start)
        except pd.PathRejected as error:
            raise DescentRejected(str(error)) from error
        return path

    def lift_targets(self, grasp):
        p = grasp.obj.pose.position
        return (tool_pose(p.x, p.y, grasp.tcp_z + SEPARATION, grasp.yaw),
                tool_pose(p.x, p.y, self.carry_height(grasp), grasp.yaw))

    def preview_pick_lift(self, grasp, descent, source):
        """Validate both lift segments from this descent's endpoint, without editing the live scene."""
        self.require_lift_preview()
        start = self.path_arm(descent)
        request = PreviewLift.Request(source_id=source, payload=attachment(grasp), speed=self.slow)
        request.closed.name = [*pd.ARM_JOINTS, gripper.JOINT]
        request.closed.position = [*start, gripper.angle_for_gap(self.expected_gap(grasp.obj))]
        request.separation, request.lift = self.lift_targets(grasp)
        result = self.wait(self.lift_preview.call_async(request), 10., 'lift preview')
        if result.status == PreviewLift.Response.BLOCKED:
            raise LiftRejected(f'상승 사전 검증 보류 · {result.reason}')
        if result.status != PreviewLift.Response.OK:
            raise Failure(f'상승 검증 오류 · {result.reason}')
        for stage, path in [('분리', result.separation), ('상승', result.lift)]:
            try:
                self.check_arm_path(path, f'{stage} 사전 검증', start)
            except pd.PathRejected as error:
                raise LiftRejected(str(error)) from error
            if len(path.points) < 2 or list(path.joint_names) != pd.ARM_JOINTS:
                raise Failure(f'{stage} 검증 경로 형식 오류')
            if not np.allclose(path.points[0].positions, start, atol=1e-5, rtol=0):
                raise Failure(f'{stage} 검증 경로 시작 관절 불일치')
            start = list(path.points[-1].positions)
        if getattr(self, '_preview_grasp', None) is grasp and (
                np.max(np.abs(np.asarray(start) - self._preview_lift_joints)) > .3):
            raise LiftRejected('상승 종료 관절과 운반 시작 관절 불일치')

    def checked_open_angle(self, grasp):
        stroke = self.check_gap(gripper.gap_for_angle(grasp.open_angle), .002)
        obj = grasp.obj
        if stroke - 2*ba_tip.LIP_INSET < max(ba_tip.approach_span(obj), obj.width) + 2*pd.MIN_MARGIN:
            raise Failure('insufficient measured B_A opening before descent')
        return gripper.angle_for_gap(stroke)

    def pick(self, grasp, *, buffer_id=None):
        obj = grasp.obj
        x, y = obj.pose.position.x, obj.pose.position.y
        clearance = grasp.tcp_z - pd.TABLE_Z - ba_tip.TIP_SWEEP
        if not clearance >= ba_tip.FLOOR_CLEARANCE - 1e-9:
            raise Failure('B_A fingertip sweep too low above supply')
        if side_box.part_of(obj).shape == 'hex' or side_box.transverse_hex(obj.code, getattr(obj, 'shape', '')):
            self.get_logger().info(ba_tip.hex_grasp_summary(grasp))
        self.get_logger().info(
            f'{obj.code} B_A TCP above supply {1000*(grasp.tcp_z-pd.TABLE_Z):.1f} mm, '
            f'min tip above nominal supply {1000*clearance:.1f} mm')
        self.set_gripper(grasp.open_angle, 'open')
        open_angle = self.checked_open_angle(grasp)
        # Retain the source and neighbours. Preview descent from the planned
        # approach endpoint, then recompute it with measured joints on arrival.
        approach = None
        if self.COMPETITION_POLICY and buffer_id is not None:
            above = tool_pose(x, y, grasp.tcp_z + pd.APPROACH, grasp.yaw)
            try:
                approach = self.buffer_empty_path(above, grasp.above_joints, open_angle, f'above {obj.code}')
            except pd.PathRejected as error:
                raise DescentRejected(f'버퍼 파지 접근 불가 · {error}') from error
        start = self.path_arm(approach) if approach is not None else grasp.above_joints
        source = buffer_id or SUPPLY + str(self.source_index)
        preview = self.plan_pick_descent(grasp, start, open_angle, '하강 사전 검증')
        self.preview_pick_lift(grasp, preview, source)
        self.status(f'{obj.code} 하강 사전 검증 통과 · 닫힘 {math.degrees(grasp.yaw):+.1f}°')
        if buffer_id is not None:
            current, target = map(math.degrees, (self.arm()[5], grasp.above_joints[5]))
            message = (f'{obj.code} 버퍼 파지 · 닫힘 방향 {math.degrees(grasp.yaw):+.1f}° · '
                       f'J6 {current:+.1f}° → {target:+.1f}° · 예상 회전량 {abs(target-current):.1f}°')
            self.status(message)
            self.get_logger().info(message)
        if approach is None:
            self.move_to(grasp.above_joints, f'above {obj.code}')
        else:
            self.execute_straight(approach, f'above {obj.code}')
        open_angle = self.checked_open_angle(grasp)
        descent = self.plan_pick_descent(grasp, self.arm(), open_angle, '하강 실측 검증')
        self.preview_pick_lift(grasp, descent, source)
        self.status(f'{obj.code} 상승 사전 검증 통과 · {SEPARATION*1000:.0f} mm 분리 및 운반 높이까지 확인')
        self.execute_straight(descent, 'descend')
        self.apply_objects([CollisionObject(id=source, operation=CollisionObject.REMOVE)])
        # Leave evidence of an interrupted cycle even if the task or MoveIt restarts.
        self.pending.write_text(obj.code + '\n')
        self.set_gripper(self.FINGERS.CLOSED_ANGLE, 'grasp')
        actual = self.check_held_gap(obj, initial=True)
        # The actual stroke can be outside the sampled preflight range.
        self._check_strokes(obj.code, grasp.above_joints, [attachment(grasp)], (actual,))
        self.check_held_gap(obj)
        # Separate from the support before introducing the part as collision geometry.
        separation, lift = self.lift_targets(grasp)
        self.straight(separation, True, 'break contact')
        self.check_held_gap(obj)
        self.apply_objects([], [attachment(grasp)])
        if self.attached() != {HELD}:
            raise Failure('MoveIt did not attach the held part')
        self.straight(lift, True, 'lift')
        self.check_held_gap(obj)

    def delivery_labels(self, grasp):
        if self.detector:
            return ('?', 'H', 'N', 'F')
        return (self.label_for(grasp.obj.code),)

    def delivery_candidates(self, grasp, label):
        """Regenerate legal sites for this grip. Buffer repicks only go to the pallet."""
        item = self.item(grasp, label)
        source = getattr(self, 'buffer_source', None)
        if source:
            area, spot = 'pallet', self.placement(item)
        else:
            area, spot = self.destination_option(grasp, label)
        skip = []
        for _ in range(7):
            if spot is None:
                break
            yield area, spot, tuple(skip)
            skip.append((spot.x, spot.y, spot.closing))
            spot = (self.placement(item, skip) if area == 'pallet'
                    else self.spot(grasp, area, label, skip=skip))

        # A geometrically legal floor site can be inaccessible from above.
        # Check temporary storage before lifting for a front-only inspection.
        if (area == 'pallet' and not source and getattr(self, 'using_series_packing', False)
                and self.use_buffers):
            if label in ('?', 'H'):
                fallback = ('N',)
            elif getattr(self.pallet, 'scan_pending', False):
                fallback = ('N', 'F') if label == 'N' else ('F', 'N')
            else:
                return
            for alternative in fallback:
                spot = self.spot(grasp, alternative, label)
                if spot is not None:
                    yield alternative, spot, ()

    def preview_delivery(self, grasp):
        """Plan with a nominal payload from the vertical lift endpoint, without changing the scene."""
        obj = grasp.obj
        p = obj.pose.position
        lift = tool_pose(p.x, p.y, self.carry_height(grasp), grasp.yaw)
        start = self.solve_ik(lift, True, grasp.above_joints)
        if start is None:
            raise NoSlotBeforePick(f'{obj.code} 파지 전 수직 리프트 IK 불가')
        stroke = self.expected_gap(obj)
        body = attachment(grasp)
        self._check_strokes(obj.code, start, [body], (stroke,))
        preview = (lift, start, (body, gripper.angle_for_gap(stroke)))
        verified = set()
        # Remember rejected slots only for this exact pick. Never reuse a
        # hypothetical trajectory after the robot or scene has changed.
        skips = {}
        for label in self.delivery_labels(grasp):
            problem = '배치 후보 없음'
            for area, spot, skip in self.delivery_candidates(grasp, label):
                key = (area, spot.x, spot.y, spot.base, spot.closing)
                if key not in verified:
                    try:
                        self.transfer_plan(grasp, spot, preview=preview)
                    except pd.BlockedDescent as error:
                        problem = str(error)
                        self.status(f'{obj.code} ({label}) {area} 배치 후보 {len(skip)+1} 보류 · '
                                    f'({spot.x*1000:.0f}, {spot.y*1000:.0f}) mm {spot.closing} · {problem}')
                        continue
                    verified.add(key)
                skips[label, area] = list(skip)
                break
            else:
                raise NoSlotBeforePick(f'{obj.code} ({label}) 파지 전 운반 불가 · {problem}')
        self._preview_grasp = grasp
        self._preview_lift_joints = np.asarray(start)
        self._preview_skips = skips

    def transfer_plan(self, grasp, spot, *, preview=None):
        """Check the carry, the complete upright descent and the open-hand retreat before moving."""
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
        from .vertical_preview import tcp_pose
        if preview is None:
            start, payload = self.arm(), None
            here = tcp_pose(self, np.asarray(start))
        else:
            here, start, payload = preview
        goals = []
        failures = []
        for yaw in yaws:
            above = tool_pose(x, y, high, yaw)
            joints = self.solve_ik(above, True, self.seed_towards(x, y))
            if joints is not None:
                if getattr(self, 'check_cables', False) and abs(joints[5]-start[5]) > math.radians(self.cable_travel):
                    failures.append('J6 이동량 초과')
                    continue
                goals.append((above, tool_pose(x, y, z, yaw), joints))
        blocked = set()
        for route, via in carry_routes(here, high):
            for index, (above, release, joints) in enumerate(goals):
                if index in blocked:
                    continue
                try:
                    path = self.plan_straight(above, True, 'carry', self.carry_speed, expect=joints,
                                              via=via, start=start, payload=payload)
                    trajectory = path.joint_trajectory
                    self.check_arm_path(trajectory, 'carry', start)
                    end = dict(zip(trajectory.joint_names, trajectory.points[-1].positions))
                    descent_start = [end[n] for n in pd.ARM_JOINTS]
                except pd.PathRejected as error:
                    failures.append(f'{route} · {error}')
                    continue
                try:
                    descent = self.plan_straight(release, True, 'preview release',
                                                 start=descent_start, payload=payload)
                    self.check_arm_path(descent.joint_trajectory, 'preview release', descent_start)
                    retreat = self.check_retreat(grasp, above, descent.joint_trajectory)
                    source = getattr(self, 'buffer_source', None)
                    if self.COMPETITION_POLICY and preview is not None and source and spot is not None:
                        item = self.item(grasp, source['label'])
                        future = [CollisionObject(id=source['scene_id'], operation=CollisionObject.REMOVE),
                                  self.scene_object('pallet_' + item.name.replace('#', '_'),
                                                    item.shape, spot, item.height)]
                        self.plan_buffer_joints(self.path_arm(retreat), self.scan_joints, grasp.open_angle,
                                                'preview buffer return', future=future)
                        self.status(f'{item.name} 버퍼 배치 후 스캔 복귀 사전 검증 통과')
                except pd.PathRejected as error:
                    # A different climb cannot fix a blocked vertical line or an
                    # open hand touching a neighbour at the same goal. Spend that budget on another site/yaw.
                    blocked.add(index)
                    failures.append(str(error))
                    continue
                stage = '파지 전' if preview is not None else '파지 후'
                self.status(f'{stage} 운반 검증 · {route} · TCP {high*1000:.0f} mm · '
                            f'목표 ({x*1000:.0f}, {y*1000:.0f}) mm · 하강·후퇴 확인')
                self.report_transfer_path(path, descent, preview=preview is not None)
                return path, release, above
        raise pd.BlockedDescent(' / '.join(dict.fromkeys(failures)) or 'no upright IK solution')

    def check_retreat(self, grasp, above, descent):
        """The jaws open wider than the held part. Check them against every neighbour, then the way up."""
        end = dict(zip(descent.joint_names, descent.points[-1].positions))
        start = [end[n] for n in pd.ARM_JOINTS]
        # The widest stroke the check after the release accepts.
        gap = min(gripper.gap_for_angle(grasp.open_angle) + RELEASE_TOLERANCE, gripper.MAX_GAP)
        path = self.plan_straight(above, True, 'preview retreat', start=start,
                                  open_angle=gripper.angle_for_gap(gap))
        self.check_arm_path(path.joint_trajectory, 'preview retreat', start)
        return path

    def report_transfer_path(self, carry, descent, *, preview):
        """Panel hook for a checked pair of segments. Never used to execute a motion."""

    def report_placement(self, grasp, spot, *, area=None, label='?'):
        """Panel hook. A destination is provisional until a transfer plan succeeds."""

    def deliver(self, grasp, label=None, *, from_buffer=None):
        """A None label means a pick or inspection trial, returned to its source."""
        item = self.item(grasp, label)
        area = getattr(self, 'destination', 'pallet') if label else None
        if from_buffer is not None:
            if area != 'pallet' or from_buffer.get('area') not in ('N', 'F'):
                raise Failure('invalid buffer transfer')
            item.name = from_buffer['name']
        skip = []
        if getattr(self, '_preview_grasp', None) is grasp:
            skip = list(self._preview_skips.get((label, area), ()))
        for attempt in range(len(skip), 7):
            if area in ('N', 'F'):
                spot = self.spot(grasp, area, label, skip=skip)
            else:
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

        self.report_placement(grasp, spot, area=area, label=label)
        self.check_held_gap(grasp.obj)
        if self.attached() != {HELD}:
            raise Failure('held part missing before transfer')
        if path is not None:
            self.execute_straight(path, 'carry')
        self.check_held_gap(grasp.obj)
        self.straight(release, True, 'vertical release approach')
        self.check_held_gap(grasp.obj)
        self.end_grip_contact()
        self.set_gripper(grasp.open_angle, 'release')
        self.check_gap(gripper.gap_for_angle(grasp.open_angle), RELEASE_TOLERANCE)

        # Detach first. MoveIt returns the detached body to the world, so
        # replace that transient body by the standing part before retreat.
        remove = CollisionObject(id=HELD, operation=CollisionObject.REMOVE)
        self.apply_objects([], [AttachedCollisionObject(link_name=pd.TCP, object=remove)])
        if self.attached():
            raise Failure('MoveIt did not detach the part')
        world = [remove]
        if spot:
            buffer = area in ('N', 'F')
            name = (f'buffer_{area}_' if buffer else 'pallet_') + item.name.replace('#', '_')
            world.append(self.scene_object(name, item.shape, spot, item.height))
            (self.buffers if buffer else self.pallet).add(item.name, label, spot, item.height, item.shape)
            if from_buffer is not None:
                self.buffers.remove(item.name)
                self.saved.remove(from_buffer)
            self.saved.append(dict(name=item.name, label=label, height=item.height, shape=item.shape,
                                   scene_id=name, placement=asdict(spot)))
            if buffer:
                self.saved[-1]['area'] = area
            if self.MANUAL_FEED:
                # The packing shape alone loses the side face of a box or hexagon.
                self.saved[-1]['stl_pose'] = getattr(grasp.obj, 'shape', item.shape)
                self.saved[-1]['inspection_file'] = (from_buffer.get('inspection_file') if from_buffer
                                                      else self.inspection_file)
                # Which camera read the label: 'top' (wrist close view) or 'front' (front90).
                self.saved[-1]['label_view'] = (from_buffer.get('label_view') if from_buffer
                                                else getattr(self, 'label_view', None))
            self.save_pallet(self.saved)
            where = f'buffer {area}' if buffer else f'layer {spot.layer}'
            self.get_logger().info(f'{item.name} {label} {where}, '
                                   f'({spot.x:.3f}, {spot.y:.3f}), base {spot.base:.3f} m')
        else:
            world.append(supply_object(self.source_index, grasp.obj))
        self.apply_objects(world)
        self.straight(above, True, 'vertical retreat')
        self.pending.unlink()

    # Batch feed (real_feed.feed_batch): F waits in the F buffer, a part with no
    # pallet position waits in the N buffer. Otherwise the pallet only.
    use_buffers = False

    def resolve_unknown(self, grasp, label, objects):
        """Hook for the feed: more views of a part whose label is still unknown."""
        return grasp, label

    def destination_option(self, grasp, label):
        """Use the same routing rules for the empty-hand check and after inspection."""
        if self.use_buffers and label == 'F':
            spot = self.spot(grasp, 'F', label)
            if spot:
                return 'F', spot
        spot = self.placement(self.item(grasp, label))
        if spot:
            return 'pallet', spot
        if self.use_buffers:
            spot = self.spot(grasp, 'N', label)
            if spot:
                return 'N', spot
        return None, None

    def destination_for(self, grasp, label):
        if getattr(self, '_preview_grasp', None) is grasp:
            for seen, area in self._preview_skips:
                if label == seen:
                    return area
        return self.destination_option(grasp, label)[0]

    def has_destination(self, grasp, label):
        """A '?' must have a deck or N-buffer fallback before lifting for front inspection."""
        area, spot = self.destination_option(grasp, label)
        self.report_placement(grasp, spot, area=None if area == 'pallet' else area, label=label)
        return spot is not None

    def placement(self, item, skip=()):
        if not self.drop_region:
            # In batches, save deck space for later H and unread labels.
            stack = self.use_buffers and item.label in ('N', 'F')
            return vertical_packing.choose(self.pallet, item, skip,
                                           deck_first=self.pallet.max_layers > 1 and not stack)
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
            self.check_held_gap(grasp.obj)
            since = self.get_clock().now()
            self.status(f'{grasp.obj.code} presented for visual inspection')
            self.pause(self.view_hold)
            self.check_held_gap(grasp.obj)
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
        """Return the final supply detection if a manual-feed part was put back unclassified."""
        if grasp is None:
            grasp = self.choose_part(objects)
        self.source_index = next(i for i, obj in enumerate(objects) if obj is grasp.obj)
        code = grasp.obj.code
        if self.refine:
            grasp = self.refine_grasp(grasp, objects)
            if grasp.obj.code != code:
                if grasp.obj.reason != RECLASSIFIED_REASON:
                    raise Failure(f'close view changed {code} to {grasp.obj.code}')
                code = grasp.obj.code
        # grasp_width is copied from the catalog. Check the actual measured
        # sides separately, after giving the close view a chance to improve them.
        obj, part = grasp.obj, side_box.part_of(grasp.obj)
        if not side_box.size_matches(code, obj.length, obj.width, getattr(obj, 'height', math.nan)):
            message = (f'{code} top measured {obj.length*1000:.0f} x {obj.width*1000:.0f} mm, '
                       f'expected {part.length*1000:.0f} x {part.width*1000:.0f} mm')
            if not relaxed(obj):
                raise Failure(message + '. Check the part and depth image')
            self.get_logger().warning(message + ' (identity accepted, grasping)')
        if self.mode == 'approach':
            self.move_to(grasp.above_joints, f'above {code}')
            self.pause(self.hold_seconds)
            return
        label = self.label_for(code) if self.mode == 'load' else None
        # A label already read from the close top view replaces the front90 trip.
        front = self.front_needed() if self.MANUAL_FEED else True
        present = (self.MANUAL_FEED or self.show_before_load or self.mode == 'inspect') and front

        def prepare(candidate):
            if label and not self.has_destination(candidate, label):
                raise NoSlotBeforePick(f'{code} 근접 확인 후 적재 가능한 자리 없음')
            if present and not self.front_ready():
                raise Failure('fixed camera image unavailable before pick')
            if self.inspection_pose != 'oblique' and (
                    present or (self.detector and self.prelabel(obj) not in ('H', 'F'))):
                self.inspection_plan(candidate)
            self.check_closed_grasp(candidate)
            if self.mode == 'load':
                self.preview_delivery(candidate)

        self.presentation_ok = True
        self.inspection_file = None
        grasp = self.pick_with_fallback(grasp, prepare)
        if self.mode == 'inspect':
            self.get_logger().info(f'inspection result: {self.inspect_held(grasp) or "unconfirmed"}')
        elif self.mode == 'pick':
            self.pause(self.hold_seconds)
        elif self.MANUAL_FEED:
            seen = None
            if present:
                seen = self.inspect_held(grasp)
                if not self.presentation_ok:
                    self.deliver(grasp)
                    raise Failure('front image unavailable, returned to supply')
            label = self.feed_label(obj, seen)
            grasp, label = self.resolve_unknown(grasp, label, objects)
            if label == '?':
                # Use the last verified grip, including any reclassification on regrip.
                self.status(f'{grasp.obj.code} · 최종 라벨 미확인 (?) · 적재 제외 · 공급 원위치로 복귀')
                self.deliver(grasp)
                self.require_empty()
                self.status(f'{grasp.obj.code} · 작업대 반환 완료 · 적재 수량 유지')
                return grasp.obj
            self.destination = self.destination_for(grasp, label)
            if self.destination is None:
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

    def front_needed(self):
        """Manual feed: whether the part still has to be shown to the fixed camera."""
        return True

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
        self.check_held_gap(grasp.obj)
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
            self.check_held_gap(grasp.obj)
            if self.attached() != {HELD} or not np.allclose(self.arm(), expected, atol=.005, rtol=0.):
                raise Failure(f'{name}: start state changed')
            self.execute_straight(path, name)
            self.pause(.3)
            self.check_feedback()
            if not np.allclose(self.arm(), goal, atol=.005, rtol=0.):
                raise Failure(f'{name}: measured endpoint mismatch')
            if i == 0:
                seen = self.look_at_held(grasp)
        self.check_held_gap(grasp.obj)
        return seen

    def check_front90(self, code=None, shape=''):
        """Check the nominal part before even scanning. Never command the raw IK result.

        shape: a side pose for a box accepted on a side face (its posed size).
        """
        if not self.ik.wait_for_service(timeout_sec=5.):
            raise Failure('90 degree inspection requires MoveIt /compute_ik')
        code = code or self.target
        nominal = SimpleNamespace(code=code, shape=shape)
        part = side_box.part_of(nominal)
        z = self.grasp_tcp_z(code, pd.TABLE_Z + part.height, part.grip, part=part)
        grasp = SimpleNamespace(obj=nominal, tcp_z=z)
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
        if not self.reset_pallet:
            self.clear_interrupted()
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
