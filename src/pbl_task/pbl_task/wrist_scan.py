"""Single and multi-view wrist scans with an empty gripper."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import time
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import numpy as np
from moveit_msgs.msg import CollisionObject
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
from pbl_interfaces.srv import VerifyTop
from pbl_perception.catalog import RESIDUAL_BOX, yaw_symmetry
from pbl_perception.fragments import FRAGMENT_REASONS, from_messages
from pbl_perception.geometry import wrap
from pbl_perception.wrist_views import (DETAIL, EXTRA, FOLLOWUPS,
                                        POSITION_TOLERANCE, SIDE_POSITIONS, WIDE, aligned)

from . import pick_demo as pd, series_packing
from .real_pick import WRIST_CAMERA

NEAR_VIEWS = {'scan_near': EXTRA['overhead480'].xyz, 'scan_detail': DETAIL}
FRONT = {v.pose: v for v in EXTRA.values() if v.tilt}
VIEWS = {'vertical_compact': 0, **dict.fromkeys(NEAR_VIEWS, 0), **{k: v.tilt for k, v in FRONT.items()}}
SIDE_VIEWS = dict.fromkeys(SIDE_POSITIONS, 35)
POSITIONS = {'vertical_compact': WIDE} | NEAR_VIEWS | SIDE_POSITIONS | {k: v.xyz for k, v in FRONT.items()}
DEPTH = '/camera/camera/aligned_depth_to_color/image_raw'


def target_joints(view):
    """Use the calibrated real RViz presets, never the simulation joint angles."""
    if view not in VIEWS and view not in SIDE_VIEWS:
        raise pd.Failure(f'unknown wrist view {view!r}')
    config = Path(get_package_share_directory('ur5e_ag95_moveit_config')) / 'config/real/robot.srdf'
    states = ET.parse(config).findall(f'group_state[@group="ur_manipulator"][@name="{view}"]')
    if len(states) != 1:
        raise pd.Failure(f'expected one {view} in {config}')
    values = {j.get('name'): float(j.get('value', 'nan')) for j in states[0].findall('joint')}
    if (len(states[0].findall('joint')) != len(pd.ARM_JOINTS) or set(values) != set(pd.ARM_JOINTS)
            or not np.isfinite(list(values.values())).all()):
        raise pd.Failure(f'invalid {view} joints in {config}')
    return [values[j] for j in pd.ARM_JOINTS]


def check_camera(node):
    """Don't start a move when the wrist stream or detection service is offline."""
    if not node.detect.service_is_ready():
        raise pd.Failure('perception service unavailable before wrist scan')
    received = False

    def on_depth(msg):
        nonlocal received
        age = (node.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds * 1e-9
        received = (msg.header.frame_id == WRIST_CAMERA and -.1 <= age <= .5
                    and msg.encoding in ('16UC1', '32FC1') and len(msg.data) > 0)

    sub = node.create_subscription(Image, DEPTH, on_depth, qos_profile_sensor_data)
    try:
        deadline = time.monotonic() + pd.patience(3.)
        while time.monotonic() < deadline:
            node.pause(.05)
            if received and node.tf.can_transform(pd.WORLD, WRIST_CAMERA, Time()):
                return
        raise pd.Failure(f'no recent wrist depth or TF before motion ({DEPTH})')
    finally:
        node.destroy_subscription(sub)


def at_target(node, joints):
    return np.allclose(node.arm(), joints, atol=.005, rtol=0.)


def current_near(node):
    for name in NEAR_VIEWS:
        joints = target_joints(name)
        if at_target(node, joints):
            return joints
    return None


def detect_at_rest(node, view=None, joints=None, *, close_client=None):
    """Ignore pre-arrival data, even when a previous detection is still buffered."""
    if joints is None:
        joints = node.arm()
    node.require_empty()
    previous = node.last_arm
    node.pause(.3)
    node.require_empty()
    if node.last_arm <= previous or not at_target(node, joints):
        raise pd.Failure('wrist scan did not settle at the requested joints')
    settled = node.get_clock().now()
    objects = (node.detect_here(settle=1.) if close_client is None
               else node.detect_here(settle=1., close_client=close_client))
    node.require_empty()
    stamp = Time.from_msg(node.objects.header.stamp)
    if stamp <= settled or not at_target(node, joints):
        raise pd.Failure('stale detection or arm left the wrist scan pose')
    if not node.tf.can_transform(pd.WORLD, WRIST_CAMERA, stamp):
        raise pd.Failure('wrist TF missing at detection time')
    pose = node.tf.lookup_transform(pd.WORLD, WRIST_CAMERA, stamp).transform
    rotation = pd.rotation_matrix(pose.rotation)
    tilt = np.degrees(np.arccos(np.clip(-rotation[2, 2], -1., 1.)))
    if not np.isfinite(tilt) or (view and abs(tilt - (VIEWS | SIDE_VIEWS)[view]) > 3.):
        raise pd.Failure(f'{view}: unexpected wrist camera tilt {tilt:.1f} deg, check TF')
    if view in POSITIONS:
        t = pose.translation
        if not np.linalg.norm(np.array([t.x, t.y, t.z]) - POSITIONS[view]) <= POSITION_TOLERANCE:
            raise pd.Failure(f'{view} 촬영 위치 오차 5 mm 초과 · 손목 TF 확인 필요')
    if view in FRONT and not aligned(FRONT[view], rotation):
        raise pd.Failure(f'{view} 정면 광축 또는 화면 수평 오차 · 손목 TF 확인 필요')
    node.get_logger().info(f'{view or "stationary"} · 손목 카메라 {tilt:.1f}° · '
                           f'인식 {sum(o.accepted for o in objects)}/{len(objects)} · 현재 자세 유지')
    return objects, tilt


def observe(node, view):
    if not node.enabled or (node.mode != 'scan' and not node.MANUAL_FEED):
        raise pd.Failure('moving wrist observation requires an explicit scan command')
    joints = target_joints(view)
    if node.posture_issues(np.array(joints)):
        raise pd.Failure(f'{view} outside configured joint or cable limits')
    node.check_drivers()
    node.check_layout()
    node.supply_scene()
    node.require_empty()
    near = current_near(node)
    if view in NEAR_VIEWS or near is not None:
        home = target_joints('vertical_compact')
        if (node.cell_layout != 'vertical_x340' or not node.check_cables
                or not np.allclose(node.scan_joints, home, atol=.001, rtol=0.)):
            raise pd.Failure('가까운 스캔은 vertical_x340 수직 설정에서 사용하세요.')
        if view != 'vertical_compact' and near is not None and not at_target(node, joints):
            raise pd.Failure('가까운 촬영 후 먼저 수직 스캔으로 복귀하세요.')
        if not at_target(node, joints):
            start = home if view in NEAR_VIEWS else near
            if not at_target(node, start):
                raise pd.Failure('가까운 스캔은 수직 스캔 자세에서 시작하세요.')
            _move_empty(node, start, joints, f'{view} 빈 그리퍼 이동')
        return detect_at_rest(node, view, joints)
    if not at_target(node, joints):
        check_camera(node)
        node.require_empty()
        with scan_clearance(node):
            node.move_to(joints, f'{view} 이동', scaling=min(node.speed, .10))
    return detect_at_rest(node, view, joints)


def check_leg(trajectory, start, target):
    """Reject detours away from the sampled vertical-to-side joint segment."""
    indices = [trajectory.joint_names.index(j) for j in pd.ARM_JOINTS]
    rows = np.asarray([[p.positions[i] for i in indices] for p in trajectory.points])
    delta = np.subtract(target, start)
    if not len(rows) or not np.isfinite(rows).all() or np.linalg.norm(delta) < .1:
        raise pd.Failure('다각도 촬영 경로 오류')
    fraction = np.clip((rows-start)@delta/(delta@delta), 0., 1.)
    if (np.max(np.abs(rows[0]-start)) > .01 or np.max(np.abs(rows[-1]-target)) > .005
            or np.max(np.abs(rows-start-fraction[:, None]*delta)) > np.radians(5.)):
        raise pd.Failure('다각도 촬영 경로가 기준 구간을 벗어났습니다.')


# Additional model clearance around tall pallet stacks during camera travel.
# This supplements the real collision objects, which always stay in the scene.
SCAN_PADDING = .025


@contextmanager
def scan_clearance(node):
    guards = []
    for part in getattr(getattr(node, 'pallet', None), 'placed', ()):
        site = part.placement
        top = site.base + part.height
        if not series_packing.needs_scan_guard(site.layer, top):
            continue
        x0, y0, x1, y1 = site.box
        pad = SCAN_PADDING
        padded = deepcopy(site)
        padded.box = (x0-pad, y0-pad, x1+pad, y1+pad)
        padded.base = node.pallet.top
        guards.append(node.scene_object('scan_guard_' + part.name.replace('#', '_'),
                                        'box', padded, top + pad - padded.base))
    if not guards:
        yield
        return
    node.apply_objects(guards)
    try:
        scene = node.supply_scene()
        if not {g.id for g in guards}.issubset(o.id for o in scene.world.collision_objects):
            raise pd.Failure('고층 촬영 여유 공간 등록 실패 · 이동 보류')
        node.status(f'고층 촬영 · {len(guards)}개 상·측면 {SCAN_PADDING*1000:.0f} mm 추가 충돌 검사')
        yield
    finally:
        node.apply_objects([CollisionObject(id=g.id, operation=CollisionObject.REMOVE) for g in guards])


def _move_empty(node, start, target, name):
    node.check_drivers()
    node.check_layout()
    node.supply_scene()
    check_camera(node)
    node.require_empty()
    if not at_target(node, start):
        raise pd.Failure('다각도 이동 시작 자세가 바뀌었습니다.')
    node.scan_leg = (start, target)
    try:
        with scan_clearance(node):
            node.move_to(target, name, scaling=min(node.speed, .08))
    finally:
        node.scan_leg = None
    node.pause(.3)
    node.require_empty()
    if not at_target(node, target):
        raise pd.Failure('다각도 촬영 자세에 도달하지 못했습니다.')


def _reset(node, client):
    result = node.wait(client.call_async(pd.Trigger.Request()), 3., 'reset multi-view')
    if not result.success:
        raise pd.Failure(result.message)


def reset_views(node):
    client = node.create_client(pd.Trigger, '/pbl/perception/multiview/reset')
    try:
        if not client.wait_for_service(timeout_sec=2.):
            raise pd.Failure('다각도 서비스 없음 · 손목 3D 인식기를 확인하세요.')
        _reset(node, client)
    finally:
        node.destroy_client(client)


def _same_verified_object(obj, result, entries):
    """Deduplicate only matching, accepted survey and final detections."""
    if not obj.accepted or obj.code not in pd.CATALOG or len(entries) != len(result):
        return False
    p = obj.pose.position
    nearby = [(o, entry) for o, entry in zip(result, entries)
              if np.hypot(p.x-o.pose.position.x, p.y-o.pose.position.y) <= .020]
    if len(nearby) != 1:
        return False
    other, entry = nearby[0]
    proof = entry.get('consensus') or {}
    if not other.accepted or other.code != obj.code or proof.get('anchor') not in (480, 585):
        return False
    if proof['anchor'] == 480 and ('overhead480' not in proof.get('votes', ())
            or not {'tilt30', 'tilt45'}.intersection([*proof['votes'], *proof.get('surface_views', ())])):
        return False
    q = other.pose.position
    yaw = [2*np.arctan2(o.pose.orientation.z, o.pose.orientation.w) for o in (obj, other)]
    return (obj.shape == other.shape == pd.CATALOG[obj.code].shape
            and np.hypot(p.x-q.x, p.y-q.y) <= .006 and abs(p.z-q.z) <= .006
            and abs(wrap(yaw[0]-yaw[1], yaw_symmetry(obj.code))) <= np.radians(5.))


def _contained_wide_fragment(obj, fused):
    """A wide-only fragment has no raw points here. Bound both possible XY axes."""
    from pbl_perception.cad import inside_part
    if (obj.accepted or obj.code or getattr(obj, 'reason', '') not in FRAGMENT_REASONS
            or obj.shape == RESIDUAL_BOX):
        return False
    p = obj.pose.position
    half = max(obj.length, obj.width)/2
    if not (half > 0 and obj.height > 0 and np.isfinite([half, obj.height, p.x, p.y, p.z]).all()):
        return False
    xy = np.array([[p.x+dx, p.y+dy] for dx in (-half, half) for dy in (-half, half)])
    top = 1000*max(obj.height, p.z-pd.TABLE_Z)
    corners = np.column_stack((1000*xy, np.full(4, top)))
    parts = [o for o in fused if o.accepted and o.code in pd.CATALOG and o.shape == pd.CATALOG[o.code].shape]
    return any(inside_part(part, corners, pd.TABLE_Z).all() for part in from_messages(parts))


def context_obstacles(wide, fused, entries=()):
    """Keep wide-only detections and peripheral geometry as non-pickable obstacles."""
    context = []
    for obj in wide:
        if _contained_wide_fragment(obj, fused):
            continue
        if _same_verified_object(obj, fused, entries):
            continue
        obstacle = deepcopy(obj)
        obstacle.accepted = False
        obstacle.reason = 'wide scan obstacle'
        context.append(obstacle)
    return context


def reconstruct(node):
    """One explicit request. No automatic recovery moves on any fault."""
    if (not node.MANUAL_FEED or not node.moving_cycle or not node.enabled
            or node.cell_layout != 'vertical_x340' or not node.check_cables):
        raise pd.Failure('다각도 촬영 설정을 확인하세요.')
    node.require_scan()
    node.multiview_context = []
    home = target_joints('vertical_compact')
    sides = [(stage, view, target_joints(view)) for stage, view in
             (('left', 'wrist_left35'), ('right', 'wrist_right35'))]
    extra = {stage: target_joints(preset.pose) for stage, preset in EXTRA.items()}
    if not np.allclose(home, node.scan_joints, atol=.001, rtol=0.):
        raise pd.Failure('수직 기준 자세 불일치')
    for target in (home, *(q for _, _, q in sides), *extra.values()):
        if node.posture_issues(np.asarray(target)):
            raise pd.Failure('다각도 촬영 자세가 관절 또는 케이블 범위를 벗어났습니다.')
    clients = {}
    history = []
    stages = []
    try:
        # Wait for the matching perception version, including close verification,
        # before the first move. The single-view and fixed camera modes stay separate.
        for key in ('reset', 'start', 'left', 'right', *EXTRA, 'finish', 'close', 'save'):
            suffix = {'close': 'verify_top', 'start': 'multiview/start_585'}.get(key, 'multiview/'+key)
            service_type = VerifyTop if key == 'close' else pd.Trigger
            client = clients[key] = node.create_client(service_type, '/pbl/perception/'+suffix)
            if not client.wait_for_service(timeout_sec=3.):
                if key in ('start', 'save', *EXTRA):
                    raise pd.Failure('다각도 인식 노드 버전 불일치 · 이동 없음 · real.launch.py와 패널 모두 재시작 필요')
                raise pd.Failure(f'{suffix} 서비스 없음 · cloud_mode:=wrist로 새 실물 런치를 확인하세요.')
        _reset(node, clients['reset'])
        node.check_drivers()
        node.check_layout()
        node.supply_scene()
        check_camera(node)

        def capture(stage, view, joints):
            objects, tilt = detect_at_rest(node, view, joints, close_client=clients[stage])
            history.append(Time.from_msg(node.detected_frame.header.stamp).nanoseconds)
            stages.append(stage)
            if (node.capture_history != (stage, history) or node.capture_stages != stages
                    or '3D cad_wrist' not in node.detection_report.splitlines()):
                raise pd.Failure('다른 촬영 결과가 섞였습니다. 다각도 작업을 중단합니다.')
            return objects

        # The first full-width capture also supplies the obstacle survey.
        wide = capture('start', 'vertical_compact', home)
        if wide:
            node.sync_supply(wide)
        for stage, view, joints in sides:
            _move_empty(node, home, joints, f'{view} 빈 그리퍼 이동')
            capture(stage, view, joints)
            _move_empty(node, joints, home, '585 mm 수직 복귀')

        def visit(stage, start):
            preset = EXTRA[stage]
            _move_empty(node, start, extra[stage], f'{preset.label} 빈 그리퍼 이동')
            capture(stage, preset.pose, extra[stage])

        visit('tilt30', home)
        plan = node.capture_followups
        if not isinstance(plan, list) or tuple(plan) not in FOLLOWUPS:
            raise pd.Failure('추가 촬영 요청 오류 · 다각도 작업 중단')
        names = ' / '.join(EXTRA[key].label for key in plan) or '없음'
        node.status('정면 30° 예비 판정 · 추가 촬영 '+names)
        if 'tilt45' in plan:
            visit('tilt45', extra['tilt30'])
            _move_empty(node, extra['tilt45'], extra['tilt30'], '정면 30° 경유')
        _move_empty(node, extra['tilt30'], home, '585 mm 수직 복귀')
        if 'overhead480' in plan:
            visit('overhead480', home)
            _move_empty(node, extra['overhead480'], home, '585 mm 수직 복귀')
        result = capture('finish', 'vertical_compact', home)
        if getattr(node, 'registration_error', ''):
            return result
        node.multiview_context = context_obstacles(wide, result, getattr(node, 'close_entries', None) or ())
        node.sync_supply([*result, *node.multiview_context])
        node.require_scan()
        return result
    finally:
        for client in clients.values():
            node.destroy_client(client)
