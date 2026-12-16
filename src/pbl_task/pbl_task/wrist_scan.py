"""Single and multi-view wrist scans with an empty gripper."""
from copy import deepcopy
from pathlib import Path
import time
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
from pbl_perception.wrist_views import DETAIL, DETAIL_MAX, DETAIL_MIN, POSITION_TOLERANCE, SIDE_POSITIONS

from . import pick_demo as pd
from .real_pick import WRIST_CAMERA

NEAR_VIEWS = {'scan_near': (.655, 0., .480), 'scan_detail': DETAIL}
VIEWS = {'vertical_compact': 0, **dict.fromkeys(NEAR_VIEWS, 0), 'scan_30': 30, 'scan_45': 45}
SIDE_VIEWS = dict.fromkeys(SIDE_POSITIONS, 35)
POSITIONS = NEAR_VIEWS | SIDE_POSITIONS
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
        deadline = time.monotonic() + 3.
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
    tilt = np.degrees(np.arccos(np.clip(-pd.rotation_matrix(pose.rotation)[2, 2], -1., 1.)))
    if not np.isfinite(tilt) or (view and abs(tilt - (VIEWS | SIDE_VIEWS)[view]) > 3.):
        raise pd.Failure(f'{view}: unexpected wrist camera tilt {tilt:.1f} deg, check TF')
    if view in POSITIONS:
        t = pose.translation
        if not np.linalg.norm(np.array([t.x, t.y, t.z]) - POSITIONS[view]) <= POSITION_TOLERANCE:
            raise pd.Failure(f'{view} 촬영 위치 오차 5 mm 초과 · 손목 TF 확인 필요')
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


def context_obstacles(wide, fused):
    """Keep wide-only detections and peripheral geometry as non-pickable obstacles."""
    context = []
    for obj in wide:
        p = obj.pose.position
        xy = np.asarray(pd.outline(obj))
        if (np.all(xy >= DETAIL_MIN) and np.all(xy <= DETAIL_MAX)
                and any(np.hypot(p.x-other.pose.position.x, p.y-other.pose.position.y) <= .010
                        for other in fused)):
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
    detail = target_joints('scan_detail')
    sides = [(stage, view, target_joints(view)) for stage, view in
             (('left', 'wrist_left35_425'), ('right', 'wrist_right35_425'))]
    if not np.allclose(home, node.scan_joints, atol=.001, rtol=0.):
        raise pd.Failure('수직 기준 자세 불일치')
    for target in (home, detail, *(q for _, _, q in sides)):
        if node.posture_issues(np.asarray(target)):
            raise pd.Failure('다각도 촬영 자세가 관절 또는 케이블 범위를 벗어났습니다.')
    clients = {}
    history = []
    try:
        # Wait for the matching perception version, including close verification,
        # before the first move. The single-view and fixed camera modes stay separate.
        for key in ('reset', 'start', 'left', 'right', 'finish', 'close', 'save'):
            suffix = {'close': 'detect_close', 'start': 'multiview/start_425'}.get(key, 'multiview/'+key)
            client = clients[key] = node.create_client(pd.Trigger, '/pbl/perception/'+suffix)
            if not client.wait_for_service(timeout_sec=3.):
                if key in ('start', 'save'):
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
            if node.capture_history != (stage, history) or '3D cad_wrist' not in node.detection_report.splitlines():
                raise pd.Failure('다른 촬영 결과가 섞였습니다. 다각도 작업을 중단합니다.')
            return objects

        # Survey the whole supply before descending. Only the four detail
        # captures enter registration. The wide view never supplies a grasp.
        wide, _ = detect_at_rest(node, 'vertical_compact', home)
        if '3D cad_wrist' not in node.detection_report.splitlines():
            raise pd.Failure('다각도 촬영은 손목 3D 인식기가 필요합니다.')
        if wide:
            node.sync_supply(wide)
        _move_empty(node, home, detail, '425 mm 수직 이동')
        initial = capture('start', 'scan_detail', detail)
        # Keep both surveys during side moves, even if one view missed a part.
        node.sync_supply([*initial, *wide])
        for stage, view, joints in sides:
            _move_empty(node, detail, joints, f'{view} 빈 그리퍼 이동')
            capture(stage, view, joints)
            _move_empty(node, joints, detail, '425 mm 수직 복귀')
        result = capture('finish', 'scan_detail', detail)
        if getattr(node, 'registration_error', ''):
            return result
        node.multiview_context = context_obstacles(wide, result)
        node.sync_supply([*result, *node.multiview_context])
        _move_empty(node, detail, home, '585 mm 수직 스캔 복귀')
        node.require_scan()
        return result
    finally:
        for client in clients.values():
            node.destroy_client(client)
