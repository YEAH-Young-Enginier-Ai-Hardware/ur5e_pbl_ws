"""Operator-gated real feed, with a fresh scan after each supply change."""
import argparse
from copy import copy, deepcopy
import math
import os
import select
import sys
import termios
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rclpy
from rclpy.time import Time
from tf2_ros import TransformException

from pbl_perception import side_box
from pbl_perception.catalog import CATALOG, RESIDUAL_BOX
from pbl_perception.fragments import FRAGMENT_REASONS

from . import ba_tip, buffer_transfer, gripper, pick_demo as pd, real_vertical, series_packing, vertical_packing, wrist_scan
from .labels import rotation_matrix
from .pick_demo import Failure
from .front_yolo import LABELS
from .real_vertical import ARM, SPEEDS, RealVertical

# Same families as the forward simulation's feed.py. The deck coordinates
# themselves are resolved by vertical_packing for the actual x340 layout.
BASES = ('C4', 'C3', 'B4', 'H1', 'B1')
INSPECTION_MODES = ('yolo', 'photo')
BATCH_COUNT = 4          # parts per multi-view batch (panel button)
LABEL_TARGETS = series_packing.LABEL_TARGETS
SERIES_COUNT = series_packing.SERIES_COUNT
IDENTITY_MATCH = .020    # m, vertical rescan to multi-view identity


def series_batch(placed):
    """Round and remaining supply, including saved parts in both buffers."""
    rounds, partial = divmod(placed, BATCH_COUNT)
    return rounds + 1, max(0, min(BATCH_COUNT - partial, SERIES_COUNT - placed))


def task_args(options):
    joint, linear, inspection = SPEEDS[options.speed]
    # ROS parses unquoted '?' as YAML. Pass the literal unknown label.
    params = dict(mode='load', cell_layout='vertical_x340', table_z=-.015, count=1,
                  max_layers=series_packing.UNLIMITED if getattr(options, 'panel', False) else 2,
                  execute=options.execute, inspection_pose='front90', inspect_views=1,
                  label="'?'", detector=options.detector, show_before_load=not options.detector, view_hold=.8,
                  front_yolo=not options.detector and getattr(options, 'inspection', 'yolo') == 'yolo',
                  velocity_scaling=joint, cartesian_scaling=linear, carry_scaling=linear,
                  inspection_scaling=inspection, wrist_speed=.4, full_open=True, refine=True,
                  refine_match=.02, read_labels=False, wrist_labels=False, startup_timeout=30.,
                  arm_action=f'/{ARM}/follow_joint_trajectory')
    folder = getattr(options, 'virtual_dir', None)
    if folder:
        # Records, inspection photos, the task lock and the cycle marker of the virtual cell.
        params['pallet_state'] = str(Path(folder)/'pallet_state.json')
    args = ['--ros-args']
    for key, value in params.items():
        if isinstance(value, bool):
            value = str(value).lower()
        args.extend(['-p', f'{key}:={value}'])
    return args


def buffer_radius(tcp_z):
    """Outer reach of the elbow-up vertical approach, in world metres.

    UR5e + AG95 workspace export (robot.json, DH + post transform).
    Reserve 5 mm at full extension. MoveIt still checks the actual motion.
    """
    shoulder_z, shoulder_offset, wrist_offset = .1625, .1333, .0997
    wrist_to_tcp = .0996 + .1911
    arm = .425 + .3922 - .005
    dz = tcp_z + wrist_to_tcp - shoulder_z
    if abs(dz) >= arm:
        return 0.
    return math.hypot(math.sqrt(arm*arm - dz*dz) + wrist_offset, shoulder_offset)


def request_cycle(node, number):
    """Accept input only at rest. Discard commands typed during the previous move."""
    fd = sys.stdin.fileno()
    if not os.isatty(fd) or not termios.tcgetattr(fd)[3] & termios.ICANON:
        raise Failure('manual feed requires an interactive terminal')
    termios.tcflush(fd, termios.TCIFLUSH)
    print(f'\n[{number}] 작업 대기. 보충 전 현장 안전 정지 절차를 따르세요.\n'
          '팔레트 기록 일치, 전원 퇴장, 접근 차단 및 정지 감독 확인 후 GO 입력. 종료는 Q',
          flush=True)
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=.1)
        if not select.select([fd], [], [], 0)[0]:
            continue
        line = os.read(fd, 4096)
        if not line or line.strip().upper() == b'Q':
            return False
        if line.upper() == b'GO\n':
            return True
        print('GO 또는 Q를 입력하세요.', flush=True)
    return False


def reason_text(reason):
    try:
        from pbl_perception.cad_viewer import translate_reason
    except ImportError:   # no display libraries
        return reason
    return translate_reason(reason)


def sticker_label(top, held):
    """Do not infer N from missing, partial or conflicting single-view evidence."""
    seen = {label for label in (top, held) if label in ('H', 'F')}
    return next(iter(seen)) if len(seen) == 1 else '?'


class RealFeed(RealVertical):
    MANUAL_FEED = True
    moving_cycle = False
    series_active = False
    buffer_source = None
    buffer_target = None
    buffer_counts = None
    _regrip_inspection = None

    def __init__(self):
        super().__init__()
        if self.SERIES_PANEL and self.pallet.max_layers == series_packing.UNLIMITED:
            self.pallet.carry_support = series_packing.MIN_CARRY
        enabled = self.declare_parameter('front_yolo', not self.detector).value
        self.front_yolo = None
        if enabled:
            from .front_yolo import FrontYolo

            try:
                self.front_yolo = FrontYolo(self)
            except Exception as error:
                raise Failure(f'정면 YOLO 초기화 실패: {error}. 검사 없이 실행하려면 --inspection photo를 선택하세요.') from error

    def run_action(self, client, goal, timeout, what):
        if not self.moving_cycle:
            raise RuntimeError(f'feed waiting: motion disabled ({what})')
        return super().run_action(client, goal, timeout, what)

    def relax(self, objects):
        """Accept the scan's identity of soft-rejected parts. Log only the reason.

        A box lying on a side face becomes a part of its posed size: the top
        it now shows and its posed height, closing across the shorter side.
        """
        for obj in objects:
            if real_vertical.relaxable(obj):
                obj.accepted = True
                obj.grasp_width = CATALOG[obj.code].grip
                self.get_logger().warning(f'{obj.code} rejected ({obj.reason}); identity accepted as a grasp candidate')
                self.status(f'{obj.code} · 제외 사유 {reason_text(obj.reason)} · 판정 유지, 파지 후보로 진행')
            elif real_vertical.lying_box(obj):
                real_vertical.pose_lying_box(obj)
                part = side_box.posed(obj.code, obj.shape)
                self.get_logger().warning(f'{obj.code} on a side face ({obj.reason}); grasping its posed '
                                          f'{part.length*1000:.0f} x {part.width*1000:.0f} x {part.height*1000:.0f} mm')
                self.status(f'{obj.code} 누움 · 제외 사유 {reason_text(obj.reason)} · 누운 자세 그대로 파지 후보 '
                            f'(윗면 {part.length*1000:.0f} × {part.width*1000:.0f} mm, 높이 {part.height*1000:.0f} mm)')

    # Translate the held part toward the optical centre without changing its face.
    CLOSER = .05
    FRONT_OPTICAL = 'front_camera_color_optical_frame'
    TOP_RETRY_HEIGHT = .260
    TOP_MAX_DESCENT = .040

    def wrist_retry_offset(self, obj, tcp):
        """Follow the downward optical axis from the verified close pose."""
        camera = self.tf.lookup_transform(pd.WORLD, real_vertical.WRIST_CAMERA, Time()).transform
        axis = rotation_matrix(camera.rotation)[:, 2]
        height = camera.translation.z - obj.pose.position.z
        if not np.isfinite(axis).all() or axis[2] > -math.cos(math.radians(5)):
            raise Failure('손목 카메라가 수직 촬영 범위를 벗어남')
        if not self.TOP_RETRY_HEIGHT < height <= .340:
            raise Failure(f'윗면 촬영 높이 {height*1000:.1f} mm · 추가 접근 불가')
        travel = min(self.TOP_MAX_DESCENT, (height - self.TOP_RETRY_HEIGHT) / -axis[2])
        offset = axis * travel
        if tcp[2] + offset[2] - ba_tip.TIP_SWEEP < pd.TABLE_Z + ba_tip.FLOOR_CLEARANCE:
            raise Failure('손목 재검사 손가락 바닥 여유 부족')
        return offset, f'윗면 높이 {height*1000:.1f} → {(height + offset[2])*1000:.1f} mm'

    def closer_read(self, grasp):
        """Retry an unknown front label once at the same orientation, then return."""
        return self.retry_inspection(grasp.obj, held_grasp=grasp)

    def check_view_state(self, expected, held, name):
        if held is None:
            self.check_feedback()
            if self.opening < .090:
                raise Failure(f'{name} · 그리퍼 열림 확인 실패')
        else:
            self.check_held_gap(held.obj)
        attached = set() if held is None else {real_vertical.HELD}
        if self.attached() != attached or not np.allclose(self.arm(), expected, atol=.005, rtol=0.):
            raise Failure(f'{name} · 파지 물체 또는 관절 위치 불일치')

    def retry_inspection(self, obj, *, held_grasp=None):
        """Plan both legs first. Only the front camera reads a held part."""
        top = held_grasp is None
        code = obj.code
        name = '손목 윗면 근접' if top else '정면 근접'

        def skip(reason):
            message = f'{code} {name} 생략 · {reason}'
            self.get_logger().warning(message)
            self.status(message)
            return '?'

        def check_state(expected):
            self.check_view_state(expected, held_grasp, name)

        start = list(self.arm())
        check_state(start)
        try:
            here = self.tf.lookup_transform(pd.WORLD, pd.TCP, Time()).transform
            tcp = np.array([here.translation.x, here.translation.y, here.translation.z])
            if not np.isfinite(tcp).all():
                return skip('TCP 위치 확인 실패')
            if top:
                offset, detail = self.wrist_retry_offset(obj, tcp)
            else:
                camera = self.tf.lookup_transform(pd.WORLD, self.FRONT_OPTICAL, Time()).transform
                centre = np.array([camera.translation.x, camera.translation.y, camera.translation.z])
                towards = centre - np.asarray(self.inspection_centre, float)
                distance = np.linalg.norm(towards)
                if not np.isfinite(distance) or distance <= self.CLOSER:
                    return skip('고정 카메라 위치 확인 실패')
                offset = towards * (self.CLOSER / distance)
                detail = f'고정 카메라 쪽 {self.CLOSER*1000:.0f} mm'
        except TransformException as error:
            return skip(f'TF 확인 실패 · {error}')
        except Failure as error:
            return skip(error)

        def pose_at(point):
            pose = pd.Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in point)
            pose.orientation = here.rotation
            return pose

        speed = min(self.carry_speed, self.slow, self.inspection_scaling)
        accel = min(speed, .05)
        try:
            forward = self.plan_straight(pose_at(tcp + offset), True, f'{name} 이동', speed,
                                         max_duration=10., start=start, acceleration_scaling=accel)
            end = forward.joint_trajectory
            self.check_arm_path(end, f'{name} 이동', start)
            near = [end.points[-1].positions[end.joint_names.index(j)] for j in pd.ARM_JOINTS]
            back = self.plan_straight(pose_at(tcp), True, f'{name} 복귀', speed, max_duration=10.,
                                      expect=start, start=near, acceleration_scaling=accel)
            home = back.joint_trajectory
            self.check_arm_path(home, f'{name} 복귀', near)
            goal = [home.points[-1].positions[home.joint_names.index(j)] for j in pd.ARM_JOINTS]
            if not np.allclose(goal, start, atol=.005, rtol=0.):
                return skip('복귀 경로 종점 불일치')
        except Failure as error:
            return skip(error)
        check_state(start)
        message = f'{code} {name} · 미확인 (?) · 같은 면 유지 · {detail}'
        self.get_logger().info(message)
        self.status(message)
        stream = self.front_yolo.cameras['wrist' if top else 'front']
        self.execute_straight(forward, f'{name} 이동')
        self.pause(.3)
        check_state(near)

        def read(since):
            stream.start(since)
            try:
                self.pause(self.view_hold)
                check_state(near)
                try:
                    if top:
                        label = self.front_yolo.decide_top(obj)
                        return label, '윗면 재검사 · ' + self.front_yolo.report
                    label = self.front_yolo.decide(held_grasp)
                    return label, self.front_yolo.report.replace('정면 YOLO', f'{name} YOLO', 1)
                except (ValueError, RuntimeError) as error:
                    self.get_logger().warning(f'{name} YOLO 판정 실패: {error}')
                    return '?', None
            finally:
                stream.stop()

        label, report = self.capture_with_retry(read, held=held_grasp)
        if report:
            self.status(report)
        elif not top:
            self.front_yolo.valid_inspection = False
        check_state(near)
        self.execute_straight(back, f'{name} 복귀')
        self.pause(.3)
        check_state(start)
        self.get_logger().info(f'{code} {name} 재검사 {label} · 원위치 복귀 완료')
        return label

    def turned_grasp(self, grasp, objects, turn=math.pi/2):
        """The part gripped turned by 90 or 180 deg from grasp, or (None, reason).

        90 deg: the other pair of sides (jaw width = the other top side).
        180 deg: the same sides with the gripper half a turn round, exactly.
        """
        obj = grasp.obj
        part = side_box.part_of(obj)
        if part.shape == 'hex' or getattr(obj, 'shape', '') == side_box.HEX_SIDE:
            return None, '육각기둥은 정해진 한 방향으로만 잡을 수 있음'
        if getattr(obj, 'label', '') in (side_box.TURNED, side_box.TURNED180):
            return None, '이미 돌려 잡음'
        turned = deepcopy(obj)
        if abs(turn - math.pi) < 1e-6:
            yaw = grasp.yaw + math.pi
            turned.label = side_box.TURNED180
        else:
            yaw = real_vertical.yaw_of(obj) + turn
            turned.length, turned.width = obj.width, obj.length
            turned.label = side_box.TURNED
        turned.pose.orientation.z, turned.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        turned.grasp_width = side_box.part_of(turned).grip
        turned.yaw_symmetry = math.pi
        others = list(objects)
        others[self.source_index] = turned
        result, reason = self.plan_grasp(turned, others)
        return (result, '') if result else (None, reason)

    def grasp_geometry(self, obj):
        width, yaw, period = super().grasp_geometry(obj)
        previous = getattr(self, '_previous_closing', None)
        if previous is not None and side_box.part_of(obj).shape == 'cylinder':
            # A cylinder has no preferred yaw. Try both signs of the perpendicular axis.
            return width, previous + math.pi/2, math.pi
        return width, yaw, period

    def finger_directions(self, obj, objects, *, minimum_tcp_z=-math.inf):
        angles, count, opening, tcp = super().finger_directions(
            obj, objects, minimum_tcp_z=minimum_tcp_z)
        old = getattr(self, '_previous_closing', None)
        if old is not None:
            # A half turn covers the same faces. Keep only other valid axes.
            angles = [a for a in angles if abs(math.remainder(a-old, math.pi)) >= math.pi/4]
        return angles, count, opening, tcp

    def report_scene(self, tilt=None):
        """Panel hook for a new survey before the regrip close view."""

    def rescan_regrip(self, grasp, fresh):
        """Reacquire the returned part once, independently of batch identities."""
        self.status(f'{grasp.obj.code}({grasp.obj.shape}) → {fresh.code}({fresh.shape}) 재판정 · '
                    '빈 그리퍼로 공급 영역 수직 재촬영')
        self.report_placement(grasp, None)
        self._preview_grasp, self._preview_skips = None, {}
        # The returned part may occupy more space than its original model.
        self.apply_objects([real_vertical.supply_object(self.source_index, fresh)])
        self.go_to_scan()
        self.pause(.3)
        self.require_scan()
        scan = self.capture_at_rest()
        self.require_scan()
        if '3D cad_wrist' not in self.detection_report.splitlines():
            raise Failure('재파지 공급 재촬영 · 손목 3D 인식 결과 없음')
        self.relax(scan)
        self.report_scene()

        p = fresh.pose.position

        def same_site(obj):
            q = obj.pose.position
            return math.hypot(p.x-q.x, p.y-q.y) <= IDENTITY_MATCH

        matches = [(i, obj) for i, obj in enumerate(scan)
                   if not real_vertical.residual(obj) and same_site(obj)]
        if len(matches) != 1:
            raise Failure(f'재파지 공급 재촬영 · 반환 위치 20 mm 이내 후보 {len(matches)}개 · 대상 식별 불가')
        self.source_index, observed = matches[0]
        q = observed.pose.position
        x0, x1, y0, y1 = pd.CELL_LAYOUTS[self.cell_layout]['staging']
        if not (x0 <= q.x <= x1 and y0 <= q.y <= y1):
            raise Failure('재파지 공급 재촬영 · 반환 물체 중심이 공급 영역 밖에 있음')
        if (not observed.accepted or observed.code not in CATALOG
                or not abs(q.z-p.z) <= real_vertical.DUPLICATE_TOP):
            raise Failure('재파지 공급 재촬영 · 반환 물체 인식 또는 윗면 높이 불일치')
        self.sync_supply(scan)

        # A vertical scan can still prefer the old code. Require the new close
        # view to independently confirm the changed identity at this site.
        reference = SimpleNamespace(obj=observed, yaw=real_vertical.yaw_of(observed))
        seen = super().observe_close(reference)
        idx = next(i for i, entry in enumerate(self.close_entries) if entry.get('close'))
        target = seen[idx]
        if (not same_site(target) or not abs(target.pose.position.z-p.z) <= real_vertical.DUPLICATE_TOP
                or (target.code, target.shape) != (fresh.code, fresh.shape)):
            raise Failure(f'재파지 근접 재확인 불일치 · {fresh.code}({fresh.shape}) → '
                          f'{target.code}({target.shape}) · 공급 위치에 반환됨')
        nearby = list(scan)
        nearby[self.source_index] = target
        nearby.extend(other for i, other in enumerate(seen) if i != idx)
        self.sync_supply(nearby)
        self.check_front90(target.code, target.shape)
        self.status(f'{target.code} 재판정 확인 · 새 형상으로 파지·하강·운반 경로 재검증')
        return target, nearby

    def resolve_unknown(self, grasp, label, objects):
        """One return to the source and one new grip after all valid views miss."""
        missed = getattr(self, 'front_views_exhausted', False)
        self.front_views_exhausted = False
        if (label != '?' or not missed or getattr(self, 'label_view', None) != 'front'
                or not self.front_yolo or not self.refine or self.inspection_pose != 'front90'):
            return grasp, label
        obj = grasp.obj
        part = side_box.part_of(obj)
        if (obj.shape == side_box.HEX_SIDE or
                (part.shape == 'box' and max(obj.length, part.length) + 2*pd.MIN_MARGIN > ba_tip.MAX_OPENING)):
            self.status(f'{obj.code} · 다른 파지축의 접촉면 또는 개방 여유 부족 · 재파지 생략')
            return grasp, label
        if '3D cad_wrist' not in self.detection_report.splitlines():
            return grasp, label

        # inspect_held has returned from front90. Release before moving the
        # empty camera to re-localise the part. No packing record is written.
        self.status(f'{obj.code} 전 방향 미확인 · 그리퍼 가림 가능성 · 공급 위치 복귀 후 다른 방향으로 재파지')
        self.deliver(grasp)
        self.require_empty()
        seen = super().observe_close(grasp)
        idx = next(i for i, entry in enumerate(self.close_entries) if entry.get('close'))
        fresh = seen[idx]
        changed = (self.close_entries[idx]['close'].get('reclassified')
                   or (fresh.code, fresh.shape) != (obj.code, obj.shape))
        if changed:
            target, nearby = self.rescan_regrip(grasp, fresh)
            part = side_box.part_of(target)
        else:
            target = deepcopy(obj)
            target.pose = deepcopy(fresh.pose)
            nearby = list(objects)
            nearby[self.source_index] = target
            nearby.extend(other for i, other in enumerate(seen) if i != idx)
            self.apply_objects([real_vertical.supply_object(self.source_index, target)])
        self._previous_closing = grasp.yaw
        try:
            # The new model's normal closing axis may already expose a new face.
            if part.shape == 'box' and not changed and not math.isclose(part.length, part.width):
                other, reason = self.turned_grasp(SimpleNamespace(obj=target), nearby)
            else:
                other, reason = self.plan_grasp(target, nearby)
                if not other and part.shape == 'box' and target.shape != side_box.HEX_SIDE:
                    other, reason = self.turned_grasp(SimpleNamespace(obj=target), nearby)
        finally:
            self._previous_closing = None
        if not other:
            error = real_vertical.NoDescentBeforePick if changed else Failure
            raise error(f'{target.code} 다른 파지 방향 불가 · {reason} · 공급 위치에 반환됨')

        def prepare(candidate):
            if not self.has_destination(candidate, '?'):
                raise real_vertical.NoSlotBeforePick('재파지 전 적재 위치 없음 · 공급 위치에 반환됨')
            if not self.front_ready():
                raise Failure('재파지 전 정면 영상 확인 실패 · 공급 위치에 반환됨')
            self.inspection_plan(candidate)
            self.check_closed_grasp(candidate)
            self.preview_delivery(candidate)
            self.status(f'{target.code} 재파지 1회 · 닫힘 방향 {math.degrees(grasp.yaw):+.1f}° → '
                        f'{math.degrees(candidate.yaw):+.1f}°')

        self.inspection_file = None
        other = self.pick_with_fallback(other, prepare)
        self._regrip_inspection = other
        try:
            result = self.inspect_held(other)
        finally:
            self._regrip_inspection = None
            self.front_views_exhausted = False
        if not self.presentation_ok:
            self.deliver(other)
            raise Failure('재파지 후 정면 영상 확인 실패 · 공급 위치에 반환됨')
        return other, self.feed_label(other.obj, result)

    def heavy_quota_full(self):
        """Include buffered H when checking a new vote, never when opening the floor to N."""
        return (self.COMPETITION_POLICY and self.using_series_packing and not self.buffer_source
                and sum(e.get('label') == 'H' for e in self.saved) >= LABEL_TARGETS['H'])

    def top_decision(self):
        """Only a confirmed wrist vote can bypass fixed-camera inspection."""
        top = getattr(self, 'top_label', None)
        if top == 'H' and self.heavy_quota_full():
            return None
        return top if top in LABELS else None

    def front_needed(self):
        top = self.top_decision()
        if getattr(self, 'top_label', None) == 'H' and top is None:
            self.status('윗면 H 수량 초과 · 기존 H 기록 확인 필요 · 정면 재검사')
        if not getattr(self, 'front_yolo', None) or top is None:
            return True
        self.status(f'근접 윗면 YOLO {top} 확정 · 정면 90° 검사 생략')
        return False

    def feed_label(self, obj, held):
        if getattr(self, 'front_yolo', None):
            top = self.top_decision()
            if top is not None:
                self.label_view = 'top'
                return top
            self.label_view = 'front'
            if held == 'H' and self.heavy_quota_full():
                return '?'
            return held if held in LABELS else '?'
        return sticker_label(self.prelabel(obj), held) if self.detector else '?'

    def read_front(self, grasp):
        """Capture one fixed-camera view. No robot motion inside the retry."""
        take_photo = super().look_at_held

        def read(since):
            self.inspection_file = None
            self.presentation_ok = True
            if self.front_yolo is None:
                return take_photo(grasp), None
            front = self.front_yolo.cameras['front']
            front.start(since)
            try:
                photo = take_photo(grasp)
                if not self.presentation_ok:
                    return photo, None
                try:
                    label = self.front_yolo.decide(grasp)
                    return label, self.front_yolo.report
                except (ValueError, RuntimeError) as error:
                    self.get_logger().warning(f'정면 YOLO 판정 실패: {error}')
                    self.status(f'정면 YOLO · {grasp.obj.code} · 미확인 (?) · 판정 오류 {error}')
                    return '?', None
            finally:
                front.stop()

        label, report = self.capture_with_retry(read, held=grasp)
        if report is not None:
            self.status(report)
        return label, report is not None

    def plan_front_roll(self, home, start, angle, name):
        """Plan the outward and return legs about the TCP approach axis."""
        rotation = rotation_matrix(home.orientation)
        p = home.position
        poses = [home]
        # J6 rolls around local TCP X. Supply intermediate poses every
        # 5 degrees so the collision planner also samples pure rotation.
        for step in np.linspace(0., angle, 19)[1:]:
            c, s = math.cos(step), math.sin(step)
            roll = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
            poses.append(pd.pose_of(rotation @ roll, (p.x, p.y, p.z)))
        speed = min(self.carry_speed, self.slow, self.inspection_scaling, .05)

        def leg(label, waypoints, source, goal):
            path = self.plan_straight(waypoints[-1], True, label, speed, via=waypoints[1:-1],
                                      start=source, expect=goal, acceleration_scaling=speed)
            traj = path.joint_trajectory
            self.check_arm_path(traj, label, source)
            indices = [traj.joint_names.index(j) for j in pd.ARM_JOINTS]
            joints = np.array([source] + [[pt.positions[i] for i in indices] for pt in traj.points])
            if (not np.allclose(joints[:, :5], start[:5], atol=.005, rtol=0.) or
                    not np.allclose(joints[-1], goal, atol=.005, rtol=0.) or
                    np.any(np.abs(np.diff(joints[:, 5])) > math.radians(6))):
                raise Failure(f'{label} · 손목 회전 경로 또는 종점 불일치')
            return path, joints[-1].tolist()

        target = list(start)
        target[5] += angle
        if not self.within_cables(target):
            raise Failure(f'{name} · 손목 케이블 범위 초과')
        forward, end = leg(name, poses, start, target)
        back, _ = leg(f'{name} 복귀', poses[::-1], end, start)
        return forward, end, back

    def read_front_view(self, grasp):
        """Retry only a sticker associated with this part, at most once per face."""
        label, inspected = self.read_front(grasp)
        valid = inspected and self.front_yolo.valid_inspection
        if valid and label == '?' and self.front_yolo.associated_frames > 0:
            label = self.closer_read(grasp)
            valid = self.front_yolo.valid_inspection
        if label == 'H' and self.heavy_quota_full():
            names = ', '.join(e['name'] for e in self.saved if e.get('label') == 'H')
            self.status(f'정면 H 수량 초과 · 미확인 처리 · 기존 H 기록 확인 필요 ({names})')
            label = '?'
        return label, valid

    def inspect_front_sides(self, grasp):
        """Inspect +90, the opposite face, then -90 from the front90 reference."""
        from .vertical_preview import tcp_pose
        start = list(self.arm())
        stage = '재파지 회전 검사' if self._regrip_inspection is grasp else '회전 검사'
        name = f'{grasp.obj.code} {stage}'
        self.check_view_state(start, grasp, name)
        # The real J6 upper limit is about +136 degrees. Reach the same
        # opposite face via -180 if needed, without wrapping a joint command.
        opposite = start.copy()
        opposite[5] += math.pi
        direction = 1 if self.within_cables(opposite) else -1
        returns = []
        current = start

        def move(path, title, goal):
            nonlocal current
            self.check_view_state(current, grasp, title)
            self.execute_straight(path, title)
            self.pause(.3)
            self.check_view_state(goal, grasp, title)
            current = goal

        def recenter():
            while returns:
                path, goal = returns.pop()
                move(path, f'{name} 복귀', goal)

        for face in (90, 180, -90):
            # Plan every quarter turn and its return before leaving for
            # this view. The intermediate -90 on the way to -180 is not read.
            if face == 180 and direction < 0:
                recenter()
                targets = (-90, -180)
            else:
                targets = (face,)
            legs = []
            source = current
            for degrees in targets:
                title = f'{name} · 정면 대비 J6 {degrees:+d}°'
                pose = tcp_pose(self, np.asarray(source))
                angle = math.copysign(math.pi/2, degrees)
                forward, end, back = self.plan_front_roll(pose, source, angle, title)
                legs.append((forward, title, end, back))
                source = end
            for forward, title, end, back in legs:
                returns.append((back, current))
                move(forward, title, end)
            self.status(f'{name} · 정면 기준 {face:+d}° 촬영')
            label, valid = self.read_front_view(grasp)
            self.check_view_state(current, grasp, name)
            if label != '?' or not valid:
                recenter()
                return label
            if face != 90:
                recenter()
        # No additional release/regrip cycle after the second inspection.
        self.front_views_exhausted = self._regrip_inspection is not grasp
        return '?'

    def look_at_held(self, grasp):
        self.front_views_exhausted = False
        label, valid = self.read_front_view(grasp)
        if label != '?' or not valid:
            return label
        return self.inspect_front_sides(grasp)

    def observe_close(self, grasp):
        self.top_label = None
        # Complete 3D verification before subscribing for the sticker vote. A
        # failed burst leaves no parallel YOLO frames to leak into the retry.
        seen = super().observe_close(grasp)
        wrist = getattr(self, 'front_yolo', None) and self.front_yolo.cameras.get('wrist')
        if not wrist or not self.close_entries:
            return seen
        index = next(i for i, entry in enumerate(self.close_entries) if entry.get('close'))

        def read(since):
            wrist.start(since)
            try:
                self.pause(self.view_hold)
                return self.front_yolo.decide_top(seen[index]), self.front_yolo.report
            except (ValueError, RuntimeError) as error:
                self.get_logger().warning(f'근접 윗면 YOLO 판정 실패: {error}')
                return None, f'근접 윗면 YOLO · {grasp.obj.code} · 미확인 (?) · 판정 오류 {error}'
            finally:
                wrist.stop()

        self.top_label, report = self.capture_with_retry(read)
        self.status(report)
        if (self.top_label == '?' and self.front_yolo.valid_inspection
                and self.front_yolo.associated_frames > 0):
            self.top_label = self.retry_inspection(seen[index])
        return seen

    def require_scan(self):
        self.require_empty()
        if not self.at_scan():
            errors = np.asarray(self.arm()) - self.scan_joints
            raise Failure('feed requires scan pose, no automatic repositioning · '
                          f'관절 오차(rad) {np.round(errors, 5).tolist()}')

    def at_scan(self):
        return wrist_scan.at_target(self, self.scan_joints)

    def at_near_scan(self):
        return wrist_scan.current_near(self) is not None

    def scan_step(self, view):
        """One panel command. No grasp, placement or automatic return."""
        self.moving_cycle = True
        try:
            return wrist_scan.observe(self, view)
        finally:
            self.moving_cycle = False

    def nominal_grasps(self):
        """Capacity estimates only. Actual parts still require a fresh grasp plan."""
        for code, upright in CATALOG.items():
            poses = side_box.poses(code) if upright.shape == 'box' else (
                (side_box.HEX_SIDE,) if upright.shape == 'hex' else ())
            for shape in (upright.shape, *poses):
                obj = SimpleNamespace(code=code, shape=shape)
                part = side_box.part_of(obj)
                span = part.length if part.shape == 'hex' else part.grip
                if span + 2*pd.MIN_MARGIN > ba_tip.MAX_OPENING:
                    continue
                z = self.grasp_tcp_z(code, pd.TABLE_Z + part.height, part.grip, part=part)
                yield SimpleNamespace(obj=obj, open_angle=gripper.OPEN_ANGLE, tcp_z=z)

    def deck_available(self):
        return any(self.placement(self.item(g, '?')) is not None for g in self.nominal_grasps())

    def batch_available(self):
        """When the deck is full, a batch may still use buffers and a supported second layer."""
        return any(self.spot(g, 'N', '?') or self.wrist_only_slot(g) for g in self.nominal_grasps())

    def configure_series(self, board):
        if self.COMPETITION_POLICY:
            series_packing.start_series(board, len(self.saved))
        else:
            board.scan_pending = None

    def series_available(self, *, centered_60=False):
        # Compact floor sites can still accept H when N is restricted to upper layers.
        board = copy(self.pallet)
        board.centered_60 = centered_60
        self.configure_series(board)
        labels = ('?', 'N') if self.front_yolo else ('?',)
        if centered_60 and self.front_yolo and series_packing.fragile_ready(board):
            labels += ('F',)
        return any(series_packing.choose(board, self.item(g, label))
                   for g in self.nominal_grasps() for label in labels)

    def spot(self, grasp, area, label=None, prefer='low', upper=False, min_layer=1, skip=()):
        if self.using_series_packing and area in ('N', 'F') and not upper and min_layer == 1:
            # Keep the open jaws across the narrow dimension of the buffer.
            # This leaves the long row available for more independent repicks.
            x0, x1, y0, y1 = self.areas[area]
            axis = 'y' if x1-x0 > y1-y0 else 'x'
            item = self.item(grasp, 'N')
            # transfer_plan clears the current pallet even for a buffer drop.
            high = max(self.buffers.top + .003 + item.tcp_above_bottom + pd.APPROACH,
                       self.carry_height(grasp, 'pallet'))
            radius = buffer_radius(high)
            if math.hypot(max(x0, 0., -x1), max(y0, 0., -y1)) > radius:
                return None
            board = self.buffers
            if area == 'N' and self.areas[area] == pd.CELL_LAYOUTS['vertical_x340']['buffers']['N']:
                # Leave room for close-view corrections like B2#16 (5 mm and
                # 6.5 degrees at ~80 mm reach), including earlier neighbours.
                board = copy(board)
                board.REPICK_MARGIN += .015
            return vertical_packing.find(board, item, region=self.areas[area], skip=skip,
                                         prefer=prefer, preferred_closing=axis,
                                         accept=lambda p: math.hypot(p.x, p.y) <= radius)
        return super().spot(grasp, area, label, prefer, upper, min_layer, skip)

    @property
    def using_series_packing(self):
        return self.series_active and self.pallet.max_layers == series_packing.UNLIMITED

    def placement(self, item, skip=()):
        if self.using_series_packing:
            # Recheck the same label rules during close verification and delivery.
            counts = self.buffer_counts if self.buffer_source else None
            return series_packing.choose(self.pallet, item, skip, preferred=self.buffer_target,
                                         **(counts or {}))
        if self.pallet.max_layers == series_packing.UNLIMITED and not self.drop_region:
            # A panel may restore a tall stack before a single pick.
            # Keep the two-layer limit on non-series buttons.
            board = copy(self.pallet)
            board.max_layers = 2
            return vertical_packing.choose(
                board, item, skip, deck_first=not (self.use_buffers and item.label in ('N', 'F')))
        return super().placement(item, skip)

    def destination_option(self, grasp, label):
        if self.using_series_packing:
            return series_packing.route(self.pallet, self.item(grasp, label),
                                        lambda area: self.spot(grasp, area, label), LABEL_TARGETS['H'])
        return super().destination_option(grasp, label)

    def delivery_labels(self, grasp):
        if self.buffer_source:
            return (self.buffer_source['label'],)
        # Only preview packing routes. A final '?' goes back to the source,
        # checked by deliver() once the source is no longer a world obstacle.
        if self.front_yolo:
            top = self.top_decision()
            if top:
                return (top,)
            return ('N', 'F') if self.heavy_quota_full() else ('H', 'N', 'F')
        return ('H', 'F') if self.detector else ()

    def finish_buffers(self, progress):
        """Operator-requested buffer retries start with a fresh survey of the supply area."""
        if not self.enabled or self.moving_cycle or not self.series_active:
            raise Failure('버퍼 이송은 전체 적재 대기 중에만 가능합니다.')
        self.check_drivers()
        self.check_layout()
        self.pause(.3)
        self.require_scan()
        self.sync_supply(self.capture_at_rest())
        self.require_scan()
        self.configure_series(self.pallet)
        return buffer_transfer.drain(self, LABEL_TARGETS['H'], progress, final=True)

    def wrist_only_slot(self, grasp):
        """Space requiring a confirmed label before lifting, never an assumed N or F."""
        return bool(getattr(self, 'front_yolo', None) and (
            self.spot(grasp, 'F', 'F') or self.placement(self.item(grasp, 'N'))))

    def has_destination(self, grasp, label):
        if not self.use_buffers or not getattr(self, 'front_yolo', None):
            return super().has_destination(grasp, label)
        top = self.top_decision()
        ready = super().has_destination(grasp, top or '?')
        if not self.using_series_packing:
            return ready
        if top == 'F' and not ready and not series_packing.fragile_ready(self.pallet):
            self.status('F 팔레트 적재 대기 · 두 버퍼에 자리 없음 · 파지 보류')
        if top not in (None, 'N'):
            return ready
        heavy = series_packing.heavy_on_deck(self.pallet)
        if heavy < LABEL_TARGETS['H']:
            if top is None and ready and self.destination_option(grasp, 'N')[1] is None:
                self.report_placement(grasp, None)
                ready = False
            if not ready:
                self.status(f"1층 H {heavy}/{LABEL_TARGETS['H']} · N 상층과 두 버퍼에 자리 없음 · 파지 보류")
        # A front inspection can reveal F only after pickup. Reserve an actual
        # buffer option while an F may still arrive and the pallet is locked.
        if (ready and top is None and not series_packing.fragile_ready(self.pallet)
                and sum(e.get('label') == 'F' for e in self.saved) < LABEL_TARGETS['F']
                and self.destination_option(grasp, 'F')[1] is None):
            self.report_placement(grasp, None)
            self.status('정면 검사에서 F 판정 시 보관할 버퍼 자리 없음 · 파지 보류')
            return False
        return ready

    def report_skip(self, obj, reason, objects):
        self.get_logger().warning(f'{obj.code} skipped: {reason}')

    def select_part(self, objects, *, preview=False, deferred=()):
        seek_base = self.using_series_packing and series_packing.normal_base_pending(self.pallet)

        def priority(obj):
            label = self.prelabel(obj) if self.detector else '?'
            if self.use_buffers:
                return (label != 'H', label == 'F', *series_packing.priority(obj, seek_base=seek_base))
            return (label != 'H', label == 'F', obj.code not in BASES, -obj.height)

        for obj in sorted((o for o in objects if o.accepted and o.code in CATALOG), key=priority):
            p = obj.pose.position
            if any(math.hypot(p.x-x, p.y-y) <= IDENTITY_MATCH for x, y in deferred):
                continue  # Still in the collision scene, but already checked in this batch.
            grasp, reason = self.plan_grasp(obj, objects)
            if not grasp:
                self.report_skip(obj, reason, objects)
                continue
            area, spot = self.destination_option(grasp, '?')
            if spot is None and not (self.use_buffers and self.wrist_only_slot(grasp)):
                self.report_skip(obj, '팔레트·버퍼 빈자리 부족' if self.use_buffers else
                                 'no free deck position', objects)
                continue
            try:
                self.check_closed_grasp(grasp)
                self.check_front90(obj.code, getattr(obj, 'shape', ''))
                self.inspection_plan(grasp)
            except Failure as error:
                self.report_skip(obj, str(error), objects)
                continue
            where = f'candidate {area} ({spot.x:.3f}, {spot.y:.3f})' if spot else 'requires wrist label'
            self.get_logger().info(f'{obj.code} supply ({p.x:.3f}, {p.y:.3f}), {where} m')
            self.report_placement(grasp, spot, area=None if area == 'pallet' else area)
            return grasp
        return None

    def wait_for_front(self, timeout=3.):
        """Allow startup jitter without accepting a stale camera frame."""
        deadline = time.monotonic() + pd.patience(timeout)
        while not self.front_ready():
            if time.monotonic() >= deadline:
                topic = '/front_camera/camera/color/image_raw'
                count = self.count_publishers(topic)
                frame = self.front_image
                detail = 'no frame received'
                if frame is not None:
                    age = (self.get_clock().now() - Time.from_msg(frame.header.stamp)).nanoseconds * 1e-9
                    detail = f'encoding={frame.encoding}, age={age:.3f}s (expected rgb8/bgr8, -0.1..0.5s)'
                raise Failure(f'fixed camera unavailable before scan after {timeout:.1f}s: '
                              f'{topic}, publishers={count}, {detail}')
            self.pause(.05)
            self.check_feedback()

    def multiview(self):
        if not self.enabled or self.moving_cycle or self.mode != 'load' or self.detector:
            raise Failure('다각도 촬영은 대기 중인 실물 패널에서만 가능합니다.')
        self.require_scan()
        self.moving_cycle = True
        try:
            return wrist_scan.reconstruct(self)
        finally:
            self.moving_cycle = False

    def item(self, grasp, label):
        # Unique names across the pallet and both buffers.
        it = super().item(grasp, label)
        it.name = (self.buffer_source['name'] if self.buffer_source else
                   f'{grasp.obj.code}#{len(getattr(self, "saved", ())) + 1}')
        return it

    def feed_batch(self, count=BATCH_COUNT, progress=None):
        """One multi-view capture, then up to count parts one by one.

        Before every later part a single 585 mm vertical capture updates the
        positions. Identities come from the multi-view result (with_identities).
        Series runs also move buffered items onto the pallet. Only new
        placements count towards the result. Returned parts wait for a new batch.
        """
        if not 1 <= count <= BATCH_COUNT:
            raise ValueError('한 번에 최대 4개까지 처리합니다.')
        if self.using_series_packing:
            # Detect a stale perception launch before the first scan motion.
            with self.close_detector(buffer=True):
                pass
        if self.pallet.check() or self.buffers.check():
            raise Failure('팔레트 또는 버퍼 적재 기록 오류 · 다각도 촬영 중단')
        progress = progress or (lambda text: None)
        if self.using_series_packing:
            self.configure_series(self.pallet)
            heavy = series_packing.heavy_on_deck(self.pallet)
            if heavy < LABEL_TARGETS['H']:
                rule = 'N 상층 또는 버퍼만 허용'
            elif series_packing.prefer_normal_floor(self.pallet, LABEL_TARGETS['H']):
                rule = '폭이 좁고 높은 N은 1층 우선 · 총 8열까지 우선 탐색'
            elif series_packing.normal_base_pending(self.pallet):
                rule = '넓고 낮은 N 1개 1층 우선 · 나머지 상층 우선'
            else:
                rule = 'N 받침 확보 · N 상층 우선 · 1층 허용'
            fragile = 'F 적재 허용' if series_packing.fragile_ready(self.pallet) else 'F 버퍼 보관만 허용'
            progress(f"팔레트 1층 H {heavy}/{LABEL_TARGETS['H']} · N {series_packing.normal_on_pallet(self.pallet)}"
                     f"/{LABEL_TARGETS['N']} · {rule} · {fragile} · 상층 균등 적재")
            if self.pallet.scan_pending:
                progress('큰 F 받침 2곳 우선 확보 · C4와 누운 H3 배치 고려')
                progress(f'다음 사선 촬영 대비 · {series_packing.SCAN_LAYER}층 이상 또는 '
                         f'상단 Z {series_packing.SCAN_TOP*1000:.0f} mm 이상 배치 보류')
        self.check_drivers()
        self.check_layout()
        self.pause(.3)
        self.require_scan()
        self.wait_for_front()
        self.require_scan()
        objects = self.multiview()
        if getattr(self, 'registration_error', ''):
            return 0
        self.require_scan()
        identities = [o for o in objects if o.code in CATALOG and getattr(o, 'shape', '') != RESIDUAL_BOX]
        known = [deepcopy(o) for o in identities]
        origin = {id(o): i for i, o in enumerate(identities)}
        objects = [*objects, *getattr(self, 'multiview_context', ())]
        done = 0
        deferred = []
        blocked = []
        returned = []
        rescan = False
        self.use_buffers = True
        try:
            while done < count:
                if self.using_series_packing:
                    series_packing.update_cap(self.pallet, self.saved)
                grasp = None
                if done + len(returned) + len(deferred) < count:
                    self.wait_for_front()
                    self.require_scan()
                    if rescan:
                        objects, origin = self.with_identities(self.capture_at_rest(), known)
                    self.relax(objects)
                    self.sync_supply(objects)
                    skip = deferred + blocked + returned
                    grasp = self.select_part(objects, deferred=skip) if skip else self.select_part(objects)
                rescan = True
                if grasp is None:
                    # A completed transfer frees a slot. No new supply or
                    # multiview scan is needed to reconsider this same batch.
                    if self.using_series_packing and buffer_transfer.drain(
                            self, LABEL_TARGETS['H'], progress, final=True):
                        self.require_empty()
                        deferred.clear()
                        blocked.clear()
                        progress(f'버퍼 이송 후 잔여 {count-done}개 수직 재촬영 · 추가 공급 금지')
                        continue
                    progress(f'연속 적재 · 남은 파지 후보 없음 · {done}/{count}개 처리')
                    break
                previous = len(self.saved)
                skipped = False
                self.moving_cycle = True
                try:
                    try:
                        put_back = self.cycle(objects, grasp)
                        if put_back is not None:
                            # Keep the corrected model as an obstacle. Neither a new
                            # support nor a buffer transfer changes the label evidence.
                            p = put_back.pose.position
                            returned.append((p.x, p.y))
                            index = origin.get(id(grasp.obj))
                            if index is not None:
                                known[index] = deepcopy(put_back)
                            progress(f'{put_back.code} (?) · 이번 회차 재파지 보류 · 작업대 유지')
                            skipped = True
                    except (real_vertical.NoSlotBeforePick, real_vertical.NoDescentBeforePick) as error:
                        self.require_empty()
                        p = grasp.obj.pose.position
                        if isinstance(error, real_vertical.NoDescentBeforePick):
                            blocked.append((p.x, p.y))
                            self.report_placement(grasp, None)
                        else:
                            deferred.append((p.x, p.y))
                        progress(f'{error} · 파지 생략 · 빈 그리퍼로 수직 복귀')
                        skipped = True
                    self.go_to_scan()
                finally:
                    self.moving_cycle = False
                self.pause(.3)
                self.require_scan()
                expected = previous if skipped else previous + 1
                if len(self.saved) != expected or self.pallet.check() or self.buffers.check():
                    raise Failure('check pallet after unexpected placement state')
                if skipped:
                    continue
                done += 1
                if blocked:
                    blocked.clear()
                    progress('공급 배치 변경 · 하강·상승 보류 물체 다시 확인')
                # A regrip rescan may have reordered the supply collision IDs.
                index = origin.get(id(grasp.obj))
                if index is not None:
                    known[index] = None
                last = self.saved[-1]
                if self.using_series_packing and deferred and not last.get('area'):
                    # A new support or the last H/N may unlock a deferred part.
                    deferred.clear()
                    progress('팔레트 배치 변경 · 자리 부족으로 보류한 물체 다시 확인')
                where = {'F': 'F 버퍼', 'N': 'N 버퍼'}.get(last.get('area'),
                                                         f"팔레트 {last['placement']['layer']}층")
                progress(f"연속 적재 {done}/{count} · {last['name']} ({last['label']}) → {where}")
            if self.using_series_packing and done == count:
                buffer_transfer.drain(self, LABEL_TARGETS['H'], progress,
                                      final=len(self.saved) >= SERIES_COUNT)
        finally:
            self.use_buffers = False
            self.destination = 'pallet'
        return done

    def with_identities(self, scan, known):
        """New vertical positions with the multi-view identities (within 20 mm).

        Residual and fragment returns stay as scanned. A scanned part no
        multi-view identity explains stays as scanned. Unmatched identities
        (moved away) are left out; picked ones are None. Returns the objects
        and, for each adopted identity, id(object) -> index in known.
        """
        out, used, origin = [], {i for i, k in enumerate(known) if k is None}, {}
        for d in scan:
            fragment = not d.code and (getattr(d, 'shape', '') == RESIDUAL_BOX
                                       or getattr(d, 'reason', '') in FRAGMENT_REASONS)
            p = d.pose.position
            free = [i for i in range(len(known)) if i not in used]
            best = None if fragment or not free else min(
                free, key=lambda i: math.hypot(known[i].pose.position.x-p.x, known[i].pose.position.y-p.y))
            if best is not None and math.hypot(known[best].pose.position.x-p.x,
                                               known[best].pose.position.y-p.y) <= IDENTITY_MATCH:
                used.add(best)
                part = deepcopy(known[best])
                part.pose.position.x, part.pose.position.y = p.x, p.y
                origin[id(part)] = best
                out.append(part)
            else:
                out.append(d)
        return out, origin

    def feed_step(self, *, preview=False, multiview=False):
        """True on placement/preview, False if no pick, None on an unclassified return."""
        # A refill can change the driver state, geometry and every detection.
        self.check_drivers()
        self.check_layout()
        self.pause(.3)
        self.require_scan()
        self.wait_for_front()
        self.require_scan()
        if multiview:
            if preview or not self.enabled:
                raise Failure('정지 인식 중에는 다각도 이동을 실행할 수 없습니다.')
            objects = self.multiview()
            if getattr(self, 'registration_error', ''):
                # The final capture is for display only. Keep the existing
                # supply obstacles in MoveIt and do not enter grasp selection.
                return False
            self.require_scan()
            known = [deepcopy(o) for o in objects if o.code in CATALOG and getattr(o, 'shape', '') != RESIDUAL_BOX]
            objects = [*objects, *getattr(self, 'multiview_context', ())]
            self.wait_for_front()
            self.require_scan()
        else:
            objects = self.capture_at_rest()
        self.prelabels = []
        if self.detector:
            if not all(self.count_publishers(t) for t in (self.label_topic, '/pbl/detections_2d')):
                raise Failure('sticker publisher disconnected, check detector before picking')
            self.read_staging_labels(objects)
        self.relax(objects)
        self.sync_supply(objects)
        grasp = self.select_part(objects, preview=preview)
        if grasp is None:
            self.get_logger().warning('No eligible part. No grasp requested.' if multiview
                                      else 'No eligible part. No motion requested.')
            return False
        if preview or not self.enabled:
            self.get_logger().info('PREVIEW ONLY. Grasp, inspection IK and deck candidate, no motion.')
            return True
        self.require_scan()
        previous = len(self.saved)
        self.moving_cycle = True
        try:
            blocked = []
            while True:
                try:
                    put_back = self.cycle(objects, grasp)
                    break
                except real_vertical.NoDescentBeforePick as error:
                    self.require_empty()
                    self.report_placement(grasp, None)
                    self.status(f'{error} · 수직 복귀 후 다른 물체 검토')
                    p = grasp.obj.pose.position
                    blocked.append((p.x, p.y))
                    self.go_to_scan()
                    self.pause(.3)
                    self.require_scan()
                    objects = self.capture_at_rest()
                    if multiview:
                        objects, _ = self.with_identities(objects, known)
                    self.prelabels = []
                    if self.detector:
                        self.read_staging_labels(objects)
                    self.relax(objects)
                    self.sync_supply(objects)
                    grasp = self.select_part(objects, deferred=blocked)
                    if grasp is None:
                        return False
            self.go_to_scan()
        finally:
            self.moving_cycle = False
        self.pause(.3)
        self.require_scan()
        expected = previous if put_back is not None else previous + 1
        if len(self.saved) != expected or self.pallet.check():
            raise Failure('check pallet after unexpected placement state')
        if put_back is not None:
            self.get_logger().info(f'{put_back.code} (?) 작업대 반환 · 스캔 복귀 완료')
            return None
        self.get_logger().info(f'Completed {self.saved[-1]["name"]}, {len(self.saved)} on deck, back at scan.')
        return True

    def run_feed(self):
        self.require_scan()
        if self.pallet.check():
            raise Failure('saved pallet does not match one-layer feed')
        self.get_logger().info(f'Feed velocity scales: joint {self.speed}, cartesian {self.slow}, '
                               f'inspection {self.inspection_scaling}, detector {self.detector}')
        while rclpy.ok():
            if not self.deck_available():
                self.get_logger().info('No remaining catalog position on layer 1. Feed finished.')
                return True
            if not self.enabled:
                return self.feed_step()
            if not request_cycle(self, len(self.saved)+1):
                return True
            self.feed_step()
        return False


def virtual_domain(folder):
    """The virtual records belong to the virtual cell only, and real ones never to it."""
    inside = os.getenv('PBL_VIRTUAL_CELL') or None
    if bool(folder) != bool(inside):
        raise Failure('가상 셀은 virtual_cell.launch.py로 실행하세요.' if folder else
                      '가상 셀 환경에서는 --virtual-dir가 필요합니다. 실물 기록은 사용하지 않습니다.')
    if folder and (inside == '0' or os.getenv('ROS_DOMAIN_ID') != inside or os.getenv('ROS_LOCALHOST_ONLY') != '1'):
        raise Failure('가상 셀은 격리된 ROS 도메인에서만 실행합니다.')


def main():
    parser = argparse.ArgumentParser(description='Front90 single-layer feed. Defaults to a stationary check.')
    parser.add_argument('--execute', action='store_true', help='Enable one cycle per GO at a local terminal')
    parser.add_argument('--panel', action='store_true',
                        help='Connect the operator panel. Only the on-screen button starts a cycle.')
    parser.add_argument('--speed', choices=SPEEDS, default='standard', help='standard 10/8/8%% or fast 15/10/8%%')
    parser.add_argument('--inspection', choices=INSPECTION_MODES, default='yolo',
                        help='yolo: classify H/F/N; photo: keep the inspection motion and save a photo')
    parser.add_argument('--detector', action='store_true', help='Require wrist and fixed sticker publishers')
    parser.add_argument('--virtual-dir', help='Records folder of virtual_cell.launch.py. Set by that launch only.')
    options = parser.parse_args()
    virtual_domain(options.virtual_dir)
    if options.panel:
        if options.detector:
            parser.error('--detector uses external publishers and is available in terminal mode only.')
        from .feed_panel import main as show_panel
        virtual = {'virtual_dir': options.virtual_dir} if options.virtual_dir else {}
        return show_panel(speed=options.speed, inspection=options.inspection, connect=True, **virtual)
    if options.execute and not sys.stdin.isatty():
        parser.error('--execute requires an interactive terminal')
    real_vertical.main(RealFeed, task_args(options))
