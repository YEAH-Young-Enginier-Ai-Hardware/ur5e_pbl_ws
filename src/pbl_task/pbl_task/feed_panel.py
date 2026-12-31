"""Operator panel for individual observations, picks and confirmed supply rounds."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
import math
import logging
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import time
from types import SimpleNamespace

import rclpy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_srvs.srv import Trigger
from tf2_ros import TransformException

from pbl_perception import side_box
from pbl_perception.cad import STL_TOLERANCE_MM
from pbl_perception.catalog import CATALOG, RESIDUAL_BOX
from pbl_perception.fragments import FRAGMENT_REASONS, MERGE_DISTANCE_MM, fragment_groups, from_messages

from . import ba_tip, pick_demo, real_vertical, wrist_scan
from .labels import rotation_matrix
from .real_feed import BATCH_COUNT, LABEL_TARGETS, SERIES_COUNT, Failure, RealFeed, series_batch, task_args

SCAN_LABELS = {view: f'{angle}°' if angle else '수직' for view, angle in wrist_scan.VIEWS.items()}
SCAN_LABELS.update({name: f'{p[2]*1000:.0f} mm' for name, p in wrist_scan.NEAR_VIEWS.items()})
REAL_AGES = real_vertical.DETECTION_AGE, real_vertical.FINISH_AGE
VIRTUAL_PATIENCE = 6.  # factor on the waits for an answer, virtual cell only
VIRTUAL_AGE = 10. * VIRTUAL_PATIENCE  # s, as long as one detection may take, virtual cell only
VIRTUAL_WAITS = 15  # s at rest for the frames of one capture, virtual cell only


def listening(node, work):
    """Run work on its own thread while the node keeps reading feedback (virtual cell only).

    The computer that simulates the cell needs up to a second for a sticker reading.
    Unread joint states would then look like a lost arm.
    """
    pool = ThreadPoolExecutor(1)

    def run(*args):
        future = pool.submit(work, *args)
        while not future.done():
            node.pause(.01)
        return future.result()
    return run


def scene_event(node, tilt=None):
    """Pair the task's published candidates with the exact cloud used for this scan."""
    from pbl_perception.cad_viewer import attach_metrics, task_scene, with_front_preview, wrist_tilt

    result = node.detected_frame
    stamp = Time.from_msg(result.header.stamp)
    detector = next((line[3:] for line in node.detection_report.splitlines()
                     if line.startswith('3D cad_')), '')
    cloud = preview = None
    want_preview = '3D 고정 ' in node.detection_report and hasattr(node, 'fixed_previews')
    if detector:
        # The two topics may arrive in either order. Don't trigger another camera capture.
        deadline = time.monotonic() + .45
        while True:
            cloud = next((c for c in reversed(node.clouds) if c.header == result.header), None)
            if want_preview:
                preview = next((c for c in reversed(node.fixed_previews) if c.header == result.header), None)
            if (cloud is not None and (not want_preview or preview is not None)) or time.monotonic() >= deadline:
                break
            node.pause(.03)
    scene = task_scene(result, cloud)
    if preview is not None:
        scene = with_front_preview(scene, task_scene(result, preview)[1])
    if getattr(node, 'capture_history', None) and node.capture_history[0] == 'finish':
        detector = '다각도 3D · 585 mm · 수직과 양쪽 35°'
        for stage in getattr(node, 'capture_stages', None) or ():
            if stage in wrist_scan.EXTRA:
                detector += ' + '+wrist_scan.EXTRA[stage].label
        if '3D 고정 융합' in node.detection_report:
            detector += ' + 고정'
        elif '3D 고정 제외' in node.detection_report:
            detector += ' · 고정 제외'
        if getattr(node, 'registration_error', ''):
            detector = '정합 보류 · 원본 점군 · 파지 차단'
            warning = '정합 보류 · '+node.registration_error
            scene = (*scene[:3], warning+(' · '+scene[3] if scene[3] else ''))
        attach_metrics(scene[0], node.close_entries)
    try:
        pose = node.tf.lookup_transform('world', wrist_scan.WRIST_CAMERA, stamp).transform
        for obj in scene[0]:
            obj.range_mm = (pose.translation.z-obj.center[2])*1000
        if tilt is None:
            tilt = wrist_tilt(rotation_matrix(pose.rotation))
    except TransformException:
        pass
    return scene, stamp.nanoseconds, tilt, detector or '인식 결과'


def report_detections(node, objects, report):
    from pbl_perception.cad_viewer import translate_reason
    lines = getattr(node, 'detection_report', '').splitlines()
    top_only = any(line.startswith('3D close 근접 윗면') for line in lines)
    for line in lines:
        if top_only and line == '3D cad_wrist':
            report('log', '근접 윗면 확인 · 2D 윤곽')
            continue
        if line.startswith('3D close 근접 윗면'):
            report('log', line.removeprefix('3D close '))
        elif line.startswith('3D '):
            report('log', line.replace('STL median', 'STL 거리 중앙값').replace(
                f'within {STL_TOLERANCE_MM:g} mm', f'전체 {STL_TOLERANCE_MM:g} mm 이내').replace(
                'per-view ', '시점별 ').replace('top ', '윗면 점 '))
    fragments = cells = 0
    parts = real_vertical.verified_parts(objects) if node.closed_world else []
    for obj in objects:
        if obj.shape == RESIDUAL_BOX:
            cells += 1
            continue
        if not obj.accepted and not obj.code and obj.reason in FRAGMENT_REASONS:
            fragments += 1
            continue
        status = '인식' if obj.accepted else '제외 ' + translate_reason(obj.reason)
        if real_vertical.relaxed(obj):
            status = f'파지 후보 · 제외 사유 {translate_reason(obj.reason)} (판정 유지)'
        if top_only and obj.code:
            report('log', f'{obj.code} · {status}')
            continue
        if obj.reason == 'wide scan obstacle':
            status = '585 mm에서 확인 · 장애물로 유지'
        if parts and real_vertical.duplicate(obj, parts):
            status = ('585 mm에서 확인 · ' if obj.reason == 'wide scan obstacle' else status + ' · ') \
                + '인식 부품과 중복 · 충돌 검사 제외 (닫힌 세계)'
        report('log', f'{obj.code or obj.shape}  {obj.length*1000:.0f} × '
               f'{obj.width*1000:.0f} × {obj.height*1000:.0f} mm   {status}')
    grouped = 0
    separate = fragments
    if (fragments or cells) and any(obj.code in CATALOG for obj in objects):
        for owner, ids in fragment_groups(from_messages(objects)).items():
            if owner is None:
                continue
            residuals = [j for j in ids if objects[j].shape == RESIDUAL_BOX]
            pieces = len(ids)-len(residuals)
            separate -= pieces
            cells -= len(residuals)
            if not objects[owner].accepted:
                grouped += pieces  # Only rejected parts share a body with their neighbours.
            numbers = ', '.join(f'{j+1:02}' for j in ids)
            points = sum(objects[j].num_points for j in residuals)
            counts = ([f'조각 {pieces}개'] if pieces else [])
            if residuals:
                counts.append(f'잔여 {points}점/{len(residuals)}칸')
            report('log', f'{owner+1:02} {objects[owner].code} · 주변 {MERGE_DISTANCE_MM:g} mm 표시만 묶음 · '
                   + ' · '.join(counts) + f' [{numbers}] · '
                   + ('충돌 검사 제외 (닫힌 세계)' if node.closed_world else '충돌 검사 유지'))
    layout = pick_demo.CELL_LAYOUTS.get(getattr(node, 'cell_layout', None))
    if layout:
        for obj in objects:
            if obj.accepted and obj.code in CATALOG and obj.shape == CATALOG[obj.code].shape:
                over = real_vertical.supply_overhang(obj, layout['staging'])
                if over > 0:
                    report('log', f'{obj.code} · 공급 영역 경계 밖 {over*1000:.0f} mm · 표시만 · 파지 판정 계속')
    kept = '충돌 검사 제외 (닫힌 세계)' if node.closed_world else '충돌 검사에 유지'
    if separate:
        report('log', f'별도 조각 {separate}개 · {kept} · 조각 펼치기로 상세 확인')
    if cells:
        report('log', f'별도 충돌 공간 {cells}칸 · {kept}')
    return grouped


def obstacle_label(index, obj):
    if obj.shape == RESIDUAL_BOX:
        name = f'잔여 {obj.num_points}점'
    elif obj.code:
        name = obj.code
    else:
        name = '조각'
    label = f'{index+1:02} {name}'
    if obj.reason == 'wide scan obstacle':
        p = obj.pose.position
        label += (f' (585 mm 촬영 · 중심 XY {p.x*1000:.0f}, {p.y*1000:.0f} mm · '
                  f'{obj.length*1000:.0f} × {obj.width*1000:.0f} × {obj.height*1000:.0f} mm)')
    return label


def finger_blockers(node, obj, indexed, *, minimum_tcp_z=-math.inf, hits=None):
    blockers = []
    for index, other in indexed:
        if other is obj:
            continue
        free, total, _, _ = node.finger_directions(obj, [obj, other], minimum_tcp_z=minimum_tcp_z)
        if len(free) == total:
            continue
        if hits is not None:
            hits.append((index, other))
        label = f'{obstacle_label(index, other)} {total-len(free)}/{total}방향'
        if not other.code and other.shape != RESIDUAL_BOX and other.reason in FRAGMENT_REASONS:
            a, b = obj.pose.position, other.pose.position
            distance = 1000*math.hypot(a.x-b.x, a.y-b.y)
            # Same horizontal bound as pick_demo.outline for an unclassified patch.
            radius = 500*max(other.length, other.width)+10
            kind = '초록 경계' if other.reason == 'raised green surface' else '측면'
            label += f' ({kind} · 중심 간 {distance:.1f} mm · 검사 반경 {radius:.1f} mm)'
        blockers.append(label)
    return blockers


def report_grasp_skip(node, obj, reason, objects, report):
    index = next(i for i, candidate in enumerate(objects, 1) if candidate is obj)
    message = {
        pick_demo.FINGER_COLLISION_REASON: '모든 방향에서 주변 장애물과 간섭',
        'no IK solution above or at the object': '접근 또는 파지 자세 도달 불가',
        'no free deck position': '팔레트 빈자리 부족',
        real_vertical.CENTRE_OUTSIDE_REASON: '중심이 공급 영역 밖 (팔레트 등)',
    }.get(reason, reason)
    if reason == 'insufficient clearance at the 89 mm B_A tip opening':
        span = max(obj.width, obj.grasp_width, ba_tip.approach_span(obj))
        message = (f'그리퍼 개구 부족 · 파지 폭 {span*1000:.1f} mm + 양쪽 여유 '
                   f'{2*pick_demo.MIN_MARGIN*1000:.1f} mm · 팁 최대 {ba_tip.MAX_OPENING*1000:.1f} mm')
        if obj.shape == 'hex_side':
            message += ' · 누운 육각기둥 · 현장 정지 절차 후 공급 자세 확인'
            upright = CATALOG[obj.code]
            if upright.length + 2*pick_demo.MIN_MARGIN <= ba_tip.MAX_OPENING:
                message += f' · 세운 자세의 파지 폭 {upright.length*1000:.1f} mm · 자세 변경 시 재촬영 필요'
    target = f'{index:02} {obj.code}'
    report('log', f'{target} 파지 보류 · {message}')
    indexed = real_vertical.collision_supply(objects, node.closed_world)
    hits = []
    if reason == pick_demo.FINGER_COLLISION_REASON:
        blockers = finger_blockers(node, obj, indexed, minimum_tcp_z=node.grasp_minimum_z(obj), hits=hits)
    elif reason == real_vertical.LIFT_COLLISION_REASON:
        hits = [(i, other) for i, other in indexed if real_vertical.lift_blocked(obj, [other])]
        blockers = [obstacle_label(i, other) for i, other in hits]
    else:
        return
    if blockers:
        report('log', f'{target} · 간섭 원인 · ' + ' / '.join(blockers))
        if hasattr(node, 'report_blockers'):
            node.report_blockers(hits)


def report_clearance(node, objects, report):
    """Only evaluate geometry. Scan-only must never request IK or motion."""
    # The planner's obstacle list first, then counterfactuals for the operator only.
    # Never return a pose or modify the scene.
    closed = node.closed_world
    indexed = real_vertical.collision_supply(objects, closed)
    planned = [o for _, o in indexed]
    if closed and len(planned) < len(objects):
        skipped, repeated = real_vertical.closed_world_excluded(objects)
        report('log', f'닫힌 세계 · 잔여 칸·조각 {skipped}개 · 인식 부품과 중복 {repeated}개 충돌 검사 제외'
               ' · CAD 물체와 미분류 장애물만 유지')
    comparison = [o for o in objects if o.code or o.reason == 'wide scan obstacle'
                  or (o.shape != RESIDUAL_BOX and o.reason not in FRAGMENT_REASONS)]
    parts_only = [o for o in objects if o.code in CATALOG]
    for i, obj in enumerate(objects, 1):
        if not obj.accepted or obj.code not in CATALOG:
            continue
        prefix = f'{i:02} {obj.code} · '
        hits = [(j, other) for j, other in indexed if real_vertical.lift_blocked(obj, [other])]
        blocked = [f'{j+1:02}' for j, _ in hits]
        if blocked:
            report('log', prefix+'파지 보류 · 상승 시 충돌 영역과 겹침 ['+', '.join(blocked)+']')
        angles, total, _, _ = node.finger_directions(obj, planned)
        report('log', prefix+f'손가락 간섭 없는 방향 {len(angles)}/{total} · 경로 미검증')
        if not angles:
            blockers = finger_blockers(node, obj, indexed, hits=hits)
            if blockers:
                report('log', prefix+'간섭 원인 · ' + ' / '.join(blockers))
        if hits and hasattr(node, 'report_blockers'):
            node.report_blockers(hits)
        if not closed and len(comparison) < len(objects) and (blocked or len(angles) < total):
            clear = len(node.finger_directions(obj, comparison)[0])
            lift = real_vertical.lift_blocked(obj, comparison)
            if bool(blocked) != lift or clear != len(angles):
                status = '상승 간섭 남음' if lift else '상승 간섭 없음'
                report('log', prefix+f'잔여 칸·조각 전체 제외 가정 · 손가락 {len(angles)}/{total} → '
                       f'{clear}/{total} · {status} · 비교 전용, 운전에 미적용')
        if len(parts_only) < len(planned) and (blocked or len(angles) < total):
            clear = len(node.finger_directions(obj, parts_only)[0])
            report('log', prefix+f'물체만 · 미분류 {len(planned)-len(parts_only)}개 제외 가정 · '
                   f'손가락 {len(angles)}/{total} → {clear}/{total} · 비교 전용, 운전에 미적용')


def report_close_obstacles(seen, index, report):
    """Numbers refer to the close-view cards, independent of the earlier survey."""
    obj = seen[index]
    blocked = [f'{i:02}' for i, other in enumerate(seen, 1)
               if real_vertical.lift_blocked(obj, [other])]
    if blocked:
        report('log', f'{obj.code} 근접 장애물 중 상승 범위와 겹침 [{", ".join(blocked)}]'
               ' · 윗면 검증과 별도 판정')


def load_totals(entries):
    f = sum(e.get('area') == 'F' for e in entries)
    n = sum(e.get('area') == 'N' for e in entries)
    return f'팔레트 {len(entries)-f-n}개 · F 버퍼 {f}개 · N 버퍼 {n}개'


def label_totals(entries):
    counts = Counter(e.get('label') for e in entries)
    unknown = len(entries) - sum(counts[k] for k in LABEL_TARGETS)
    text = '   '.join(f'{k} {counts[k]}/{v}' for k, v in LABEL_TARGETS.items())
    return f'공급 {len(entries)}/{SERIES_COUNT}   {text}   ? {unknown}'


@contextmanager
def packing_command(node, report, *, series, centered):
    """One operator confirmation, including any buffer transfers within it."""
    node.series_active = series
    node.pallet.centered_60 = centered
    try:
        if centered:
            report('log', '이번 작업 · 상층 중앙 정렬 · 단일 받침 · 지지율 60% 이상 · ±3 mm 검사')
        yield
    finally:
        node.pallet.centered_60 = False
        node.pallet.scan_pending = None
        node.series_active = False


def operate(node, commands, report):
    """Wait with an empty gripper. Only the upright view allows loading."""
    competition = getattr(node, 'COMPETITION_POLICY', False) is True
    series_start = None
    retry = False
    while rclpy.ok():
        node.require_empty()
        if node.pallet.check():
            raise Failure('팔레트 기록을 확인하세요.')
        upright = node.at_scan()
        number, remaining = series_batch(len(node.saved))
        buffered = sum(e.get('area') in ('F', 'N') for e in node.saved)
        can_load = upright and remaining and node.deck_available()
        can_batch = can_load or (upright and remaining and node.batch_available())
        can_series = can_batch or (upright and remaining and node.series_available(centered_60=competition))
        can_center = can_series or (not competition and upright and remaining and node.series_available(centered_60=True))
        pending = upright and buffered and not can_center
        if series_start is not None and not remaining:
            report('log', '공급 종료 · ' + load_totals(node.saved))
            series_start = None
        elif series_start is not None and not can_center:
            report('log', '전체 적재 종료 · 사용 가능한 적재 위치 또는 수직 자세 확인 필요 · '
                   + load_totals(node.saved))
            series_start = None
        while not commands.empty():
            commands.get_nowait()
        waiting_since = time.monotonic()
        if series_start is not None:
            state = (f'{number}차 · 잔여 {remaining}개 확인 · 추가 공급 보류' if retry else
                     f'{number}차 · {remaining}개 공급 대기 · 퇴장 확인 후 시작')
            report('refill' if can_series else 'refill_center', (number, remaining, retry, state))
        elif pending:
            report('pending', f'팔레트 {len(node.saved)-buffered}/{SERIES_COUNT} · 버퍼 {buffered}개 남음 · 공급 보류')
        elif not remaining and upright:
            report('complete', f'팔레트 {len(node.saved)}개 적재 완료 · 버퍼 비움')
        elif can_load:
            report('ready', f'팔레트 {len(node.saved)-buffered}개' + (f' · 버퍼 {buffered}개' if buffered else '')
                   + f' · 다음 {len(node.saved)+1}번째')
        elif can_batch:
            report('batch_only', '1층 빈자리 부족 · 2층 또는 버퍼 사용 가능')
        elif can_series:
            report('series_only', '전체 적재 상층 후보 확인 가능')
        elif can_center:
            report('center_only', '상층 중앙 정렬 60% 후보만 확인 가능')
        elif upright:
            report('full', f'팔레트·버퍼 빈자리 부족 · 미처리 {SERIES_COUNT-len(node.saved)}개')
        elif node.at_near_scan():
            report('near', '근거리 관찰 중 · 다른 촬영과 적재 전 수직 스캔으로 복귀하세요.')
        else:
            report('observe', '적재하려면 수직 스캔을 선택하세요.')
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.05)
            try:
                action, stamp = commands.get_nowait()
                break
            except Empty:
                pass
        else:
            return False
        if action == 'quit':
            return True
        allowed = (('series_next', 'series_center', 'series_end', 'save_multi') if series_start is not None else
                   ('check', 'close_check', 'load', 'save', 'save_multi', 'reset', 'pallet_reset',
                    'multi', 'multi_load', 'multi_batch', 'series_start', 'series_center',
                    'drain', 'drain_center', *SCAN_LABELS))
        if action not in allowed or stamp < waiting_since or not 0 <= time.monotonic() - stamp <= 2:
            raise Failure('입력이 만료됐습니다. 다시 연결하세요.')
        if not remaining and action in ('load', 'multi_load', 'series_start', 'series_center', 'multi_batch'):
            raise Failure('목표 수량 도달 · 적재 기록을 확인하세요.')
        if action in ('load', 'multi_load') and not can_load:
            raise Failure('수직 스캔 자세와 팔레트 빈자리를 확인하세요.')
        if action == 'series_end':
            report('log', f'전체 적재 종료 · 이번 작업 {len(node.saved)-series_start}개 · '
                   + load_totals(node.saved))
            series_start = None
            continue
        if action in ('drain', 'drain_center'):
            if not pending:
                raise Failure('버퍼 이송 대기 상태를 확인하세요.')
            previous = len(node.saved)
            with packing_command(node, report, series=True, centered=competition or action == 'drain_center'):
                node.finish_buffers(lambda text: report('log', text))
            if len(node.saved) != previous:
                raise Failure('버퍼 이송 수량 불일치')
            report('log', load_totals(node.saved))
            continue
        if action == 'reset':
            wrist_scan.reset_views(node)
            report('clear', '촬영 데이터 초기화 완료 · 팔레트 기록 유지')
            continue
        if action == 'pallet_reset':
            node.require_empty()
            node.clear_pallet_records(node.saved)
            report('log', '팔레트 초기화 완료 · 적재 기록 0개')
            continue
        if action == 'multi':
            if not upright:
                raise Failure('수직 스캔에서 다각도 촬영을 시작하세요.')
            objects = node.multiview()
            node.report_scene()
            grouped = report_detections(node, objects, report)
            if getattr(node, 'registration_error', ''):
                report('log', '정합 보류 · 585 mm 유지 · 다각도 저장으로 확인하세요.')
            else:
                if objects:
                    report_clearance(node, [*objects, *node.multiview_context], report)
                parts = sum(bool(o.code) for o in objects)
                unknown = sum(not o.code and o.shape != RESIDUAL_BOX for o in objects) - grouped
                report('log', f'다각도 복원 완료 · 부품 후보 {parts}개 중 {sum(o.accepted for o in objects)}개 통과'
                              f' · 미분류 장애물 {unknown}개 · 파지 없음')
            continue
        if action == 'close_check':
            with node.close_detector() as client:
                objects, tilt = wrist_scan.detect_at_rest(node, close_client=client)
            report('scene', (*scene_event(node, tilt), node.close_entries))
            report_detections(node, objects, report)
            report('log', '근접 윗면 확인 완료 · 이동 및 파지 없음')
            continue
        if action in SCAN_LABELS or (action == 'check' and (not can_load or not remaining)):
            if action == 'check':
                objects, tilt = wrist_scan.detect_at_rest(node)
            else:
                objects, tilt = node.scan_step(action)
            node.report_scene(tilt)
            report_detections(node, objects, report)
            if action in wrist_scan.NEAR_VIEWS:
                report('log', f'근거리 관찰 · 카메라 월드 Z {SCAN_LABELS[action]} · 복귀는 수직 스캔')
            report('log', f'손목 {tilt:.1f}° · 인식 {sum(o.accepted for o in objects)}/{len(objects)}개'
                   ' · 현재 자세 유지')
            continue
        if action in ('save', 'save_multi'):
            suffix = 'multiview/save' if action == 'save_multi' else 'save_cad'
            client = node.create_client(Trigger, '/pbl/perception/'+suffix)
            try:
                if client.wait_for_service(timeout_sec=.5):
                    result = node.wait(client.call_async(Trigger.Request()), 5., 'save CAD snapshot')
                    report('log', ('3D 저장 완료 ' if result.success else '3D 저장 실패 ') + result.message)
                else:
                    report('log', '3D 모드에서만 저장할 수 있습니다.')
            finally:
                node.destroy_client(client)
            continue
        if action in ('multi_batch', 'series_start', 'series_next', 'series_center'):
            centered = action == 'series_center' or (competition and action != 'multi_batch')
            available = can_center if centered else can_series
            if not (can_batch if action == 'multi_batch' else available):
                raise Failure('수직 스캔 자세와 팔레트·버퍼 빈자리를 확인하세요.')
            if series_start is None and action != 'multi_batch':
                series_start = len(node.saved)
            previous = len(node.saved)
            if series_start is None:
                title, count = '연속 적재', min(BATCH_COUNT, SERIES_COUNT-previous)
            else:
                title, count = f'전체 적재 {number}차', remaining
            report('log', f'{title} 시작 · 다각도 1회 후 최대 {count}개 · 작업 중 공급 금지')
            with packing_command(node, report, series=series_start is not None, centered=centered):
                done = node.feed_batch(count, progress=lambda text: report('log', text))
            if not 0 <= done <= count or len(node.saved) != previous + done:
                raise Failure('처리 수량과 적재 기록 불일치 · 현장 확인 필요')
            if getattr(node, 'registration_error', ''):
                node.report_scene()
                report_detections(node, [], report)
                report('log', '정합 보류 · 연속 적재 취소 · 다각도 저장 가능')
            else:
                report('log', f'{title} · 이번 촬영 {done}/{count}개 처리 · ' + load_totals(node.saved))
            report('log', '라벨 집계 · ' + label_totals(node.saved))
            if any(sum(e.get('label') == k for e in node.saved) > v for k, v in LABEL_TARGETS.items()):
                report('log', '라벨 목표 수량 초과 · 판정 유지 · 실물과 기록을 확인하세요.')
            retry = done < count
            if series_start is not None and retry:
                report('log', f'추가 공급 보류 · 남은 {count-done}개 확인 후 재촬영 또는 전체 적재 종료')
            continue
        preview = action == 'check'
        found = (node.feed_step(multiview=True) if action == 'multi_load'
                 else node.feed_step(preview=preview))
        if action == 'multi_load' and getattr(node, 'registration_error', ''):
            node.report_scene()
            report_detections(node, [], report)
            report('log', '정합 보류 · 적재 취소 · 다각도 저장 가능')
        elif found is None:
            report('log', '라벨 미확인 (?) · 작업대 반환 및 스캔 복귀 완료 · 추가 공급 보류')
        elif not found:
            report('log', '파지 가능한 물체가 없습니다. 위치와 검출 결과를 확인하세요.')
        elif preview:
            report('log', '정지 인식 확인 완료 · 실제 적재 시 다시 스캔합니다.')
        else:
            report('log', f'{node.saved[-1]["name"]} 적재 및 스캔 복귀 완료')
    return False


def worker(speed, inspection, commands, events, poses=None, virtual_dir=None, feed_type=RealFeed):
    from .cell_view import body_shape, route_points

    def report(kind, text):
        events.put((kind, text))

    class PanelFeed(feed_type):
        SERIES_PANEL = True
        next_pose = 0.

        def on_joints(self, msg):
            super().on_joints(msg)
            now = time.monotonic()
            if poses is not None and now >= self.next_pose and now - getattr(self, 'last_arm', -math.inf) < .1:
                self.next_pose = now + .095
                gap = self.opening if now - getattr(self, 'last_gap', -math.inf) < .5 else None
                q = tuple(self.joints.get(j, math.nan) for j in pick_demo.ARM_JOINTS)
                if all(map(math.isfinite, q)):
                    poses.append((self.last_arm, q, gap if gap is not None and math.isfinite(gap) else None))

        def report_blockers(self, hits):
            try:
                report('blockers', [body_shape(real_vertical.supply_object(i, obj)) for i, obj in hits])
            except Exception:
                logging.exception('Cell display obstacle unavailable')

        def apply_objects(self, objects, attached=()):
            super().apply_objects(objects, attached)
            for attachment in attached:
                body = attachment.object
                if body.id == real_vertical.HELD:
                    try:
                        report('cell', dict(held=None if body.operation == body.REMOVE else body_shape(body)))
                    except Exception:
                        logging.exception('Cell display attachment unavailable')

        def report_target(self, grasp, buffer_id=None):
            p = grasp.obj.pose.position
            target = dict(sid=buffer_id, x=p.x, y=p.y, z=grasp.tcp_z,
                          code=grasp.obj.code, stl_pose=grasp.obj.shape)
            report('cell', dict(target=target, rejected=None,
                                status=f'{grasp.obj.code} · 파지 대상'))

        def plan_pick_descent(self, grasp, start, open_angle, stage):
            try:
                path = super().plan_pick_descent(grasp, start, open_angle, stage)
            except real_vertical.DescentRejected:
                p = grasp.obj.pose.position
                report('cell', dict(rejected=[p.x, p.y, grasp.tcp_z, pick_demo.APPROACH],
                                    status=f'{grasp.obj.code} · {stage} 보류', route=[], approach=[], forecast=[]))
                raise
            try:
                report('cell', dict(approach=route_points(path.joint_trajectory, pick_demo.ARM_JOINTS)))
            except Exception:
                logging.exception('Cell display approach unavailable')
            return path

        def report_transfer_path(self, carry, descent, *, preview):
            try:
                segments = [route_points(t.joint_trajectory, pick_demo.ARM_JOINTS) for t in (carry, descent)]
                if preview:
                    self._forecast.append(segments)
                else:
                    # The measured, held-object plan supersedes all label branches.
                    report('cell', dict(forecast=[segments], approach=[], route=[]))
            except Exception:
                logging.exception('Cell display transfer unavailable')

        def preview_delivery(self, grasp):
            self._forecast = []
            report('cell', dict(approach=[], forecast=[], route=[], rejected=None,
                                status=f'{grasp.obj.code} · 예상 운반 경로 계산 중'))
            try:
                result = super().preview_delivery(grasp)
            except real_vertical.NoSlotBeforePick as error:
                # A failed transport preview does not establish a collision pair.
                self.get_logger().warning(str(error))
                report('cell', dict(status=f'{grasp.obj.code} · 파지 전 운반 검증 보류', route=[]))
                raise
            # Publish only after every required destination passed. Never connect
            # separate label branches or substitute an unplanned straight line.
            report('cell', dict(forecast=self._forecast))
            return result

        def __init__(self):
            super().__init__()
            if self.front_yolo:
                for camera in self.front_yolo.cameras.values():
                    camera.on_preview = lambda stream: report('yolo', stream)
                if virtual_dir:
                    self.front_yolo.detector.detect = listening(self, self.front_yolo.detector.detect)
            self.clouds = deque(maxlen=3)
            self.create_subscription(PointCloud2, '/pbl/perception/cloud', lambda msg: self.clouds.append(msg), 3)
            self.fixed_previews = deque(maxlen=3)
            self.create_subscription(PointCloud2, '/pbl/perception/fixed_preview',
                                     lambda msg: self.fixed_previews.append(msg), 3)

        def report_scene(self, tilt=None):
            report('scene', scene_event(self, tilt))

        def status(self, line):
            report('log', line)
            super().status(line)

        def report_delayed(self, objects, message):
            scene, stamp, tilt, _ = scene_event(self)
            report('scene', (scene, stamp, tilt, '다각도 585 mm · 시간 초과 · 표시 전용 · 파지 차단'))
            report_detections(self, objects, report)
            report('log', message + ' · 다각도 저장 가능 · 자동 복귀 없음')

        def report_close(self, seen, index, problem):
            from pbl_perception.cad_viewer import translate_reason
            report('log', '근접 재검증 · ' + (translate_reason(problem) if problem else '통과'))
            report_detections(self, seen, report)
            if index is not None and not problem:
                report_close_obstacles(seen, index, report)
                if any((entry.get('close') or {}).get('reclassified') for entry in self.close_entries or ()):
                    report('placement', None)
            report('close', (*scene_event(self), self.close_entries, self.source_index, index, problem))

        def run_feed(self):
            self.report_board(self.saved)
            if self.COMPETITION_POLICY:
                report('log', '실물 개선판 · 전체 적재 및 버퍼 이송은 중앙 정렬 60% · 자동 재배치·세우기 미사용')
            report('log', '라벨 검사 · ' + ('YOLO H/F/N · 윗면 우선' if self.front_yolo else '사진만 · 촬영 후 작업대 반환'))
            return operate(self, commands, report)

        def report_board(self, entries):
            # No ROS handles or live packing lists cross into the Tk thread.
            report('pallet', (self.pallet_area, self.pallet.top, tuple(entries),
                              dict(self.areas), self.buffers.top))

        def save_pallet(self, entries):
            super().save_pallet(entries)
            self.report_board(entries)

        def report_placement(self, grasp, spot, *, area=None, label='?'):
            if spot is None:
                report('placement', None)
                return
            obj = grasp.obj
            if self.pallet.centered_60 and spot.layer > 1:
                report('log', f'{obj.code} · {spot.layer}층 중앙 정렬 · 받침 {spot.on[0]} · '
                       f'계산 지지율 {spot.support:.1%}')
            report('placement', dict(name=self.item(grasp, label).name, stl_pose=obj.shape,
                                     placement=asdict(spot), area=area, label=label))

        def report_skip(self, obj, reason, objects):
            super().report_skip(obj, reason, objects)
            report_grasp_skip(self, obj, reason, objects, report)

        def select_part(self, objects, *, preview=False, deferred=()):
            self.report_scene()
            report_detections(self, objects, report)
            if preview:
                report_clearance(self, objects, report)
            grasp = super().select_part(objects, preview=preview, deferred=deferred)
            if grasp:
                self.report_target(grasp)
                report('log', f'선택한 물체  {grasp.obj.code}')
                if grasp.obj.shape == 'hex' or side_box.transverse_hex(grasp.obj.code, grasp.obj.shape):
                    report('log', '스캔 계획 · ' + ba_tip.hex_grasp_summary(grasp))
            return grasp

        def pick(self, grasp, *, buffer_id=None):
            self.report_target(grasp, buffer_id)
            label = self.buffer_source.get('label') if self.buffer_source else self.top_decision()
            report('cell', dict(held_label=label or '?'))
            if grasp.obj.shape == 'hex' or side_box.transverse_hex(grasp.obj.code, grasp.obj.shape):
                report('log', '최종 계획 · ' + ba_tip.hex_grasp_summary(grasp))
            return super().pick(grasp, buffer_id=buffer_id)

        def look_at_held(self, grasp):
            label = super().look_at_held(grasp)
            if label in ('H', 'F', 'N'):
                # Retire the provisional '?' destination until delivery replans.
                report('placement', None)
                report('cell', dict(held_label=label))
            return label

        def deliver(self, grasp, label=None, *, from_buffer=None):
            super().deliver(grasp, label, from_buffer=from_buffer)
            if label is None:
                report('returned', grasp.obj.code)

        def run_action(self, client, goal, timeout, what):
            report('log', what)
            if client is self.execute or client is self.arm_direct:
                try:
                    trajectory = getattr(goal.trajectory, 'joint_trajectory', goal.trajectory)
                    report('cell', dict(route=route_points(trajectory, pick_demo.ARM_JOINTS), status=what))
                except Exception:
                    logging.exception('Cell display trajectory unavailable')
            return super().run_action(client, goal, timeout, what)

        def detect_here(self, *args, **kwargs):
            if virtual_dir:
                # Keep collecting frames of this stop. A repeated capture would discard them.
                kwargs.pop('raise_on_frame_loss', None)
            objects = super().detect_here(*args, **kwargs)
            if virtual_dir:
                age = (self.get_clock().now() - Time.from_msg(self.objects.header.stamp)).nanoseconds * 1e-9
                limit = REAL_AGES[(getattr(self, 'capture_history', None) or [''])[0] == 'finish']
                if age > limit:
                    report('log', f'가상 셀 · 인식 {age:.1f}초 · 실물 허용 {limit:.1f}초 초과 · 계속 진행')
            return objects

    if virtual_dir:
        # This computer also draws both cameras, and nothing moves a virtual part meanwhile.
        real_vertical.DETECTION_AGE = real_vertical.FINISH_AGE = VIRTUAL_AGE
        pick_demo.FRAME_RETRIES_AT_REST = VIRTUAL_WAITS
        # A laptop at its power limit falls to a tenth of its clock for a minute.
        pick_demo.PATIENCE = VIRTUAL_PATIENCE
    # real_vertical.main owns the shared task lock and handles shutdown.
    options = SimpleNamespace(speed=speed, inspection=inspection, execute=True, detector=False, panel=True,
                              virtual_dir=virtual_dir)
    try:
        real_vertical.main(PanelFeed, task_args(options), on_error=lambda text: report('log', text))
    except SystemExit as exc:
        report('log', f'작업 중단 ({exc.code}). 현장 상태와 위 메시지를 확인하세요.')
    except Exception as exc:
        report('log', str(exc))
    finally:
        report('done', '연결 종료 · 다시 시작하려면 연결을 누르세요.')


class Panel:
    refill = None
    can_batch = False
    series_only = False
    center_only = False
    pending = False

    def __init__(self, root, *, preview=Path('data/analysis/front_preview.json'), virtual_dir=None,
                 feed_type=RealFeed):
        import tkinter as tk
        from tkinter import ttk
        from tkinter.scrolledtext import ScrolledText

        from pbl_perception.cad_viewer import BAD, CYAN, DIM, INK, NAVY, PANEL, Viewer, label
        from .pallet_stl import PalletView
        from .cell_view import CellView
        from .yolo_view import YoloView

        self.root = root
        self.virtual_dir = virtual_dir
        self.feed_type = feed_type
        self.viewer = Viewer(root, SimpleNamespace(snapshot=None, preview=preview), operator=True)
        self.camera = YoloView(self.viewer)
        self.pallet = PalletView(self.viewer, self.camera)
        self.cell = CellView(self.viewer, self.pallet, self.camera)
        self.viewer.on_change = self.update_buttons
        root.protocol('WM_DELETE_WINDOW', self.close)
        frame = tk.Frame(self.viewer.sidebar, bg=PANEL)
        frame.pack(fill='both', expand=True, padx=15, pady=14)
        self.speed = tk.StringVar(value='standard')
        self.inspection = tk.StringVar(value='yolo')
        self.state = tk.StringVar(value='연결 전 · 가상 셀 작업 대기' if virtual_dir else '연결 전 · 실물 작업 대기')
        self.events = Queue()
        self.poses = deque(maxlen=1)
        self.commands = Queue()
        self.thread = None
        self.ready = self.closing = self.can_load = self.upright = self.near = False

        style = ttk.Style(root)
        style.theme_use('clam')
        tile, muted = '#263D55', '#8296AC'
        font = ('Noto Sans CJK KR', 10)
        for name, bg, fg in [('Task', tile, INK), ('Move', '#224E62', CYAN), ('Load', CYAN, NAVY),
                             ('Reset', '#562E3A', BAD)]:
            key = name + '.TButton'
            style.configure(key, font=(*font, 'bold'), anchor='center', borderwidth=0, relief='flat',
                            padding=(5, 7), background=bg, foreground=fg)
            style.map(key, foreground=[('disabled', muted), ('active', INK)],
                      background=[('disabled', '#203349'), ('active', '#346481')])
        style.configure('TRadiobutton', font=font, foreground=INK, background=PANEL,
                        indicatorbackground=tile, indicatorforeground=CYAN)
        style.map('TRadiobutton', foreground=[('disabled', DIM)], background=[('active', PANEL)],
                  indicatorbackground=[('selected', CYAN), ('!selected', tile)],
                  indicatorforeground=[('selected', NAVY)])

        def row(top=6):
            line = tk.Frame(frame, bg=PANEL)
            line.pack(fill='x', pady=(top, 0))
            return line

        def control(parent, title, cmd, style='Task'):
            return ttk.Button(parent, text=title, command=cmd, style=style+'.TButton', width=1)

        line = row(0)
        heading = '가상 셀 작업' if virtual_dir else ('실물 개선판' if feed_type.COMPETITION_POLICY else '실물 작업')
        label(line, heading, 16, bold=True).pack(side='left')
        self.connect = control(line, '로봇 연결', self.start)
        self.connect.pack(side='right', ipadx=38)
        self.indicator = label(frame, '', 10, CYAN, True, textvariable=self.state, wraplength=309)
        self.indicator.pack(fill='x', pady=(8, 6))
        label(frame, '관절  /  운반  /  정면 검사 속도 배율', 9, DIM).pack(anchor='w')
        line = row(2)
        self.modes = []
        for name, label_text in [('standard', '기본'), ('fast', '고속')]:
            scales = ' / '.join(f'{scale*100:g}' for scale in real_vertical.SPEEDS[name])
            radio = ttk.Radiobutton(line, text=f'{label_text} {scales}%', variable=self.speed, value=name)
            radio.pack(side='left', expand=True)
            self.modes.append(radio)
        label(frame, '라벨 검사 방식', 9, DIM).pack(anchor='w', pady=(7, 0))
        line = row(2)
        for name, title in [('yolo', 'YOLO H/F/N'), ('photo', '사진만')]:
            radio = ttk.Radiobutton(line, text=title, variable=self.inspection, value=name)
            radio.pack(side='left', expand=True)
            self.modes.append(radio)
        label(frame, '이동 없이 현재 자세에서 확인', 9, DIM).pack(anchor='w', pady=(7, 0))
        line = row(2)
        self.preview = control(line, '정지 인식', lambda: self.submit('check'))
        self.preview.pack(side='left', fill='x', expand=True, padx=(0, 5))
        self.close_check = control(line, '근접 윗면 확인', lambda: self.submit('close_check'))
        self.close_check.pack(side='left', fill='x', expand=True, padx=(0, 5))
        self.save = control(line, '작업 3D 저장', lambda: self.submit('save'))
        self.save.pack(side='left', fill='x', expand=True)
        label(frame, '손목 스캔  ·  월드 Z 또는 정면 기울기  ·  최대 10%', 9, DIM).pack(anchor='w', pady=(10, 0))
        line = row(4)
        self.scans = []
        for view, title in SCAN_LABELS.items():
            home = view == 'vertical_compact'
            button = control(line, '수직 스캔' if home else title, lambda v=view: self.submit(v), 'Move')
            button.pack(side='left', fill='x', expand=True, padx=(0, 2),
                        ipadx=10 if home else (8 if view in wrist_scan.NEAR_VIEWS else 0))
            self.scans.append(button)
        label(frame, '585 mm · 좌우 35° · 정면 30°/45° · 최대 8%', 9, DIM).pack(anchor='w', pady=(7, 0))
        line = row(3)
        self.multi = control(line, '다각도 3D 스캔만', lambda: self.submit('multi'), 'Move')
        self.multi.pack(side='left', fill='x', expand=True, padx=(0, 4), ipadx=14)
        self.save_multi = control(line, '다각도 저장', lambda: self.submit('save_multi'))
        self.save_multi.pack(side='left', fill='x', expand=True, padx=(0, 4))
        self.reset = control(line, '스캔 초기화', lambda: self.submit('reset'))
        self.reset.pack(side='left', fill='x', expand=True)
        label(frame, '실물 1개 적재  ·  필요 시 정면 90° 검사', 10, INK, True).pack(anchor='w', pady=(8, 0))
        line = row(3)
        self.load = control(line, '수직 촬영 + 적재', lambda: self.submit('load'), 'Load')
        self.load.pack(side='left', fill='x', expand=True, padx=(0, 4))
        self.multi_load = control(line, '다각도 촬영 + 적재', lambda: self.submit('multi_load'), 'Load')
        self.multi_load.pack(side='left', fill='x', expand=True)
        self.batch_hint = label(frame, '', 10, INK, True)
        self.batch_hint.pack(anchor='w', pady=(8, 0))
        line = row(3)
        self.multi_batch = control(line, '', lambda: self.submit(
            'series_end' if self.refill else 'multi_batch'))
        self.multi_batch.pack(side='left', fill='x', expand=True, padx=(0, 4))
        self.series = control(line, '', lambda: self.submit(
            'drain' if self.pending else 'series_next' if self.refill else 'series_start'), 'Load')
        self.series.pack(side='left', fill='x', expand=True, ipadx=8)
        self.centered = control(row(3), '', lambda: self.submit(
            'drain_center' if self.pending else 'series_center'), 'Move')
        if feed_type.COMPETITION_POLICY:
            label(row(3), '전체 적재 · 버퍼 이송  |  중앙 정렬 60%', 10, CYAN, True).pack(anchor='w')
        else:
            self.centered.pack(fill='x')
        line = row(10)
        label(line, '작업 기록', 11, INK, True).pack(side='left', pady=(0, 4))
        self.pallet_reset = control(line, '팔레트 초기화', self.confirm_pallet_reset, 'Reset')
        self.pallet_reset.pack(side='right', ipadx=50, pady=(0, 4))
        label(frame, '보충 전 현장 안전 정지 절차를 따르세요.\n이 창은 비상 정지 장치가 아닙니다.', 9, BAD,
              justify='left').pack(side='bottom', anchor='w', pady=(9, 0))
        self.log = ScrolledText(frame, width=30, height=4, state='disabled', wrap='word',
                                bg=NAVY, fg=INK, relief='flat', highlightthickness=0, font=font,
                                padx=9, pady=7, spacing3=4)
        self.log.pack(fill='both', expand=True)
        self.update_buttons()
        root.after(80, self.poll)

    def update_buttons(self):
        idle = self.thread is None
        waiting = self.ready and not self.viewer.busy
        ready = waiting and not self.refill
        self.viewer.take.config(state='normal' if not self.viewer.busy and (self.ready or idle) else 'disabled')
        self.connect.configure(text='로봇 연결' if idle else '연결 종료',
                               state='normal' if waiting or (idle and not self.viewer.busy) else 'disabled')
        for widget in self.modes:
            widget.configure(state='normal' if idle else 'disabled')
        self.save_multi.configure(state='normal' if waiting else 'disabled')
        for widget in (self.preview, self.close_check, self.save, self.reset, self.pallet_reset):
            widget.configure(state='normal' if ready else 'disabled')
        for view, button in zip(SCAN_LABELS, self.scans):
            allowed = (ready and (view not in wrist_scan.NEAR_VIEWS or self.upright)
                       and (not self.near or view == 'vertical_compact'))
            button.configure(state='normal' if allowed else 'disabled')
        self.multi.configure(state='normal' if ready and self.upright else 'disabled')
        for button in (self.load, self.multi_load):
            button.configure(state='normal' if ready and self.can_load else 'disabled')
        entries = self.pallet.entries
        number, count = series_batch(len(entries))
        self.batch_hint.configure(text=label_totals(entries))
        if self.pending:
            title = '버퍼 → 팔레트 재시도'
        elif self.refill and self.ready:
            number, count, retry = self.refill
            title = f'남은 {count}개 재시도' if retry else f'{count}개 공급 완료 · {number}차 시작'
        elif not count:
            title = '버퍼 이송 대기' if any(e.get('area') for e in entries) else '전체 적재 완료'
        elif self.ready and entries:
            title = f'전체 적재 · {number}차 {count}개 이어서'
        else:
            title = '전체 적재 중' if self.refill else '전체 적재 시작'
        once = min(BATCH_COUNT, SERIES_COUNT-len(entries))
        self.multi_batch.configure(text='전체 적재 종료' if self.refill else
                                   (f'{once}개 1회 적재' if once > 0 else '공급 종료'),
                                   state='normal' if waiting and (self.refill or self.can_batch) else 'disabled')
        allowed = self.can_batch or self.series_only or self.pending
        self.series.configure(text=title, state='normal' if waiting and allowed else 'disabled')
        center_title = '버퍼 → 팔레트' if self.pending else '이번 회차 적재'
        self.centered.configure(text=f'{center_title} · 상층 중앙 정렬 · 지지율 60% 이상',
                                state='normal' if waiting and (allowed or self.center_only) else 'disabled')

    def start(self):
        if self.viewer.busy:
            return
        if self.thread:
            if self.ready:
                self.disconnect()
            return
        self.commands = Queue()
        self.state.set('로봇과 팔레트 상태 확인 중')
        self.poses.clear()
        self.thread = Thread(target=worker, args=(self.speed.get(), self.inspection.get(), self.commands,
                                                  self.events, self.poses, self.virtual_dir, self.feed_type))
        self.update_buttons()
        self.thread.start()

    def confirm_pallet_reset(self):
        from tkinter import messagebox

        if self.ready and not self.viewer.busy and messagebox.askyesno(
                '팔레트 초기화',
                '실물 팔레트, F·N 버퍼와 그리퍼가 모두 비어 있습니까?\n\n'
                '초기화하면 전체 적재 기록과 MoveIt의 적재물 모델을 지웁니다.',
                icon='warning', default='no', parent=self.root):
            self.submit('pallet_reset')

    def submit(self, action):
        if not self.ready or self.viewer.busy:
            return
        if self.refill and action not in ('series_next', 'series_center', 'series_end', 'save_multi'):
            return
        if not self.refill and action in ('series_next', 'series_end'):
            return
        if action in ('multi', *wrist_scan.NEAR_VIEWS) and not self.upright:
            return
        if action in ('load', 'multi_load') and not self.can_load:
            return
        if action in ('drain', 'drain_center') and not self.pending:
            return
        if action == 'series_center' and not (self.can_batch or self.series_only or self.center_only):
            return
        if action == 'multi_batch' and not self.can_batch:
            return
        if action in ('series_start', 'series_next') and not (self.can_batch or self.series_only):
            return
        self.ready = False
        if action == 'multi_batch':
            count = min(BATCH_COUNT, SERIES_COUNT-len(self.pallet.entries))
            self.state.set(f'다각도 촬영과 최대 {count}개 연속 적재 중 · 접근 금지')
        elif action in ('series_start', 'series_next', 'series_center'):
            number, count = series_batch(len(self.pallet.entries))
            mode = '중앙 60%' if action == 'series_center' else '전체 적재'
            self.state.set(f'{mode} {number}차 · 최대 {count}개 · 작업 중 접근 금지')
        elif action in SCAN_LABELS:
            self.state.set(f'{SCAN_LABELS[action]} 이동 및 인식 중 · 접근 금지')
        else:
            self.state.set({'load': '실물 작업 진행 중 · 접근 금지', 'check': '정지 인식 중',
                            'close_check': '근접 윗면 윤곽 확인 중 · 이동 없음',
                            'reset': '스캔 초기화 중',
                            'pallet_reset': '팔레트 적재 기록 초기화 중',
                            'multi': '다각도 촬영 이동 중 · 접근 금지',
                            'multi_load': '다각도 촬영과 실물 적재 중 · 접근 금지',
                            'series_end': '전체 적재 종료 중 · 적재 기록 유지',
                            'drain': '버퍼 확인과 팔레트 이송 중 · 접근 금지',
                            'drain_center': '중앙 60% · 버퍼 이송 중 · 접근 금지',
                            'save_multi': '최근 다각도 원본 저장 중',
                            'save': '직전 3D 데이터 저장 중'}[action])
        self.update_buttons()
        self.commands.put((action, time.monotonic()))

    def disconnect(self):
        self.ready = False
        self.state.set('작업 연결 종료 중')
        self.update_buttons()
        self.commands.put(('quit', time.monotonic()))

    def close(self):
        if not self.thread:
            self.cell.shutdown(self.root.destroy)
        elif self.ready:
            self.closing = True
            self.disconnect()
        else:
            self.events.put(('log', '작업 중에는 창을 닫을 수 없습니다. 긴급 시 현장 정지 장치를 사용하세요.'))

    def poll(self):
        while not self.events.empty():
            kind, text = self.events.get_nowait()
            try:
                self.cell.observe(kind, text)
            except Exception:
                logging.exception('Ignored invalid cell display event')
            if kind in ('cell', 'blockers', 'returned'):
                continue
            if kind == 'pallet':
                self.pallet.set_board(*text)
                self.batch_hint.configure(text=label_totals(self.pallet.entries))
                continue
            if kind == 'placement':
                self.pallet.preview(text)
                continue
            if kind == 'yolo':
                self.camera.start(*text)
                continue
            if kind in ('clear', 'scene', 'done'):
                self.camera.clear()
                self.pallet.preview(None)
            if kind == 'clear':
                self.viewer.clear_task()
            if kind == 'scene':
                self.viewer.show_task(*text)
                continue
            if kind == 'close':
                self.viewer.show_close(*text)
                continue
            if kind in ('ready', 'observe', 'near', 'full', 'batch_only', 'refill', 'complete',
                        'pending', 'series_only', 'center_only', 'refill_center', 'done'):
                self.refill = None
                if kind in ('refill', 'refill_center'):
                    number, remaining, retry, text = text
                    self.refill = (number, remaining, retry)
                if kind == 'done':
                    self.thread.join()
                    self.thread = None
                    if self.closing:
                        self.cell.shutdown(self.root.destroy)
                        return
                self.ready = kind != 'done'
                self.near = kind == 'near'
                self.can_load = kind == 'ready'
                self.can_batch = kind in ('ready', 'batch_only', 'refill')
                self.series_only = kind == 'series_only'
                self.center_only = kind in ('center_only', 'refill_center')
                self.pending = kind == 'pending'
                self.upright = self.center_only or kind in (
                    'ready', 'full', 'batch_only', 'refill', 'complete', 'pending', 'series_only')
                self.state.set(text)
                self.update_buttons()
            self.log.configure(state='normal')
            self.log.insert('end', text + '\n')
            self.log.see('end')
            self.log.configure(state='disabled')
        self.camera.refresh()
        if self.thread and self.poses and self.cell.visible:
            self.cell.observe('arm', self.poses.pop())
        self.cell.flush()
        self.root.after(80, self.poll)


def main(*, speed='standard', inspection='yolo', connect=False, preview=Path('data/analysis/front_preview.json'),
         virtual_dir=None, feed_type=RealFeed):
    import tkinter as tk
    root = tk.Tk()
    panel = Panel(root, preview=preview, virtual_dir=virtual_dir, feed_type=feed_type)
    if feed_type.COMPETITION_POLICY:
        root.title('UR5e   |   실물 개선판   |   전체 적재 중앙 정렬 60%')
    if virtual_dir:
        root.title('가상 셀 (MuJoCo)   |   실물 아님   |   3D 인식과 적재')
    panel.speed.set(speed)
    panel.inspection.set(inspection)
    if connect:
        root.after_idle(panel.start)
    else:
        root.after(100, panel.viewer.refresh)
    root.mainloop()
