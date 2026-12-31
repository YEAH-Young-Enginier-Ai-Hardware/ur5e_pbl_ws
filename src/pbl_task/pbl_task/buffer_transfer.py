"""Reacquire a recorded temporary placement and move it onto the single pallet."""
from collections import Counter
import math

from pbl_cell.cell_layouts import PREVIOUS_N_X340
from pbl_interfaces.msg import DetectedObject
from pbl_perception import side_box
from pbl_perception.catalog import CATALOG, HEIGHT_TOLERANCE

from . import ba_tip, pick_demo as pd, real_vertical as rv, series_packing
from .real_pick import RealPick


# Per edge, in metres. Only for a fresh repick observation, never a placement.
BUFFER_OUTLINE_TOLERANCE = .015


def source_region(node, entry):
    """Resolve a saved pickup by its entire footprint, never move a recorded pose."""
    area = entry['area']
    active = node.areas[area]
    if area == 'N' and node.cell_layout == 'vertical_x340':
        x0, y0, x1, y1 = entry['placement']['box']
        for a, b, c, d in (active, PREVIOUS_N_X340):
            if a <= x0 < x1 <= b and c <= y0 < y1 <= d:
                return a, b, c, d
        raise pd.Failure(f"{entry['name']} 저장 위치가 신·구 N 버퍼 밖입니다.")
    return active


def reference(node, entry):
    """Reconstruct the nominal top for the wrist camera, never a blind pickup."""
    code, serial = entry['name'].split('#')
    area, site = entry['area'], entry['placement']
    shape = entry.get('stl_pose', entry['shape'])
    if (area not in ('N', 'F') or code not in CATALOG or not serial.isdecimal()
            or entry['scene_id'] != f'buffer_{area}_{code}_{serial}'
            or entry['label'] not in ('N', 'F', 'H', '?')
            or site['closing'] not in ('x', 'y') or site['layer'] != 1
            or abs(site['base']-pd.TABLE_Z) > 1e-6):
        raise pd.Failure('버퍼 기록과 실물 배치를 확인하세요.')
    obj = DetectedObject(code=code, shape=shape, accepted=True)
    part = side_box.part_of(obj)
    if (shape not in (CATALOG[code].shape, *side_box.POSES) or entry['shape'] != part.shape
            or not math.isclose(entry['height'], part.height, abs_tol=1e-6)):
        raise pd.Failure(f'{code} 버퍼 자세 기록 불일치')
    obj.height, obj.length, obj.width, obj.grasp_width = part.height, part.length, part.width, part.grip
    obj.yaw_symmetry = side_box.symmetry_of(obj)
    p = obj.pose.position
    p.x, p.y, p.z = float(site['x']), float(site['y']), pd.TABLE_Z + part.height
    yaw = math.pi/2 if site['closing'] == 'y' else 0.
    if part.shape == 'hex':
        yaw -= ba_tip.HEX_YAW_OFFSET
    obj.pose.orientation.z, obj.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
    grasp = pd.Grasp(obj, yaw, site['open_angle'], pd.TABLE_Z + site['tcp_above_bottom'], None)
    item = node.item(grasp, entry['label'])
    item.name = entry['name']
    dx, dy = item.along_closing/2, item.along_other/2
    if site['closing'] == 'y':
        dx, dy = dy, dx
    x0, x1, y0, y1 = source_region(node, entry)
    expected = (p.x-dx, p.y-dy, p.x+dx, p.y+dy)
    if (not (x0+dx <= p.x <= x1-dx and y0+dy <= p.y <= y1-dy)
            or any(abs(a-b) > 1e-6 for a, b in zip(expected, site['box'], strict=True))):
        raise pd.Failure(f'{code} 버퍼 크기 또는 위치 불일치')
    return grasp, item


def verify(node, entry, initial, *, neighbours=()):
    """Require a fresh, aligned depth silhouette, with its own height and obstacle measurements."""
    with node.close_detector(buffer=True) as client:
        if not .26 <= node.refine_height <= .34:
            raise pd.Failure('버퍼 손목 촬영 거리 확인 필요')
        node.move_for_close(initial)
        seen = node.capture_at_rest(client=client, target=initial.obj)
    # Only the perception service's copy of the request carries the buffer flag.
    index, problem = rv.close_match(initial.obj, seen, node.close_entries, node.refine_match, buffer=True)
    if problem or index is None:
        raise pd.Failure(f"{entry['name']} 버퍼 재확인 실패 · {problem}")
    obj = seen[index]
    info = node.close_entries[index]['close']
    if (info.get('method') != 'top_iou' or not info.get('aligned') or info.get('reclassified')
            or info.get('clearance_error') or obj.code != initial.obj.code or obj.shape != initial.obj.shape
            or not abs(info.get('buffer_dz', math.inf)) <= HEIGHT_TOLERANCE
            or not abs(obj.grasp_width-initial.obj.grasp_width) <= .001):
        raise pd.Failure(f"{entry['name']} 버퍼 실측 자세 또는 장애물 확인 실패")
    x0, x1, y0, y1 = source_region(node, entry)
    excess = 0.
    for x, y in pd.outline(obj):
        if not (math.isfinite(x) and math.isfinite(y)):
            raise pd.Failure(f"{entry['name']} 버퍼 실측 외곽 좌표 오류")
        excess = max(excess, x0-x, x-x1, y0-y, y-y1)
    if excess > 0:
        message = (f"{entry['name']} · {entry['area']} 버퍼 실측 외곽 이탈 {excess*1000:.2f} mm"
                   f" · 허용 {BUFFER_OUTLINE_TOLERANCE*1000:.0f} mm")
        if excess > BUFFER_OUTLINE_TOLERANCE + 1e-9:
            raise pd.Failure(message + ' 초과')
        node.status(message + ' 이내 · 간섭 검사 진행')
    # Match against the complete observation first. Use the same closed-world
    # policy as supply only for the subsequent lift and finger checks.
    obstacles = seen
    if node.closed_world:
        obstacles = [other for _, other in rv.collision_supply(seen, closed_world=True)]
        # A close view can report a neighbouring buffered part as residual
        # columns. Retain its recorded body independently of the depth filter.
        obstacles.extend(neighbours)
        residuals, duplicates = rv.closed_world_excluded(seen)
        message = (f"{entry['area']} 버퍼 · 닫힌 세계 · 잔여 칸·조각 {residuals}개 · "
                   f"중복 {duplicates}개 충돌 검사 제외 · 다른 버퍼 물체 {len(neighbours)}개 유지")
        node.get_logger().info(message)
        node.status(message)
    if rv.lift_blocked(obj, obstacles):
        raise pd.Failure(rv.LIFT_COLLISION_REASON)
    # The staging-area check in RealVertical.plan_grasp applies only to supply picks.
    # Here the source is bounded by the verified buffer, with the same B_A and IK checks.
    minimum = ba_tip.min_tcp_z(pd.TABLE_Z + max(0., info['buffer_dz']))
    grasp, reason = RealPick.plan_grasp(node, obj, obstacles, minimum_tcp_z=minimum)
    if grasp is None and (reason in (pd.FINGER_COLLISION_REASON, pd.GRASP_IK_REASON)
                          or (node.COMPETITION_POLICY and reason.startswith(pd.GRASP_J6_PREFIX))):
        raise pd.BlockedDescent(reason)
    if grasp is None:
        raise pd.Failure(f"{entry['name']} 버퍼 파지 불가 · {reason}")
    return grasp


def drain(node, heavy, progress, *, final):
    """Replan after each successful release. No automatic retry on a motion or vision fault."""
    moved = 0
    deferred = set()
    # final=True also means "try to free a slot" midway through supply.
    complete = len(node.saved) == series_packing.SERIES_COUNT
    if getattr(node.pallet, 'scan_pending', None) is not None:
        node.pallet.scan_pending = not complete
    normal = series_packing.NORMAL_COUNT
    allow_final_fallback = False
    if complete:
        final = True
        counts = Counter(e['label'] for e in node.saved)
        heavy, normal = counts['H'], counts['N']
        allow_final_fallback = not node.COMPETITION_POLICY or counts != series_packing.LABEL_TARGETS
        policy = 'H·N 우선 이송 후 남은 자리에 F 배치' if allow_final_fallback else 'H·N 적재 완료 후 F 이송'
        progress(f"공급 완료 · 기록 기준 H {heavy} · N {normal} · F {counts['F']} · ? {counts['?']} · {policy}")
    while True:
        series_packing.update_cap(node.pallet, node.saved)
        waiting = {e['name']: e for e in node.saved if e.get('area') in ('F', 'N')}
        if not waiting:
            return moved
        node.require_scan()
        if (node.buffers.check() or node.pallet.check()
                or {p.name for p in node.buffers.placed} != set(waiting)):
            raise pd.Failure('버퍼와 팔레트 기록 확인 필요')
        refs = {name: reference(node, e) for name, e in waiting.items()}
        # A deferred part is still a physical neighbour. Only exclude it from
        # selection until a successful transfer changes the scene.
        candidates = [item for name, (_, item) in refs.items()
                      if name not in deferred and item.label != '?']
        targets = dict(heavy=heavy, normal=normal)
        move = series_packing.next_buffer(node.pallet, candidates, final=final, **targets)
        # Keep the original final fallback for the standard panel and mismatched records.
        if allow_final_fallback and not move:
            # A floor-only H may have no site. Try remaining N on free floor
            # space, then F on usable supports. Never relabel a blocked H.
            targets = dict(heavy=series_packing.heavy_on_deck(node.pallet),
                           normal=series_packing.normal_on_pallet(node.pallet))
            for label in ('N', 'F'):
                group = [it for it in candidates if it.label == label]
                if group and (targets['heavy'] < heavy or targets['normal'] < normal):
                    move = series_packing.next_buffer(node.pallet, group, final=True, **targets)
                    if move:
                        progress(f'H·N 우선 배치 한계 · 남은 자리에 {label} 이송 검토')
                        break
        # Searching transfer orders can outlast a joint-state update.
        node.pause(.1)
        node.require_scan()
        if not move:
            if deferred:
                progress(f"버퍼 접근·파지 보류 {', '.join(sorted(deferred))} · "
                         "현재 이송 가능한 다른 물체 없음 · 버퍼 기록 유지")
                return moved
            held_f = sum(e['label'] == 'F' for e in waiting.values())
            locked = held_f and not allow_final_fallback and not series_packing.fragile_ready(node.pallet, heavy, normal)
            if locked:
                progress(f"취급주의 F {held_f}개 버퍼 유지 · 팔레트 1층 H "
                         f"{series_packing.heavy_on_deck(node.pallet)}/{heavy} · "
                         f"N {series_packing.normal_on_pallet(node.pallet)}/{series_packing.NORMAL_COUNT} · "
                         "H·N 적재 완료 후 이송")
                if held_f == len(waiting):
                    return moved
            progress(f'버퍼 {len(waiting)}개 대기 · 현재 옮길 수 있는 팔레트 자리 없음' if final else
                     f'버퍼 {len(waiting)}개 임시 보관 · 다음 묶음에서 다시 배치 계산')
            if final:
                placed_h = series_packing.heavy_on_deck(node.pallet)
                for name, entry in waiting.items():
                    if locked and entry['label'] == 'F':
                        continue
                    if not allow_final_fallback and entry['label'] == 'N' and placed_h < heavy:
                        reason = f'1층 H {placed_h}/{heavy} · N은 1층 대기 중 · 조건을 만족하는 상층 없음'
                    elif entry['label'] == '?':
                        reason = '라벨 미확인 · 기존 버퍼 위치 유지'
                    elif entry['label'] == 'H':
                        reason = '1층에 놓을 공간 또는 그리퍼 여유 부족'
                    else:
                        reason = '바닥과 상층에 지지·간격·그리퍼 조건을 모두 만족하는 자리 없음'
                    progress(f"{name} ({entry['label']}) · {reason}")
            return moved
        item, target = move
        entry = waiting[item.name]
        node.supply_scene()
        progress(f'버퍼 재검증 · {item.name} ({item.label}) → 팔레트 {target.layer}층 후보')
        node.moving_cycle = True
        node.buffer_source = entry
        node.buffer_target = target
        node.buffer_counts = targets
        try:
            neighbours = [other.obj for name, (other, _) in refs.items() if name != item.name]

            def prepare(candidate):
                if node.placement(node.item(candidate, item.label)) is None:
                    raise rv.NoSlotBeforePick('버퍼 재검증 후 배치 후보 없음')
                node.check_closed_grasp(candidate)
                node.preview_delivery(candidate)
                node.require_empty()
                node.supply_scene()
                node.destination = 'pallet'

            try:
                grasp = verify(node, entry, refs[item.name][0], neighbours=neighbours)
                grasp = node.pick_with_fallback(grasp, prepare, buffer_id=entry['scene_id'])
            except (pd.BlockedBufferApproach, pd.BlockedDescent, rv.NoSlotBeforePick,
                    rv.NoDescentBeforePick) as error:
                # A successful camera approach requires an empty return.
                # Execution, feedback and perception failures must propagate.
                if not isinstance(error, pd.BlockedBufferApproach):
                    node.require_empty()
                    node.go_to_scan()
                    node.pause(.3)
                node.require_scan()
                deferred.add(item.name)
                progress(f'{item.name} 버퍼 이송 보류 · {error} · 다른 버퍼 물체 우선 검토')
                continue
            node.deliver(grasp, item.label, from_buffer=entry)
            node.go_to_scan()
        finally:
            node.buffer_source = None
            node.buffer_target = None
            node.buffer_counts = None
            node.moving_cycle = False
        node.pause(.3)
        node.require_scan()
        node.supply_scene()
        if (node.pallet.check() or node.buffers.check() or len(node.buffers.placed) != len(waiting)-1
                or node.saved[-1]['name'] != item.name or node.saved[-1].get('area')):
            raise pd.Failure('버퍼 이송 후 기록 불일치')
        moved += 1
        deferred.clear()
        progress(f'{item.name} 버퍼 이송 완료 · 팔레트 {len(node.pallet.placed)}개')
