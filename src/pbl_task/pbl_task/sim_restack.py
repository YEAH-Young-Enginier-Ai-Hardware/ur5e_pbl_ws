"""Plan and replay elevated repicks in the isolated virtual cell only.

Unlike a real pallet the simulator knows the exact source poses, including
the Z of each support. Never use this adapter to issue controller commands.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import math

from moveit_msgs.msg import AttachedCollisionObject, CollisionObject

from . import ba_tip, buffer_transfer, gripper, pick_demo as pd, real_vertical as rv, restack, series_packing as sp
from .packing import Pallet, Placement
from .real_pick import RealPick


def _end(plan):
    jt = plan.joint_trajectory
    return [jt.points[-1].positions[jt.joint_names.index(n)] for n in pd.ARM_JOINTS]


class NoTransfer(pd.Failure):
    """All compatible pickup orientations were rejected."""


def _plan(node, grasp, source, dest):
    x, y = source['x'], source['y']
    # The common attachment and transfer code expects a table-relative grasp.
    # Only the descent and lift at source need the elevated support plane.
    pickup = source['base'] + grasp.tcp_z - pd.TABLE_Z
    above = max(node.carry_height(grasp, 'pallet'), pickup + pd.APPROACH)
    gap = node.expected_gap(grasp.obj)
    payload = (rv.attachment(grasp), gripper.angle_for_gap(gap))
    angles = [grasp.yaw, grasp.yaw-math.pi]
    if grasp.obj.code == 'B4':
        angles += [grasp.yaw-math.pi/2, grasp.yaw+math.pi/2]
    if grasp.obj.shape == 'hex':
        # Only upright prisms have three interchangeable vertex pairs.
        angles += [grasp.yaw + i*math.pi/3 for i in (-1, 1, -2, 2)]
    if grasp.obj.shape == 'cylinder':
        angles += [grasp.yaw+i*math.pi/6 for i in range(1, 12) if i != 6]
    errors = []
    for angle in angles:
        grasp.yaw = angle
        high = pd.tool_pose(x, y, above, angle)
        q = node.solve_ik(high, True)
        if q is None or abs(q[5] - node.arm()[5]) > math.radians(node.cable_travel):
            continue
        try:
            down = node.plan_straight(pd.tool_pose(x, y, pickup, angle), True, 'pickup', start=q)
            node.check_arm_path(down.joint_trajectory, 'pickup', q)
            low = _end(down)
            node._check_strokes(grasp.obj.code, low, [], (gap,))
            lift = node.plan_straight(high, True, 'lift', start=low, payload=payload)
            node.check_arm_path(lift.joint_trajectory, 'lift', low)
            node.transfer_plan(replace(grasp, open_angle=dest.open_angle), dest,
                               preview=(high, _end(lift), payload))
            return q, high, pickup
        except (pd.BlockedDescent, pd.PathRejected) as exc:
            errors.append(f'{math.degrees(angle):.0f}° {exc}')
    raise NoTransfer(f'no transfer {grasp.obj.code}: {errors}')


def _source_grasp(entry, supply):
    p = entry['placement']
    obj = supply(entry, p['x'], p['y'])
    obj.accepted = True
    yaw = math.pi/2 if p['closing'] == 'y' else 0.
    return pd.Grasp(obj, yaw, p['open_angle'], pd.TABLE_Z+p['tcp_above_bottom'], None)


def _preview_recenter(node, moves, supply):
    """Check a buried normal base before committing to changes elsewhere.

    Project the preceding moves with the original collision IDs. Keep the
    simulator's saved entries, markers and joint feedback untouched.
    """
    records = {e['name']: e for e in node.saved}
    projected = {}
    for step in moves:
        e = records[step.name]
        if (step.name not in projected and not e.get('area') and e['label'] == 'N'
                and e['placement']['layer'] == step.site.layer == 1 and not step.temporary):
            break
        projected[step.name] = step.site
    else:
        return True

    def body(name, spot):
        record = records[name]
        return node.scene_object(record['scene_id'], record['shape'], spot, record['height'])

    updates = [body(n, spot) for n, spot in projected.items()]
    updates.append(CollisionObject(id=e['scene_id'], operation=CollisionObject.REMOVE))
    restore = [body(n, Placement(**records[n]['placement'])) for n in (*projected, step.name)]
    try:
        rv.RealVertical.apply_objects(node, updates)
        _plan(node, _source_grasp(e, supply), e['placement'], step.site)
        return True
    except NoTransfer as exc:
        node.status(f'재배치 전 {step.name} 경로 보류 · {exc}')
        return False
    finally:
        rv.RealVertical.apply_objects(node, restore)


def _move(node, step, supply):
    entry = next(e for e in node.saved if e['name'] == step.name)
    p, dest = entry['placement'], step.site
    node.status(f'재배치 {step.name} → {"공급대 임시" if step.temporary else str(dest.layer)+"층"} '
                f'({dest.x*1000:.1f}, {dest.y*1000:.1f}) mm')
    if any(step.name in e['placement']['on'] for e in node.saved):
        raise pd.Failure('cannot remove a supporting part')
    grasp = _source_grasp(entry, supply)
    source = entry['scene_id']
    node.virtual_gap = node.expected_gap(grasp.obj)
    node.set_gripper(grasp.open_angle, 'open')
    # Exclude only the picked part for a hypothetical contact and lift.
    # Restore it even on rejection, before moving the open hand above it.
    remove = CollisionObject(id=source, operation=CollisionObject.REMOVE)
    node.apply_objects([remove])
    try:
        q, high, pickup = _plan(node, grasp, p, dest)
    finally:
        node.apply_objects([node.scene_object(source, entry['shape'], Placement(**p), entry['height'])])
    node.move_to(q, 'above '+step.name)
    node.apply_objects([remove])
    node.straight(pd.tool_pose(p['x'], p['y'], pickup, grasp.yaw), True, 'descend')
    node.set_gripper(0., 'grasp')
    node.active = p['x'], p['y']
    node.straight(pd.tool_pose(p['x'], p['y'], pickup+.005, grasp.yaw), True, 'break contact')
    node.apply_objects([], [rv.attachment(grasp)])
    node.straight(high, True, 'lift')
    # Source and destination may have different neighbour clearances.
    if grasp.open_angle != dest.open_angle:
        node.status(f'{step.name} 해제 폭 {1000*gripper.gap_for_angle(dest.open_angle):.1f} mm')
        grasp.open_angle = dest.open_angle
    path, release, above = node.transfer_plan(grasp, dest)
    node.execute_straight(path, 'carry')
    node.straight(release, True, 'vertical release approach')
    node.set_gripper(grasp.open_angle, 'release')
    remove = CollisionObject(id=rv.HELD, operation=CollisionObject.REMOVE)
    node.apply_objects([], [AttachedCollisionObject(link_name=pd.TCP, object=remove)])
    if entry.get('area') in ('N', 'F'):
        node.buffers.remove(step.name)
    elif not entry.get('area'):
        node.pallet.remove(step.name)
    if step.temporary:
        entry['area'] = 'temp'
    else:
        entry.pop('area', None)
        node.pallet.add(step.name, entry['label'], dest, entry['height'], entry['shape'])
    entry['placement'] = asdict(dest)
    entry['scene_id'] = ('temp_' if step.temporary else 'pallet_')+step.name.replace('#', '_')
    node.saved.remove(entry)
    node.saved.append(entry)
    node.apply_objects([remove, node.scene_object(entry['scene_id'], entry['shape'], dest, entry['height'])])
    node.active = None
    node.save_pallet(node.saved)
    node.straight(above, True, 'vertical retreat')
    node.status(f'재배치 완료 {step.name}')


def _can_finish(node, entries, moves, *, first_only=False):
    """Preview the remaining buffer sequence in a temporary MoveIt scene.

    Use the same collision IDs so objects are present at exactly one site.
    The real simulator state file, markers and arm stay at the scan pose.
    """
    original = node.pallet
    board = deepcopy(original)
    items = {p.name: restack.placed_item(p) for p in original.placed}
    refs = {e['name']: buffer_transfer.reference(node, e) for e in entries if e.get('area')}
    items.update({name: pair[1] for name, pair in refs.items()})
    records = {e['name']: e for e in entries}
    counts = Counter(item.label for item in items.values())
    targets = dict(heavy=counts['H'], normal=counts['N'])
    # Only the final locations affect the remaining transfers.
    changed = {step.name: step.site for step in moves}
    for name in changed:
        if name in refs:
            del refs[name]
        else:
            board.remove(name)
    for name, site in sorted(changed.items(), key=lambda pair: pair[1].layer):
        item = items[name]
        board.add(name, item.label, site, item.height, item.shape)
    if board.check():
        return False

    restore = {}

    def project(name, site):
        e = records[name]
        key = e['scene_id']
        restore[key] = node.scene_object(key, e['shape'], Placement(**e['placement']), e['height'])
        return node.scene_object(key, e['shape'], site, e['height'])

    previous = {attr: getattr(node, attr, None) for attr in
                ('buffer_source', 'buffer_target', 'buffer_counts', '_preview_grasp', '_preview_skips')}
    node.pallet = board
    try:
        # Bypass only the marker mirror. The virtual collision world must
        # include the projected stacks during all subsequent previews.
        if changed:
            rv.RealVertical.apply_objects(node, [project(n, p) for n, p in changed.items()])
        while refs:
            move = sp.next_buffer(board, [i for _, i in refs.values()], final=True, **targets)
            if not move:
                node.status('이송 예측 · 남은 물체의 적재 공간 부족')
                return False
            item, site = move
            initial, _ = refs.pop(item.name)
            node.buffer_source = records[item.name]
            node.buffer_target, node.buffer_counts = site, targets
            # The saved closing axis need not be the best pickup yaw.
            obstacles = [initial.obj, *(other.obj for other, _ in refs.values())]
            grasp, reason = RealPick.plan_grasp(node, initial.obj, obstacles,
                                               minimum_tcp_z=ba_tip.min_tcp_z(pd.TABLE_Z))
            if not grasp:
                node.status(f'이송 예측 · {item.name} · {reason}')
                return False
            item = node.item(grasp, item.label)
            try:
                node.preview_delivery(grasp)
            except rv.NoSlotBeforePick as exc:
                node.status(f'이송 예측 · {item.name} · {exc}')
                return False
            skips = node._preview_skips[item.label, 'pallet']
            site = node.placement(item, skips)
            if site is None:
                return False
            board.add(item.name, item.label, site, item.height, item.shape)
            if first_only:
                return not board.check()
            rv.RealVertical.apply_objects(node, [project(item.name, site)])
        return not board.check()
    finally:
        node.pallet = original
        for attr, value in previous.items():
            setattr(node, attr, value)
        if restore:
            rv.RealVertical.apply_objects(node, list(restore.values()))


def _select_moves(node, waiting, stage):
    moves = restack.repair(node.pallet, waiting, stage)
    if not moves or not any(i.label == 'N' for i in waiting):
        return moves
    if _can_finish(node, node.saved, []):
        node.status('기존 배치에서 전량 이송 가능 · 재배치 생략')
        return []
    node.status('기존 배치에서 전량 이송 불가 · 재배치 후 운반 경로 비교')
    if not _can_finish(node, node.saved, moves):
        node.status('재배치 후에도 전량 이송 경로 미확보 · 기존 배치 유지')
        return []
    node.status(f'재배치 후 전량 이송 경로 확인 · 자동 재배치 {len(moves)}회')
    return moves


def run(node, supply):
    from . import sim_turn
    from .sim_feed import SimFeed

    if not isinstance(node, SimFeed) or node.enabled or node.staged or node.attached():
        raise pd.Failure('restacking requires an empty virtual staging area and gripper')
    waiting = [buffer_transfer.reference(node, e)[1] for e in node.saved if e.get('area')]
    stage = Pallet(*pd.CELL_LAYOUTS[node.cell_layout]['staging'], top=pd.TABLE_Z,
                   max_layers=1, fingers=node.FINGERS)
    moves = _select_moves(node, waiting, stage)
    plan = None
    if any(step.turn for step in moves[1:]):
        raise pd.Failure('only an initial turn can be previewed against the original scene')
    if moves and moves[0].turn:
        try:
            plan = sim_turn.preview(node, moves[0], supply)
        except NoTransfer as exc:
            node.status(f'자세 변경 보류 · 기존 방향 재탐색 · {exc}')
            moves = restack.repair(node.pallet, waiting, stage, reorient=False)
    if not moves:
        node.status('재배치 후보 없음 · 기존 버퍼 이송 검토')
        return
    if not _preview_recenter(node, moves, supply):
        node.status('받침 이동 경로 없음 · 재배치 시작 전 기존 배치 유지')
        return
    node.status(f"가상 재배치 {len(moves)}회 · 공급대 임시 이동 {sum(m.temporary for m in moves)}회 포함")
    if plan is not None:
        sim_turn.play(node, moves[0], plan)
        moves = moves[1:]
    for step in moves:
        _move(node, step, supply)
    if node.pallet.check() or any(e.get('area') == 'temp' for e in node.saved):
        raise pd.Failure('invalid pallet or temporary parts remaining')
    node.go_to_scan()
    node.pause(.3)
    node.require_scan()


def finish_competition(node, supply):
    """Only replay verified changes in a full virtual cell with no incoming parts."""
    from . import sim_turn
    from .sim_feed import SimFeed

    if (not isinstance(node, SimFeed) or node.enabled or not node.competition or node.staged
            or node.attached() or Counter(e['label'] for e in node.saved) != sp.LABEL_TARGETS):
        raise pd.Failure('competition recovery requires a complete, isolated virtual inventory')
    while node.buffers.placed:
        node.require_scan()
        node.require_empty()
        node.supply_scene()
        entries = [e for e in node.saved if e.get('area')]
        waiting = [buffer_transfer.reference(node, e)[1] for e in entries]
        regions = {e['name']: buffer_transfer.source_region(node, e) for e in entries}
        node.status(f'최종 재배치 검사 · 버퍼 {len(entries)}개')
        for step in restack.exposed_moves(node.pallet, waiting):
            if not _can_finish(node, node.saved, [step], first_only=True):
                continue
            try:
                _move(node, step, supply)
            except NoTransfer as error:
                node.status(f'재배치 경로 보류 · {error}')
                continue
            break
        else:
            for step in restack.buffer_turns(node.pallet, node.buffers, regions):
                try:
                    plan = sim_turn.preview(node, step, supply)
                except NoTransfer as error:
                    node.status(f'버퍼 자세 변경 보류 · {error}')
                    continue
                sim_turn.play(node, step, plan)
                break
            else:
                node.status('최종 재배치 · 검증된 추가 후보 없음')
                return
        node.go_to_scan()
        node.pause(.3)
        node.require_scan()
        if node.pallet.check() or node.buffers.check() or node.attached():
            raise pd.Failure('invalid state after competition recovery')
        # A new cycle requires actual progress, even if a turn was feasible.
        if not buffer_transfer.drain(node, sp.HEAVY_COUNT, node.status, final=True):
            return
