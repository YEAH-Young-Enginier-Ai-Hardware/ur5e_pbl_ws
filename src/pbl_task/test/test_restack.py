"""Replay geometry tests for the virtual pallet snapshots."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from pbl_task import ba_tip, packing, pick_demo as pd, restack, series_packing as sp, sim_restack, vertical_packing as vp


@pytest.fixture
def scene():
    return _scene("dec19")


def _scene(scenario, seed=None):
    data = json.loads((Path(__file__).parents[1]/f'scenarios/{scenario}.json').read_text())
    if seed is not None:
        from pbl_task.sim_feed import offset_snapshot
        data = offset_snapshot(data, seed, 3, 3)
    board = packing.Pallet(*data['pallet'], top=data['top'], fingers=ba_tip, carry_support=.82)
    board.centered_60 = True
    stage = packing.Pallet(*pd.CELL_LAYOUTS['vertical_x340']['staging'], top=pd.TABLE_Z,
                           max_layers=1, fingers=ba_tip)
    waiting = []
    for e in data['placed']:
        part = packing.Placed(e['name'], e['label'], packing.Placement(**e['placement']),
                              e['height'], shape=e['shape'])
        if e.get('area'):
            waiting.append(restack.placed_item(part))
        else:
            board.add(part.name, part.label, part.placement, part.height, part.shape)
    return board, waiting, stage


@pytest.mark.parametrize('heavy', [6, 8])
def test_repair_moves_only_uncovered_parts_and_restores_staging(scene, heavy):
    board, waiting, stage = scene
    if heavy == 6:
        waiting = [replace(i, label='N') if i.label == 'H' else i for i in waiting]
    items = {p.name: restack.placed_item(p) for p in board.placed}
    items.update({i.name: i for i in waiting})
    moves = restack.repair(board, waiting, stage)
    assert len(board.placed) == 17 and len(waiting) == 5 and not stage.placed
    for move in moves:
        item, spot = items[move.name], move.site
        assert item.label != 'F'
        assert item.label != 'H' or spot.layer == 1
        assert not any(move.name in p.placement.on for p in board.placed)
        if item in waiting:
            waiting.remove(item)
        else:
            src = stage if any(p.name == move.name for p in stage.placed) else board
            src.remove(move.name)
        dst = stage if move.temporary else board
        if spot.layer > 1:
            parent, = spot.on
            q = next(p.placement for p in board.placed if p.name == parent)
            assert (spot.x, spot.y) == (q.x, q.y)
            assert vp.verified_support(board, item, spot, nominal_min=.60, shifted_min=.60) >= .60
        dst.add(item.name, item.label, spot, item.height, item.shape)
        assert not board.check() and not stage.check()
    assert not stage.placed and sp.heavy_on_deck(board) == heavy
    assert sorted(i.label for i in waiting) == ['F']*3
    while waiting:
        item, spot = sp.next_buffer(board, waiting, heavy, final=True, normal=18-heavy)
        waiting.remove(item)
        board.add(item.name, item.label, spot, item.height, item.shape)
    assert len(board.placed) == 22 and not board.check()
    assert {p.name: p.label for p in board.placed} == {i.name: i.label for i in items.values()}


@pytest.mark.parametrize('previews, repair', [([True], False), ([False, False], False), ([False, True], True)])
def test_corrected_normals_restack_only_if_routes_improve(scene, monkeypatch, previews, repair):
    board, waiting, stage = scene
    waiting = [replace(i, label='N') if i.label == 'H' else i for i in waiting]
    node = NS(pallet=board, saved=[], status=Mock())
    preview = Mock(side_effect=previews)
    monkeypatch.setattr(sim_restack, '_can_finish', preview)
    moves = sim_restack._select_moves(node, waiting, stage)
    assert bool(moves) == repair
    assert preview.call_count == len(previews)
    assert preview.call_args_list[0].args[2] == []
    assert len(board.placed) == 17 and not stage.placed
    assert not restack.repair(board, [i for i in waiting if i.label == 'N'], stage)


def test_preview_restores_scene_on_service_failure(scene, monkeypatch):
    board, waiting, stage = scene
    waiting = [replace(i, label='N') if i.label == 'H' else i for i in waiting]
    entries = json.loads((Path(__file__).parents[1]/'scenarios/dec19.json').read_text())['placed']
    refs = {i.name: (NS(obj=i), i) for i in waiting}
    node = NS(pallet=board, buffer_source=None, buffer_counts=None, buffer_target=None,
              scene_object=lambda key, shape, spot, height: (key, spot),
              item=lambda grasp, label: grasp.obj, preview_delivery=Mock(side_effect=pd.Failure('timeout')))
    monkeypatch.setattr(sim_restack.buffer_transfer, 'reference', lambda n, e: refs[e['name']])
    monkeypatch.setattr(sim_restack.RealPick, 'plan_grasp', lambda n, obj, *a, **kw: (NS(obj=obj), ''))
    apply = Mock()
    monkeypatch.setattr(sim_restack.rv.RealVertical, 'apply_objects', apply)
    moves = restack.repair(board, waiting, stage)
    with pytest.raises(pd.Failure, match='timeout'):
        sim_restack._can_finish(node, entries, moves)
    assert node.pallet is board and node.buffer_source is node.buffer_target is node.buffer_counts is None
    projected, restored = (dict(call.args[1]) for call in apply.call_args_list)
    assert projected.keys() == restored.keys() and projected != restored
    assert restored == {e['scene_id']: packing.Placement(**e['placement']) for e in entries
                        if e['name'] in {m.name for m in moves}}


def test_repair_requires_centered_mode_two_arrivals_and_empty_stage(scene):
    board, waiting, stage = scene
    board.centered_60 = False
    assert not restack.repair(board, waiting, stage)
    board.centered_60 = True
    assert not restack.repair(board, [i for i in waiting if i.label != 'H'], stage)
    item = waiting[0]
    site = restack.site(stage, item, .57, -.13, 'x')
    stage.add(item.name, item.label, site, item.height, item.shape)
    assert not restack.repair(board, waiting, stage)
    assert len(board.placed) == 17 and len(stage.placed) == 1


@pytest.mark.parametrize('seed, count, temporary', [(None, 14, 4), (2, 15, 5), (8, 18, 6), (3, 16, 5), (5, 16, 5)])
def test_late_heavy_exchange_from_recorded_buffers(seed, count, temporary):
    board, waiting, stage = _scene('dec28', seed)
    items = {p.name: restack.placed_item(p) for p in board.placed}
    items.update({i.name: i for i in waiting})
    assert not sp.next_buffer(board, waiting, 6, normal=9, final=True)
    moves = restack.repair(board, list(reversed(waiting)), stage, reorient=seed != 8)
    if seed in (3, 5):
        assert not restack.repair(board, waiting, stage, reorient=False)
        step = moves[0]
        assert step.name == 'H1#14' and step.turn.source_pose == 'hex_side'
        assert step.turn.target_pose == 'hex' and step.turn.transverse
        assert step.site.on == ['C2#6']
        assert step.turn.item.height == pytest.approx(.070)
        assert sum(m.name == step.name for m in moves) == 2
    else:
        assert not any(m.turn for m in moves)
    assert len(board.placed) == 19 and not stage.placed
    assert len(moves) == count and sum(m.temporary for m in moves) == temporary
    destinations = {m.name: m.site for m in moves}
    if seed is None:
        assert max(q.layer for q in destinations.values()) == 3
        assert destinations['B2#22'].on == ['H1#21']
        assert destinations['B1#8'].on == ['C2#6']
    if seed == 2:
        assert destinations['B4#9'].on == ['C3#1']
        assert destinations['C4#17'].on == ['B4#13']
    if seed == 8:
        assert destinations['B2#20'].on == ['H2#18']
        assert destinations['H2#18'].layer == 1
    for move in moves:
        if move.turn:
            items[move.name] = move.turn.item
        item, spot = items[move.name], move.site
        assert item.label != '?'
        assert item.label != 'H' or spot.layer == 1
        if item in waiting:
            if item.label == 'F':
                assert sp.fragile_ready(board, heavy=6, normal=9)
            waiting.remove(item)
        else:
            src = stage if any(p.name == move.name for p in stage.placed) else board
            src.remove(move.name)
        dst = stage if move.temporary else board
        assert spot == restack.site(dst, item, spot.x, spot.y, spot.closing,
                                    parent=spot.on[0] if spot.on else None)
        if spot.layer > 1:
            assert len(spot.on) == 1
            assert vp.verified_support(board, item, spot, nominal_min=.60, shifted_min=.60) >= .60
        dst.add(item.name, item.label, spot, item.height, item.shape)
        assert not board.check() and not stage.check() and len(stage.placed) <= 4
    assert not waiting and not stage.placed
    assert len(board.placed) == 22 and sp.heavy_on_deck(board) == 6
    assert {p.name: p.label for p in board.placed} == {i.name: i.label for i in items.values()}


def test_late_heavy_incomplete_plan_leaves_both_maps_untouched():
    board, waiting, stage = _scene('dec28')
    oversized = [replace(i, along_other=.4) if i.label == 'F' else i for i in waiting]
    assert not restack.repair(board, oversized, stage)
    assert len(board.placed) == 19 and not stage.placed
    board.centered_60 = False
    assert not restack.repair(board, waiting, stage)


def test_recenter_path_rejection_restores_scene_before_any_transfer(monkeypatch):
    from pbl_task.sim_feed import supply, offset_snapshot
    data = json.loads((Path(__file__).parents[1]/'scenarios/dec28.json').read_text())
    saved = offset_snapshot(data, 1, 3, 3)['placed']
    for e in saved:
        e['scene_id'] = e['name']
    board, waiting, stage = _scene('dec28', 1)
    moves = restack.repair(board, waiting, stage, reorient=False)
    node = NS(saved=saved, status=Mock(), scene_object=lambda key, shape, spot, height: (key, spot))
    apply = Mock()
    monkeypatch.setattr(sim_restack.rv.RealVertical, 'apply_objects', apply)
    plan = Mock(side_effect=sim_restack.NoTransfer('pickup'))
    monkeypatch.setattr(sim_restack, '_plan', plan)
    assert not sim_restack._preview_recenter(node, moves, supply)
    assert plan.call_args.args[1].obj.code == 'H2'
    assert len(apply.call_args_list) == 2
    restored = dict(apply.call_args.args[1])
    assert 'H2#18' in restored and 'B2#20' in restored
    for e in saved:
        if e['name'] in restored:
            assert restored[e['name']] == packing.Placement(**e['placement'])
    assert len(board.placed) == 19 and not stage.placed


def test_quarter_turn_preserves_box_dimensions_and_rejects_low_release():
    from pbl_perception import side_box
    from pbl_task import sim_turn
    import numpy as np

    spot = packing.Placement(0., 0., 'x', .1, 2, 1., (0., 0., .045, .070))
    box = packing.Placed('B1#1', 'N', spot, .040)
    turn, = restack._turns(box)
    assert turn.source_pose == 'box' and turn.target_pose == side_box.LENGTH
    assert not turn.transverse
    assert (turn.item.along_closing, turn.item.along_other, turn.item.height) == pytest.approx(
        (.040, .045, .070))
    frames = list(sim_turn._frames(restack.Move(box.name, spot, False, turn), .045))
    assert len(frames) == 4
    for frame in frames:
        assert np.linalg.det(frame) == pytest.approx(1.)
        assert abs(frame[2, 2]) == abs(frame[1, 1]) == 1.
    for bad in (replace(box, label='?'), replace(box, label='H'), replace(box, name='B4#4'),
                replace(box, height=.046), replace(box, shape='cylinder')):
        assert not list(restack._turns(bad))
    # A reverse turn onto the short side would trap the 60 mm pads.
    tall = replace(box, height=.070, placement=replace(spot, box=(0., 0., .040, .045)))
    assert not list(restack._turns(tall))


def test_turn_preview_restores_original_scene_if_no_ik(monkeypatch):
    from pbl_task import sim_turn
    from pbl_task.sim_feed import supply, offset_snapshot

    data = json.loads((Path(__file__).parents[1]/'scenarios/dec28.json').read_text())
    saved = offset_snapshot(data, 3, 3, 3)['placed']
    board, waiting, stage = _scene('dec28', 3)
    step = restack.repair(board, waiting, stage)[0]
    old = next(e for e in saved if e['name'] == step.name)
    node = NS(saved=saved, scene_object=lambda key, shape, spot, height: NS(id=key, shape=shape, height=height),
              expected_gap=Mock(return_value=.066), solve_ik=Mock(return_value=None),
              carry_height=Mock(return_value=.35))
    apply = Mock()
    monkeypatch.setattr(sim_restack.rv.RealVertical, 'apply_objects', apply)
    with pytest.raises(sim_restack.NoTransfer):
        sim_turn.preview(node, step, supply)
    assert node.solve_ik.call_count == 2
    body, = apply.call_args.args[1]
    assert body.id == old['scene_id'] and body.shape == 'box' and body.height == .052
    assert old['stl_pose'] == 'hex_side'


def test_turn_checks_projected_height_and_centre_before_regrip():
    from copy import deepcopy
    from pbl_task import sim_turn
    from pbl_task.real_pick import RealPick

    step = restack.repair(*_scene('dec28', 3))[0]
    expected = RealPick.scene_object(None, 'cap', 'hex', step.site, step.turn.item.height)
    body = deepcopy(expected)
    node = Mock()
    node.wait.return_value.scene.world.collision_objects = [body]
    # MoveIt can express the centre as the sum of object and primitive offsets.
    body.pose.position.z = .1
    body.primitive_poses[0].position.z -= .1
    sim_turn._verify(node, expected)
    body.primitives[0].dimensions[0] = .052
    with pytest.raises(pd.Failure, match='planned pose'):
        sim_turn._verify(node, expected)
    body.primitives[0].dimensions[0] = .070
    body.pose.position.z += .01
    with pytest.raises(pd.Failure, match='planned pose'):
        sim_turn._verify(node, expected)
    node.wait.return_value.scene.world.collision_objects = []
    with pytest.raises(pd.Failure, match='missing'):
        sim_turn._verify(node, expected)


@pytest.mark.parametrize('seed', [15, 17, 33, 39, 40, 70, 89, 25, 36, 72, 79])
def test_dec28_shorter_exchange_and_release_clearance(seed):
    """Seven blocked exchanges and four formerly unstable final stacks."""
    from pbl_task import gripper

    board, waiting, stage = _scene('dec28', seed)
    items = {p.name: restack.placed_item(p) for p in board.placed}
    items.update({i.name: i for i in waiting})
    moves = restack.repair(board, waiting, stage)
    assert moves and len(board.placed) == 19 and not stage.placed
    destinations = {m.name: m.site for m in moves}
    assert destinations['B4#13'].layer == 1
    if seed in (25, 36, 72, 79):
        assert destinations['H1#21'].on == ['B2#22']
        assert destinations['B1#8'].on == ['C2#6']
    else:
        assert gripper.gap_for_angle(destinations['B4#13'].open_angle) == pytest.approx(
            .084 if seed == 70 else .082)
    if seed == 70:
        assert destinations['B4#13'].x > destinations['C3#1'].x
        assert gripper.gap_for_angle(destinations['C4#17'].open_angle) == pytest.approx(.090)
    for move in moves:
        item = move.turn.item if move.turn else items[move.name]
        assert item.label != '?' and (item.label != 'H' or move.site.layer == 1)
        if item in waiting:
            waiting.remove(item)
        else:
            src = stage if any(p.name == item.name for p in stage.placed) else board
            assert not any(item.name in p.placement.on for p in src.placed)
            src.remove(item.name)
        q = move.site
        if q.open_angle != item.open_angle:
            assert gripper.gap_for_angle(q.open_angle) >= item.along_closing + 2*(ba_tip.LIP_INSET+.002)-1e-9
        items[item.name] = item = replace(item, open_angle=q.open_angle)
        dst = stage if move.temporary else board
        checked = restack.site(dst, item, q.x, q.y, q.closing, parent=q.on[0] if q.on else None)
        assert checked is not None and checked.box == pytest.approx(q.box, abs=1e-12)
        assert replace(checked, box=q.box) == q
        dst.add(item.name, item.label, q, item.height, item.shape)
        assert not board.check() and not stage.check() and len(stage.placed) <= 4
    assert not waiting and not stage.placed
    assert len(board.placed) == 22 and sp.heavy_on_deck(board) == 6
    assert max(p.height+p.placement.base for p in board.placed) == pytest.approx(.305)
    assert sum(p.placement.layer >= 4 for p in board.placed) == 1


@pytest.mark.parametrize('seed', [41, 53, 78])
def test_dec28_invalid_input_does_not_trigger_restacks(seed):
    board, waiting, stage = _scene('dec28', seed)
    assert board.check()
    assert not restack.repair(board, waiting, stage)
    assert not stage.placed and len(board.placed) == 19


def test_plan_previews_release_opening_without_changing_source_pick(monkeypatch):
    from pbl_task import gripper

    board, waiting, stage = _scene('dec28', 15)
    dest = next(m.site for m in restack.repair(board, waiting, stage) if m.name == 'B4#13')
    assert gripper.gap_for_angle(dest.open_angle) == pytest.approx(.082)
    grasp = pd.Grasp(NS(code='B4', shape='box'), 0., gripper.OPEN_ANGLE, .03, None)
    node = Mock(cable_travel=180.)
    node.arm.return_value = node.solve_ik.return_value = [0.]*6
    node.carry_height.return_value = .35
    node.expected_gap.return_value = .072
    monkeypatch.setattr(sim_restack.rv, 'attachment', lambda g: None)
    monkeypatch.setattr(sim_restack, '_end', lambda p: [0.]*6)
    sim_restack._plan(node, grasp, dict(x=.1, y=.345, base=pd.TABLE_Z), dest)
    assert node.transfer_plan.call_args.args[0].open_angle == dest.open_angle
    assert grasp.open_angle == gripper.OPEN_ANGLE


def test_competition_recovery_requires_virtual_empty_source_and_complete_inventory():
    from pbl_task.sim_feed import SimFeed
    node = SimFeed.__new__(SimFeed)
    node.enabled, node.competition = True, True
    with pytest.raises(pd.Failure, match='isolated'):
        sim_restack.finish_competition(node, None)
    node.enabled, node.staged = False, {'staged': True}
    with pytest.raises(pd.Failure, match='isolated'):
        sim_restack.finish_competition(node, None)
    node.staged, node.attached, node.saved = {}, Mock(return_value=set()), []
    with pytest.raises(pd.Failure, match='isolated'):
        sim_restack.finish_competition(node, None)


def competition_deck():
    board = packing.Pallet(.19, .49, .3, .5, top=.025, fingers=ba_tip, carry_support=.82)
    board.centered_60 = True
    sp.start_series(board, 22)
    for i, (x, y) in enumerate(((.25, .45), (.34, .45), (.43, .45), (.23, .34), (.45, .34))):
        part = packing.Item(f'B4#{i}', 'H', .066, .066, .070, 0., .034)
        spot = sp.exact_site(board, part, x, y, 'y')
        assert spot
        board.add(part.name, part.label, spot, part.height)
    return board


def test_exposed_move_releases_a_centre_without_disturbing_other_stacks():
    board = competition_deck()
    top = packing.Item('C1#6', 'N', .05, .05, .08, 0., .04, 'cylinder')
    spot = sp.exact_site(board, top, 0., 0., 'y', board.placed[0])
    board.add(top.name, top.label, spot, top.height, top.shape)
    arrival = packing.Item('C2#7', 'N', .064, .064, .06, 0., .03, 'cylinder')
    original = board.height.copy()
    steps = list(restack.exposed_moves(board, [arrival]))
    assert steps and all(s.name == top.name and s.site.on != spot.on for s in steps)
    assert (board.height == original).all() and board.placed[-1].placement == spot
    assert not list(restack.exposed_moves(board, [replace(arrival, label='F')]))


def test_turn_rechecks_buffer_bounds_and_does_not_modify_current_pose():
    board = competition_deck()
    buffers = packing.Pallet(.0, .3, .0, .2, top=pd.TABLE_Z, fingers=ba_tip,
                             max_layers=1, check_repick=True, keep_grip=True)
    from pbl_perception import side_box
    model = side_box.posed('H3', side_box.HEX_SIDE)
    part = packing.Item('H3#6', 'N', model.width, model.length, model.height, 0., .023)
    spot = sp.exact_site(buffers, part, .15, .10, 'y')
    buffers.add(part.name, part.label, spot, part.height)
    turns = list(restack.buffer_turns(board, buffers, {part.name: (0., .3, 0., .2)}))
    assert turns and all(s.turn.target_pose == 'hex' for s in turns)
    assert not list(restack.buffer_turns(board, buffers, {part.name: (.14, .16, 0., .2)}))
    assert buffers.placed[0].placement == spot and buffers.placed[0].shape == 'box'
