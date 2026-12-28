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


@pytest.mark.parametrize('seed, count, temporary', [(None, 14, 4), (2, 15, 5), (8, 18, 6)])
def test_late_heavy_exchange_from_recorded_buffers(seed, count, temporary):
    board, waiting, stage = _scene('dec28', seed)
    items = {p.name: restack.placed_item(p) for p in board.placed}
    items.update({i.name: i for i in waiting})
    assert not sp.next_buffer(board, waiting, 6, normal=9, final=True)
    moves = restack.repair(board, list(reversed(waiting)), stage)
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
    moves = restack.repair(board, waiting, stage)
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
