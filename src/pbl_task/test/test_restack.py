"""Replay geometry tests for the Dec 19 virtual pallet."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from pbl_task import ba_tip, packing, pick_demo as pd, restack, series_packing as sp, sim_restack, vertical_packing as vp


@pytest.fixture
def scene():
    data = json.loads((Path(__file__).parents[1]/'scenarios/dec19.json').read_text())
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
