"""Tests run without starting MoveIt or a simulator."""
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

from launch import LaunchContext
from pbl_cell.cell_layouts import LAYOUTS
from pbl_task import gripper, pick_demo as pd
import pytest

from pbl_forward_sim.feed import FAMILY, FeedPick, centred
from pbl_forward_sim.forward_pick import CELL, ForwardPick


def make_task():
    task = FeedPick.__new__(FeedPick)
    task.cell_layout = CELL
    task.label_camera = object()
    task.flow = 'sort'
    task.pallet = pd.Pallet(*LAYOUTS[CELL]['pallet'], top=pd.PALLET_TOP)
    task.areas = LAYOUTS[CELL]['buffers']
    regions = list(task.areas.values())
    bounds = [fn(values) for fn, values in zip((min, max, min, max), zip(*regions))]
    task.buffers = pd.Pallet(*bounds, top=0., max_layers=1, keep_grip=True,
                             check_repick=True, fill='rows')
    return task


def grip(code):
    it = pd.CATALOG[code]
    angle = gripper.angle_for_gap(min(gripper.MAX_GAP, it.width+.016))
    z = max(pd.TIP_CLEARANCE, it.height-.003-gripper.PAD_LENGTH)
    z += gripper.tip_for_angle(gripper.angle_for_gap(it.width))
    return SimpleNamespace(obj=SimpleNamespace(code=code), open_angle=angle, tcp_z=z)


def test_batch_launch_keeps_feed_and_budget(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', '94')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    launch = runpy.run_path(str(Path(__file__).parents[1]/'launch/forward_pick.launch.py'))
    context = LaunchContext()
    for action in launch['generate_launch_description']().entities[:-1]:
        action.execute(context)
    args = context.launch_configurations
    assert (args['layout'], args['max_picks'], args['pallet_inset_mm']) == ('feed', '18', '0')
    monkeypatch.setitem(launch['start'].__globals__, 'Node', lambda **kw: kw)
    nodes = launch['start'](context)
    task = nodes[-1]['parameters'][0]
    assert task['max_picks'] == task['total_objects'] == 18
    assert task['read_labels'] and task['flow'] == 'sort'
    assert tuple(task['pallet']) == tuple(LAYOUTS[CELL]['pallet'])
    for key, value in [('layout', 'random'), ('max_picks', '5')]:
        saved = args[key]
        args[key] = value
        with pytest.raises(ValueError, match='feed18'):
            launch['start'](context)
        args[key] = saved


def test_scan_discards_frames_from_return(monkeypatch):
    scan = Mock()
    monkeypatch.setattr(ForwardPick, 'scan', scan)
    task = make_task()
    task.scan()
    assert scan.call_args.args[0] > 3.5
    assert scan.call_args.args[1] >= 30.
    task.scan(5., 40.)
    scan.assert_called_with(5., 40.)


def test_batch_capacity_and_rule_checks():
    # A random rehearsal, with two H1, B1, B2, C4 and C1 instances.
    inputs = 'C3:H H1:H C4:H H1:N B1:H B4:N B1:N C4:N H3:N C1:N C2:F B6:F B3:N H2:N B2:N B5:N C1:F B2:F'
    task = make_task()
    deferred = []
    assert set(FAMILY) == set(pd.CATALOG)
    for serial, entry in enumerate(inputs.split()):
        code, label = entry.split(':')
        grasp = grip(code)
        item = task.item(grasp, label)
        area, _ = task.where_to(grasp, label)
        assert area is not None
        spot = task.spot(grasp, area, label)
        assert spot is not None
        if area == 'pallet':
            task.pallet.add(item.name, label, spot, item.height, item.shape)
        else:
            task.buffers.add(str(serial), 'N', spot, item.height, item.shape)
            deferred.append((grasp, label))
    for grasp, label in deferred:
        item = task.item(grasp, label)
        spot = task.spot(grasp, 'pallet', label)
        assert spot is not None
        task.pallet.add(item.name, label, spot, item.height, item.shape)
    assert len(task.pallet.placed) == 18
    assert len({p.name for p in task.pallet.placed}) == 18
    assert not task.pallet.check()
    assert all(p.placement.support >= .8 for p in task.pallet.placed)
    assert all(p.placement.layer == 1 for p in task.pallet.placed if p.label == 'H')


@pytest.mark.parametrize('label', ['F', '?'])
def test_no_stacking_over_fragile_or_unreadable(label):
    task = make_task()
    base = task.item(grip('B4'), label)
    spot = centred(task.pallet, base, 'B4')
    assert spot is not None and spot.layer == 1
    task.pallet.add(base.name, label, spot, base.height, base.shape)
    top = task.item(grip('B6'), 'N')
    assert centred(task.pallet, top, 'B6') is None
    assert not task.pallet.check()


def test_column_choices_follow_measured_labels_and_skip_blocked_spot():
    task = make_task()
    item = task.item(grip('H1'), 'N')
    first = centred(task.pallet, item, 'H1')
    next_spot = centred(task.pallet, item, 'H1', skip=[(first.x, first.y, first.closing)])
    assert abs(next_spot.x-first.x) > .1
    task.pallet.add(item.name, item.label, first, item.height, item.shape)
    upper = centred(task.pallet, task.item(grip('C1'), 'N'), 'C1')
    heavy = centred(task.pallet, task.item(grip('C1'), 'H'), 'C1')
    assert upper.layer == 2 and heavy.layer == 1
