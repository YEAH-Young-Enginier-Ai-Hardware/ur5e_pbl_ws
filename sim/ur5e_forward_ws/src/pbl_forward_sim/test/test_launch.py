"""Load the launch description without starting any ROS processes."""
from pathlib import Path
import runpy

from launch import LaunchContext
import numpy as np
from pbl_cell.cell_layouts import LAYOUTS
from pbl_task import gripper, pick_demo as pd
from pbl_task.packing import place_item
import pytest


@pytest.mark.parametrize('inset, camera', [(5, True), (0, False), (10, False)])
def test_launch_and_seed13_capacity(monkeypatch, inset, camera):
    monkeypatch.setenv('ROS_DOMAIN_ID', '93')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    ns = runpy.run_path(str(Path(__file__).parents[1] / 'launch' / 'forward_pick.launch.py'))
    context = LaunchContext()
    for action in ns['generate_launch_description']().entities[:-1]:
        action.execute(context)
    args = context.launch_configurations
    assert args['pallet_inset_mm'] == '5'
    assert args['layout'] == 'random' and args['seed'] == '13'
    assert args['camera_view'] == args['viewer'] == 'true'
    args.update(camera_view=str(camera).lower(), pallet_inset_mm=str(inset))
    monkeypatch.setitem(ns['start'].__globals__, 'Node', lambda **kw: kw)
    nodes = ns['start'](context)[1:]
    assert [n['package'] for n in nodes] == (
        ['pbl_perception'] + (['rqt_image_view'] if camera else []) + ['pbl_forward_sim'])
    estimator, task = nodes[0]['parameters'][0], nodes[-1]['parameters'][0]
    assert estimator['front_zoom_point'] == task['inspection_centre'] == [.840, 0., .300]
    assert task['flow'] == 'sort' and task['place'] == 'pallet' and task['read_labels']
    deck = np.array(LAYOUTS['vertical_compact']['pallet'])
    np.testing.assert_allclose(task['pallet'], deck + inset * np.array([1, -1, 1, -1]) / 1000)
    board = pd.Pallet(*task['pallet'], top=pd.PALLET_TOP)
    for code, label in zip(('C2', 'B4', 'B6', 'B2', 'C1'), 'HNNNF'):
        spec = pd.CATALOG[code]
        opened = gripper.angle_for_gap(min(gripper.MAX_GAP, spec.width + .016))
        tip = max(pd.TIP_CLEARANCE, spec.height - .003 - gripper.PAD_LENGTH)
        z = tip + gripper.tip_for_angle(gripper.angle_for_gap(spec.width))
        item = pd.Item(code, label, spec.width, spec.length, spec.height, opened, z, spec.shape)
        spot = place_item(board, item)
        assert spot is not None and spot.layer == 1
        x0, y0, x1, y1 = spot.box
        assert min(x0-deck[0], deck[1]-x1, y0-deck[2], deck[3]-y1) >= inset / 1000 + board.MARGIN - 1e-9
