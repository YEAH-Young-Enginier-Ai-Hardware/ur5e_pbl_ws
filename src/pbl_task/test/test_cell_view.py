"""No ROS graph, display or controllers are needed for these tests."""
from collections import deque
from queue import Queue
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest

from pbl_task import cell_view as view, feed_panel, real_vertical as rv


def display():
    cell = view.CellView.__new__(view.CellView)
    cell.state = dict(target=None, parts=[], blockers=[])
    cell.dirty = set()
    cell.pose_stamp = 0
    return cell


def test_path_reorders_joints_and_bounds_copy_without_changing_goal():
    path = NS(joint_names=['b', 'a'], points=[NS(positions=[i, i+1]) for i in range(500)])
    q = view.route_points(path, ['a', 'b'])
    assert len(q) <= 48 and q[0] == [1., 0.] and q[-1] == [500., 499.]
    assert path.points[-1].positions == [499, 500]
    assert view.route_points(path, ['missing']) == []


def test_limited_cloud_and_real_gap():
    cell = display()
    cell.set(points=np.ones((20000, 3))*1000.)
    cell.observe('arm', (time.monotonic(), (0.,)*6, .045))
    data = cell.snapshot()
    assert 0 < len(data['points']) <= 9000 and max(data['points']) == 1.
    assert data['pose']['gap'] == .045
    assert data['pose']['angle'] == pytest.approx(view.gripper.angle_for_gap(.045))
    cell.observe('arm', (time.monotonic()-1, (1.,)*6, None))
    assert cell.snapshot()['pose'] is None
    cell.observe('done', '')
    assert cell.snapshot()['route'] == []


def test_supply_correction_then_attachment_retires_only_selected():
    cell = display()
    a = NS(code='B2', center=[.818, .172, .024])
    b = NS(code='H2', center=[.625, .15, .033])
    refined = NS(code='B1', center=[.817, .17, .025])
    scene = ([a, b], [], [], '')
    cell.observe('scene', (scene, 100, 0, 'scan'))
    cell.observe('close', (([refined], []), 101, 0, '', [], 0, 0, ''))
    assert cell.state['parts'][0] is refined and scene[0][0] is a
    cell.observe('cell', dict(target=dict(sid=None, x=.818, y=.172)))
    cell.observe('cell', dict(held={'box': True}))
    assert cell.state['parts'] == [b]
    assert scene[0] == [a, b]


def test_unresponsive_renderer_does_not_block_or_accumulate_samples():
    cell = display()
    cell.child, cell.pipe, cell.output = Mock(), Mock(), b''
    cell.child.poll.return_value = None
    cell.pipe.send.side_effect = BlockingIOError
    cell.set(status='initial')
    cell.flush()
    for i in range(200):
        cell.set(status=str(i))
        cell.flush()
    assert cell.dirty == {'status'} and cell.state['status'] == '199'
    assert cell.output == b'{"status":"initial"}\n'


def test_panel_telemetry_only_observes_and_propagates_planner_failure():
    poses = deque(maxlen=1)
    events = Queue()
    with patch.object(rv, 'main') as main:
        feed_panel.worker('standard', 'yolo', Queue(), events, poses)
    cls = main.call_args.args[0]
    node = cls.__new__(cls)
    node.joints = dict.fromkeys(feed_panel.pick_demo.ARM_JOINTS, 0.)
    node.last_arm = node.last_gap = time.monotonic()
    node.opening = .064
    with patch.object(rv.RealVertical, 'on_joints') as previous:
        node.on_joints(None)
        node.on_joints(None)
        assert previous.call_count == 2 and len(poses) == 1
    assert poses[0][2] == .064
    node.get_logger = Mock()
    with patch.object(rv.RealVertical, 'preview_delivery', side_effect=rv.NoSlotBeforePick('blocked')):
        with pytest.raises(rv.NoSlotBeforePick, match='blocked'):
            node.preview_delivery(NS(obj=NS(code='B2')))
    assert any(k == 'cell' and '운반 검증 보류' in value['status'] for k, value in events.queue)


def test_forecast_is_atomic_and_replaced_after_grasp_and_release():
    events = Queue()
    with patch.object(rv, 'main') as main:
        feed_panel.worker('standard', 'yolo', Queue(), events, deque(maxlen=1))
    cls = main.call_args.args[0]
    node = cls.__new__(cls)
    node.get_logger = Mock()
    cell = display()
    grasp = NS(obj=NS(code='B2'))

    def path(a, b):
        return NS(joint_trajectory=NS(joint_names=feed_panel.pick_demo.ARM_JOINTS,
                                      points=[NS(positions=[x]*6) for x in (a, b)]))

    def read():
        while not events.empty():
            cell.observe(*events.get_nowait())
        return cell.state['forecast']

    def plans(_):
        for dest in (1, 3):
            node.report_transfer_path(path(0, dest), path(dest, dest+1), preview=True)

    def blocked(g):
        plans(g)
        raise rv.NoSlotBeforePick('last branch blocked')

    with patch.object(rv.RealVertical, 'preview_delivery', side_effect=blocked):
        with pytest.raises(rv.NoSlotBeforePick):
            node.preview_delivery(grasp)
    assert not read()
    with patch.object(rv.RealVertical, 'preview_delivery', side_effect=plans):
        node.preview_delivery(grasp)
    assert [descent[-1][0] for _, descent in read()] == [2, 4]
    with patch.object(rv.RealVertical, 'plan_pick_descent', return_value=path(6, 5)):
        node.plan_pick_descent(grasp, [], 0., 'preview')
    assert len(read()) == 2 and cell.state['approach'][-1][0] == 5
    cell.observe('cell', dict(held={'box': True}))
    assert not cell.state['approach']
    node.report_transfer_path(path(0, 3), path(3, 4), preview=False)
    assert [descent[-1][0] for _, descent in read()] == [4]
    cell.observe('cell', dict(held=None))
    assert not read()
