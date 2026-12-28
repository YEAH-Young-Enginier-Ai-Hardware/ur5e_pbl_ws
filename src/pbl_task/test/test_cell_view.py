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
    a = NS(code='B2', shape='box', center=[.818, .172, .024])
    b = NS(code='H2', center=[.625, .15, .033])
    refined = NS(code='B1', shape='box', center=[.817, .17, .025])
    scene = ([a, b], [], [], '')
    cell.observe('scene', (scene, 100, 0, 'scan'))
    cell.observe('cell', dict(target=dict(sid=None, code='B2', x=.818, y=.172)))
    cell.observe('close', (([refined], []), 101, 0, '', [], 0, 0, ''))
    assert cell.state['parts'][0] is refined and scene[0][0] is a
    assert cell.state['target']['code'] == 'B1' and cell.state['target']['x'] == .817
    cell.observe('cell', dict(held=dict(box=True, dims=[.04, .045, .07], pos=[0., 0., 0.])))
    assert cell.state['parts'] == [b]
    assert scene[0] == [a, b]
    cell.observe('cell', dict(held=None))
    assert cell.state['parts'] == [b]
    cell.observe('returned', 'B1')
    assert cell.state['parts'] == [refined, b] and cell.state['target'] is None
    cell.observe('close', (([a], []), 102, 0, '', [], 0, 0, ''))
    assert cell.state['parts'] == [a, b]


def test_reclassified_lying_hex_is_rendered_during_front_inspection_before_placement():
    events = Queue()
    with patch.object(rv, 'main') as main:
        feed_panel.worker('standard', 'yolo', Queue(), events)
    cls = main.call_args.args[0]
    node = cls.__new__(cls)
    cell = display()

    def receive():
        while not events.empty():
            cell.observe(*events.get_nowait())
        return cell.snapshot()

    receive()
    original = NS(code='B6', shape='box_side_width', pose=NS(position=NS(x=.734, y=-.019)))
    node.report_target(NS(obj=original, tcp_z=.01))
    obj = NS(code='H3', shape='hex_side', pose=NS(position=NS(x=.725, y=-.023)))
    grasp = NS(obj=obj, tcp_z=rv.pd.TABLE_Z+.0261, yaw=np.deg2rad(127.3))
    attached = rv.attachment(grasp)
    with patch.object(rv.RealVertical, 'pick'), patch.object(rv.RealVertical, 'apply_objects'):
        node.pick(grasp)
        node.apply_objects([], [attached])
        data = receive()
        assert data['held']['title'] == 'H3 누움' and data['held_label'] == '?'
        xyz = np.array(data['held']['xyz']).reshape(-1, 3)
        assert np.ptp(xyz, axis=0) == pytest.approx([.069, .079674, .090], abs=.0001)
        assert xyz[:, 0].max() == pytest.approx(.0261, abs=.0001)
        assert len(np.unique(xyz[:, :2].round(5), axis=0)) == 6
        assert view.body_shape(attached.object)['box']
        cell.observe('placement', {'name': 'H3#3', 'label': '?'})
        with patch.object(feed_panel.RealFeed, 'look_at_held', return_value='F'):
            assert node.look_at_held(grasp) == 'F'
        changed = receive()
        assert changed['held_label'] == 'F' and changed['placement'] is None
        assert cell.state['held'] == data['held']
        attached.object.operation = attached.object.REMOVE
        node.apply_objects([], [attached])
        released = receive()
        assert released['held'] is None and released['held_label'] == '?'


@pytest.mark.parametrize('code,shape,turn,dimensions', [
    ('H1', 'hex', '', [.070, .06004, .052]),
    ('H1', 'hex_side', '', [.052, .070, .06004]),
    ('B2', 'box', 'turned90', [.045, .080, .042]),
    ('B3', 'box_side_length', '', [.072, .055, .058]),
    ('C2', 'cylinder', '', [.060, .064, .064]),
])
def test_held_stl_follows_grasp_axes(code, shape, turn, dimensions):
    obj = NS(code=code, shape=shape, label=turn)
    body = view.body_shape(rv.attachment(NS(obj=obj, tcp_z=.012)).object)
    item = view.held_visual(body, dict(code=code, stl_pose=shape))
    xyz = np.array(item['xyz']).reshape(-1, 3)
    assert np.ptp(xyz, axis=0) == pytest.approx(dimensions, abs=.0001)
    assert (xyz.max(axis=0)+xyz.min(axis=0))/2 == pytest.approx(body['pos'], abs=.0001)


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
