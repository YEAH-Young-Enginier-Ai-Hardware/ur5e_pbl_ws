"""Test operator gating and first-layer placement with no ROS graph or hardware."""
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest

from pbl_perception.catalog import CATALOG
from pbl_task import real_feed as feed, pick_demo as pd
from pbl_task.packing import Pallet
from pbl_task.real_feed import RealFeed


def node():
    n = RealFeed.__new__(RealFeed)
    n.inspection_pose = 'front90'
    n.check_closed_grasp = Mock()
    n.scan_joints = pd.SCAN_POSES['vertical_x340'].copy()
    n.arm = Mock(return_value=n.scan_joints.copy())
    n.pallet = Pallet(*pd.CELL_LAYOUTS['vertical_x340']['pallet'], top=.025, max_layers=1)
    n.pallet.MARGIN, n.pallet.GAP = .006, .010
    n.drop_region = None
    n.mode, n.enabled, n.detector = 'load', True, False
    n.speed, n.slow, n.inspection_scaling = feed.SPEEDS['standard']
    n.opening, n.refine, n.show_before_load = .095, True, True
    n.saved, n.default_label, n.code_labels = [], '?', {}
    n.pending = Mock()
    n.pending.exists.return_value = False
    n.attached = Mock(return_value=set())
    n.front_ready = Mock(return_value=True)
    for name in ('pause', 'check_feedback', 'check_drivers', 'check_layout', 'get_logger', 'sync_supply',
                 'detect_here', 'check_front90', 'inspection_plan', 'go_to_scan', 'pick'):
        setattr(n, name, Mock())
    n.plan_grasp = lambda obj, objects: (NS(obj=obj, tcp_z=pd.TABLE_Z+.055, open_angle=0.), '')
    n.refine_grasp = lambda grasp, objects: grasp
    n.inspect_held = Mock(return_value='?')
    return n


def obj(code):
    part = CATALOG[code]
    return NS(accepted=True, code=code, height=part.height, width=part.width, length=part.length,
              pose=NS(position=NS(x=.61, y=.0)))


def test_bad_registration_preserves_scene_and_skips_grasp_selection():
    n = node()
    n.registration_error = '수직 전체 일치율 65%'
    n.multiview = Mock(return_value=[])
    n.select_part = Mock()
    assert not n.feed_step(multiview=True)
    n.sync_supply.assert_not_called()
    n.select_part.assert_not_called()
    n.pick.assert_not_called()
    n.go_to_scan.assert_not_called()


def test_fresh_scan_and_one_inspection_per_go():
    n = node()
    b2, c3, c1 = obj('B2'), obj('C3'), obj('C1')
    n.detect_here.side_effect = [[b2, c3], [b2, c1]]
    events = []
    n.pick.side_effect = lambda g: events.append(('pick', g.obj.code))
    n.inspect_held.side_effect = lambda g: events.append(('photo', g.obj.code)) or '?'

    def place(g, label):
        assert n.moving_cycle and label == '?'
        it = n.item(g, label)
        spot = n.placement(it)
        assert spot.layer == 1
        n.pallet.add(it.name, label, spot, it.height, it.shape)
        n.saved.append(dict(name=it.name))
        events.append(('place', it.name))

    n.deliver = place
    n.go_to_scan.side_effect = lambda: events.append('return')
    with patch.object(feed.rclpy, 'ok', return_value=True), patch.object(
            feed, 'request_cycle', side_effect=[True, True, False]) as gate:
        assert n.run_feed()
    assert gate.call_count == 3 and n.detect_here.call_count == 2
    assert events == [('pick', 'C3'), ('photo', 'C3'), ('place', 'C3#1'), 'return',
                      ('pick', 'C1'), ('photo', 'C1'), ('place', 'C1#2'), 'return']
    assert not n.moving_cycle and not n.pallet.check()


def test_idle_and_preview_never_dispatch():
    n = node()
    with pytest.raises(RuntimeError, match='motion disabled'):
        n.run_action(None, None, 0, 'test')
    n.enabled = False
    n.detect_here.return_value = [obj('B1')]
    with patch.object(feed.rclpy, 'ok', return_value=True), patch.object(feed, 'request_cycle') as gate:
        assert n.run_feed()
    gate.assert_not_called()
    n.pick.assert_not_called()
    n.go_to_scan.assert_not_called()
    n.check_front90.assert_called_once_with('B1')


def test_no_accepted_objects_wait_for_new_command():
    n = node()
    n.detect_here.return_value = []
    with patch.object(feed.rclpy, 'ok', return_value=True), patch.object(
            feed, 'request_cycle', side_effect=[True, False]):
        assert n.run_feed()
    n.detect_here.assert_called_once()
    n.pick.assert_not_called()


def test_avoid_unreachable_candidate():
    n = node()
    n.check_front90.side_effect = [pd.Failure('IK'), None]
    assert n.select_part([obj('C3'), obj('C1')]).obj.code == 'C1'
    n.pick.assert_not_called()


def test_interrupted_pick_relocks_and_never_repeats():
    n = node()
    n.detect_here.return_value = [obj('C3')]
    n.pick.side_effect = pd.Failure('gap')
    with patch.object(feed.rclpy, 'ok', return_value=True), patch.object(
            feed, 'request_cycle', return_value=True) as gate:
        with pytest.raises(pd.Failure, match='gap'):
            n.run_feed()
    assert gate.call_count == 1 and not n.moving_cycle
    n.go_to_scan.assert_not_called()


@pytest.mark.parametrize('fault', ['gripper', 'scan', 'attached', 'pending'])
def test_refuse_changed_cell_before_motion(fault):
    n = node()
    if fault == 'gripper':
        n.opening = .065
    elif fault == 'scan':
        n.arm.return_value[3] += .1
    elif fault == 'pending':
        n.pending.exists.return_value = True
    else:
        n.attached.return_value = {'part'}
    with pytest.raises(pd.Failure):
        n.feed_step()
    n.pick.assert_not_called()
    n.detect_here.assert_not_called()


def test_filled_deck_stops_without_prompt():
    n = node()
    for _ in range(25):
        g = n.select_part([obj(c) for c in CATALOG])
        if not g:
            break
        it = n.item(g, '?')
        spot = n.placement(it)
        assert spot.layer == 1
        n.pallet.add(it.name, '?', spot, it.height, it.shape)
    assert not n.pallet.check() and len(n.pallet.placed) > 1
    assert not n.deck_available()
    with patch.object(feed.rclpy, 'ok', return_value=True), patch.object(feed, 'request_cycle') as gate:
        assert n.run_feed()
    gate.assert_not_called()


@pytest.mark.parametrize('top,held,label', [
    ('H', 'F', '?'), ('F', 'F', 'F'), (None, 'H', 'H'), ('H', None, 'H'),
    (None, None, '?'), ('?', None, '?'), (None, 'N', '?')])
def test_sticker_compatibility(top, held, label):
    assert feed.sticker_label(top, held) == label
    n = node()
    assert n.feed_label(None, held) == '?'
    n.detector, n.show_before_load = True, False
    n.prelabel = Mock(return_value=top)
    n.inspect_held.return_value = held
    n.deliver = Mock()
    o = obj('B2')
    n.cycle([o], n.plan_grasp(o, [o])[0])
    n.inspect_held.assert_called_once()
    assert n.deliver.call_args.args[1] == label


def test_failed_capture_returns_to_supply():
    n = node()
    n.inspect_held.side_effect = lambda g: setattr(n, 'presentation_ok', False)
    n.deliver = Mock()
    n.detect_here.return_value = [obj('C3')]
    with pytest.raises(pd.Failure, match='returned to supply'):
        n.feed_step()
    assert len(n.deliver.call_args.args) == 1
    assert not n.saved and not n.moving_cycle


@pytest.mark.parametrize('submitted,accepted', [(b'GO\n', True), (b'q\n', False), (b'\n', False)])
def test_terminal_drops_queued_go_and_requires_fresh_command(submitted, accepted):
    import os
    import pty

    master, slave = pty.openpty()
    try:
        os.write(master, b'GO\n')
        writes = iter([submitted, b'Q\n'])

        def send(node, timeout_sec):
            os.write(master, next(writes))

        with patch.object(feed.sys, 'stdin') as stdin, patch.object(feed.rclpy, 'ok', return_value=True), \
                patch.object(feed.rclpy, 'spin_once', side_effect=send):
            stdin.fileno.return_value = slave
            assert feed.request_cycle(None, 1) is accepted
    finally:
        os.close(slave)
        os.close(master)


@pytest.mark.parametrize(('speed', 'joint', 'cartesian'), [
    ('standard', '0.1', '0.08'), ('fast', '0.15', '0.1'),
])
def test_feed_task_args_fixed_to_front90_and_one_layer(speed, joint, cartesian):
    args = feed.task_args(NS(execute=False, speed=speed, detector=False))
    for value in ('label:=\'?\'', 'show_before_load:=true', 'inspection_pose:=front90',
                  'detector:=false', 'execute:=false', 'count:=1', 'max_layers:=1',
                  f'velocity_scaling:={joint}', f'cartesian_scaling:={cartesian}', 'inspection_scaling:=0.08'):
        assert value in args


@pytest.mark.parametrize('actual', [[], ['pallet_C3_1'], ['pallet_C3_1', 'pallet_C2_2']])
def test_scene_after_refill_must_include_saved_placements(actual):
    n = node()
    n.saved = [{'scene_id': 'pallet_C3_1'}]
    n.scene = Mock()
    items = [NS(id=i) for i in ['pallet_deck', 'staging', *actual]]
    n.wait = Mock(return_value=NS(scene=NS(world=NS(collision_objects=items))))
    n.apply_objects = Mock()
    if actual == ['pallet_C3_1']:
        RealFeed.sync_supply(n, [])
        n.apply_objects.assert_called_once()
    else:
        with pytest.raises(pd.Failure, match='pallet scene mismatch'):
            RealFeed.sync_supply(n, [])
        n.apply_objects.assert_not_called()


def test_delayed_front_frame_retries_without_motion():
    n = node()
    n.front_ready.side_effect = [False, False, True]
    n.wait_for_front()
    assert n.pause.call_count == n.check_feedback.call_count == 2
    n.pick.assert_not_called()


def test_missing_front_camera_blocks_before_scan():
    n = node()
    n.front_ready.return_value = False
    n.front_image = None
    n.count_publishers = Mock(return_value=0)
    with patch.object(feed.time, 'monotonic', side_effect=[0., 4.]):
        with pytest.raises(pd.Failure, match='publishers=0, no frame received'):
            n.feed_step()
    n.detect_here.assert_not_called()
    n.pick.assert_not_called()


def test_multiview_load_never_uses_a_preview_or_old_detection():
    n = node()
    fresh = obj('C4')
    obstacle = obj('C3')
    obstacle.accepted = False
    n.multiview_context = [obstacle]
    n.multiview = Mock(return_value=[fresh])
    n.deliver = Mock(side_effect=lambda g, lab: n.saved.append(dict(name=g.obj.code)))
    assert n.feed_step(multiview=True)
    n.multiview.assert_called_once()
    n.sync_supply.assert_called_once_with([fresh, obstacle])
    n.detect_here.assert_not_called()
    assert n.pick.call_args.args[0].obj is fresh
    n.inspect_held.assert_called_once()
    n.go_to_scan.assert_called_once()
    with pytest.raises(pd.Failure, match='정지 인식'):
        n.feed_step(multiview=True, preview=True)
    n.multiview.assert_called_once()
