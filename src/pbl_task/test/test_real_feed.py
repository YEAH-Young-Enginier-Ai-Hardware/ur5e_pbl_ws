"""Test operator gating and first-layer placement with no ROS graph or hardware."""
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest
from rclpy.time import Time

from pbl_perception.catalog import CATALOG
from pbl_task import real_feed as feed, pick_demo as pd
from pbl_task.packing import Pallet
from pbl_task.real_feed import RealFeed
from pbl_task.real_feed_competition import CompetitionFeed


def node(feed_type=RealFeed):
    n = feed_type.__new__(feed_type)
    n.status = Mock()
    n.inspection_pose = 'front90'
    n.check_closed_grasp = Mock()
    n.preview_delivery = Mock()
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
    n.front_yolo = object()
    b2, c3, c1 = obj('B2'), obj('C3'), obj('C1')
    n.detect_here.side_effect = [[b2, c3], [b2, c1]]
    events = []
    n.pick.side_effect = lambda g: events.append(('pick', g.obj.code))
    n.inspect_held.side_effect = lambda g: events.append(('photo', g.obj.code)) or 'H'

    def place(g, label):
        assert n.moving_cycle and label == 'H'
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
    n.check_front90.assert_called_once_with('B1', '')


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


@pytest.mark.parametrize('fault', ['gripper', 'scan', 'attached'])
def test_refuse_changed_cell_before_motion(fault):
    n = node()
    if fault == 'gripper':
        n.opening = .065
    elif fault == 'scan':
        n.arm.return_value[3] += .1
    else:
        n.attached.return_value = {'part'}
    with pytest.raises(pd.Failure):
        n.feed_step()
    n.pick.assert_not_called()
    n.detect_here.assert_not_called()


def test_interrupted_cycle_is_cleared_once_the_gripper_is_empty(tmp_path):
    n = node()
    n.pending = tmp_path/'pending'
    n.pending.write_text('B2\n')
    n.require_empty()
    assert not n.pending.exists()
    n.get_logger.return_value.warning.assert_called_once()
    assert 'B2' in n.get_logger.return_value.warning.call_args[0][0]


@pytest.mark.parametrize('fault', ['gripper', 'attached'])
def test_interrupted_cycle_stays_while_a_part_may_be_held(tmp_path, fault):
    n = node()
    n.pending = tmp_path/'pending'
    n.pending.write_text('B2\n')
    if fault == 'gripper':
        n.opening = .042
    else:
        n.attached.return_value = {'part'}
    with pytest.raises(pd.Failure):
        n.require_empty()
    with pytest.raises(pd.Failure, match='B2'):
        n.clear_interrupted()
    assert n.pending.read_text() == 'B2\n'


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
    if label == '?':
        assert n.deliver.call_args.args == (n.pick.call_args.args[0],)
    else:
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
def test_feed_task_args_fixed_to_front90_and_two_layers(speed, joint, cartesian):
    args = feed.task_args(NS(execute=False, speed=speed, detector=False))
    for value in ('label:=\'?\'', 'show_before_load:=true', 'inspection_pose:=front90',
                  'detector:=false', 'execute:=false', 'count:=1', 'max_layers:=2',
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
    n.front_yolo = object()
    n.inspect_held.return_value = 'H'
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


@pytest.mark.parametrize('held', ['H', 'F', 'N', '?'])
def test_only_confirmed_labels_are_placed_and_photo_returns_to_supply(held):
    n = node()
    n.front_yolo = object()
    n.status = Mock()
    n.turned_grasp = Mock()
    n.inspect_held.return_value = held
    n.deliver = Mock()
    o = obj('B2')
    g = n.plan_grasp(o, [o])[0]
    returned = n.cycle([o], g)
    if held == '?':
        assert returned is o
        n.deliver.assert_called_once_with(g)
    else:
        assert returned is None
        n.deliver.assert_called_once_with(g, held)
    n.turned_grasp.assert_not_called()
    n.inspect_held.assert_called_once_with(g)
    n.front_yolo = None
    n.deliver.reset_mock()
    assert n.delivery_labels(g) == ()
    assert n.cycle([o], g) is o
    n.deliver.assert_called_once_with(g)


def test_single_unknown_returns_without_creating_a_record():
    n = node()
    n.front_yolo = object()
    n.detect_here.return_value = [obj('C3')]
    n.deliver, n.destination_for = Mock(), Mock()
    assert n.feed_step() is None
    n.destination_for.assert_not_called()
    n.deliver.assert_called_once_with(n.pick.call_args.args[0])
    n.go_to_scan.assert_called_once()
    assert not n.saved and not n.moving_cycle


def test_failed_unknown_return_stops_batch_before_next_pick():
    n = batch_node()
    n.multiview = Mock(return_value=[obj('C4'), obj('C1')])
    n.front_yolo = object()
    n.deliver = Mock(side_effect=pd.Failure('return path blocked'))
    with pytest.raises(pd.Failure, match='return path blocked'):
        n.feed_batch(2)
    n.pick.assert_called_once()
    n.go_to_scan.assert_not_called()
    assert not n.saved and not n.moving_cycle


def test_front_yolo_rejects_stickers_outside_the_held_volume():
    import numpy as np
    from pbl_task.front_yolo import held_detections
    from pbl_task.labels import Box

    depth = np.ones((120, 180), dtype=np.float32)
    depth[40:70, 45:75] = .5
    box = Box((0., 0., .5), np.eye(3), (.035, .035, .035))
    sticker = dict(code='N', xyxy=[45, 40, 75, 70])
    background = dict(code='F', xyxy=[102, 40, 132, 70])
    intrinsics = (450., 0., 60., 0., 450., 55., 0., 0., 1.)
    assert held_detections([sticker, background], depth, intrinsics, np.eye(3), np.zeros(3), box) == [sticker]
    depth[40:45, 45:75] = .70
    assert not held_detections([sticker], depth, intrinsics, np.eye(3), np.zeros(3), box)


def test_sticker_vote_needs_five_single_candidate_frames():
    from pbl_task.front_yolo import vote

    one = lambda code: [dict(code=code)]
    assert vote([one('F')]*5) == ('F', '')
    # Missing or ambiguous frames abstain instead of restarting the count.
    assert vote([one('F'), [], one('F'), one('F'), [one('F')[0]]*2, one('F'), one('F')])[0] == 'F'
    assert vote([one('F')]*4+[[]]*6) == ('?', '유효 프레임 부족 4/5')
    assert vote([[]]*10) == ('?', '물체 위 스티커 없음')
    assert vote([one('F') + one('N')]*10) == ('?', '복수 후보만 검출')
    assert vote([one('F')]*3+[one('H')]*2)[0] == '?'        # 60% < 80%
    assert vote([one('N')]*5) == ('N', '')


@pytest.mark.parametrize('top,front,label', [
    ('F', 'F', 'F'), ('F', '?', 'F'), ('N', 'H', 'N'), (None, 'H', 'H'), ('?', 'N', 'N'), (None, '?', '?')])
def test_top_label_decides_otherwise_front90(top, front, label):
    n = node()
    n.front_yolo, n.top_label = object(), top
    assert n.feed_label(None, front) == label
    assert n.label_view == ('top' if top in ('H', 'F', 'N') else 'front')


@pytest.mark.parametrize('top', ['H', 'F', 'N'])
def test_top_label_skips_the_whole_front90_trip(top):
    n = node()
    n.front_yolo, n.top_label, n.status = object(), top, Mock()
    n.front_ready = Mock(return_value=False)     # not even required
    n.deliver = Mock()
    o = obj('B2')
    g = n.plan_grasp(o, [o])[0]
    n.cycle([o], g)
    n.inspect_held.assert_not_called()
    n.inspection_plan.assert_not_called()
    n.front_ready.assert_not_called()
    n.deliver.assert_called_once_with(g, top)
    assert '정면 90° 검사 생략' in n.status.call_args.args[0]


@pytest.mark.parametrize('top', [None, '?'])
def test_unread_top_still_uses_front90(top):
    n = node()
    n.front_yolo, n.top_label = object(), top
    n.inspect_held.return_value = 'H'
    n.deliver = Mock()
    o = obj('B2')
    g = n.plan_grasp(o, [o])[0]
    n.cycle([o], g)
    n.inspect_held.assert_called_once()
    n.inspection_plan.assert_called_once()
    n.deliver.assert_called_once_with(g, 'H')


def test_yolo_report_names_the_stage_that_dropped_the_sticker(monkeypatch):
    import numpy as np
    from collections import deque
    from pbl_task import front_yolo as fy

    stamp = Time(seconds=10)
    from std_msgs.msg import Header
    frames = deque([(stamp, NS(header=Header(frame_id='cam')), None, NS(k=[1.]*9)) for _ in range(6)])
    node_ = NS(pause=Mock(), get_logger=Mock(),
               tf=NS(lookup_transform=lambda *a: NS(transform=NS(
                   rotation=NS(x=0., y=0., z=0., w=1.), translation=NS(x=0., y=0., z=0.)))))
    yolo = fy.FrontYolo.__new__(fy.FrontYolo)
    yolo.node, yolo.report = node_, ''
    yolo.cameras = {'wrist': NS(frames=frames, stop=Mock())}
    yolo.detector = NS(detect=lambda image: [dict(code='F', score=.9, xyxy=[0, 0, 10, 10])])
    yolo.publish, yolo.images = Mock(), {'wrist': Mock()}
    monkeypatch.setattr(fy, 'colour_bgr', lambda c: np.zeros((1080, 1920, 3), np.uint8))
    monkeypatch.setattr(fy, 'depth_metres', lambda d: None)
    monkeypatch.setattr(fy, 'standing_box', lambda obj, item: None)

    def too_big(boxes, *args, **kwargs):
        args[-1]['size'] += len(boxes)
        return []

    monkeypatch.setattr(fy, 'held_detections', too_big)
    target = NS(code='C3')
    assert yolo.decide_top(target) == '?'
    assert yolo.associated_frames == 0
    assert '프레임 6장' in yolo.report and '원본 검출 6개' in yolo.report and '탈락 크기 6' in yolo.report
    assert '물체 위 스티커 없음' in yolo.report and yolo.publish.call_count == 6
    monkeypatch.setattr(fy, 'held_detections', lambda boxes, *args, **kwargs: boxes * 2)
    yolo.cameras['wrist'].frames = deque(list(frames))
    assert yolo.decide_top(target) == '?' and yolo.associated_frames == 6
    assert '복수 후보만 검출' in yolo.report
    monkeypatch.setattr(fy, 'held_detections', lambda boxes, *args, **kwargs: boxes)
    yolo.cameras['wrist'].frames = deque(list(frames))
    assert yolo.decide_top(target) == 'F' and '표 F 6' in yolo.report
    # One annotated evidence frame per decision, reduced for the debug image.
    image = yolo.images['wrist'].publish.call_args.args[0]
    assert (image.width, image.height, image.encoding) == (960, 540, 'bgr8')
    assert yolo.banner[0] == 'C3  result F' and 'votes F6' in yolo.banner[1]
    pixels = np.frombuffer(bytes(image.data), np.uint8).reshape(540, 960, 3)
    assert tuple(pixels[0, 3]) != (0, 0, 0) or tuple(pixels[2, 0]) != (0, 0, 0)   # box or banner drawn
    yolo.cameras['wrist'].frames = deque(list(frames)[:3])
    assert yolo.decide_top(target) == '?' and '프레임 부족 3/5' in yolo.report
    assert yolo.associated_frames == 0


def test_front_sticker_size_allows_the_measured_c3_label():
    """172 px at 0.28 m with fx 910 is a 53 mm box: kept, only if on the part."""
    import numpy as np
    from pbl_task.front_yolo import held_detections
    from pbl_task.labels import Box
    from collections import Counter

    depth = np.ones((720, 1280), dtype=np.float32)
    depth[300:480, 600:800] = .28
    intrinsics = (910., 0., 640., 0., 910., 360., 0., 0., 1.)
    sticker = dict(code='F', score=.91, xyxy=[614, 325, 786, 459])
    on_part = Box((.28*(700-640)/910, .28*(392-360)/910, .28), np.eye(3), (.04, .04, .01))
    reasons = Counter()
    assert held_detections([sticker], depth, intrinsics, np.eye(3), np.zeros(3), on_part, reasons) == [sticker]
    off = Box((.5, .5, .28), np.eye(3), (.04, .04, .01))
    assert not held_detections([sticker], depth, intrinsics, np.eye(3), np.zeros(3), off, reasons)
    assert reasons == Counter(outside=1) and sticker['drop'] == 'outside'


def test_front_sticker_without_depth_is_matched_by_its_ray_into_the_held_part():
    """Closer than the D435 minimum range the face has no depth: cast the box ray instead."""
    import numpy as np
    from collections import Counter
    from pbl_task.front_yolo import held_detections, ray_depth
    from pbl_task.labels import Box, MARGIN

    depth = np.zeros((720, 1280), dtype=np.float32)
    intrinsics = (910., 0., 640., 0., 910., 360., 0., 0., 1.)
    sticker = dict(code='H', score=.9, xyxy=[560, 280, 720, 440])          # 160 px at 0.23 m: 40 mm
    on_part = Box((0., 0., .25), np.eye(3), (.04, .04, .02))
    assert ray_depth(640, 360, (910., 910., 640., 360.), np.eye(3), np.zeros(3), on_part) == \
        pytest.approx(.23 - MARGIN, abs=.002)       # first 2 mm step inside the association volume
    reasons = Counter()
    assert held_detections([sticker], depth, intrinsics, np.eye(3), np.zeros(3), on_part, reasons) == [sticker]
    off = Box((.3, .3, .25), np.eye(3), (.04, .04, .02))
    assert not held_detections([sticker], depth, intrinsics, np.eye(3), np.zeros(3), off, reasons)
    assert reasons == Counter(depth=1)


def closer_node(raw=3, label='N'):
    import numpy as np
    n = node()
    n.stationary_capture = lambda: nullcontext(n.get_clock().now())
    n.attached.return_value = {feed.real_vertical.HELD}
    start = [-.27, -.97, 1.88, -4.06, -1.30, .005]
    n.arm = Mock(side_effect=lambda: list(start))
    rotation = pd.Pose().orientation
    rotation.y, rotation.w = np.sin(np.pi/4), np.cos(np.pi/4)
    t = lambda x, y, z: NS(transform=NS(translation=NS(x=x, y=y, z=z), rotation=rotation))
    n.tf = Mock()
    n.tf.lookup_transform.side_effect = lambda parent, child, stamp: \
        t(1.084, 0., .501) if 'front_camera' in child else t(.80, 0., .30)
    n.inspection_centre = np.array([.84, 0., .3])
    n.carry_speed = n.slow = n.inspection_scaling = .08
    n.view_hold = .8
    end = NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=start)])
    n.plan_straight = Mock(return_value=NS(joint_trajectory=end))
    n.check_arm_path, n.execute_straight = Mock(), Mock()
    n.check_held_gap, n.expected_gap, n.status, n.get_clock = Mock(), Mock(return_value=.042), Mock(), Mock()
    n.front_yolo = NS(raw=raw, valid_inspection=True, associated_frames=int(raw > 0),
                      cameras={'front': Mock()}, decide=Mock(return_value=label),
                      report='정면 YOLO · B2 · ' + label)
    return n


def wrist_retry_node(height=.300):
    n = closer_node()
    n.attached.return_value = set()
    n.close_entries = [{}, {'close': {'aligned': True}}]
    target = obj('C4')
    target.pose.position.z = .030
    wrist = pd.Pose()
    wrist.orientation.x, wrist.orientation.w = 1., 0.
    wrist.position.z = target.pose.position.z + height
    lookup = n.tf.lookup_transform.side_effect
    n.tf.lookup_transform.side_effect = lambda parent, child, stamp: (
        NS(transform=NS(translation=wrist.position, rotation=wrist.orientation))
        if child == feed.real_vertical.WRIST_CAMERA else lookup(parent, child, stamp))
    n.front_yolo.cameras['wrist'] = Mock()
    n.front_yolo.associated_frames = 10
    n.front_yolo.decide_top = Mock(return_value='?')
    n.front_yolo.report = '근접 윗면 YOLO · C4'
    return n, target


def simulate_stationary_feedback(n, monkeypatch):
    from rclpy.clock import ClockType
    rv = feed.real_vertical
    del n.stationary_capture
    n.stillness = rv.ArmStillness()
    tick = 0
    monkeypatch.setattr(rv, 'time', NS(monotonic=lambda: tick/8))
    n.get_clock.return_value.now.side_effect = lambda: Time(nanoseconds=tick*125000000, clock_type=ClockType.ROS_TIME)

    def sample(_, velocity=0.):
        nonlocal tick
        tick += 1
        n.stillness.update(n.arm(), [velocity]*6, tick*125000000, tick/8)

    n.pause = sample
    return sample


@pytest.mark.parametrize('stage', ['single', 'close', 'multiview'])
def test_discarded_depth_is_recaptured_only_for_independent_views(monkeypatch, stage):
    n, _ = wrist_retry_node()
    del n.detect_here
    sample = simulate_stationary_feedback(n, monkeypatch)
    n.begin_depth_capture = Mock()

    def detect(**kwargs):
        first = n.begin_depth_capture.call_count == 1
        sample(None, .03 if first else 0.)
        n.objects = NS(header=NS(frame_id=pd.WORLD, stamp=n.get_clock().now().to_msg()))
        return ['discarded' if first else 'fresh']

    with patch.object(pd.PickDemo, 'detect_here', side_effect=detect):
        if stage == 'multiview':
            with pytest.raises(feed.real_vertical.CaptureInterrupted):
                n.detect_here(close_client=Mock())
            assert n.begin_depth_capture.call_count == 1
        else:
            kwargs = dict(close_client=Mock(), close_request=Mock()) if stage == 'close' else {}
            assert n.detect_here(**kwargs) == ['fresh']
            first, again = n.begin_depth_capture.call_args_list
            assert again.args[0].nanoseconds > first.args[0].nanoseconds + 1000000000


@pytest.mark.parametrize('stage', ['front', 'near', 'wrist'])
def test_interrupted_vote_is_discarded_and_retried_at_same_pose(monkeypatch, stage):
    n, target = wrist_retry_node() if stage == 'wrist' else (closer_node(), obj('H1'))
    sample = simulate_stationary_feedback(n, monkeypatch)
    g = NS(obj=target)
    camera = n.front_yolo.cameras['wrist' if stage == 'wrist' else 'front']
    reads = []

    def decide(_):
        reads.append(n.get_clock().now().nanoseconds)
        if len(reads) == 1:
            sample(None, .02)
            n.front_yolo.report = 'discarded H'
            return 'H'
        n.front_yolo.report = 'accepted F'
        return 'F'

    if stage == 'wrist':
        n.front_yolo.decide_top.side_effect = decide
        with patch.object(feed.RealVertical, 'observe_close', return_value=[obj('B2'), target]):
            n.observe_close(g)
        assert n.top_label == 'F'
    else:
        n.front_yolo.decide.side_effect = decide
        with patch.object(feed.RealVertical, 'look_at_held', return_value='?'):
            assert (n.look_at_held(g) if stage == 'front' else n.closer_read(g)) == 'F'
    cutoffs = [c.args[0].nanoseconds for c in camera.start.call_args_list]
    assert len(cutoffs) == camera.stop.call_count == 2
    assert cutoffs[1] >= reads[0] + 125000000 + 1000000000
    assert not any('discarded' in c.args[0] for c in n.status.call_args_list)
    assert n.execute_straight.call_count == (2 if stage == 'near' else 0)
    n.pick.assert_not_called()


@pytest.mark.parametrize('fault, count', [('twice', 2), ('pose', 1), ('attachment', 1), ('gap', 1)])
def test_stillness_retry_stops_on_repeat_or_lost_hold(monkeypatch, fault, count):
    n = closer_node()
    sample = simulate_stationary_feedback(n, monkeypatch)

    def decide(_):
        sample(None, .03)
        if fault == 'pose':
            n.arm.side_effect = lambda: [0.]*6
        elif fault == 'attachment':
            n.attached.return_value = set()
        elif fault == 'gap':
            n.check_held_gap.side_effect = pd.Failure('invalid stroke')
        return '?'

    n.front_yolo.decide.side_effect = decide
    with patch.object(feed.RealVertical, 'look_at_held', return_value='?'), pytest.raises(pd.Failure):
        n.look_at_held(NS(obj=obj('B2')))
    assert n.front_yolo.decide.call_count == count
    n.execute_straight.assert_not_called()


@pytest.mark.parametrize('retry', ['F', '?', ValueError('image')])
def test_ambiguous_wrist_top_routes_unresolved_retry_to_fixed_camera(retry):
    n, target = wrist_retry_node()
    events = []
    wrist = n.front_yolo.cameras['wrist']
    wrist.stop.side_effect = lambda: events.append('stop')
    wrist.start.side_effect = lambda stamp: events.append('start')
    n.execute_straight.side_effect = lambda path, name: events.append(name)

    def read(o):
        assert o is target
        events.append('YOLO')
        if events.count('YOLO') == 1:
            return '?'
        n.front_yolo.associated_frames = 0  # second exposure cannot clear the first sighting
        if isinstance(retry, Exception):
            raise retry
        return retry

    n.front_yolo.decide_top.side_effect = read
    seen = [obj('B2'), target]
    g = n.plan_grasp(target, seen)[0]
    with patch.object(feed.RealVertical, 'observe_close', return_value=seen):
        assert n.observe_close(g) is seen
    assert events == ['start', 'YOLO', 'stop', '손목 윗면 근접 이동', 'start', 'YOLO', 'stop', '손목 윗면 근접 복귀']
    forward, back = n.plan_straight.call_args_list
    assert forward.args[1] and back.args[1] and n.check_arm_path.call_count == 2
    assert forward.args[0].position.z == pytest.approx(.260)
    assert back.args[0].position.z == pytest.approx(.300)
    assert forward.args[0].orientation == back.args[0].orientation
    n.front_yolo.cameras['front'].start.assert_not_called()
    n.front_yolo.decide.assert_not_called()
    n.deliver = Mock()
    n.inspect_held.return_value = 'N'
    n.cycle([target], g)
    needs_front = retry != 'F'
    assert n.inspect_held.called == n.inspection_plan.called == n.front_ready.called == needs_front
    n.deliver.assert_called_once_with(g, 'N' if needs_front else 'F')
    assert n.label_view == ('front' if needs_front else 'top')


@pytest.mark.parametrize('first, associated, front', [('?', 0, True), ('N', 10, False)])
def test_wrist_retry_selection_resets_for_each_part(first, associated, front):
    n, target = wrist_retry_node()
    n.top_label = 'F'
    n.front_yolo.associated_frames = associated
    n.front_yolo.decide_top.return_value = first
    with patch.object(feed.RealVertical, 'observe_close', return_value=[obj('B2'), target]):
        n.observe_close(NS(obj=target))
    assert n.front_needed() is front
    assert n.feed_label(target, 'H') == ('H' if front else 'N')
    n.plan_straight.assert_not_called()
    n.front_yolo.decide_top.assert_called_once_with(target)


@pytest.mark.parametrize('case', ['height', 'tf', 'return blocked', 'tilt'])
def test_skipped_wrist_retry_uses_front(case):
    n, target = wrist_retry_node(.250 if case == 'height' else .300)
    if case == 'tf':
        n.tf.lookup_transform.side_effect = feed.TransformException('missing')
    elif case == 'return blocked':
        n.plan_straight.side_effect = [n.plan_straight.return_value, pd.Failure('blocked')]
    elif case == 'tilt':
        camera = n.tf.lookup_transform(pd.WORLD, feed.real_vertical.WRIST_CAMERA, Time()).transform
        camera.rotation.x, camera.rotation.w = 0., 1.
    with patch.object(feed.RealVertical, 'observe_close', return_value=[obj('B2'), target]):
        n.observe_close(NS(obj=target))
    n.execute_straight.assert_not_called()
    assert '생략' in n.status.call_args.args[0]
    assert n.front_needed() and n.feed_label(target, 'F') == 'F' and n.label_view == 'front'


@pytest.mark.parametrize('height, descent', [(.280, .020), (.300, .040), (.330, .040)])
def test_top_retry_respects_distance_and_floor(height, descent):
    n, target = wrist_retry_node(height)
    offset, _ = n.wrist_retry_offset(target, np.array([.7, .1, .15]))
    assert offset == pytest.approx([0., 0., -descent])
    with pytest.raises(pd.Failure, match='바닥'):
        n.wrist_retry_offset(target, np.array([.7, .1, pd.TABLE_Z + .025]))


@pytest.mark.parametrize('raw, associated, second', [(0, 0, '?'), (20, 0, '?'), (20, 5, 'H'), (20, 1, '?')])
def test_front_approach_only_for_associated_stickers(raw, associated, second):
    n = closer_node(raw=raw)
    n.front_yolo.associated_frames = associated
    n.inspect_front_sides = Mock(return_value='N')
    n.presentation_ok = True
    n.turn_wrist, n.turned_grasp = Mock(), Mock()
    g = NS(obj=obj('B2'))
    events = []
    front = n.front_yolo.cameras['front']
    front.start.side_effect = lambda stamp: events.append('start')
    front.stop.side_effect = lambda: events.append('stop')
    n.execute_straight.side_effect = lambda path, name: events.append(name)
    answers = iter(['?', second])

    def decide(grasp):
        events.append('YOLO')
        return next(answers)

    n.front_yolo.decide.side_effect = decide
    with patch.object(feed.RealVertical, 'look_at_held', return_value='?'):
        result = n.look_at_held(g)
    assert result == ('N' if second == '?' else second)
    assert n.inspect_front_sides.called == (second == '?')
    expected = ['start', 'YOLO', 'stop']
    if associated:
        expected += ['정면 근접 이동', 'start', 'YOLO', 'stop', '정면 근접 복귀']
    assert events == expected
    n.turned_grasp.assert_not_called()
    n.pick.assert_not_called()


@pytest.mark.parametrize('first', ['H', 'F', 'N', ValueError('image')])
def test_known_label_or_detector_failure_does_not_start_a_retry(first):
    n = closer_node()
    n.presentation_ok = True
    n.front_yolo.decide.side_effect = [first]
    with patch.object(feed.RealVertical, 'look_at_held', return_value='?'):
        assert n.look_at_held(NS(obj=obj('B2'))) == (first if isinstance(first, str) else '?')
    n.plan_straight.assert_not_called()


@pytest.mark.parametrize('failure', ['tf', 'blocked approach', 'blocked return', 'wrong endpoint'])
def test_closer_requires_camera_and_complete_return_plan(failure):
    n = closer_node()
    if failure == 'tf':
        n.tf.lookup_transform.side_effect = feed.TransformException('missing camera')
    elif failure == 'blocked approach':
        n.plan_straight.side_effect = pd.Failure('blocked')
    elif failure == 'blocked return':
        n.plan_straight.side_effect = [n.plan_straight.return_value, pd.Failure('blocked')]
    else:
        wrong = NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=[0.]*6)])
        n.plan_straight.side_effect = [n.plan_straight.return_value, NS(joint_trajectory=wrong)]
    assert n.closer_read(NS(obj=obj('B2'))) == '?'
    n.execute_straight.assert_not_called()
    assert '근접 생략' in n.get_logger().warning.call_args.args[0]


def test_no_wrist_turn_or_blind_return_after_attachment_loss():
    n = closer_node()
    n.turn_wrist = Mock()
    n.attached.side_effect = [{feed.real_vertical.HELD}, {feed.real_vertical.HELD}, set()]
    with pytest.raises(pd.Failure, match='파지 물체'):
        n.closer_read(NS(obj=obj('B2')))
    assert n.execute_straight.call_count == 1
    n.turn_wrist.assert_not_called()


def test_ambiguous_front_reading_is_read_again_closer_to_the_fixed_camera():
    import numpy as np
    n = closer_node()
    g = NS(obj=obj('B2'))
    assert n.closer_read(g) == 'N'
    (forward, *_), kwargs = n.plan_straight.call_args_list[0]
    moved = np.array([forward.position.x, forward.position.y, forward.position.z]) - [.80, 0., .30]
    towards = np.array([1.084-.84, 0., .501-.3])
    assert moved == pytest.approx(.05 * towards/np.linalg.norm(towards))
    (back, *_), kwargs = n.plan_straight.call_args_list[1]
    assert forward.orientation == back.orientation
    assert (forward.orientation.y, forward.orientation.w) == pytest.approx([2**-.5, 2**-.5])
    assert (back.position.x, back.position.z) == pytest.approx((.80, .30)) and kwargs['expect'] == n.arm()
    assert [c.args[1] for c in n.execute_straight.call_args_list] == ['정면 근접 이동', '정면 근접 복귀']
    assert '정면 근접 YOLO' in n.status.call_args.args[0]
    # Still unread: back at the same joints with '?'.
    n = closer_node(label='?')
    assert n.closer_read(g) == '?' and n.execute_straight.call_count == 2


def detect_node(messages):
    n = pd.PickDemo.__new__(pd.PickDemo)
    n.detect, n.object_count = Mock(), 0
    n.objects = NS(objects=['part'], header=None)
    n.pause, n.get_logger, n.status = Mock(), Mock(), Mock()
    responses = iter(messages)

    def wait(*args):
        success, message = next(responses)
        if success:
            n.object_count += 1
        return NS(success=success, message=message)

    n.wait = wait
    return n


def test_missing_wrist_frames_are_retried_at_rest_after_one_second():
    n = detect_node([(False, pd.STILL_BURST), (True, '1/1 objects accepted')])
    assert n.detect_here(settle=0.) == ['part']
    n.pause.assert_any_call(1.)
    assert '재촬영 1/5' in n.status.call_args.args[0]
    # A still-burst shortage followed by a missing colour/depth pair (the logged
    # abort) now keeps waiting at rest instead of stopping the job.
    no_pair = 'No fresh aligned colour/depth pair with camera TF. Check both wrist streams'
    n = detect_node([(False, pd.STILL_BURST), (False, no_pair), (True, '1/1 objects accepted')])
    assert n.detect_here(settle=0.) == ['part']
    assert [c.args[0] for c in n.pause.call_args_list] == [0., 1., 1.]
    assert '최신 영상·깊이·TF 부족' in n.status.call_args.args[0]
    n = detect_node([(False, pd.STILL_BURST)] + [(False, no_pair)]*5)
    with pytest.raises(pd.Failure, match='5회 재시도 후에도 프레임 부족'):
        n.detect_here(settle=0.)
    assert n.pause.call_count == 1 + pd.FRAME_RETRIES_AT_REST
    n = detect_node([(False, 'other failure')])
    with pytest.raises(pd.Failure, match='other failure'):
        n.detect_here(settle=0.)
    n.status.assert_not_called()


def test_yolo_cameras_subscribe_only_while_collecting():
    from pbl_task.front_yolo import CameraFrames
    node_ = Mock()
    camera = CameraFrames(node_, '/camera/camera')
    node_.create_subscription.assert_not_called()       # nothing between readings
    camera.start(Time(seconds=1))
    assert node_.create_subscription.call_count == 3 and camera.active
    topics = [c.kwargs['topic'] for c in node_.create_subscription.call_args_list]
    assert topics == ['/camera/camera/color/image_raw', '/camera/camera/aligned_depth_to_color/image_raw',
                      '/camera/camera/aligned_depth_to_color/camera_info']
    camera.stop()
    assert node_.destroy_subscription.call_count == 3 and not camera.active and camera.since is None
    camera.stop()                                        # idempotent
    assert node_.destroy_subscription.call_count == 3


def detected(code, reason, shape=None, length=None):
    from pbl_interfaces.msg import DetectedObject
    part = CATALOG[code]
    o = DetectedObject(code=code, shape=shape or part.shape, accepted=False, reason=reason,
                       length=length or part.length, width=part.width, height=part.height, grasp_width=0.)
    o.pose.position.x, o.pose.position.z = .61, pd.TABLE_Z+part.height
    o.pose.orientation.w = 1.
    return o


def test_soft_rejected_upright_parts_become_candidates_and_only_log_the_reason():
    from pbl_task import real_vertical as rv
    n = node()
    n.status = Mock()
    b3 = detected('B3', 'measured dimensions outside catalog tolerance', length=.0812)
    fit = detected('C3', 'ambiguous 3D fit')
    lying = detected('B2', 'possible side-lying box, check oblique views', shape='box_side_length')
    cut = detected('C4', 'outside wrist image or truncated')
    wide = detected('B4', 'wide scan obstacle')
    n.relax([b3, fit, lying, cut, wide])
    assert b3.accepted and fit.accepted and rv.relaxed(b3)
    assert b3.grasp_width == CATALOG['B3'].grip and b3.reason            # reason kept for the log
    assert lying.accepted                       # posed: see test_lying_b2_*
    assert not cut.accepted and not wide.accepted
    lines = [c.args[0] for c in n.status.call_args_list]
    assert len(lines) == 3 and 'B3 · 제외 사유' in lines[0] and '파지 후보로 진행' in lines[0]
    assert 'B2 누움' in lines[2] and '윗면 45 × 42 mm, 높이 80 mm' in lines[2]


def test_relaxed_part_measured_too_long_is_still_grasped():
    n = node()
    n.status, n.deliver = Mock(), Mock()
    b3 = detected('B3', 'measured dimensions outside catalog tolerance', length=.0812)
    n.relax([b3])
    g = n.plan_grasp(b3, [b3])[0]
    n.cycle([b3], g)                       # no 'Check the part and depth image' failure
    n.pick.assert_called_once()
    strict = detected('B3', '', length=.0812)
    strict.accepted = True
    with pytest.raises(pd.Failure, match='Check the part'):
        n.cycle([strict], n.plan_grasp(strict, [strict])[0])


def test_panel_shows_a_relaxed_part_with_its_original_reason():
    from pbl_task import feed_panel
    b3 = detected('B3', 'measured dimensions outside catalog tolerance', length=.0812)
    b3.accepted = True
    lines = []
    feed_panel.report_detections(NS(closed_world=True), [b3], lambda _, text: lines.append(text))
    assert any('파지 후보 · 제외 사유 치수 허용 범위 초과 (판정 유지)' in line for line in lines)


def lying_b2(yaw_deg=10., reason='possible side-lying box, check oblique views'):
    """B2 standing on its 45 x 42 mm end, as the perception side estimate reports it."""
    import math
    o = detected('B2', reason, shape='box_side_length')
    o.length, o.width, o.height = .0608, .0529, .0828       # along / across the former axis, measured
    o.pose.position.x, o.pose.position.y, o.pose.position.z = .606, -.157, pd.TABLE_Z+.0828
    o.pose.orientation.z, o.pose.orientation.w = math.sin(math.radians(yaw_deg)/2), math.cos(math.radians(yaw_deg)/2)
    return o


def test_lying_b2_becomes_a_part_of_its_posed_size():
    import math
    from pbl_perception import side_box
    from pbl_task import real_vertical as rv
    n = node()
    n.status = Mock()
    b2 = lying_b2()
    n.relax([b2])
    part = side_box.part_of(b2)
    assert b2.accepted and rv.relaxed(b2) and b2.shape == 'box_side_length'
    assert (part.length, part.width, part.height, part.grip) == pytest.approx((.045, .042, .080, .042))
    assert b2.grasp_width == pytest.approx(.042) and b2.yaw_symmetry == pytest.approx(math.pi)
    # 45 mm runs along the former axis, so the jaws close across it (+90 deg).
    assert math.degrees(rv.yaw_of(b2)) == pytest.approx(100.)
    assert (b2.width, b2.length) == pytest.approx((.0529, .0608))
    ambiguous = lying_b2(reason='ambiguous box orientation, grasp disabled')
    n.relax([ambiguous])
    assert not ambiguous.accepted


def test_lying_b2_is_planned_moved_and_packed_at_its_posed_size():
    from pbl_perception import side_box
    from pbl_task import real_vertical as rv
    n = node()
    n.status, n.deliver = Mock(), Mock()
    b2 = lying_b2()
    n.relax([b2])
    body = rv.supply_object(0, b2)
    assert body.primitives[0].type == 1 and list(body.primitives[0].dimensions) == pytest.approx(
        [.042, .045, .0828])                                  # posed box, measured height
    held = rv.attachment(NS(obj=b2, tcp_z=pd.TABLE_Z+.070))
    assert list(held.object.primitives[0].dimensions) == pytest.approx([.080, .042, .045])
    g = n.plan_grasp(b2, [b2])[0]
    item = n.item(g, '?')
    assert (item.height, item.along_closing, item.along_other) == pytest.approx((.080, .042, .045))
    n.cycle([b2], g)
    n.pick.assert_called_once()
    n.deliver.assert_called_once_with(g)


def test_cycle_continues_with_the_identity_the_close_view_found():
    from pbl_task import real_vertical as rv
    n = node()
    n.front_yolo = object()
    n.inspect_held.return_value = 'H'
    n.deliver = Mock()
    c1 = obj('C1')
    b2 = lying_b2()
    b2.accepted, b2.reason, b2.grasp_width = True, rv.RECLASSIFIED_REASON, .042
    grasp = NS(obj=b2, tcp_z=pd.TABLE_Z+.058, open_angle=0.)
    n.refine_grasp = lambda g, objects: grasp
    n.report_placement = Mock()
    n.pick.side_effect = lambda _: n.report_placement.assert_called_once()
    n.cycle([c1], NS(obj=c1, tcp_z=0., open_angle=0.))
    assert n.report_placement.call_args.args[0] is grasp
    assert n.report_placement.call_args.args[1].layer == 1
    n.pick.assert_called_once_with(grasp)
    n.deliver.assert_called_once_with(grasp, 'H')
    other = lying_b2()
    other.accepted = True
    n.refine_grasp = lambda g, objects: NS(obj=other, tcp_z=0., open_angle=0.)
    with pytest.raises(pd.Failure, match='close view changed C1 to B2'):
        n.cycle([c1], NS(obj=c1, tcp_z=0., open_angle=0.))


def test_top_view_keeps_a_sticker_whose_box_reaches_past_a_small_top():
    """B2 on its 45 x 42 end: the box edge lands on the floor 83 mm further, not an occluder."""
    import numpy as np
    from collections import Counter
    from pbl_task.front_yolo import held_detections
    from pbl_task.labels import Box

    depth = np.full((720, 1280), .383, dtype=np.float32)   # cloth, 83 mm below the top
    depth[300:420, 580:700] = .300                          # the B2 top face
    intrinsics = (1365., 0., 640., 0., 1365., 360., 0., 0., 1.)
    sticker = dict(code='F', score=.92, xyxy=[575, 300, 700, 420])   # left edge on the cloth
    top = Box((0., 0., .300), np.eye(3), (.0225, .021, .040))
    reasons = Counter()
    assert not held_detections([dict(sticker)], depth, intrinsics, np.eye(3), np.zeros(3), top, reasons)
    assert reasons == Counter(occluded=1)                    # the front90 rule
    assert held_detections([dict(sticker)], depth, intrinsics, np.eye(3), np.zeros(3), top,
                           occlusion=False)                  # the close top view


def batch_node(*, buffers=None, feed_type=RealFeed):
    n = node(feed_type)
    layout = pd.CELL_LAYOUTS['vertical_x340']
    n.areas = dict(buffers or layout['buffers'])
    n.buffers = Pallet(*pd.buffer_bounds('vertical_x340', n.areas),
                       top=pd.TABLE_Z, max_layers=1, keep_grip=True, fill='rows')
    n.cell_layout, n.status = 'vertical_x340', Mock()
    return n


def test_n_buffer_on_negative_x_side_of_pallet_with_50_mm_separation():
    layout = pd.CELL_LAYOUTS['vertical_x340']
    assert layout['buffers']['N'] == (-.140, .140, .305, .655)
    assert layout['buffers']['F'] == (.285, .430, -.225, .250)
    assert layout['pallet'][0] - layout['buffers']['N'][1] == pytest.approx(.050)
    for rect in layout['buffers'].values():
        x0, x1, y0, y1 = rect
        for a, b, c, d in (layout['pallet'], layout['staging'], *layout['buffers'].values()):
            if rect != (a, b, c, d):
                assert max(a-x1, x0-b, c-y1, y0-d) >= .050-1e-9


def test_series_buffer_avoids_outer_n_corner_as_pallet_grows():
    n = batch_node()
    n.pallet.max_layers = feed.series_packing.UNLIMITED
    n.series_active = True
    g = next(g for g in n.nominal_grasps() if g.obj.code == 'C2')
    n.carry_height = Mock(return_value=.22)
    low = n.spot(g, 'N')
    assert low.closing == 'x' and n.spot(g, 'F').closing == 'x'
    n.carry_height.return_value = .45
    assert n.spot(g, 'N') == low
    n.carry_height.return_value = .652
    high = n.spot(g, 'N')
    assert np.hypot(high.x, high.y) <= feed.buffer_radius(.652) < np.hypot(low.x, low.y)
    n.carry_height.return_value = .70
    assert n.spot(g, 'N') is None and n.spot(g, 'F') is None


def test_expanded_buffers_hold_six_normal_and_five_fragile_c4_with_repick_clearance():
    n = batch_node()
    n.series_active = True
    n.pallet.max_layers = feed.series_packing.UNLIMITED
    b = n.buffers
    n.buffers = Pallet(b.x_min, b.x_max, b.y_min, b.y_max, top=pd.TABLE_Z, max_layers=1,
                       keep_grip=True, fill='rows', check_repick=True, fingers=feed.ba_tip)
    g = next(g for g in n.nominal_grasps() if g.obj.code == 'C4')
    for i, area in enumerate('N'*6 + 'F'*5):
        slot = n.spot(g, area, area)
        assert slot and slot.layer == 1
        if area == 'N':
            assert -.140 <= slot.box[0] < slot.box[2] <= .140
            assert .305 <= slot.box[1] < slot.box[3] <= .655
        item = n.item(g, area)
        n.buffers.add(f'C4#{i}', area, slot, item.height, item.shape)
    assert not n.buffers.check()


def test_batch_destination_f_buffer_pallet_then_n_buffer():
    n = batch_node()
    g = n.plan_grasp(obj('B2'), [])[0]
    assert n.destination_for(g, 'F') == 'pallet'            # single-part buttons: pallet only
    n.use_buffers = True
    assert n.destination_for(g, 'F') == 'F'
    assert n.destination_for(g, 'H') == 'pallet' and n.destination_for(g, '?') == 'pallet'
    n.placement = Mock(return_value=None)                    # pallet full
    assert n.destination_for(g, 'N') == 'N'
    assert n.destination_for(g, 'F') == 'F'
    n.spot = Mock(return_value=None)                         # buffers full too
    assert n.destination_for(g, 'N') is None and not n.has_destination(g, '?')


def test_rescan_keeps_multiview_identities_within_20_mm():
    from copy import deepcopy
    from pbl_interfaces.msg import DetectedObject
    n = batch_node()
    b2 = lying_b2()                                          # multi-view: B2 on its end
    scanned = DetectedObject(code='C1', shape='cylinder', accepted=False, reason='poor 3D surface agreement')
    scanned.pose.position.x, scanned.pose.position.y = b2.pose.position.x+.006, b2.pose.position.y
    stranger = deepcopy(scanned)
    stranger.pose.position.x += .2
    cell = DetectedObject(shape='residual_box')
    cell.pose.position.x = b2.pose.position.x
    out, origin = n.with_identities([scanned, stranger, cell], [b2])
    assert origin == {id(out[0]): 0}
    assert n.with_identities([scanned], [None])[0] == [scanned]    # a picked identity is retired
    assert out[0].code == 'B2' and out[0].shape == 'box_side_length'
    assert out[0].pose.position.x == pytest.approx(b2.pose.position.x+.006) and out[0] is not b2
    assert out[1] is stranger and out[2] is cell


def test_buffer_delivery_is_recorded_with_its_area(tmp_path):
    from pbl_task import real_vertical as rv
    n = batch_node()
    n.state_path = str(tmp_path/'pallet_state.json')
    n.pallet_area = n.pallet.x_min, n.pallet.x_max, n.pallet.y_min, n.pallet.y_max
    n.pending = tmp_path/'pending'
    n.pending.write_text('B2\n')
    n.inspection_file, n.label_view, n.saved = None, 'top', []
    for name in ('check_gap', 'check_held_gap', 'execute_straight', 'straight', 'set_gripper', 'apply_objects'):
        setattr(n, name, Mock())
    n.transfer_plan = Mock(return_value=(None, None, None))
    n.attached = Mock(side_effect=[{rv.HELD}, set()])
    n.use_buffers, n.destination = True, 'F'
    g = NS(obj=obj('B2'), tcp_z=pd.TABLE_Z+.055, open_angle=0.)
    n.expected_gap = Mock(return_value=.042)
    n.report_placement = Mock()
    rv.RealVertical.deliver(n, g, 'F')
    entry, = n.saved
    assert entry['stl_pose'] == 'box'
    assert n.report_placement.call_args.kwargs == dict(area='F', label='F')
    assert n.report_placement.call_args.args[1].x == entry['placement']['x']
    assert entry['area'] == 'F' and entry['label'] == 'F' and entry['scene_id'] == 'buffer_F_B2_1'
    assert len(n.buffers.placed) == 1 and not n.pallet.placed
    x0, x1, y0, y1 = n.areas['F']
    assert x0 <= entry['placement']['x'] <= x1 and y0 <= entry['placement']['y'] <= y1
    # A restart restores the buffer part to the buffer board, not the pallet.
    m = batch_node()
    m.state_path, m.pallet_area, m.reset_pallet = n.state_path, n.pallet_area, False
    m.apply_objects = Mock()
    rv.RealVertical.load_pallet(m)
    assert len(m.buffers.placed) == 1 and not m.pallet.placed


def test_batch_runs_one_multiview_then_rescans_until_count_or_no_part():
    n = batch_node()
    n.multiview = Mock(return_value=[obj('C3'), obj('B4')])
    n.registration_error = ''
    for name in ('check_drivers', 'check_layout', 'require_scan', 'wait_for_front', 'sync_supply', 'relax'):
        setattr(n, name, Mock())
    picks = []

    def cycle(objects, grasp):
        picks.append(grasp.obj.code)
        n.saved.append(dict(name=f'{grasp.obj.code}#{len(n.saved)+1}', label='?', area=None,
                            placement=dict(layer=1)))

    def cycle_and_source(objects, grasp):
        # The first regrip rescan swapped the collision IDs. The batch must
        # still retire the original C3 identity, not the next B4.
        n.source_index = 1 if not picks else 0
        cycle(objects, grasp)

    n.cycle = cycle_and_source
    # Both parts lie within 20 mm in this test: the picked C3 must not name the B4.
    n.detect_here = Mock(side_effect=[[obj('B4')], []])
    n.select_part = Mock(side_effect=lambda objects: NS(obj=objects[0]) if objects else None)
    progress = []
    assert n.feed_batch(4, progress.append) == 2
    assert picks == ['C3', 'B4']
    n.multiview.assert_called_once()
    assert n.detect_here.call_count == 2                     # a vertical rescan before each later part
    assert '연속 적재 1/4' in progress[0] and '남은 파지 후보 없음' in progress[-1]
    assert not n.use_buffers and n.destination == 'pallet'



def test_turned_part_swaps_the_gripped_sides_of_a_box_only():
    import math
    from pbl_perception import side_box
    from pbl_task import real_vertical as rv
    n = node()
    n.source_index = 0
    b3 = detected('B3', '')
    b3.accepted, b3.grasp_width = True, CATALOG['B3'].grip
    turned, reason = n.turned_grasp(NS(obj=b3), [b3])
    t = turned.obj
    assert t.label == side_box.TURNED and t is not b3
    assert side_box.part_of(t).grip == pytest.approx(.072) and t.grasp_width == pytest.approx(.072)
    assert (t.length, t.width) == (b3.width, b3.length)
    assert math.degrees(rv.yaw_of(t)) == pytest.approx(90.) and t.yaw_symmetry == pytest.approx(math.pi)
    assert n.turned_grasp(NS(obj=t), [t]) == (None, '이미 돌려 잡음')
    c3 = detected('C3', '')
    assert side_box.part_of(n.turned_grasp(NS(obj=c3), [c3])[0].obj).grip == pytest.approx(.072)
    h3 = detected('H3', '')
    assert n.turned_grasp(NS(obj=h3), [h3])[0] is None


def test_buffer_parts_count_as_placed_scene_objects():
    from pbl_task.real_pick import placed_scene_id
    assert placed_scene_id('pallet_C3_1') and placed_scene_id('buffer_F_C3_3') and placed_scene_id('buffer_N_B5_4')
    for fixed in ('pallet_deck', 'buffer_n', 'buffer_f', 'staging', 'real_vertical_supply_0'):
        assert not placed_scene_id(fixed)
    n = batch_node()
    n.saved = [dict(scene_id='pallet_H3_2'), dict(scene_id='buffer_F_C3_3', area='F')]
    world = [NS(id=i) for i in ('pallet_deck', 'buffer_f', 'pallet_H3_2', 'buffer_F_C3_3', 'staging')]
    n.wait = Mock(return_value=NS(scene=NS(world=NS(collision_objects=world))))
    n.scene = Mock()
    assert RealFeed.supply_scene(n).world.collision_objects is world     # no mismatch
    n.saved.append(dict(scene_id='buffer_N_B5_4', area='N'))
    with pytest.raises(pd.Failure, match="missing \\['buffer_N_B5_4'\\]"):
        RealFeed.supply_scene(n)


def lying_h1(axis_deg=20., reason='possible side-lying hexagon, check oblique views'):
    import math
    o = detected('H1', reason, shape='hex_side')
    o.length, o.width, o.height = .072, .061, .053               # along / across the axis, measured
    o.pose.position.x, o.pose.position.y, o.pose.position.z = .65, .05, pd.TABLE_Z+.053
    o.pose.orientation.z, o.pose.orientation.w = math.sin(math.radians(axis_deg)/2), math.cos(math.radians(axis_deg)/2)
    return o


def test_lying_hexagon_is_gripped_along_its_axis_on_the_flat_ends():
    import math
    from pbl_perception import side_box
    from pbl_task import ba_tip, real_vertical as rv
    n = node()
    n.status = Mock()
    h1 = lying_h1()
    n.relax([h1])
    part = side_box.part_of(h1)
    assert h1.accepted and rv.relaxed(h1)
    # Jaws along the 70 mm axis; top view 70 x 60 (axis x corners); 52 mm tall (across flats).
    assert part.shape == 'box'
    assert (part.width, part.length, part.height, part.grip) == pytest.approx((.070, .060, .052, .070), abs=1e-4)
    assert math.degrees(rv.yaw_of(h1)) == pytest.approx(20.)                # closing = the axis
    assert (h1.width, h1.length) == pytest.approx((.072, .061)) and h1.grasp_width == pytest.approx(.070)
    assert ba_tip.contact_gap('H1', part) == pytest.approx(.070 + 2*ba_tip.LIP_INSET)
    body = rv.supply_object(0, h1)
    assert list(body.primitives[0].dimensions)[:2] == pytest.approx([.070, .060], abs=1e-4)
    assert n.turned_grasp(NS(obj=h1), [h1])[0] is None                     # never turned onto the slopes


@pytest.mark.parametrize('code', ['H1', 'H2'])
def test_lying_hexagon_keeps_scan_height_and_axial_grip_after_close_alignment(code):
    from copy import deepcopy
    from pbl_perception import side_box, side_hex
    from pbl_task import real_vertical as rv
    from pbl_task.real_pick import RealPick
    n = node()
    del n.plan_grasp
    n.cell_layout, n.full_open = 'vertical_x340', True
    n.solve_ik = Mock(return_value=[0.]*6)
    n.status = Mock()
    scan = detected(code, side_hex.CONFIRMED, shape=side_box.HEX_SIDE)
    part = CATALOG[code]
    scan.length, scan.width, scan.height = part.height, part.length, part.width-.005
    scan.pose.position.z = pd.TABLE_Z + scan.height
    n.relax([scan])
    fresh = deepcopy(scan)
    fresh.pose.position.x += .0065
    z = scan.pose.position.z
    n.observe_close = Mock(return_value=[fresh])
    n.detected_frame = NS(objects=[fresh])
    identity = code + ' 누움'
    info = dict(method='top_iou', aligned=True, targeted=True, identity=identity,
                top_iou={identity: .916}, shift_mm=6.5, turn_deg=0., scan_iou=.811,
                use_scan_height=True)
    n.close_entries = [dict(close=info)]
    fresh.pose.position.z += .006
    assert '스캔 윗면 높이' in rv.close_match(scan, [fresh], n.close_entries, .02)[1]
    assert rv.close_match(scan, [scan], n.close_entries, .02, buffer=True) == (0, '')
    assert rv.close_match(scan, [fresh], n.close_entries, .02, buffer=True)[1]
    fresh.pose.position.z = z
    assert rv.close_match(scan, [fresh], n.close_entries, .02) == (0, '')
    initial, reason = n.plan_grasp(scan, [scan])
    assert initial, reason
    refined = RealPick.refine_grasp(n, NS(obj=scan), [scan])
    assert refined.tcp_z == pytest.approx(initial.tcp_z)
    assert refined.obj.pose.position.x == pytest.approx(scan.pose.position.x+.0065)
    assert refined.obj.pose.position.z == pytest.approx(z)
    assert refined.obj.height == pytest.approx(fresh.height)
    assert refined.obj.grasp_width == pytest.approx(part.height)
    assert scan.pose.position.z == pytest.approx(z)


@pytest.mark.parametrize('scan_height', [.064, .061, .055])
def test_lying_h3_closes_across_ridges_and_replans_from_b6(monkeypatch, scan_height):
    import math
    from pbl_perception import cad_viewer, side_box, side_hex
    from pbl_task import ba_tip, gripper, real_vertical as rv
    from pbl_task.real_pick import RealPick
    monkeypatch.setattr(pd, 'TABLE_Z', -.015)
    n = node()
    del n.plan_grasp
    n.cell_layout, n.full_open, n.close_entries = 'vertical_x340', True, None
    n.solve_ik = Mock(return_value=[0.]*6)
    n.status = Mock()
    axis = math.radians(6.5)
    h3 = detected('H3', side_hex.CONFIRMED, shape=side_box.HEX_SIDE)
    h3.length, h3.width, h3.height = .090, .080, .069
    h3.pose.position.x, h3.pose.position.y, h3.pose.position.z = .778, -.128, .054
    h3.pose.orientation.z, h3.pose.orientation.w = math.sin(axis/2), math.cos(axis/2)
    n.relax([h3])
    assert (h3.length, h3.width, h3.grasp_width) == pytest.approx((.090, .080, CATALOG['H3'].length))
    assert side_box.axis_yaw('H3', h3.shape, rv.yaw_of(h3)) == pytest.approx(axis)
    assert cad_viewer.task_scene(NS(objects=[h3]), None)[0][0].yaw == pytest.approx(axis)
    g, reason = n.plan_grasp(h3, [h3])
    assert g is not None, reason
    assert math_remainder(g.yaw-axis-math.pi/2) == pytest.approx(0.)
    assert n.expected_gap(h3) == pytest.approx(.0856743, abs=1e-7)
    assert '축 직각' in ba_tip.hex_grasp_summary(g)
    tip = g.tcp_z - gripper.tip_for_angle(gripper.angle_for_gap(n.expected_gap(h3)))
    assert pd.TABLE_Z + .069/2 - tip == pytest.approx(.010)
    assert g.tcp_z >= ba_tip.min_tcp_z(pd.TABLE_Z)
    assert rv.attachment(g).object.primitives[0].dimensions == pytest.approx([.069, CATALOG['H3'].length, .090])
    assert any(p.obj.code == 'H3' and p.obj.shape == h3.shape for p in n.nominal_grasps())
    # The 55 mm B6 scan used to block the 69 mm H3 before the fingers closed.
    scan = detected('B6', '', shape=side_box.WIDTH)
    scan.accepted = True
    scan.pose.position.x, scan.pose.position.y, scan.pose.position.z = .778, -.128, pd.TABLE_Z + scan_height
    scan.height = scan_height
    h3.height = .0675
    h3.pose.position.z = pd.TABLE_Z + h3.height
    n.observe_close = Mock(return_value=[h3])
    n.close_entries = [dict(close=dict(method='top_iou', aligned=True, targeted=True,
                                       reclassified=dict(scan='B6 누움', close='H3 누움'),
                                       identity='H3 누움', top_iou={'H3 누움': .876},
                                       shift_mm=9.5, turn_deg=0., scan_iou=.708))]
    n.detected_frame = NS(objects=[h3])
    info = n.close_entries[0]['close']
    assert '높이 확인 실패' in rv.close_match(scan, [h3], n.close_entries, .02)[1]
    info['hex_height'] = dict(scan_z=scan.pose.position.z, top_z=h3.pose.position.z, points=450)
    info['h3_width'] = dict(sections=[.079, .080, .079], offset=.0005)
    assert rv.close_match(scan, [h3], n.close_entries, .02) == (0, '')
    for field, invalid in [('points', 99), ('scan_z', .080), ('top_z', .080)]:
        with patch.dict(info['hex_height'], {field: invalid}):
            assert '높이 확인 실패' in rv.close_match(scan, [h3], n.close_entries, .02)[1]
    h3.height = scan_height
    assert '높이 확인 실패' in rv.close_match(scan, [h3], n.close_entries, .02)[1]
    h3.height = .0675
    h3.grasp_width = .090
    assert '파지 방향 불일치' in rv.close_match(scan, [h3], n.close_entries, .02)[1]
    h3.grasp_width = CATALOG['H3'].length
    refined = RealPick.refine_grasp(n, NS(obj=scan), [scan])
    assert refined.obj.code == 'H3' and refined.obj.shape == side_box.HEX_SIDE
    assert refined.obj.height == pytest.approx(.0675)
    assert refined.obj.pose.position.z == pytest.approx(pd.TABLE_Z + .0675)
    assert scan.code == 'B6' and scan.height == scan_height
    assert scan.pose.position.z == pytest.approx(pd.TABLE_Z + scan_height)
    assert refined.tcp_z == pytest.approx(max(ba_tip.min_tcp_z(pd.TABLE_Z), g.tcp_z - .0015))
    assert math_remainder(refined.yaw-g.yaw) == pytest.approx(0.)
    assert refined.tcp_z >= ba_tip.min_tcp_z(pd.TABLE_Z)
    n.settled_opening = Mock(return_value=gripper.MAX_GAP)
    with pytest.raises(pd.Failure, match='개방 범위'):
        n.check_held_gap(refined.obj, initial=True)
    n.settled_opening.return_value = .086
    with pytest.raises(pd.Failure, match='최초 파지'):
        n.check_held_gap(refined.obj)

    # An H3 retained from the multi-view scan may still carry the 95 mm
    # spill width. Verify it also gets the measured width before descent.
    from copy import deepcopy
    same = deepcopy(h3)
    same.width, same.length, same.height = .095, .119, .064
    same.pose.position.z = pd.TABLE_Z + .064
    del info['reclassified']
    del info['hex_height']
    h3.pose.position.z = same.pose.position.z
    h3.height = same.height
    assert rv.close_match(same, [h3], n.close_entries, .02) == (0, '')
    second = RealPick.refine_grasp(n, NS(obj=same), [same])
    assert second.obj.width == pytest.approx(.080)
    assert second.obj.pose.position.z == pytest.approx(same.pose.position.z)
    assert same.width == .095
    with patch.dict(info['h3_width'], sections=[.080, .080, .095]):
        assert '폭 확인 실패' in rv.close_match(same, [h3], n.close_entries, .02)[1]


@pytest.mark.parametrize('code, angle', [('H1', 60), ('B3', 90), ('B4', 90), ('C3', 90)])
def test_all_front_views_missed_return_then_regrip_once(monkeypatch, code, angle):
    from copy import deepcopy
    import math
    monkeypatch.setattr(pd, 'TABLE_Z', -.015)
    n = node()
    del n.plan_grasp
    n.source_index, n.label_view, n.full_open = 0, 'front', True
    n.cell_layout, n.detection_report = 'vertical_x340', '3D cad_wrist'
    n.solve_ik = Mock(return_value=[0.]*6)
    n.status, n.front_yolo = Mock(), Mock()
    n.presentation_ok = n.front_views_exhausted = True
    n.has_destination = Mock(return_value=True)
    target = detected(code, '')
    target.accepted, target.grasp_width = True, CATALOG[code].grip
    target.yaw_symmetry = feed.side_box.symmetry_of(target)
    first, reason = n.plan_grasp(target, [target])
    assert first, reason
    fresh = deepcopy(target)
    fresh.pose.position.x += .002
    n.close_entries = [dict(close=dict(method='top_iou', aligned=True))]
    n.detected_frame = NS(objects=[fresh])
    events = []
    n.deliver = Mock(side_effect=lambda g: events.append('return'))
    n.require_empty = Mock(side_effect=lambda: events.append('empty'))
    n.apply_objects = Mock()
    n.pick.side_effect = lambda g: events.append('pick')
    def inspect(g):
        assert n._regrip_inspection is g
        events.append('inspect')
        return 'F'

    n.inspect_held.side_effect = inspect
    with patch.object(feed.RealVertical, 'observe_close',
                      side_effect=lambda g: events.append('verify') or [fresh]):
        other, label = n.resolve_unknown(first, '?', [target])
    assert events == ['return', 'empty', 'verify', 'pick', 'inspect']
    delta = abs(math.degrees(math.remainder(other.yaw-first.yaw, math.pi)))
    assert delta == pytest.approx(angle)
    assert other.obj.pose.position.x == pytest.approx(.612)
    assert label == 'F' and not n.front_views_exhausted
    assert n._regrip_inspection is None
    n.check_closed_grasp.assert_called_once_with(other)
    n.inspection_plan.assert_called_once_with(other)
    assert n.resolve_unknown(other, '?', [target]) == (other, '?')
    n.pick.assert_called_once()


def reclassified_return(monkeypatch):
    """B3 on its long side, returned for another grip, now recognized as B4."""
    from copy import deepcopy
    monkeypatch.setattr(pd, 'TABLE_Z', -.015)
    n = node()
    del n.plan_grasp
    n.cell_layout, n.full_open = 'vertical_x340', True
    n.solve_ik = Mock(return_value=[0.]*6)
    n.front_yolo, n.status, n.apply_objects = Mock(), Mock(), Mock()
    n.has_destination = Mock(return_value=True)
    n.refine_match, n.refine_height = .020, .300
    n.close_detector = Mock(side_effect=lambda **kw: nullcontext('close'))
    n.move_for_close, n.report_scene = Mock(), Mock()
    n.detection_report = '3D cad_wrist'
    n.deliver = Mock()
    n.destination_for = Mock(return_value='F')

    def part(code, shape, x, yaw):
        o = detected(code, '', shape)
        dims = feed.side_box.part_of(o)
        o.accepted, o.grasp_width = True, dims.grip
        o.length, o.width, o.height = dims.length, dims.width, .072
        o.yaw_symmetry = feed.side_box.symmetry_of(o)
        o.pose.position.x, o.pose.position.y, o.pose.position.z = x, -.141, .057
        o.pose.orientation.z = float(np.sin(np.radians(yaw)/2))
        o.pose.orientation.w = float(np.cos(np.radians(yaw)/2))
        return o

    old = part('B3', feed.side_box.LENGTH, .701, -5.9)
    old.reason = feed.side_box.UNCERTAIN
    fresh = part('B4', 'box', .708, -.9)
    scan = [part('C2', 'cylinder', .525, 0.), part('B4', 'box', .707, 0.)]
    confirmed = deepcopy(fresh)
    confirmed.pose.position.x = .709
    frames = iter([fresh, confirmed])

    def capture(*, client=None, target=None):
        if client is None:
            n.close_entries = None
            return scan
        result = next(frames)
        info = dict(method='top_iou', targeted=True, aligned=True,
                    identity=result.code, top_iou={result.code: .801})
        if (result.code, result.shape) != (target.code, target.shape):
            info['reclassified'] = dict(scan=target.code, close=result.code)
        n.close_entries = [dict(close=info)]
        n.detected_frame = NS(objects=[result])
        return [result]

    def inspect(g):
        if g.obj is old:
            n.front_views_exhausted = True
            return '?'
        assert n._regrip_inspection is g
        return 'F'

    n.capture_at_rest = Mock(side_effect=capture)
    n.inspect_held.side_effect = inspect
    first, reason = n.plan_grasp(old, [old])
    assert first, reason
    return n, first, scan, confirmed


def test_unknown_after_regrip_returns_corrected_grasp_without_placement(monkeypatch):
    n, first, _, confirmed = reclassified_return(monkeypatch)
    n.destination_for = Mock()

    def miss(g):
        n.front_views_exhausted = True
        return '?'

    n.inspect_held.side_effect = miss
    assert n.cycle([first.obj], first) is confirmed
    other = n.pick.call_args.args[0]
    assert other.obj is confirmed and n.pick.call_count == 2
    assert [c.args for c in n.deliver.call_args_list] == [(first,), (other,)]
    n.destination_for.assert_not_called()


@pytest.mark.parametrize('vertical_agrees', [True, False])
def test_reclassified_return_rescans_then_replans_before_second_pick(monkeypatch, vertical_agrees):
    from copy import deepcopy
    n, first, scan, confirmed = reclassified_return(monkeypatch)
    if not vertical_agrees:
        scan[1] = deepcopy(first.obj)  # The independent close view still confirms B4.
    events = []
    n.go_to_scan.side_effect = lambda: events.append('scan')
    n.move_for_close.side_effect = lambda g: events.append('close '+g.obj.code)
    n.preview_delivery.side_effect = lambda g: events.append('carry '+g.obj.code)
    n.pick.side_effect = lambda g: events.append('pick '+g.obj.code)
    n.cycle([first.obj], first)
    assert events == ['carry B3', 'pick B3', 'close B3', 'scan', 'close '+scan[1].code,
                      'carry B4', 'pick B4']
    n.report_scene.assert_called_once()
    assert n.source_index == 1
    assert n.sync_supply.call_args.args[0] == [scan[0], confirmed]
    other = n.pick.call_args.args[0]
    assert other.obj is confirmed and other.obj.grasp_width == pytest.approx(.066)
    assert abs(np.sin(other.yaw-first.yaw)) > .9
    assert n.check_closed_grasp.call_args.args == (other,)
    assert n.has_destination.call_args.args == (other, '?')
    assert n.inspection_plan.call_args.args == (other,)
    assert n.preview_delivery.call_args.args == (other,)
    assert n.deliver.call_args_list[0].args == (first,)
    assert n.deliver.call_args_list[1].args == (other, 'F')
    assert len(n.deliver.call_args_list) == 2
    assert n._previous_closing is None and n._regrip_inspection is None


@pytest.mark.parametrize('fault,reason', [
    ('missing', '후보 0개'), ('duplicate', '후보 2개'), ('height', '높이 불일치'),
    ('rejected', '인식 또는'), ('flip', '근접 재확인 불일치'), ('carry', '운반 불가'),
])
def test_reclassified_return_never_reuses_old_plan_on_failure(monkeypatch, fault, reason):
    from copy import deepcopy
    n, first, scan, confirmed = reclassified_return(monkeypatch)
    if fault == 'missing':
        scan.pop()
    elif fault == 'duplicate':
        scan.append(deepcopy(scan[1]))
    elif fault == 'height':
        scan[1].pose.position.z += .015
    elif fault == 'rejected':
        scan[1].accepted = False
    elif fault == 'flip':
        confirmed.code, confirmed.shape = first.obj.code, first.obj.shape
    elif fault == 'carry':
        def reject(g):
            if g.obj.code == 'B4':
                raise feed.real_vertical.NoSlotBeforePick('운반 불가')
        n.preview_delivery.side_effect = reject
    with pytest.raises(pd.Failure, match=reason):
        n.cycle([first.obj], first)
    n.go_to_scan.assert_called_once()
    n.pick.assert_called_once_with(first)
    n.deliver.assert_called_once_with(first)
    assert not n.saved and not n.front_views_exhausted


def test_reclassified_return_checks_descent_for_each_new_direction(monkeypatch):
    n, first, _, confirmed = reclassified_return(monkeypatch)
    n.set_gripper, n.move_to, n.execute_straight = Mock(), Mock(), Mock()
    n.checked_open_angle = Mock(return_value=0.)
    n.plan_pick_descent = Mock(side_effect=feed.real_vertical.DescentRejected('blocked'))

    def pick(g):
        if g.obj is not first.obj:
            feed.RealVertical.pick(n, g)

    n.pick.side_effect = pick
    with pytest.raises(feed.real_vertical.NoDescentBeforePick, match='B4 하강'):
        n.cycle([first.obj], first)
    attempts = [call.args[0] for call in n.plan_pick_descent.call_args_list]
    assert len(attempts) == 2 and all(g.obj is confirmed for g in attempts)
    assert [call.args[0] for call in n.preview_delivery.call_args_list] == [first, *attempts]
    assert all(call.args[1] == 'open' for call in n.set_gripper.call_args_list)
    n.move_to.assert_not_called()
    n.execute_straight.assert_not_called()
    n.deliver.assert_called_once_with(first)


@pytest.mark.parametrize('valid, second, retry', [
    (True, True, True), (False, True, False), (True, False, False)])
def test_rotations_require_valid_bursts_for_an_ambiguous_label(valid, second, retry):
    n = closer_node()
    n.inspect_front_sides = Mock(return_value='?')
    n.presentation_ok = True
    reads = iter([valid, second])

    def decide(grasp):
        n.front_yolo.valid_inspection = next(reads)
        return '?'

    n.front_yolo.decide.side_effect = decide
    with patch.object(feed.RealVertical, 'look_at_held', return_value='?'):
        assert n.look_at_held(NS(obj=obj('B2'))) == '?'
    assert n.inspect_front_sides.called is retry
    assert not n.front_views_exhausted


def test_no_alternate_grip_on_lying_prism_or_long_box():
    n = node()
    n.front_yolo, n.label_view, n.status = object(), 'front', Mock()
    n.deliver = Mock()
    for code, shape in [('H3', 'hex_side'), ('B6', feed.side_box.WIDTH)]:
        n.front_views_exhausted = True
        g = NS(obj=detected(code, '', shape=shape))
        assert n.resolve_unknown(g, '?', [g.obj]) == (g, '?')
    n.deliver.assert_not_called()


def test_real_planner_grips_a_lying_h1(monkeypatch):
    from pbl_task import real_vertical as rv
    monkeypatch.setattr(pd, 'TABLE_Z', -.015)
    n = rv.RealVertical.__new__(rv.RealVertical)
    n.cell_layout, n.full_open, n.close_entries = 'vertical_x340', True, None
    n.solve_ik = Mock(return_value=[0.]*6)
    n.arm = Mock(return_value=[0.]*6)
    h1 = lying_h1()
    assert n.plan_grasp(h1, [h1]) == (None, 'side-lying hexagon is an obstacle only')
    rv.pose_lying_box(h1)
    grasp, reason = n.plan_grasp(h1, [h1])
    assert grasp is not None, reason
    assert abs(math_remainder(grasp.yaw - rv.yaw_of(h1))) < 1e-6


def math_remainder(angle):
    import math
    return math.remainder(angle, math.pi)


def test_accepted_part_uses_its_catalog_width_not_the_depth_spill(monkeypatch):
    """Real run, 2026-12-19: 'H1 lying' measured 64 x 96 mm, rejected at the 89 mm tip opening."""
    from pbl_task import real_vertical as rv
    monkeypatch.setattr(pd, 'TABLE_Z', -.015)
    n = rv.RealVertical.__new__(rv.RealVertical)
    n.cell_layout, n.full_open, n.close_entries = 'vertical_x340', True, None
    n.solve_ik = Mock(return_value=[0.]*6)
    n.arm = Mock(return_value=[0.]*6)
    h1 = lying_h1()
    h1.length, h1.width = .096, .064
    rv.pose_lying_box(h1)
    assert h1.width == pytest.approx(.096)                      # the measured axis, spill included
    grasp, reason = n.plan_grasp(h1, [h1])
    assert grasp is not None, reason
    strict = detected('B3', '')                                 # a normally accepted part keeps the measurement
    strict.accepted, strict.grasp_width, strict.width = True, .058, .095
    assert 'insufficient clearance' in n.plan_grasp(strict, [strict])[1]


def test_180_degree_regrip_keeps_its_closing_direction():
    import math
    from pbl_perception import side_box
    n = node()
    n.source_index = 0
    b3 = detected('B3', '')
    b3.accepted, b3.grasp_width = True, CATALOG['B3'].grip
    first = NS(obj=b3, yaw=math.radians(30.))
    turned, _ = n.turned_grasp(first, [b3], math.pi)
    t = turned.obj
    assert t.label == side_box.TURNED180 and (t.length, t.width) == (b3.length, b3.width)
    assert side_box.part_of(t).grip == pytest.approx(CATALOG['B3'].grip)
    from pbl_task import real_vertical as rv
    assert math.degrees(math.remainder(rv.yaw_of(t), 2*math.pi)) == pytest.approx(-150.)   # 30 + 180
    assert n.turned_grasp(NS(obj=t, yaw=0.), [t], math.pi) == (None, '이미 돌려 잡음')


def test_planner_never_flips_a_180_degree_regrip():
    import math
    from pbl_perception import side_box
    arm = RealFeed.__new__(RealFeed)
    arm.full_open = True
    arm.fingers_free = Mock(return_value=True)
    b3 = detected('B3', '')
    b3.accepted, b3.grasp_width, b3.yaw_symmetry = True, CATALOG['B3'].grip, math.pi
    yaw = math.radians(-150.)
    b3.pose.orientation.z, b3.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
    both = arm.finger_directions(b3, [b3])[0]
    assert len(both) == 2                                             # yaw and yaw + 180 deg
    b3.label = side_box.TURNED180
    only = arm.finger_directions(b3, [b3])[0]
    assert only == pytest.approx([yaw])


def real_cables(n):
    import math
    n.cable_centre = np.radians([-14.1, -67.3, 20.6, -43.4, -90., -14.1])
    n.cable_bounds = np.radians([150., 115., 140., 200., 105., 150.])
    n.cable_centre_name = 'vertical'
    n.cable_j6_low = math.radians(RealFeed.DEFAULT_J6_MIN) - n.cable_centre[5]
    return n


@pytest.mark.parametrize('regripped', [False, True])
@pytest.mark.parametrize('votes, observed_angles, associated', [
    ('H', [0], 0), ('?F', [0, 0], 1), ('?N', [0, 90], 0),
    ('??H', [0, 90, -180], 0), ('???F', [0, 90, -180, -90], 0),
    ('????', [0, 90, -180, -90], 0), ('!??!F', [0, 0, 0, 90, 90], 1),
    ('????N', [0, 0, 90, 90, -180], 1)])
def test_first_and_second_grip_inspect_all_faces_until_confirmed(monkeypatch, votes, observed_angles,
                                                               associated, regripped):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    from layout_reach import fk
    n = real_cables(closer_node())
    sample = simulate_stationary_feedback(n, monkeypatch)
    n.vertical, n.cable_travel = True, 180.
    n.check_arm_path = feed.RealVertical.check_arm_path.__get__(n)
    initial = n.arm()
    q = initial.copy()
    n.arm = lambda: q.copy()
    g = NS(obj=obj('H1'))
    n._regrip_inspection = g if regripped else None
    n.front_yolo.associated_frames = associated
    observed = []
    movements = []

    def decide(grasp):
        observed.append(round(np.degrees(q[5]-initial[5])))
        vote = votes[len(observed)-1]
        if vote == '!':
            sample(None, .02)
            return 'N'  # this frame set must not end the inspection
        return vote

    def plan(pose, collision, name, speed, *, start, expect=None, via=(), **kwargs):
        assert collision
        end = expect if expect is not None else start
        path = np.linspace(start, end, 19)
        if via:
            assert len(via) == 17 and speed <= .05
            for state, waypoint in zip(path[1:], [*via, pose], strict=True):
                rotation, position = fk(state)
                p = waypoint.position
                np.testing.assert_allclose([p.x, p.y, p.z], position, atol=1e-6)
                np.testing.assert_allclose(feed.rotation_matrix(waypoint.orientation), rotation, atol=1e-6)
        return NS(joint_trajectory=NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=x) for x in path]))

    def execute(path, name):
        q[:] = path.joint_trajectory.points[-1].positions
        movements.append(round(np.degrees(q[5]-initial[5])))

    n.front_yolo.decide.side_effect = decide
    n.plan_straight.side_effect, n.execute_straight.side_effect = plan, execute
    with patch.object(feed.RealVertical, 'look_at_held', return_value='?'), \
            patch('pbl_task.vertical_preview.tcp_pose', side_effect=lambda node, pos: pd.pose_of(*fk(pos))):
        assert n.look_at_held(g) == votes[-1]
    assert observed == observed_angles
    assert n.front_views_exhausted == (votes[-1] == '?' and not regripped)
    if not associated and -90 in observed:
        assert movements == [90, 0, -90, -180, -90, 0, -90, 0]
    assert all(abs(a-b) <= 90 for a, b in zip([0]+movements, movements))
    assert n.front_yolo.cameras['front'].start.call_count == len(votes)
    np.testing.assert_allclose(q, initial)
    n.pick.assert_not_called()


def test_blocked_opposite_face_is_rejected_before_transit():
    n = real_cables(closer_node(raw=0))
    n.cable_j6_low = np.radians(-130)
    q = n.arm()
    n.arm = lambda: q.copy()
    n.read_front_view = Mock(return_value=('?', True))

    def plan(*args, start, expect, **kwargs):
        pts = [NS(positions=x) for x in np.linspace(start, expect, 19)]
        return NS(joint_trajectory=NS(joint_names=pd.ARM_JOINTS, points=pts))

    n.plan_straight.side_effect = plan
    n.execute_straight.side_effect = lambda path, name: q.__setitem__(5, path.joint_trajectory.points[-1].positions[5])
    with patch('pbl_task.vertical_preview.tcp_pose', return_value=pd.tool_pose(.8, 0., .3, 0.)), \
            pytest.raises(pd.Failure, match='케이블 범위 초과'):
        n.look_at_held(NS(obj=obj('B3')))
    assert n.execute_straight.call_count == 2
    assert not n.front_views_exhausted
    assert q[5] == pytest.approx(.005)


@pytest.mark.parametrize('fault', ['end', 'return', 'limit', 'attachment'])
def test_regripped_roll_requires_valid_round_trip_and_hold(fault):
    n = real_cables(closer_node())
    g = NS(obj=obj('H1'))
    if fault == 'return':
        def plan(*args, start, expect, **kwargs):
            if '복귀' in args[2]:
                raise pd.Failure('return blocked')
            pts = [NS(positions=q) for q in np.linspace(start, expect, 19)]
            return NS(joint_trajectory=NS(joint_names=pd.ARM_JOINTS, points=pts))
        n.plan_straight.side_effect = plan
    elif fault == 'limit':
        n.cable_bounds[5] = np.radians(60)
    elif fault == 'attachment':
        n.attached.return_value = set()
    with patch('pbl_task.vertical_preview.tcp_pose', return_value=pd.tool_pose(.8, 0., .3, 0.)), \
            pytest.raises(pd.Failure):
        n.inspect_front_sides(g)
    assert n.plan_straight.call_count == {'end': 1, 'return': 2, 'limit': 0, 'attachment': 0}[fault]
    n.execute_straight.assert_not_called()


def test_real_j6_cable_limit_is_minus_181_to_136_degrees():
    import math
    n = real_cables(RealFeed.__new__(RealFeed))
    q = np.radians([-15., -55., 108., -232., -75., 0.])
    for j6, inside in [(-181., True), (-181.2, False), (135.8, True), (136.2, False), (-164.5, True)]:
        q[5] = math.radians(j6)
        assert n.within_cables(q) == inside, j6
        assert bool(n.posture_issues(q)) != inside, j6
    assert n.cable_limit_text(5) == '-181..136° (vertical)'
    assert n.cable_limit_text(3) == '-243..157° (vertical)'        # other joints stay symmetric
    path = np.radians([[-15., -55., 108., -232., -75., a] for a in (0., -90., -180.)])
    assert n.cable_excess(path - n.cable_centre).max() == 0.
    n.cable_j6_low = None                                           # the simulation default
    q[5] = math.radians(-170.)
    assert not n.within_cables(q)


def test_batch_preserves_floor_for_heavy_and_unknown_and_uses_only_flat_supports():
    n = batch_node()
    n.pallet.max_layers = 2
    n.use_buffers = True
    g = n.plan_grasp(obj('C4'), [])[0]
    base = n.placement(n.item(g, 'H'))
    n.pallet.add('C4#1', 'H', base, .045, 'cylinder')
    child = n.plan_grasp(obj('C1'), [])[0]
    second = n.placement(n.item(child, 'N'))
    assert second.layer == 2 and second.on == ['C4#1']
    for label in ('H', '?'):
        assert n.placement(n.item(child, label)).layer == 1
    for label in ('F', '?'):
        n.pallet.clear()
        n.pallet.add('C4#1', label, base, .045, 'cylinder')
        assert n.placement(n.item(child, 'N')).layer == 1
    n.pallet.clear()
    # A lying hexagon is represented as a box for transport only.
    lying = n.plan_grasp(lying_h1(), [])[0]
    item = n.item(lying, 'N')
    n.pallet.add(item.name, 'N', n.placement(item), item.height, item.shape)
    assert n.placement(n.item(child, 'N')).layer == 1


def test_batch_needs_a_destination_for_the_actual_label_before_gripping():
    n = batch_node()
    n.use_buffers = True
    g = n.plan_grasp(obj('C1'), [])[0]
    n.placement = Mock(side_effect=lambda it: 'upper' if it.label == 'N' else None)
    n.spot = Mock(side_effect=lambda grasp, area, label: 'buffer' if area == 'F' else None)
    n.front_yolo = object()
    assert n.batch_available()
    for n.top_label in ('H', None, '?'):
        assert not n.has_destination(g, '?')    # no deck/N buffer for H or front inspection
    for n.top_label in ('F', 'N'):
        assert n.has_destination(g, '?')
    n.front_yolo = None
    assert not n.batch_available()              # photo mode will only produce '?'
    n.spot = Mock(return_value='buffer')
    assert n.batch_available() and n.has_destination(g, '?')


def test_unknown_stays_on_table_during_other_picks_and_buffer_retry():
    n = batch_node()
    n.close_detector = Mock(return_value=nullcontext())
    n.series_active, n.pallet.max_layers = True, 0
    first, second = obj('C4'), obj('C1')
    second.pose.position.y = .12
    n.multiview = Mock(return_value=[first, second])
    n.capture_at_rest = Mock(side_effect=[[first, second], [first], [first]])
    n.front_yolo = object()
    n.inspect_held.side_effect = ['?', 'H']

    def deliver(g, label=None):
        if g.obj.code == 'C4':
            assert label is None
            return
        assert label == 'H'
        n.saved.append(dict(name='C1#1', label=label, placement=dict(layer=1)))

    n.deliver = deliver
    with patch.object(feed.buffer_transfer, 'drain', side_effect=[1, 0]) as drain:
        assert n.feed_batch(3, Mock()) == 1
    assert drain.call_count == 2
    assert [c.args[0].obj.code for c in n.pick.call_args_list] == ['C4', 'C1']
    assert [o.code for o in n.sync_supply.call_args.args[0]] == ['C4']
    assert len(n.saved) == 1 and n.saved[0]['name'] == 'C1#1'


def test_batch_defers_only_an_empty_hand_destination_veto_and_keeps_obstacle():
    n = batch_node()
    first, second = obj('C4'), obj('C1')
    second.pose.position.y = .12
    n.multiview = Mock(return_value=[first, second])
    n.capture_at_rest = Mock(return_value=[first, second])
    n.registration_error = ''
    n.front_yolo = object()
    n.placement = Mock(return_value=None)
    n.spot = Mock(side_effect=lambda g, area, label: 'buffer' if area == 'F' else None)
    n.refine_grasp = lambda g, objects: (setattr(n, 'top_label', 'F' if g.obj.code == 'C1' else 'H') or g)
    n.deliver = Mock(side_effect=lambda g, label: n.saved.append(
        dict(name='C1#1', label=label, area='F', placement=dict(layer=1))))
    progress = []
    assert n.feed_batch(2, progress.append) == 1
    n.pick.assert_called_once()
    assert n.pick.call_args.args[0].obj.code == 'C1'
    assert n.go_to_scan.call_count == 2
    assert any('파지 생략' in line for line in progress)
    assert [o.code for o in n.sync_supply.call_args.args[0]] == ['C4', 'C1']
    assert not n.moving_cycle and not n.use_buffers
    n.go_to_scan.reset_mock()
    n.cycle = Mock(side_effect=pd.Failure('motion fault'))
    with pytest.raises(pd.Failure, match='motion fault'):
        n.feed_batch()
    n.go_to_scan.assert_not_called()
    assert not n.moving_cycle and not n.use_buffers


def test_series_rechecks_deferred_part_after_success_without_another_multiview():
    n = batch_node()
    n.close_detector = Mock(return_value=nullcontext())
    n.pallet.max_layers = feed.series_packing.UNLIMITED
    n.series_active = True
    first, second = obj('C4'), obj('B1')
    second.pose.position.y = .12
    n.multiview = Mock(return_value=[first, second])
    n.capture_at_rest = Mock(side_effect=[[first, second], [first]])
    calls = []

    def cycle(objects, grasp):
        calls.append(grasp.obj.code)
        if len(calls) == 1:
            raise feed.real_vertical.NoSlotBeforePick('자리 없음')
        n.source_index = objects.index(grasp.obj)
        n.saved.append(dict(name=grasp.obj.code, label='H', placement=dict(layer=1)))

    n.cycle = cycle
    assert n.feed_batch(2) == 2
    assert calls == ['C4', 'B1', 'C4']
    n.multiview.assert_called_once()
    assert n.capture_at_rest.call_count == 2


@pytest.mark.parametrize('moved', [0, 1])
def test_series_rechecks_remaining_supply_only_after_actual_buffer_progress(moved):
    n = batch_node()
    n.close_detector = Mock(return_value=nullcontext())
    n.pallet.max_layers = feed.series_packing.UNLIMITED
    n.series_active = True
    n.multiview = Mock(return_value=[obj('B1')])
    n.capture_at_rest = Mock(return_value=[obj('B1')])
    n.cycle = Mock(side_effect=feed.real_vertical.NoSlotBeforePick('자리 없음'))
    with patch.object(feed.buffer_transfer, 'drain', side_effect=[moved, 0]) as drain:
        assert n.feed_batch(1) == 0
    assert drain.call_count == n.cycle.call_count == 1 + moved
    assert n.capture_at_rest.call_count == moved
    n.multiview.assert_called_once()
    n.pick.assert_not_called()


def test_two_rounds_take_fresh_multiview_and_retain_pallet_and_buffer(tmp_path):
    from pbl_task import real_vertical as rv
    from pbl_task import feed_panel
    from queue import Queue
    import time

    n = batch_node()
    n.pallet.max_layers = 2
    n.state_path, n.pending = str(tmp_path/'state.json'), tmp_path/'pending'
    n.pallet_area = pd.CELL_LAYOUTS['vertical_x340']['pallet']
    n.registration_error = ''
    n.front_yolo = object()
    n.refine_grasp = lambda g, objects: (setattr(n, 'top_label', 'F' if g.obj.code == 'C1' else 'N') or g)
    for name in ('check_gap', 'check_held_gap', 'execute_straight', 'straight', 'set_gripper', 'apply_objects'):
        setattr(n, name, Mock())
    n.transfer_plan = Mock(return_value=(None, None, None))
    n.expected_gap = Mock(return_value=.042)
    n.attached = lambda: {rv.HELD} if held else set()
    n.apply_objects.side_effect = lambda *args: held.clear() if len(args) == 2 else None
    held, supply = [], []
    rounds = iter([['C4', 'B4', 'C1', 'B1'], ['B5', 'C2', 'C1', 'B3']])

    def multiview():
        assert not supply
        for idx, code in enumerate(next(rounds)):
            part = obj(code)
            part.shape = CATALOG[code].shape
            part.pose.position.y = -.18 + idx*.12
            supply.append(part)
        return list(supply)

    def pick(g):
        n.pending.write_text(g.obj.code)
        held.append(g.obj.code)
        supply.remove(next(p for p in supply if p.pose.position.y == g.obj.pose.position.y))

    n.pick.side_effect = pick
    n.multiview = Mock(side_effect=multiview)
    n.capture_at_rest = Mock(side_effect=lambda: list(supply))
    commands = Queue()
    actions = iter(['series_start', 'series_next', 'series_end', 'quit'])
    waits = []

    def report(kind, data):
        if kind == 'refill':
            assert not held and not n.moving_cycle and not supply
            waits.append(len(n.saved))
        if kind in ('ready', 'refill', 'batch_only'):
            commands.put((next(actions), time.monotonic()))

    with patch.object(feed_panel.rclpy, 'ok', return_value=True), patch.object(
            feed_panel.rclpy, 'spin_once', side_effect=[None]*10):
        assert feed_panel.operate(n, commands, report)
    assert waits == [4, 8]
    assert n.multiview.call_count == 2 and n.capture_at_rest.call_count == 6
    assert n.pick.call_count == n.go_to_scan.call_count == 8
    assert len(n.pallet.placed) == 6 and len(n.buffers.placed) == 2
    assert [row['name'].split('#')[1] for row in n.saved] == list('12345678')
    assert not n.pallet.check() and not n.buffers.check()


def test_series_checks_possible_normal_before_front_inspection():
    n = batch_node()
    n.pallet.max_layers = feed.series_packing.UNLIMITED
    n.series_active = n.use_buffers = True
    n.front_yolo = object()
    g = n.plan_grasp(obj('H1'), [])[0]
    assert n.destination_for(g, 'N') == 'N'
    n.spot = Mock(return_value=None)
    for n.top_label in (None, 'N'):
        assert not n.has_destination(g, '?')
    assert '1층 H 0/5' in n.status.call_args.args[0]
    n.top_label = 'H'
    assert n.has_destination(g, '?')
    n.top_label = 'F'
    assert not n.has_destination(g, '?')
    assert n.destination_for(g, 'F') is None
    n.top_label = '?'
    assert not n.has_destination(g, '?')  # fixed camera can still find an N
    assert n.delivery_labels(g) == ('H', 'N', 'F')
    n.spot = Mock(side_effect=lambda g, area, label: 'tmp' if area == 'F' else None)
    assert n.has_destination(g, '?') and n.destination_for(g, 'N') == 'F'


def test_series_seeks_low_normal_base_and_uses_final_label_for_release():
    from pbl_task import series_packing as sp
    n = batch_node()
    n.pallet.max_layers = sp.UNLIMITED
    n.series_active = n.use_buffers = True
    grasps = {(g.obj.code, g.obj.shape): g for g in n.nominal_grasps()}
    g = grasps['C2', 'cylinder']
    for _ in range(5):
        item = n.item(g, 'H')
        n.pallet.add(item.name, 'H', n.placement(item), item.height, item.shape)
        n.saved.append({'name': item.name})
    assert n.select_part([obj('B4'), obj('C2')]).obj.code == 'C2'
    assert n.destination_option(g, 'F')[0] == 'F'
    area, spot = n.destination_option(g, 'N')
    item = n.item(g, 'N')
    assert area == 'pallet' and spot.layer == 1 and n.placement(item) == spot
    n.pallet.add(item.name, 'N', spot, item.height, item.shape)
    n.saved.append({'name': item.name})
    assert n.destination_option(g, 'N')[1].layer == 2
    assert n.placement(n.item(g, 'N')).layer == 2


def test_series_only_uses_upper_layers_with_centred_support():
    from pbl_task import series_packing as sp
    n = batch_node()
    n.pallet.max_layers = sp.UNLIMITED
    n.series_active = n.use_buffers = True
    for i, label in enumerate(('H', 'N', 'N', 'N'), 1):
        g = n.plan_grasp(obj('B4'), [])[0]
        item = n.item(g, label)
        spot = n.placement(item)
        assert spot.layer == i
        assert sp.centred(n.pallet, spot)
        n.pallet.add(item.name, label, spot, item.height, item.shape)
        n.saved.append({'name': item.name})
        if i == 2:
            n.series_active = False
            assert n.placement(item).layer == 1
            n.series_active = True
        if i >= 3:
            from dataclasses import replace
            assert not sp.centred(n.pallet, replace(spot, x=spot.x+.020))
    assert n.placement(n.item(g, 'F')) is None
    assert n.placement(n.item(g, 'H')).layer == 1
    assert not n.pallet.check()
    assert 'max_layers:=0' in feed.task_args(NS(panel=True, speed='standard', detector=False, execute=True))


def test_series_direct_and_buffer_placements_above_320_mm():
    from pbl_task import series_packing as sp
    n = batch_node()
    n.pallet.max_layers = sp.UNLIMITED
    n.series_active = n.use_buffers = True
    g = n.plan_grasp(obj('B1'), [])[0]
    for layer in range(1, 11):
        item = n.item(g, 'H' if layer == 1 else 'N')
        spot = n.placement(item)
        assert spot.layer == layer and sp.centred(n.pallet, spot)
        n.pallet.add(item.name, item.label, spot, item.height, item.shape)
        n.saved.append({'name': item.name})
    assert n.pallet.max_height == pytest.approx(n.pallet.top + .400)
    area, target = n.destination_option(g, 'N')
    assert area == 'pallet' and target.layer == 11
    assert n.placement(n.item(g, 'H')).layer == 1
    area, target = n.destination_option(g, 'F')
    assert area == 'F' and target.layer == 1
    fragile = n.item(g, 'F')
    assert sp.next_buffer(n.pallet, [fragile], sp.HEAVY_COUNT) is None
    assert sp.next_buffer(n.pallet, [fragile], sp.HEAVY_COUNT, final=True) is None
    n.spot = Mock(return_value=None)
    assert n.destination_option(g, 'F') == (None, None)
    for label in 'NNNHHHH':
        item = n.item(g, label)
        spot = n.placement(item)
        n.pallet.add(item.name, label, spot, item.height, item.shape)
        n.saved.append({'name': item.name})
    fragile = n.item(g, 'F')
    _, spot = sp.next_buffer(n.pallet, [fragile], sp.HEAVY_COUNT, final=True)
    # New supports are preferred to extending the 13-layer column.
    assert spot.layer == 2 and spot.base == pytest.approx(n.pallet.top + .040)
    # A high release is still allowed when every shorter column is blocked.
    skip = [(p.placement.x, p.placement.y, c) for p in n.pallet.placed[-4:] for c in ('x', 'y')]
    high = n.placement(fragile, skip)
    assert high.layer == 14 and high.base == pytest.approx(n.pallet.max_height)
    n.buffer_target = spot
    assert n.placement(fragile) == spot
    n.buffer_target = None
    assert n.destination_option(g, 'F') == ('pallet', spot)
    assert not n.pallet.check()


def test_alternate_buffer_target_is_rechecked_and_can_be_skipped():
    from pbl_task import series_packing as sp
    n = batch_node()
    n.pallet.max_layers = sp.UNLIMITED
    n.series_active = True
    g = n.plan_grasp(obj('B1'), [])[0]
    for _ in range(2):
        item = n.item(g, 'H')
        n.pallet.add(item.name, 'H', n.placement(item), item.height, item.shape)
        n.saved.append({'name': item.name})
    top = n.item(g, 'N')
    first = n.placement(top)
    alternate = n.placement(top, [(first.x, first.y, axis) for axis in ('x', 'y')])
    assert alternate.layer == 2 and alternate.on != first.on
    n.buffer_target = alternate
    assert n.placement(top) == alternate
    assert n.placement(top, [(alternate.x, alternate.y, alternate.closing)]) == first
    assert n.placement(n.item(g, 'H')).layer == 1


def buffer_test_node(tmp_path, area='F', label=None, *, feed_type=RealFeed):
    from dataclasses import asdict
    from pbl_task import series_packing as sp
    n = batch_node(feed_type=feed_type)
    n.pallet.max_layers = sp.UNLIMITED
    n.series_active = True
    n.state_path, n.pending = str(tmp_path/'state.json'), tmp_path/'pending'
    n.pallet_area = pd.CELL_LAYOUTS['vertical_x340']['pallet']
    n.refine_match, n.refine_height = .020, .300
    n.supply_scene = Mock()
    n.move_for_close = Mock()
    n.close_detector = Mock(return_value=nullcontext(Mock()))
    g = n.plan_grasp(obj('B1'), [])[0]
    label = label or area
    item, spot = n.item(g, label), n.spot(g, area, label)
    n.buffers.add(item.name, item.label, spot, item.height, item.shape)
    n.saved = [dict(name=item.name, label=label, height=item.height, shape=item.shape,
                    placement=asdict(spot), stl_pose='box', area=area, scene_id=f'buffer_{area}_B1_1',
                    label_view='front', inspection_file='sample.png')]
    return n


def buffer_view_node(tmp_path, feed_type=CompetitionFeed):
    n = real_cables(buffer_test_node(tmp_path, 'N', feed_type=feed_type))
    del n.move_for_close
    n.check_cables = n.vertical = True
    n.cable_travel = 180.
    n.buffer_source = n.saved[0]
    n.tf, n.cartesian, n.move, n.execute = Mock(), Mock(), Mock(), Mock()
    n.tf.lookup_transform.return_value = NS(transform=NS(
        translation=NS(x=0., y=.1, z=0.), rotation=NS(x=0., y=2**-.5, z=0., w=2**-.5)))
    n.solve_ik = Mock(return_value=[0.] * 6)
    n.wait = Mock(return_value=NS(fraction=.80, error_code=NS(val=pd.SUCCESS)))
    return n


def buffer_path(start, end):
    # MoveIt is free to return joints in a different order.
    return NS(joint_trajectory=NS(joint_names=pd.ARM_JOINTS[::-1],
                                  points=[NS(positions=q[::-1]) for q in (start, end)]))


def test_buffer_return_checks_future_world_without_applying_or_moving(tmp_path):
    from pbl_task import buffer_transfer as bt, gripper
    n = buffer_test_node(tmp_path, 'N', feed_type=CompetitionFeed)
    n.buffer_source = n.saved[0]
    g, _ = bt.reference(n, n.saved[0])
    n.carry_speed, n.carry_height = .08, Mock(return_value=.22)
    n.seed_towards, n.solve_ik, n.check_arm_path = Mock(), Mock(return_value=[1.]*6), Mock()
    n.move, n.execute, n.apply_objects = Mock(), Mock(), Mock()
    n.execute_straight = Mock()
    q = [.1, .2, .3, .4, .5, .6]
    n.plan_straight = Mock(side_effect=[buffer_path([0.]*6, [1.]*6), buffer_path([1.]*6, [2.]*6),
                                        buffer_path([2.]*6, q)])
    n.run_action = Mock(return_value=NS(error_code=NS(val=1), planned_trajectory=buffer_path(q, n.scan_joints)))
    site = NS(x=.3, y=.4, base=.1, box=(.27, .38, .33, .42), closing='x')
    n.transfer_plan(g, site, preview=(pd.tool_pose(.1, .5, .22, 0.), [0.]*6, (Mock(), .45)))
    n.run_action.assert_called_once()
    client, goal = n.run_action.call_args.args[:2]
    assert client is n.move and goal.planning_options.plan_only
    state = goal.request.start_state.joint_state
    assert state.name == [*pd.ARM_JOINTS, gripper.JOINT]
    assert list(state.position) == [*q, g.open_angle]
    diff = goal.planning_options.planning_scene_diff
    assert diff.is_diff and diff.robot_state.is_diff
    removed, added = diff.world.collision_objects
    assert removed.id == 'buffer_N_B1_1' and removed.operation == removed.REMOVE
    assert added.id == 'pallet_B1_1' and added.operation == added.ADD
    assert added.primitive_poses[0].position.z == pytest.approx(site.base + g.obj.height/2)
    n.apply_objects.assert_not_called()
    n.execute_straight.assert_not_called()
    assert n.saved[0]['area'] == 'N'


@pytest.mark.parametrize('fault', ['wrong_start', 'wrong_end', 'feedback', 'start_collision'])
def test_buffer_joint_plan_rejects_mismatched_endpoints_and_propagates_faults(fault):
    n = node()
    n.move, n.run_action, n.check_arm_path = Mock(), Mock(), Mock()
    q = [.1]*6
    path = buffer_path([1.]*6 if fault == 'wrong_start' else q,
                       [2.]*6 if fault == 'wrong_end' else n.scan_joints)
    n.run_action.return_value = NS(error_code=NS(val=-10 if fault == 'start_collision' else 1),
                                   planned_trajectory=path)
    if fault == 'feedback':
        n.run_action.side_effect = pd.Failure('feedback unavailable')
    malformed = fault.startswith('wrong')
    with pytest.raises(pd.Failure) as exc:
        n.plan_buffer_joints(q, n.scan_joints, 0., 'test')
    assert isinstance(exc.value, pd.PathRejected) == malformed
    assert n.run_action.call_count == (pd.PLAN_ATTEMPTS if malformed else 1)


@pytest.mark.parametrize('persistent', [False, True])
def test_buffer_unknown_moveit_failure_requires_control_plan(persistent):
    from moveit_msgs.msg import CollisionObject
    n = node()
    n.move, n.execute, n.check_arm_path = Mock(), Mock(), Mock()
    start = [.1]*6
    obstacle = CollisionObject(id='pallet_C2_5')
    failed = NS(error_code=NS(val=pd.MoveItErrorCodes.FAILURE))
    clear = NS(error_code=NS(val=pd.SUCCESS), planned_trajectory=buffer_path(start, n.scan_joints))
    n.run_action = Mock(side_effect=[failed, failed if persistent else clear])
    with pytest.raises(pd.Failure, match='99999') as exc:
        n.plan_buffer_joints(start, n.scan_joints, 0., 'return', future=[obstacle])
    assert isinstance(exc.value, pd.PathRejected) == (not persistent)
    forecast, control = n.run_action.call_args_list
    for call in (forecast, control):
        assert call.args[0] is n.move and call.args[1].planning_options.plan_only
    assert forecast.args[1].request == control.args[1].request
    assert forecast.args[1].planning_options.planning_scene_diff.world.collision_objects == [obstacle]
    assert not control.args[1].planning_options.planning_scene_diff.world.collision_objects


def test_empty_buffer_return_limits_joint_excursion_only_after_rejection(tmp_path):
    n = buffer_view_node(tmp_path)
    del n.go_to_scan
    n.require_empty, n.refill_off, n.check_arm_path = Mock(), Mock(), Mock()
    start = [-.1, -1.2, .1, -1.8, -.1, -.5]
    n.scan_joints = [-.2, -1., .2, -1.7, -.2, .5]
    n.arm.return_value = start
    n.buffer_empty_path = Mock(side_effect=pd.PathRejected('no valid direct path'))
    checked = buffer_path(start, n.scan_joints)
    n.run_action = Mock(return_value=NS(error_code=NS(val=1), planned_trajectory=checked))
    n.execute_straight = Mock(side_effect=RuntimeError('execution failed'))
    with patch('pbl_task.vertical_preview.tcp_pose'), pytest.raises(RuntimeError, match='execution failed'):
        n.go_to_scan()
    n.run_action.assert_called_once()
    goal = n.run_action.call_args.args[1]
    assert goal.planning_options.plan_only
    limits = goal.request.path_constraints.joint_constraints
    assert [limit.joint_name for limit in limits] == pd.ARM_JOINTS
    for i, limit in enumerate(limits):
        low, high = limit.position-limit.tolerance_below, limit.position+limit.tolerance_above
        assert low <= min(start[i], n.scan_joints[i]) <= max(start[i], n.scan_joints[i]) <= high
        if i == 2:
            assert low >= 0.
        if i == 4:
            assert high <= 0.
    n.execute_straight.assert_called_once_with(checked, 'return to scan pose')
    assert n.require_empty.call_count == 2


def test_buffer_blocked_approach_replans_yaw_before_moving_and_never_retries_execution(tmp_path):
    from pbl_task import buffer_transfer as bt
    n = buffer_test_node(tmp_path, 'N', feed_type=CompetitionFeed)
    n.buffer_source = n.saved[0]
    a, _ = bt.reference(n, n.saved[0])
    a.above_joints = [.1]*6
    b = pd.Grasp(a.obj, a.yaw + np.pi, 0., a.tcp_z, [.2]*6)
    a.alternatives = (b,)
    del n.pick
    n.set_gripper, n.checked_open_angle, n.apply_objects = Mock(), Mock(return_value=0.), Mock()
    n.plan_buffer_joints = Mock(side_effect=pd.PathRejected('no path'))
    endpoint = [.201]*6
    checked = buffer_path(n.arm(), endpoint)
    n.check_arm_path, n.plan_pick_descent = Mock(), Mock()
    n.preview_pick_lift = Mock()
    n.plan_straight = Mock(side_effect=[pd.PathRejected('80%'), checked])
    n.execute_straight = Mock(side_effect=RuntimeError('execution failed'))
    prepare = Mock()
    with pytest.raises(RuntimeError, match='execution failed'):
        n.pick_with_fallback(a, prepare, buffer_id=n.saved[0]['scene_id'])
    assert [c.args[0] for c in prepare.call_args_list] == [a, b]
    n.execute_straight.assert_called_once_with(checked, 'above B1')
    n.plan_pick_descent.assert_called_once_with(b, endpoint, 0., '하강 사전 검증')
    n.apply_objects.assert_not_called()
    assert not n.pending.exists()


def test_buffer_single_rejected_grasp_defers_without_closing(tmp_path):
    n = buffer_test_node(tmp_path, 'N', feed_type=CompetitionFeed)
    load_test_pallet(n, 'H'*5)
    n.check_closed_grasp.side_effect = pd.PathRejected('closed fingers blocked')
    progress = Mock()
    with patch('pbl_task.buffer_transfer.verify', side_effect=lambda n, e, g, **kw: g):
        assert feed.buffer_transfer.drain(n, 5, progress, final=True) == 0
    n.pick.assert_not_called()
    n.go_to_scan.assert_called_once()
    assert n.saved[0]['area'] == 'N'
    assert any('버퍼 이송 보류' in c.args[0] for c in progress.call_args_list)


def test_buffer_camera_joint_detour_requires_empty_return_before_approach(tmp_path):
    from pbl_task import buffer_transfer as bt
    n = buffer_view_node(tmp_path)
    g, _ = bt.reference(n, n.saved[0])
    n.straight = Mock(side_effect=pd.PathRejected('camera line blocked'))
    n.plan_buffer_joints = Mock(side_effect=[pd.PathRejected('no return'), Mock()])
    n.move_to = Mock()
    n.move_for_close(g)
    assert n.plan_buffer_joints.call_count == 2
    assert all(c.args[1] == n.scan_joints for c in n.plan_buffer_joints.call_args_list)
    n.move_to.assert_called_once_with(n.solve_ik.return_value, 'look at B1 from close')


def test_buffer_view_replans_after_collision_and_vertical_branch_rejection(tmp_path):
    from pbl_task import buffer_transfer as bt
    from moveit_msgs.msg import RobotTrajectory
    n = buffer_view_node(tmp_path)
    g, _ = bt.reference(n, n.saved[0])
    bad = RobotTrajectory()
    bad.joint_trajectory.joint_names = pd.ARM_JOINTS
    bad.joint_trajectory.points = [pd.JointTrajectoryPoint(positions=[0.] * 6)]
    invalid = NS(error_code=NS(val=-2))
    n.run_action = Mock(side_effect=[invalid, NS(error_code=NS(val=1), planned_trajectory=bad), invalid])
    n.straight = Mock(side_effect=pd.PathRejected('80% feasible'))
    n.plan_buffer_joints = Mock(return_value=Mock())
    n.solve_ik.side_effect = [[0.]*6, None, None, None]
    with pytest.raises(pd.BlockedBufferApproach):
        n.move_for_close(g)
    assert len(n.run_action.call_args_list) == 3
    assert all(c.args[0] is n.move and c.args[1].planning_options.plan_only
               for c in n.run_action.call_args_list)


def test_buffer_view_prefers_next_direct_angle_over_joint_detour(tmp_path):
    from pbl_task import buffer_transfer as bt
    n = buffer_view_node(tmp_path)
    g, _ = bt.reference(n, n.saved[0])
    n.run_action = Mock()
    n.straight = Mock(side_effect=[pd.PathRejected('80% feasible'), None])
    n.move_for_close(g)
    n.run_action.assert_not_called()
    a, b = [c.args[0].position for c in n.solve_ik.call_args_list]
    p = g.obj.pose.position
    assert (b.x-p.x, b.y-p.y, b.z) == pytest.approx((p.y-a.y, a.x-p.x, p.z+.3))
    assert n.straight.call_count == 2
    assert all(c.args[1] for c in n.straight.call_args_list)


@pytest.mark.parametrize('failure', ['execution', 'feedback', 'tf', 'start_collision'])
def test_buffer_view_does_not_retry_faults(tmp_path, failure):
    from pbl_task import buffer_transfer as bt
    n = buffer_view_node(tmp_path)
    n.buffer_source = None
    load_test_pallet(n, 'H'*5)
    n.run_action = Mock(return_value=NS(error_code=NS(val=-10)))
    if failure == 'execution':
        n.straight = Mock(side_effect=RuntimeError('execution failed'))
    if failure == 'feedback':
        n.wait.side_effect = pd.Failure('feedback missing')
    if failure == 'tf':
        n.tf.lookup_transform.side_effect = RuntimeError('TF failed')
    with pytest.raises((pd.Failure, RuntimeError), match='execution failed|feedback missing|no TF|MoveIt error -10'):
        bt.drain(n, 5, Mock(), final=True)
    if failure == 'start_collision':
        # All direct views were rejected before the first joint detour.
        assert n.solve_ik.call_count == 4
        n.run_action.assert_called_once()
    else:
        assert n.solve_ik.call_count <= 1
    n.pick.assert_not_called()
    assert not n.moving_cycle and n.buffer_source is n.buffer_target is None


def test_all_buffer_view_angles_blocked_holds_record_and_stops_retrying(tmp_path):
    from pbl_task import buffer_transfer as bt
    n = buffer_view_node(tmp_path)
    n.buffer_source = None
    load_test_pallet(n, 'H'*5)
    n.solve_ik.side_effect = [None, [0.]*6, None, [0.]*6]
    n.run_action = Mock(return_value=NS(error_code=NS(val=-2)))
    n.capture_at_rest = Mock()
    progress = Mock()
    assert bt.drain(n, 5, progress, final=True) == 0
    assert n.solve_ik.call_count == 4 and n.run_action.call_count == 6
    assert '기록 유지' in progress.call_args.args[0]
    assert len(n.buffers.placed) == 1 and n.saved[0]['area'] == 'N'
    n.capture_at_rest.assert_not_called()
    n.go_to_scan.assert_not_called()
    n.pick.assert_not_called()
    assert not n.moving_cycle and n.buffer_source is n.buffer_target is None


@pytest.mark.parametrize('blocked', [pd.BlockedBufferApproach, pd.BlockedDescent])
def test_buffer_deferral_keeps_neighbour_then_retries_after_other_release(tmp_path, blocked):
    from dataclasses import asdict
    from pbl_task import buffer_transfer as bt
    n = buffer_test_node(tmp_path, 'N')
    g = n.plan_grasp(obj('B1'), [])[0]
    item, spot = n.item(g, 'N'), n.spot(g, 'N', 'N')
    n.buffers.add(item.name, item.label, spot, item.height, item.shape)
    n.saved.append(dict(n.saved[0], name=item.name, scene_id='buffer_N_B1_2', placement=asdict(spot)))
    load_test_pallet(n, 'H'*5)
    attempts = []

    def verify(node, entry, initial, *, neighbours):
        attempts.append(entry['name'])
        if len(attempts) == 1:
            raise blocked('blocked')
        if len(attempts) == 2:
            assert len(neighbours) == 1
            assert neighbours[0].pose.position.x == n.saved[0]['placement']['x']
        return initial

    def deliver(grasp, label, *, from_buffer):
        n.buffers.remove(from_buffer['name'])
        n.pallet.add(from_buffer['name'], label, n.buffer_target, from_buffer['height'], from_buffer['shape'])
        n.saved.remove(from_buffer)
        n.saved.append(dict(from_buffer, area=None))

    n.deliver = deliver
    with patch.object(bt, 'verify', side_effect=verify):
        assert bt.drain(n, 5, Mock(), final=True) == 2
    assert attempts == ['B1#1', 'B1#2', 'B1#1']
    assert [c.kwargs['buffer_id'] for c in n.pick.call_args_list] == ['buffer_N_B1_2', 'buffer_N_B1_1']
    assert n.go_to_scan.call_count == 2 + (blocked is pd.BlockedDescent)


@pytest.mark.parametrize('start, expected', [(-143.4, -89.5), (-120., -89.5), (40., 90.5)])
def test_b3_buffer_repick_uses_short_j6_turn_from_close_view(tmp_path, monkeypatch, start, expected):
    from pathlib import Path
    from pbl_task import buffer_transfer as bt
    from pbl_task.labels import rotation_matrix
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    from vertical_layout import vertical_ik

    n = real_cables(buffer_test_node(tmp_path, 'N'))
    n.full_open = n.check_cables = n.vertical = True
    n.cable_travel = 180.
    # Original B3 in the former N strip, 72 × 58 mm with closing along Y.
    entry = n.buffer_source = dict(name='B3#4', label='N', area='N',
                                   placement=dict(box=(.470, .555, .542, .613)))
    b3 = detected('B3', '')
    b3.accepted, b3.grasp_width, b3.yaw_symmetry = True, CATALOG['B3'].grip, np.pi
    b3.pose.position.x, b3.pose.position.y = .506, .584
    b3.pose.orientation.z, b3.pose.orientation.w = np.sin(np.radians(90.5)/2), np.cos(np.radians(90.5)/2)
    n.close_entries = [dict(close=dict(method='top_iou', targeted=True, aligned=True,
                                        top_iou={'B3': .957}, identity='B3', buffer_dz=.001))]
    n.capture_at_rest = Mock(return_value=[b3])
    def move_for_close(_):
        n.arm.return_value[5] = np.radians(start)

    n.move_for_close.side_effect = move_for_close
    targets = []

    def ik(pose, avoid_collisions, seed=None):
        p, rotation = pose.position, rotation_matrix(pose.orientation)
        q = vertical_ik(np.array([p.x, p.y, p.z]), rotation[:, 0], rotation[:, 1])
        assert n.within_cables(q)
        if avoid_collisions:
            targets.append(np.degrees(q[5]))
        return q.tolist()

    n.solve_ik = ik
    g = bt.verify(n, entry, NS(obj=b3))
    assert targets == pytest.approx([38.61, -141.39], abs=.02)
    assert np.degrees(g.yaw) == pytest.approx(expected)
    assert abs(np.degrees(g.above_joints[5])-start) == pytest.approx(min(abs(a-start) for a in targets))
    n.pick.assert_not_called()


def test_buffer_repick_dec28_b2_corner_beyond_n_lower_edge(tmp_path):
    from copy import deepcopy
    from pbl_task import buffer_transfer as bt

    n = buffer_test_node(tmp_path, 'N')
    n.full_open = True
    n.solve_ik = Mock(return_value=[0.]*6)
    entry = dict(name='B2#20', area='N', label='N', scene_id='buffer_N_B2_20',
                 shape='box', stl_pose='box_side_length', height=.080,
                 placement=dict(x=-.024, y=.3325, closing='x', base=pd.TABLE_Z, layer=1,
                                box=(-.045, .310, -.003, .355), open_angle=0., tcp_above_bottom=.0578))
    initial, _ = bt.reference(n, entry)
    fresh = deepcopy(initial.obj)
    fresh.pose.position.x, fresh.pose.position.y = -.023, .330
    yaw = np.radians(-9.5)
    fresh.pose.orientation.z, fresh.pose.orientation.w = np.sin(yaw/2), np.cos(yaw/2)
    n.capture_at_rest = Mock(return_value=[fresh])
    n.close_entries = [dict(close=dict(method='top_iou', targeted=True, aligned=True,
                                       top_iou={'B2': .858}, identity='B2', buffer_dz=0.))]
    assert min(y for x, y in pd.outline(fresh)) == pytest.approx(.304343, abs=1e-6)
    assert bt.verify(n, entry, initial).obj is fresh
    assert any('이탈 0.66 mm' in c.args[0] for c in n.status.call_args_list)
    assert n.areas['N'][2] == .305
    entry['placement']['box'] = (-.045, .304, -.003, .349)
    with pytest.raises(pd.Failure, match='저장 위치'):
        bt.source_region(n, entry)


@pytest.mark.parametrize('area', ['F', 'N'])
@pytest.mark.parametrize('edge', range(4))
def test_buffer_repick_outline_limit_before_collision_checks(tmp_path, area, edge):
    from pbl_task import buffer_transfer as bt

    n = buffer_test_node(tmp_path, area)
    n.closed_world = False
    entry, = n.saved
    initial, _ = bt.reference(n, entry)
    n.capture_at_rest = Mock(return_value=[initial.obj])
    n.close_entries = [dict(close=dict(method='top_iou', targeted=True, aligned=True,
                                       top_iou={'B1': .90}, identity='B1', buffer_dz=0.))]
    # Isolate the footprint test from the independent 10 mm centre-shift limit.
    point = [initial.obj.pose.position.x, initial.obj.pose.position.y]
    sign = 1 if edge % 2 else -1
    with patch.object(pd, 'outline', return_value=[point]), \
            patch.object(bt.rv, 'lift_blocked', return_value=True) as blocked:
        point[edge//2] = n.areas[area][edge] + sign*.015
        with pytest.raises(pd.Failure, match=bt.rv.LIFT_COLLISION_REASON):
            bt.verify(n, entry, initial)
        blocked.assert_called_once()
        point[edge//2] += sign*.0001
        with pytest.raises(pd.Failure, match='15.10 mm · 허용 15 mm 초과'):
            bt.verify(n, entry, initial)
        blocked.assert_called_once()
    n.pick.assert_not_called()


@pytest.mark.parametrize('area', ['F', 'N'])
def test_buffer_repick_respects_closed_world_after_matching(tmp_path, area):
    from copy import deepcopy
    from pbl_interfaces.msg import DetectedObject
    from pbl_perception.catalog import RESIDUAL_BOX
    from pbl_task import buffer_transfer as bt, real_vertical as rv
    n = buffer_test_node(tmp_path, area)
    n.full_open = True
    n.solve_ik = Mock(return_value=[0.]*6)
    entry, = n.saved
    initial, _ = bt.reference(n, entry)
    fresh = deepcopy(initial.obj)
    edge = DetectedObject(shape=RESIDUAL_BOX, length=.004, width=.004, height=.044)
    edge.pose = deepcopy(fresh.pose)
    # The long B1 edge runs perpendicular to the chosen closing direction.
    if entry['placement']['closing'] == 'y':
        edge.pose.position.x += .034
    else:
        edge.pose.position.y += .034
    edge.pose.position.z = pd.TABLE_Z + edge.height
    seen = [edge, fresh]
    info = dict(method='top_iou', targeted=True, aligned=True, top_iou={'B1': .86},
                identity='B1', buffer_dz=.0029)
    n.close_entries = [dict(close=None), dict(close=info)]
    n.capture_at_rest = Mock(return_value=seen)
    assert rv.lift_blocked(fresh, seen)
    n.closed_world = False
    with pytest.raises(pd.Failure, match=rv.LIFT_COLLISION_REASON):
        bt.verify(n, entry, initial)
    n.solve_ik.assert_not_called()
    n.closed_world = True
    assert bt.verify(n, entry, initial).obj is fresh
    assert seen == [edge, fresh] and '잔여 칸·조각 1개' in n.status.call_args.args[0]
    n.solve_ik.return_value = None
    with pytest.raises(pd.BlockedDescent, match=pd.GRASP_IK_REASON):
        bt.verify(n, entry, initial)
    n.solve_ik.return_value = [0.]*6
    # Keep a real neighbour in the sweep even if the close detector reports
    # only residual cells there. An identified neighbour must also block it.
    neighbour = deepcopy(fresh)
    if entry['placement']['closing'] == 'y':
        neighbour.pose.position.y += .053
    else:
        neighbour.pose.position.x += .053
    with pytest.raises(pd.Failure, match=pd.FINGER_COLLISION_REASON):
        bt.verify(n, entry, initial, neighbours=[neighbour])
    seen[0] = neighbour
    with pytest.raises(pd.Failure, match=pd.FINGER_COLLISION_REASON):
        bt.verify(n, entry, initial)
    n.pick.assert_not_called()


@pytest.mark.parametrize('area', ['F', 'N'])
@pytest.mark.parametrize('final', [False, True])
def test_fragile_waits_without_close_inspection_or_pick(tmp_path, area, final):
    from pbl_task import buffer_transfer as bt
    n = buffer_test_node(tmp_path, area, 'F')
    progress = Mock()
    assert bt.drain(n, 5, progress, final=final) == 0
    n.move_for_close.assert_not_called()
    n.close_detector.assert_not_called()
    n.pick.assert_not_called()
    assert len(n.saved) == len(n.buffers.placed) == 1 and not n.pallet.placed
    assert n.saved[0]['area'] == area and '버퍼 유지' in progress.call_args.args[0]


def test_legacy_unknown_buffer_is_not_loaded(tmp_path):
    from pbl_task import buffer_transfer as bt
    n = buffer_test_node(tmp_path, 'N', '?')
    progress = Mock()
    assert bt.drain(n, 5, progress, final=True) == 0
    n.move_for_close.assert_not_called()
    n.pick.assert_not_called()
    assert len(n.saved) == len(n.buffers.placed) == 1
    assert '라벨 미확인' in progress.call_args.args[0]


def load_test_pallet(n, labels='H'*5 + 'N'*12):
    from dataclasses import asdict
    g = n.plan_grasp(obj('B1'), [])[0]
    for label in labels:
        item = n.item(g, label)
        spot = n.placement(item)
        n.pallet.add(item.name, label, spot, item.height, item.shape)
        n.saved.append(dict(name=item.name, label=label, height=item.height, shape=item.shape,
                            placement=asdict(spot), stl_pose='box', scene_id='pallet_'+item.name.replace('#', '_')))


def test_reloaded_pallet_with_unknown_instead_of_last_normal_still_holds_fragile(tmp_path):
    from pbl_task import buffer_transfer as bt
    initial = buffer_test_node(tmp_path)
    load_test_pallet(initial, 'H'*5 + 'N'*11 + '?')
    initial.save_pallet(initial.saved)
    n = batch_node()
    n.pallet.max_layers = feed.series_packing.UNLIMITED
    n.series_active = n.use_buffers = True
    n.state_path, n.pallet_area, n.reset_pallet = initial.state_path, initial.pallet_area, False
    n.apply_objects = Mock()
    n.load_pallet()
    assert feed.series_packing.normal_on_pallet(n.pallet) == 11
    assert bt.drain(n, 5, Mock(), final=True) == 0
    n.pick.assert_not_called()


def test_front_inspection_needs_free_buffer_for_possible_fragile():
    n = batch_node()
    n.pallet.max_layers = feed.series_packing.UNLIMITED
    n.series_active = n.use_buffers = True
    n.front_yolo = object()
    n.top_label = None
    g = n.plan_grasp(obj('B1'), [])[0]
    item = n.item(g, 'H')
    n.pallet.add(item.name, item.label, n.placement(item), item.height, item.shape)
    n.spot = Mock(return_value=None)
    assert n.destination_for(g, 'N') == n.destination_for(g, '?') == 'pallet'
    assert not n.has_destination(g, '?')
    assert '정면 검사에서 F' in n.status.call_args.args[0]
    n.top_label = 'N'
    assert n.has_destination(g, '?')


def test_old_n_is_recovered_at_saved_location_but_new_drops_use_new_region(tmp_path):
    from pbl_task import buffer_transfer as bt
    old = buffer_test_node(tmp_path, 'N')
    entry, = old.saved
    site = entry['placement']
    x0, y0, x1, y1 = site['box']
    dx, dy = .510-site['x'], .610-site['y']
    site.update(x=.510, y=.610, box=[x0+dx, y0+dy, x1+dx, y1+dy])
    old.save_pallet(old.saved)
    n = batch_node()
    n.state_path, n.pallet_area, n.reset_pallet = old.state_path, old.pallet_area, False
    n.apply_objects = Mock()
    n.load_pallet()
    saved, = n.saved
    initial, _ = bt.reference(n, saved)
    assert (initial.obj.pose.position.x, initial.obj.pose.position.y) == (.510, .610)
    assert n.buffers.owner.max() == 0
    assert n.spot(initial, 'N').box[2] <= .140
    saved['placement']['box'] = [.170, .340, .215, .410]
    with pytest.raises(pd.Failure, match='버퍼 밖'):
        bt.reference(n, saved)


def test_buffer_repick_verifies_fresh_depth_and_keeps_the_original_serial_and_label(tmp_path):
    from pbl_task import buffer_transfer as bt, real_vertical as rv
    n = buffer_test_node(tmp_path)
    load_test_pallet(n)
    n.close_entries = [{'close':dict(method='top_iou', targeted=True, aligned=True,
                                     top_iou={'B1': .99}, identity='B1', buffer_dz=.001)}]
    n.capture_at_rest = Mock(side_effect=lambda **kw: [kw['target']])
    for name in ('check_gap', 'check_held_gap', 'execute_straight', 'straight', 'set_gripper', 'apply_objects'):
        setattr(n, name, Mock())
    n.transfer_plan = Mock(return_value=(None, None, None))
    n.expected_gap = Mock(return_value=.045)
    held = set()
    n.attached = lambda: held.copy()

    def pick(g, *, buffer_id):
        assert buffer_id == 'buffer_F_B1_1'
        assert n.moving_cycle and n.saved[0]['area'] == 'F'
        n.pending.write_text('B1')
        held.add(rv.HELD)

    n.pick.side_effect = pick
    n.apply_objects.side_effect = lambda *args: held.clear() if len(args) == 2 else None
    def replan(node, obj, seen, **kw):
        return node.plan_grasp(obj, seen)

    with patch.object(bt.RealPick, 'plan_grasp', replan):
        assert bt.drain(n, 5, Mock(), final=True) == 1
    n.close_detector.assert_called_once_with(buffer=True)
    n.check_closed_grasp.assert_called_once()
    n.preview_delivery.assert_called_once()
    n.go_to_scan.assert_called_once()
    assert not n.buffers.placed and not n.moving_cycle and n.buffer_source is n.buffer_target is None
    assert len(n.pallet.placed) == len(n.saved) == 18
    e = n.saved[-1]
    assert e['name'] == 'B1#1' and e['scene_id'] == 'pallet_B1_1' and e['label'] == 'F'
    assert e['label_view'] == 'front' and e['inspection_file'] == 'sample.png' and 'area' not in e
    restored = batch_node()
    restored.pallet.max_layers = feed.series_packing.UNLIMITED
    restored.state_path, restored.pallet_area, restored.reset_pallet = n.state_path, n.pallet_area, False
    restored.apply_objects = Mock()
    restored.load_pallet()
    assert not restored.buffers.placed and restored.pallet.placed[-1].name == 'B1#1'


@pytest.mark.parametrize('failure', ['wrong_id', 'metadata', 'height', 'blocked', 'unknown_version'])
def test_buffer_failure_never_picks_or_deletes_the_record(tmp_path, failure):
    from pbl_task import buffer_transfer as bt
    n = buffer_test_node(tmp_path)
    load_test_pallet(n)
    info = dict(method='top_iou', targeted=True, aligned=True, top_iou={'B1': .99},
                identity='B1', buffer_dz=.001)
    if failure == 'wrong_id':
        n.saved[0]['scene_id'] = 'pallet_B1_1'
    if failure == 'metadata':
        n.saved[0]['placement']['x'] = .99
    if failure == 'height':
        info['buffer_dz'] = .010
    if failure == 'blocked':
        info['clearance_error'] = 'no depth'
    if failure == 'unknown_version':
        del info['buffer_dz']
    n.close_entries = [{'close':info}]
    n.capture_at_rest = Mock(side_effect=lambda **kw: [kw['target']])
    with pytest.raises(pd.Failure):
        bt.drain(n, 5, Mock(), final=True)
    assert len(n.buffers.placed) == 1 and len(n.saved) == 18 and len(n.pallet.placed) == 17
    n.pick.assert_not_called()
    n.go_to_scan.assert_not_called()
    assert not n.moving_cycle and n.buffer_source is n.buffer_target is None


@pytest.mark.parametrize('seed,codes,mixed,remaining,unprocessed', [
    (14, ('B1', 'B2'), False, 0, 0), (362, tuple(CATALOG), False, 0, 0),
    (41, tuple(CATALOG), False, 0, 0), (500, tuple(CATALOG), False, 0, 0),
    (4930, tuple(CATALOG), True, 1, 0),
    (465, tuple(CATALOG), True, 0, 0), (12, tuple(CATALOG), False, 7, 0),
    # Same orders in the smaller legacy buffers must stop without unloading F.
    (465, tuple(CATALOG), True, 4, 8), (12, tuple(CATALOG), False, 5, 9)])
def test_single_pallet_series_22_with_real_placement_records(tmp_path, seed, codes, mixed, remaining, unprocessed):
    """No robot or ROS graph. Feed real packing and persistence with perfect wrist readings."""
    import random
    from collections import Counter
    from pbl_perception import side_box, side_hex
    from pbl_task import ba_tip, buffer_transfer, gripper, real_vertical as rv, series_packing as sp

    n = batch_node(buffers=pd.CELL_LAYOUTS['vertical_compact']['buffers'] if unprocessed else None,
                   feed_type=CompetitionFeed)
    n.state_path, n.pending = str(tmp_path/'state.json'), tmp_path/'pending'
    n.pallet_area = pd.CELL_LAYOUTS['vertical_x340']['pallet']
    n.pallet = Pallet(*n.pallet_area, top=.025, max_layers=sp.UNLIMITED, fingers=ba_tip,
                      carry_support=sp.MIN_CARRY)
    n.pallet.MARGIN, n.pallet.GAP = .006, .010
    b = n.buffers
    n.buffers = Pallet(b.x_min, b.x_max, b.y_min, b.y_max, top=pd.TABLE_Z, max_layers=1,
                       keep_grip=True, fill='rows', check_repick=True, fingers=ba_tip)
    n.registration_error, n.series_active, n.front_yolo = '', True, object()
    n.supply_scene, n.close_detector = Mock(), Mock(return_value=nullcontext(Mock()))
    n.transfer_plan = Mock(return_value=(None, None, None))
    for name in ('check_gap', 'check_held_gap', 'execute_straight', 'straight', 'set_gripper', 'apply_objects'):
        setattr(n, name, Mock())
    held, supply, returns = set(), [], []
    repicked = {}
    n.attached = lambda: held.copy()
    n.apply_objects.side_effect = lambda *args: held.clear() if len(args) == 2 else None
    n.multiview = Mock(side_effect=lambda: list(supply))
    n.capture_at_rest = Mock(side_effect=lambda: list(supply))

    def plan(part, _):
        model = side_box.part_of(part)
        z = n.grasp_tcp_z(part.code, pd.TABLE_Z+model.height, model.grip, part=model)
        return pd.Grasp(part, 0., gripper.OPEN_ANGLE, z, None), ''

    def pick(g, *, buffer_id=None):
        n.pending.write_text(g.obj.code)
        held.add(rv.HELD)
        if buffer_id is None:
            supply.remove(next(p for p in supply if p.pose.position.y == g.obj.pose.position.y))
        else:
            returns.append(buffer_id)
            source = next(e for e in n.saved if e['scene_id'] == buffer_id)
            repicked[source['name']] = (source['stl_pose'], source['label'])

    n.pick.side_effect, n.plan_grasp = pick, plan
    n.refine_grasp = lambda g, _: (setattr(n, 'top_label', g.obj.sticker) or g)
    rng = random.Random(seed)
    labels = list('H'*5+'F'*5+'N'*12)
    rng.shuffle(labels)
    parts = [rng.choice(codes) for _ in labels]
    retries = 0
    def verify(node, entry, initial, *, neighbours):
        if entry['label'] == 'F' and not sp.fragile_ready(node.pallet):
            assert len(node.saved) == 22
            for other in node.saved:
                if other.get('area') and other['label'] in ('H', 'N'):
                    _, item = buffer_transfer.reference(node, other)
                    assert sp.choose(node.pallet, item, heavy=sp.heavy_on_deck(node.pallet)) is None
        return initial

    with patch.object(buffer_transfer, 'verify', side_effect=verify):
        for start in range(0, 22, 4):
            for j, label in enumerate(labels[start:start+4]):
                p = obj(parts[start+j])
                p.shape, p.sticker, p.pose.position.y = CATALOG[p.code].shape, label, -.18+j*.12
                if mixed and p.shape == 'box':
                    p.shape = rng.choice((p.shape, side_box.WIDTH, side_box.poses(p.code)[-1]))
                elif mixed and p.shape == 'hex':
                    p.shape = rng.choice((p.shape, side_box.HEX_SIDE))
                model = side_box.part_of(p)
                p.length, p.width, p.height, p.grasp_width = model.length, model.width, model.height, model.grip
                if p.shape in side_box.POSES:
                    # As delivered by perception, before RealFeed.relax converts
                    # the measured axis and transverse dimensions to a grasp.
                    p.accepted = False
                    p.pose.orientation = NS(x=0., y=0., z=0., w=1.)
                    if p.shape == side_box.HEX_SIDE:
                        p.reason = side_hex.CONFIRMED
                        p.length, p.width = CATALOG[p.code].height, CATALOG[p.code].length
                    else:
                        p.reason = side_box.CONFIRMED
                        p.length, p.width, p.height = side_box.dimensions(p.code, p.shape)
                supply.append(p)
            count = len(supply)
            done = n.feed_batch(count)
            if done < count:
                # A later H or buffer transfer may free a position. Simulate the
                # operator requesting a new scan of just the remaining supply.
                assert len(supply) == count-done and not held and not n.moving_cycle
                retries += 1
                retried = n.feed_batch(count-done)
                if retried < count-done:
                    assert unprocessed and len(supply) == count-done-retried
                    assert not held and not n.moving_cycle
                    break
            assert not supply and not held and not n.moving_cycle
            assert len(n.saved) == start+count
    assert n.multiview.call_count == start//4 + 1 + retries and returns
    assert len(n.saved) == 22 - unprocessed
    assert len(n.pallet.placed) == len(n.saved) - remaining and len(n.buffers.placed) == remaining
    assert {e['name'].split('#')[1] for e in n.saved} == {str(i) for i in range(1, len(n.saved)+1)}
    totals = Counter(p.label for p in n.pallet.placed + n.buffers.placed)
    assert totals + Counter(p.sticker for p in supply) + Counter(labels[start+count:]) == feed.LABEL_TARGETS
    heavy = normal = 0
    for p in n.pallet.placed:
        if p.label == 'H':
            assert p.placement.layer == 1
            heavy += 1
        elif p.label == 'N':
            normal += 1
            if p.placement.layer == 1:
                assert heavy == 5
        elif p.label == 'F':
            assert (heavy, normal) == (5, 12)
    if seed == 12 and not unprocessed:
        # Two N cannot be placed. All five F must still be in the buffers.
        assert Counter(p.label for p in n.buffers.placed) == {'F': 5, 'N': 2}
    if unprocessed:
        assert not sp.fragile_ready(n.pallet)
        assert Counter(p.label for p in n.buffers.placed) == {'F': 2, 'N': remaining-2}
    else:
        assert heavy == 5
    assert all((e['stl_pose'], e['label']) == repicked[e['name']] for e in n.saved if e['name'] in repicked)
    if codes == tuple(CATALOG) and not unprocessed:
        assert max(p.placement.layer for p in n.pallet.placed) >= (4 if remaining else 5)
        assert {p.shape for p in n.pallet.placed} == {'hex', 'box', 'cylinder'}
    if seed in (41, 500):
        assert n.pallet.max_height > n.pallet.top + .320
    if mixed:
        assert any(e['stl_pose'] in side_box.POSES for e in n.saved)
    assert not n.pallet.check()
    assert n.pallet.max_height == pytest.approx(max(p.placement.base + p.height for p in n.pallet.placed))
    assert all(sp.centred(n.pallet, p.placement) for p in n.pallet.placed)
    waiting = {p.name for p in n.buffers.placed}
    for e in n.saved:
        if e['name'] in waiting:
            assert e['area'] in ('N', 'F') and e['scene_id'].startswith('buffer_' + e['area'] + '_')
        else:
            assert e['scene_id'].startswith('pallet_') and not e.get('area')


def test_final_buffer_uses_recorded_labels_and_keeps_blocked_heavy_on_floor(tmp_path):
    from dataclasses import asdict
    from pbl_task import buffer_transfer as bt
    n = buffer_test_node(tmp_path, 'F')
    g = n.plan_grasp(obj('B1'), [])[0]
    load_test_pallet(n, 'H'*6 + 'N'*10)
    for label in 'FFFHH':
        area = 'F' if label == 'F' else 'N'
        item, spot = n.item(g, label), n.spot(g, area, label)
        n.buffers.add(item.name, label, spot, item.height, item.shape)
        n.saved.append(dict(n.saved[0], name=item.name, label=label, area=area,
                            scene_id=f"buffer_{area}_{item.name.replace('#', '_')}", placement=asdict(spot)))
    assert len(n.saved) == 22
    original = n.pallet.fingers_clear
    n.pallet.fingers_clear = lambda x, y, hx, hy, closing, base, *args: (
        base > n.pallet.top and original(x, y, hx, hy, closing, base, *args))

    def deliver(grasp, label, *, from_buffer):
        assert label == 'F'
        target = n.placement(n.item(grasp, label))
        assert target.layer > 1 and target == n.buffer_target
        n.buffers.remove(from_buffer['name'])
        n.pallet.add(from_buffer['name'], label, target, from_buffer['height'], from_buffer['shape'])
        n.saved.remove(from_buffer)
        n.saved.append(dict(from_buffer, area=None))

    n.deliver = deliver
    progress = Mock()
    with patch.object(bt, 'verify', side_effect=lambda node, entry, initial, **kw: initial):
        assert bt.drain(n, 5, progress, final=True) > 0
    assert sum(p.label == 'H' for p in n.buffers.placed) == 2
    assert 'H 8 · N 10 · F 4' in progress.call_args_list[0].args[0]
    assert len(n.saved) == 22 and n.buffer_counts is None
    assert not feed.series_packing.fragile_ready(n.pallet)


@pytest.mark.parametrize('shape, score, ok', [
    ('box_side_width', .643, True), ('box_side_length', .60, True),
    ('box_side_width', .599, False), ('hex_side', .60, True),
    ('box', .725, False), ('box', .75, True)])
def test_buffer_close_threshold_by_recorded_pose(shape, score, ok):
    from pbl_task import real_vertical as rv
    part = obj('H1' if shape == 'hex_side' else 'B2')
    part.shape, part.reason = shape, ''
    part.pose.position.z = pd.TABLE_Z + part.height
    part.pose.orientation = NS(z=0., w=1.)
    key = part.code if shape == 'box' else part.code + ' 누움'
    info = dict(method='top_iou', targeted=True, identity=key, top_iou={key: score})
    index, reason = rv.close_match(part, [part], [{'close': info}], .02, buffer=True)
    assert index == 0 and (not reason) == ok


def test_transfer_validation_blocks_before_pick_and_defers_instead_of_gripping():
    n = node()
    n.front_yolo, n.top_label = object(), 'H'
    target = obj('C2')
    n.status = Mock()
    n.preview_delivery.side_effect = feed.real_vertical.NoSlotBeforePick('blocked carry')
    with pytest.raises(feed.real_vertical.NoSlotBeforePick, match='blocked carry'):
        n.cycle([target], n.plan_grasp(target, [target])[0])
    n.pick.assert_not_called()
    n.inspect_held.assert_not_called()


def test_transfer_labels_cover_front_only_and_keep_buffer_label():
    n = node()
    n.front_yolo = object()
    n.top_label = None
    assert set(n.delivery_labels(None)) == {'H', 'N', 'F'}
    n.top_label = 'N'
    assert n.delivery_labels(None) == ('N',)
    n.buffer_source = {'label': 'F', 'area': 'N'}
    assert n.delivery_labels(None) == ('F',)


@pytest.mark.parametrize('measured', [False, True])
def test_descent_blocked_before_or_after_approach_rechecks_other_yaw(measured):
    n = batch_node()
    target = obj('B4')
    target.shape, target.grasp_width = 'box', target.width
    a, b = [pd.Grasp(target, np.radians(yaw), 0., pd.TABLE_Z+.0361, [0.]*5+[j])
            for yaw, j in [(96.7, -.5), (6.7, 1.07)]]
    a.alternatives = (b,)
    n.source_index = 0
    n.require_empty = Mock()
    n.pick = RealFeed.pick.__get__(n)
    n.move_to, n.apply_objects = Mock(), Mock()
    n.set_gripper = Mock()
    n.check_gap = Mock(return_value=.095)
    n.check_arm_path = Mock()
    n.arm = Mock(return_value=[.01]*6)
    bad = pd.PathRejected('descend: straight path only 81% feasible')
    n.preview_pick_lift = Mock()
    n.plan_straight = Mock(side_effect=([Mock()] if measured else []) + [bad, Mock(), Mock()])
    # End the test at the execution boundary, with the source still in the scene.
    n.execute_straight = Mock(side_effect=pd.Failure('execution fault'))
    prepare = Mock()
    with pytest.raises(pd.Failure, match='execution fault'):
        n.pick_with_fallback(a, prepare)
    assert [c.args[0] for c in prepare.call_args_list] == [a, b]
    assert n.move_to.call_count == 1 + int(measured)
    assert n.move_to.call_args.args[0] == b.above_joints
    assert n.plan_straight.call_args_list[-2].kwargs['start'] == b.above_joints
    assert n.plan_straight.call_args.kwargs['start'] == [.01]*6
    assert all(c.args[1] and 'open_angle' in c.kwargs for c in n.plan_straight.call_args_list)
    n.require_empty.assert_called_once()
    n.execute_straight.assert_called_once()
    n.apply_objects.assert_not_called()
    n.pending.write_text.assert_not_called()
    assert all(call.args[1] == 'open' for call in n.set_gripper.call_args_list)


@pytest.mark.parametrize('blocked', [feed.real_vertical.DescentRejected, feed.real_vertical.LiftRejected])
def test_all_pick_yaws_blocked_then_other_part_first_and_rescan(blocked):
    n = batch_node()
    first, second = obj('C4'), obj('B1')
    second.pose.position.y = .12
    n.multiview = Mock(return_value=[first, second])
    n.capture_at_rest = Mock(side_effect=[[first, second], [first]])
    n.require_empty = Mock()
    calls = []

    def pick(g):
        calls.append(g.obj.code)
        if len(calls) < 3:
            raise blocked('path blocked')

    def cycle(objects, grasp):
        n.source_index = objects.index(grasp.obj)
        grasp.yaw = 0.
        grasp.alternatives = (NS(obj=grasp.obj, yaw=np.pi),)
        g = n.pick_with_fallback(grasp, Mock())
        n.saved.append(dict(name=g.obj.code, label='N', placement=dict(layer=1)))

    n.pick, n.cycle = pick, cycle
    assert n.feed_batch(2) == 2
    assert calls == ['C4', 'C4', 'B1', 'C4']
    assert [e['name'] for e in n.saved] == ['B1', 'C4']
    assert n.capture_at_rest.call_count == 2
    n.multiview.assert_called_once()


def test_descent_rejection_never_masks_a_feedback_fault():
    n = batch_node()
    target = obj('C4')
    g = NS(obj=target, yaw=0., alternatives=(NS(obj=target, yaw=np.pi),))
    n.pick.side_effect = feed.real_vertical.DescentRejected('81%')
    n.require_empty = Mock(side_effect=pd.Failure('feedback stale'))
    with pytest.raises(pd.Failure, match='feedback stale'):
        n.pick_with_fallback(g, Mock())
    n.pick.assert_called_once()
    n.go_to_scan.assert_not_called()


@pytest.mark.parametrize('rejection', [pd.PathRejected, feed.real_vertical.NoSlotBeforePick])
def test_blocked_descent_skips_infeasible_alternate_preflight(rejection):
    n = batch_node()
    target = obj('B4')
    a, b, c = [NS(obj=target, yaw=y) for y in (1.69, .12, -3.02)]
    a.alternatives = (b, c)
    prepare = Mock(side_effect=[None, rejection('blocked alternative'), None])
    n.require_empty = Mock()
    n.pick.side_effect = [feed.real_vertical.DescentRejected('81%'), None]
    assert n.pick_with_fallback(a, prepare) is c
    assert [call.args[0] for call in n.pick.call_args_list] == [a, c]
    assert prepare.call_count == 3
    assert n.require_empty.call_count == 2


@pytest.mark.parametrize('buffer_id', [None, 'buffer_N_B2_16'])
def test_failed_carry_before_first_pick_replans_b2_opposite_yaw(buffer_id):
    n = batch_node()
    target = obj('B2')
    a, b = [NS(obj=target, yaw=np.radians(yaw)) for yaw in (39.5, -140.5)]
    a.alternatives = (b,)
    n.require_empty = Mock()
    tried = []

    def prepare(g):
        tried.append(g.yaw)
        assert n._preview_grasp is None and not n._preview_skips
        if g is a:
            n._preview_grasp = g
            n._preview_skips['?', 'pallet'] = [(0.312, 0.328, 'y')]
            raise feed.real_vertical.NoSlotBeforePick('preview release: 62.7%')

    assert n.pick_with_fallback(a, prepare, buffer_id=buffer_id) is b
    assert tried == [a.yaw, b.yaw]
    n.require_empty.assert_called_once()
    n.pick.assert_called_once_with(b, **({'buffer_id': buffer_id} if buffer_id else {}))


def test_preflight_keeps_all_failed_yaws_empty_and_does_not_retry_faults():
    n = batch_node()
    target = obj('B2')
    a = NS(obj=target, yaw=0., alternatives=(NS(obj=target, yaw=np.pi),))
    n.require_empty = Mock()
    blocked = Mock(side_effect=feed.real_vertical.NoSlotBeforePick('blocked carry'))
    with pytest.raises(feed.real_vertical.NoSlotBeforePick, match='2방향'):
        n.pick_with_fallback(a, blocked)
    assert blocked.call_count == 2
    n.pick.assert_not_called()
    timeout = Mock(side_effect=pd.Failure('service timeout'))
    with pytest.raises(pd.Failure, match='service timeout'):
        n.pick_with_fallback(a, timeout)
    timeout.assert_called_once_with(a)
    n.pick.assert_not_called()
    n.pick.side_effect = pd.PathRejected('execution failure')
    with pytest.raises(pd.PathRejected, match='execution failure'):
        n.pick_with_fallback(a, Mock())
    n.pick.assert_called_once_with(a)


def test_excess_heavy_rechecks_other_views_without_rewriting_records():
    n = node(CompetitionFeed)
    n.series_active, n.pallet.max_layers = True, feed.series_packing.UNLIMITED
    n.front_yolo = NS(valid_inspection=True, associated_frames=10)
    n.top_label = 'H'
    n.saved = [dict(name=f'B4#{i}', label='H') for i in range(1, 5)]
    assert not n.front_needed()
    n.saved.append(dict(name='C2#5', label='H', area='N'))
    assert n.front_needed()
    assert n.delivery_labels(None) == ('N', 'F')
    assert n.feed_label(None, 'H') == '?'
    assert n.feed_label(None, '?') == '?'
    g = NS(obj=obj('H1'))
    n.read_front = Mock(return_value=('H', True))
    n.inspect_front_sides = Mock(return_value='N')
    assert n.feed_label(g.obj, n.look_at_held(g)) == 'N'
    n.inspect_front_sides.assert_called_once_with(g)
    assert all(e['label'] == 'H' for e in n.saved)
    n.buffer_source = n.saved[-1]
    assert n.delivery_labels(g) == ('H',)


@pytest.mark.parametrize('feed_type', [RealFeed, CompetitionFeed])
def test_only_standard_panel_tries_final_fragile_fallback_with_normal_waiting(tmp_path, feed_type):
    from pbl_task import buffer_transfer as bt
    n = buffer_test_node(tmp_path, 'N', feed_type=feed_type)
    load_test_pallet(n, 'H'*5 + 'N'*11)
    # Only the scheduling decision is under test. No buffer pickup is executed.
    n.saved.extend(dict(name=f'B1#{i}', label='F', area='F',
                        placement=n.saved[0]['placement']) for i in range(18, 23))
    n.buffers = NS(check=lambda: False, placed=[NS(name=e['name']) for e in n.saved if e.get('area')])
    with patch.object(bt, 'reference', side_effect=lambda _, e: (None, NS(label=e['label']))), patch.object(
            bt.series_packing, 'next_buffer', return_value=None) as schedule:
        assert bt.drain(n, 5, Mock(), final=True) == 0
    assert schedule.call_args_list[0].kwargs == {'heavy': 5, 'normal': 12, 'final': True}
    if feed_type is CompetitionFeed:
        assert schedule.call_count == 1
    else:
        assert schedule.call_count == 3
        assert all(it.label == 'F' for it in schedule.call_args.args[1])


def test_standard_camera_still_tries_joint_path_at_first_angle(tmp_path):
    from pbl_task import buffer_transfer as bt
    n = buffer_view_node(tmp_path, RealFeed)
    g, _ = bt.reference(n, n.saved[0])
    n.straight = Mock(side_effect=pd.PathRejected('80% feasible'))
    n.move_to, n.plan_buffer_joints = Mock(), Mock()
    n.move_for_close(g)
    n.move_to.assert_called_once_with(n.solve_ik.return_value, 'look at B1 from close')
    n.plan_buffer_joints.assert_not_called()
    assert n.solve_ik.call_count == 1


@pytest.mark.parametrize('feed_type', [RealFeed, CompetitionFeed])
def test_series_layout_and_heavy_limit_selected_by_execution_file(feed_type):
    n = node(feed_type)
    n.pallet.max_layers = feed.series_packing.UNLIMITED
    n.series_active = n.pallet.centered_60 = True
    n.saved = [dict(label='H') for _ in range(5)]
    n.top_label = 'H'
    n.configure_series(n.pallet)
    if feed_type is CompetitionFeed:
        assert n.pallet.scan_pending is True
        assert n.top_decision() is None
    else:
        assert n.pallet.scan_pending is None
        assert n.top_decision() == 'H'
    n.saved.extend(dict(label='N') for _ in range(17))
    n.configure_series(n.pallet)
    assert n.pallet.scan_pending is (False if feed_type is CompetitionFeed else None)


@pytest.mark.parametrize('measured', [False, True])
@pytest.mark.parametrize('buffer_id', [None, 'buffer_N_B4_1'])
def test_blocked_lift_changes_direction_before_descent(measured, buffer_id):
    from pbl_task import gripper, real_vertical as rv
    n = batch_node()
    target = obj('B4')
    target.shape = 'box'
    target.pose.position.x, target.pose.position.y = .708, -.147
    first, second = [pd.Grasp(target, np.radians(angle), 0., pd.TABLE_Z+.0395, [.1]*6)
                     for angle in (94.3, 4.3)]
    first.alternatives = (second,)
    del n.pick
    n.source_index = 2
    n.set_gripper, n.apply_objects, n.move_to, n.require_empty = Mock(), Mock(), Mock(), Mock()
    n.checked_open_angle = Mock(return_value=0.)
    n.execute_straight = Mock(side_effect=pd.Failure('execution boundary'))
    n.check_arm_path = Mock()
    n.plan_pick_descent = Mock(return_value=buffer_path([.1]*6, [.2]*6))
    n.lift_preview = Mock()
    n.wait = lambda result, *_: result
    ok = rv.PreviewLift.Response(status=rv.PreviewLift.Response.OK)
    from trajectory_msgs.msg import JointTrajectoryPoint
    for path, a, b in [(ok.separation, .2, .21), (ok.lift, .21, .3)]:
        path.joint_names = pd.ARM_JOINTS
        path.points = [JointTrajectoryPoint(positions=[v]*6) for v in (a, b)]
    blocked = rv.PreviewLift.Response(status=rv.PreviewLift.Response.BLOCKED,
                                      reason='lift: collision B4 / neighbour')
    n.lift_preview.call_async.side_effect = ([ok] if measured else []) + [blocked, ok, ok]
    prepare = Mock()
    with pytest.raises(pd.Failure, match='execution boundary'):
        n.pick_with_fallback(first, prepare, buffer_id=buffer_id)
    assert [c.args[0] for c in prepare.call_args_list] == [first, second]
    assert n.move_to.call_count == 1 + int(measured)
    assert n.move_to.call_args.args[0] is second.above_joints
    n.execute_straight.assert_called_once_with(n.plan_pick_descent.return_value, 'descend')
    assert all(c.args[1] == 'open' for c in n.set_gripper.call_args_list)
    n.apply_objects.assert_not_called()
    n.pending.write_text.assert_not_called()
    n.require_empty.assert_called_once()
    assert n.check_arm_path.call_count == 2 * (2 + int(measured))
    for call in n.lift_preview.call_async.call_args_list:
        req = call.args[0]
        assert req.source_id == (buffer_id or rv.SUPPLY + '2')
        assert req.closed.name == [*pd.ARM_JOINTS, gripper.JOINT]
        assert list(req.closed.position) == pytest.approx([.2]*6 + [gripper.angle_for_gap(n.expected_gap(target))])
        assert req.payload.object.id == rv.HELD
        assert req.separation.position.z == pytest.approx(first.tcp_z + .005)
        assert req.lift.position.z == pytest.approx(n.carry_height(first))


@pytest.mark.parametrize('fault', ['unavailable', 'missing source', 'timeout', 'invalid trajectory'])
def test_lift_infrastructure_fault_does_not_retry(fault):
    from pbl_task import real_vertical as rv
    n = batch_node()
    target = obj('B4')
    target.shape = 'box'
    first, second = [pd.Grasp(target, angle, 0., .025, [.1]*6) for angle in (0., np.pi)]
    first.alternatives = (second,)
    n.lift_preview = Mock()
    n.lift_preview.wait_for_service.return_value = fault != 'unavailable'
    n.wait = Mock(return_value=rv.PreviewLift.Response(reason='missing source'))
    if fault == 'timeout':
        n.wait.side_effect = pd.Failure('timeout')
    if fault == 'invalid trajectory':
        n.wait.return_value.status = rv.PreviewLift.Response.OK
    n.pick.side_effect = lambda g: n.preview_pick_lift(g, buffer_path([.1]*6, [.2]*6), rv.SUPPLY+'1')
    with pytest.raises(pd.Failure, match='미연결|missing source|timeout|cannot verify'):
        n.pick_with_fallback(first, Mock())
    n.pick.assert_called_once_with(first)
    n.pending.write_text.assert_not_called()
