"""No ROS graph or hardware. Exercise the handoff from a scan to close verification."""
from contextlib import nullcontext
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
from pbl_interfaces.msg import DetectedObject, DetectedObjectArray
from rclpy.clock import ClockType
from rclpy.time import Time
from std_msgs.msg import Header

from pbl_task import ba_tip, pick_demo as pd
from pbl_task.real_vertical import RealVertical, close_match


def part(x=.787, code='C4', z=.030):
    obj = DetectedObject(code=code, shape='cylinder', height=.045, width=.080, length=.080,
                         accepted=True, grasp_width=.080)
    obj.pose.position.x, obj.pose.position.y, obj.pose.position.z = x, .092, z
    obj.pose.orientation.w = 1.
    return obj


def entry():
    return dict(code='C4', fit={}, close=dict(offset_mm=3.81, floor_mm=3.81, rim_error_mm=.60))


def test_only_one_consistent_recent_target():
    for seen, entries in [([], []), ([part(), part()], [entry(), entry()]),
                          ([part(.817)], [entry()]), ([part(.796)], [entry()]),
                          ([part(code='B5')], [entry()]), ([part(z=.038)], [entry()]),
                          ([part()], [dict(close=None)]), ([part()], [dict(close={'offset_mm': 6.})])]:
        assert close_match(part(), seen, entries, .020)[1]
    assert close_match(part(), [part(.665), part(.786)], [dict(close=None), entry()], .020) == (1, '')


def aligned_info(**changes):
    info = dict(method='top_iou', targeted=True, top_iou={'C4': .93}, aligned=True, scan_iou=.80,
                shift_mm=1., turn_deg=0., max_shift_mm=15., max_turn_deg=10.)
    info.update(changes)
    return info


def make_node(cls=RealVertical):
    n = cls.__new__(cls)
    n.stationary_capture = lambda: nullcontext(Time(clock_type=ClockType.ROS_TIME))
    n.begin_depth_capture = Mock()
    n.refine_match, n.refine_height = .020, .30
    n.refine = True
    n.detection_report = '1/2 objects accepted\n3D cad_wrist'
    n.object_count = 1
    n.get_clock = Mock()
    n.get_clock.return_value.now.side_effect = [
        Time(seconds=x, clock_type=ClockType.ROS_TIME) for x in (9, 11)]
    for name in ('get_logger', 'pause', 'move_for_close', 'create_client', 'destroy_client',
                 'plan_grasp', 'report_close', 'pick', 'apply_objects'):
        setattr(n, name, Mock())
    return n


def test_missing_close_estimator_stops_before_approach():
    n = make_node()
    n.create_client.return_value.wait_for_service.return_value = False
    with pytest.raises(pd.Failure, match='verify_top'):
        n.observe_close(NS(obj=part()))
    n.move_for_close.assert_not_called()
    n.destroy_client.assert_called_once()


@pytest.mark.parametrize('failure', ['rejected', 'stale', 'mixed_frames', 'mismatch', ''])
def test_close_report_before_planning_even_on_rejection(failure):
    n = make_node()
    scan, close = part(), part(.786)
    if failure == 'rejected':
        close.accepted, close.reason = False, 'uneven local floor'
    grasp = NS(obj=scan)
    stamp = Time(seconds=8 if failure == 'stale' else 10)
    header = Header(frame_id='world', stamp=stamp.to_msg())

    def wait(*args):
        n.on_objects(DetectedObjectArray(header=header, objects=[close]))
        info = aligned_info()
        payload = dict(report='3D cad_wrist', entries=[dict(entry(), close=info, accepted=close.accepted)],
                       oldest_ns=stamp.nanoseconds-(1500000000 if failure == 'mixed_frames' else 300000000),
                       stamp_ns=stamp.nanoseconds+int(failure == 'mismatch'))
        return NS(success=True, message=json.dumps(payload))

    n.wait = wait
    if failure:
        with pytest.raises(pd.Failure, match='uneven' if failure == 'rejected' else 'stale'):
            n.cycle([scan], grasp)
        n.pick.assert_not_called()
        n.plan_grasp.assert_not_called()
        if failure == 'rejected':
            n.report_close.assert_called_once_with([close], 0, 'uneven local floor')
        else:
            n.report_close.assert_not_called()
    else:
        n.plan_grasp.side_effect = lambda obj, objects: (NS(obj=obj), '')
        refined = n.refine_grasp(grasp, [scan]).obj
        n.report_close.assert_called_once_with([close], 0, '')
        # The close outline moved the grasp 1 mm. The scan keeps the rest.
        assert refined is not scan and n.plan_grasp.call_args.args[0] is refined
        assert refined.pose.position.x == pytest.approx(.786) and refined.pose.position.z == scan.pose.position.z
        assert refined.height == scan.height and refined.code == scan.code
        # The scan copy is replaced, never left beside the target as a neighbour.
        assert n.plan_grasp.call_args.args[1] == [refined]
    n.destroy_client.assert_called_once()


def test_positive_floor_preserves_tip_clearance_for_selected_object_only():
    n = RealVertical.__new__(RealVertical)
    n.cell_layout = 'vertical_x340'
    target = part(.7)
    n.detected_frame = NS(objects=[target])
    n.close_entries = [entry()]
    with patch.object(pd, 'TABLE_Z', -.015), patch.object(pd.PickDemo, 'plan_grasp') as plan:
        n.plan_grasp(target, [target])
        minimum = plan.call_args.kwargs['minimum_tcp_z']
        assert minimum-ba_tip.TIP_SWEEP == pytest.approx(-.015+.00381+.010)
        n.plan_grasp(part(.7), [])
        assert plan.call_args.kwargs['minimum_tcp_z'] == pytest.approx(ba_tip.min_tcp_z(-.015))


def test_h2_legacy_refit_checks_height_but_cannot_replace_targeted_verification():
    n = make_node()
    n.detection_report += '\n3D 다각도 정합'
    scan = part(.775, code='H2', z=.0297)
    close = part(.7738, code='H2', z=.03509)
    close.pose.position.y += .0035
    for o in (scan, close):
        o.shape, o.width, o.length, o.grasp_width = 'hex', .062, .07159, .062
        o.height = o.pose.position.z + .015
    evidence = dict(code='H2', accepted=True,
                    close=dict(offset_mm=3.38, floor_mm=3.38, rim_error_mm=.5))
    n.close_entries = [evidence]
    n.detect_here = Mock(return_value=[close])
    assert close_match(scan, [close], [evidence], .020) == (0, '')
    with pytest.raises(pd.Failure, match='버전 불일치'):
        n.refine_grasp(NS(obj=scan), [scan])
    close.pose.position.z = .03847  # uncorrected 53.47 mm above the nominal table
    with pytest.raises(pd.Failure, match='높이'):
        n.refine_grasp(NS(obj=scan), [scan])
    n.plan_grasp.assert_not_called()
    n.pick.assert_not_called()


def box(x=.600, y=.050, yaw_deg=0., code='B4'):
    import math
    from pbl_perception.catalog import CATALOG
    p = CATALOG[code]
    obj = DetectedObject(code=code, shape='box', height=p.height, width=p.width, length=p.length,
                         accepted=True, grasp_width=p.grip)
    obj.pose.position.x, obj.pose.position.y, obj.pose.position.z = x, y, -.015+p.height
    obj.pose.orientation.z, obj.pose.orientation.w = (math.sin(math.radians(yaw_deg)/2),
                                                      math.cos(math.radians(yaw_deg)/2))
    return obj


NO_PAIR = 'No fresh aligned colour/depth pair with camera TF. Check both wrist streams'


def b3_retry_node(errors, *, stale=False, iou=.93):
    from pbl_task.real_feed import RealFeed
    n = make_node(RealFeed)
    n.mode, n.detector, n.inspection_pose, n.view_hold = 'load', False, 'front90', .8
    n.status, n.check_feedback, n.arm = Mock(), Mock(), Mock(return_value=[0.]*6)
    n.check_closed_grasp, n.deliver = Mock(), Mock()
    n.preview_delivery = Mock()
    n.destination_for, n.label_for = Mock(return_value='pallet'), Mock(return_value=None)
    n.plan_grasp.side_effect = lambda obj, objects: (NS(obj=obj), '')
    wrist = Mock(active=True)
    wrist.stop.side_effect = lambda: setattr(wrist, 'active', False)
    n.front_yolo = NS(cameras={'wrist': wrist}, decide_top=Mock(return_value='H'), report='H')
    scan, close = box(code='B3'), box(.601, code='B3')
    now = 10.

    def advance(seconds):
        nonlocal now
        now += seconds

    n.get_clock.return_value.now.side_effect = lambda: Time(seconds=now, clock_type=ClockType.ROS_TIME)
    n.stationary_capture = lambda: nullcontext(n.get_clock().now())
    n.pause.side_effect = advance
    failures = iter(errors)

    def wait(*args):
        reason = next(failures, None)
        if reason:
            return NS(success=False, message=reason)
        stamp = Time(seconds=now-.1)
        header = Header(frame_id='world', stamp=stamp.to_msg())
        n.on_objects(DetectedObjectArray(header=header, objects=[close]))
        payload = dict(report='3D cad_wrist', stamp_ns=stamp.nanoseconds,
                       oldest_ns=stamp.nanoseconds-(1100000000 if stale else 300000000),
                       entries=[dict(code='B3', accepted=True, close=aligned_info(top_iou={'B3': iou}))])
        return NS(success=True, message=json.dumps(payload))

    n.wait = wait
    return n, scan


def test_b3_missing_burst_then_missing_pair_recovers_at_rest_and_picks_once():
    n, scan = b3_retry_node([pd.STILL_BURST, NO_PAIR])
    n.cycle([scan], NS(obj=scan))
    n.move_for_close.assert_called_once()
    calls = n.create_client.return_value.call_async.call_args_list
    assert len(calls) == 3 and all(call.args[0].target == scan for call in calls)
    assert [call.args[0] for call in n.pause.call_args_list] == [1., 1., 1., .8]
    assert any('수신 복구' in call.args[0] for call in n.status.call_args_list)
    wrist = n.front_yolo.cameras['wrist']
    assert [c[0] for c in wrist.method_calls] == ['start', 'stop']
    assert n.begin_depth_capture.call_count == 3
    assert wrist.start.call_args.args[0].nanoseconds == 13_000_000_000
    n.front_yolo.decide_top.assert_called_once()
    n.check_closed_grasp.assert_called_once()
    n.preview_delivery.assert_called_once()
    n.pick.assert_called_once()
    grasp = n.pick.call_args.args[0]
    assert grasp.obj.pose.position.x == pytest.approx(.601)
    n.deliver.assert_called_once_with(grasp, 'H')


@pytest.mark.parametrize('stale', [False, True])
def test_vertical_capture_recovers_without_reusing_an_earlier_detection(stale):
    n = make_node()
    n.status, n.detect, n.check_feedback, n.arm = Mock(), Mock(), Mock(), Mock(return_value=[0.]*6)
    n.get_clock.return_value.now.side_effect = [
        Time(seconds=x, clock_type=ClockType.ROS_TIME) for x in (9, 10, 11)]
    target = box(code='B3')

    def wait(*args):
        if n.detect.call_async.call_count == 1:
            return NS(success=False, message=NO_PAIR)
        stamp = Time(seconds=9.8 if stale else 10.8).to_msg()
        n.on_objects(DetectedObjectArray(header=Header(frame_id='world', stamp=stamp), objects=[target]))
        return NS(success=True, message='3D cad_wrist')

    n.wait = wait
    if stale:
        with pytest.raises(pd.Failure, match='stale'):
            n.capture_at_rest()
    else:
        assert n.capture_at_rest() == [target]
    assert n.detect.call_async.call_count == 2
    n.move_for_close.assert_not_called()
    n.pick.assert_not_called()


@pytest.mark.parametrize('case, expected, attempts', [
    ('offline', '5회 재시도', 6), ('stale', 'stale', 2),
    ('low overlap', '겹침률 부족', 2), ('moved', '관절 위치 변경', 2),
    ('other', 'unexpected camera frame', 1)])
def test_close_retry_never_bypasses_validation(case, expected, attempts):
    errors = [NO_PAIR]*6 if case == 'offline' else ['unexpected camera frame' if case == 'other' else NO_PAIR]
    n, scan = b3_retry_node(errors, stale=case == 'stale', iou=.5 if case == 'low overlap' else .93)
    if case == 'moved':
        n.arm.side_effect = [[0.]*6, [0.]*6, [.02]*6]
    with pytest.raises(pd.Failure, match=expected):
        n.cycle([scan], NS(obj=scan))
    assert n.create_client.return_value.call_async.call_count == attempts
    n.move_for_close.assert_called_once()
    n.front_yolo.decide_top.assert_not_called()
    n.pick.assert_not_called()
    n.deliver.assert_not_called()


@pytest.mark.parametrize('close, problem', [
    (box(.613, .056, 4.), ''),                    # 14.3 mm, 4 deg
    (box(.600, .050, 94.), ''),                   # B4 is square: 94 deg is a 4 deg turn
    (box(.614, .057, 0.), '한도'),                 # 15.7 mm
    (box(.600, .050, 12.), '한도'),                # 12 deg
    (box(.600, .050, 0.), '높이')])                # top Z changed
def test_close_alignment_bound_is_rechecked_from_published_poses(close, problem):
    scan = box()
    if problem == '높이':
        close.pose.position.z += .002
    entries = [dict(code='B4', accepted=True, close=aligned_info(top_iou={'B4': .9}))]
    index, reason = close_match(scan, [close], entries, .020)
    assert index == 0 and (problem in reason if problem else reason == '')


def test_aligned_grasp_updates_the_moveit_source_before_preflight():
    from pbl_task import real_vertical as rv
    n = make_node()
    scan, close, neighbour = box(), box(.606, .047, 3.), box(.750, .050)
    n.close_entries = [dict(code='B4', accepted=True, close=aligned_info(top_iou={'B4': .9}, shift_mm=6.7,
                                                                       turn_deg=3.))]
    n.observe_close = Mock(return_value=[close])
    n.source_index = 0
    n.plan_grasp.side_effect = lambda obj, objects: (NS(obj=obj), '')
    refined = n.refine_grasp(NS(obj=scan), [scan, neighbour]).obj
    assert (refined.pose.position.x, refined.pose.position.y) == (close.pose.position.x, close.pose.position.y)
    assert refined.pose.orientation == close.pose.orientation and refined is not close
    assert n.plan_grasp.call_args.args[1] == [refined, neighbour]
    body, = n.apply_objects.call_args.args[0]
    assert body.id == rv.SUPPLY+'0'
    assert body.primitive_poses[0].position.x == pytest.approx(.606)


def test_close_without_alignment_is_a_version_mismatch():
    n = make_node()
    scan = part()
    n.detect_here = Mock(return_value=[part(.787)])
    n.close_entries = [dict(entry(), close=dict(method='top_iou', targeted=True, top_iou={'C4': .93}))]
    n.detection_report = '3D cad_wrist'
    n.create_client.return_value.wait_for_service.return_value = True
    with pytest.raises(pd.Failure, match='버전 불일치'):
        n.observe_close(NS(obj=scan))


def c1_scan_and_b2_close():
    import math
    scan = DetectedObject(code='C1', shape='cylinder', accepted=True, length=.05, width=.05, height=.082,
                          grasp_width=.05, reason='poor 3D surface agreement')
    scan.pose.position.x, scan.pose.position.y, scan.pose.position.z = .606, -.157, .067
    scan.pose.orientation.w = 1.
    close = DetectedObject(code='B2', shape='box_side_length', accepted=True, length=.045, width=.042,
                           height=.082, grasp_width=.042, yaw_symmetry=math.pi)
    close.pose.position.x, close.pose.position.y, close.pose.position.z = .609, -.155, .067
    close.pose.orientation.z, close.pose.orientation.w = math.sin(.5), math.cos(.5)
    info = aligned_info(top_iou={'C1': .70, 'B2 누움': .93}, identity='B2 누움',
                        reclassified={'scan': 'C1', 'close': 'B2 누움'}, shift_mm=3.6, turn_deg=57.3)
    return scan, close, info


def test_close_view_may_replace_the_scan_identity_by_a_clearly_better_top():
    scan, close, info = c1_scan_and_b2_close()
    entries = [dict(code='B2', accepted=True, close=info)]
    assert close_match(scan, [close], entries, .020) == (0, '')      # 57 deg turn: a new shape
    plain = {k: v for k, v in info.items() if k != 'reclassified'}
    assert '다릅니다' in close_match(scan, [close], [dict(entries[0], close=plain)], .020)[1]
    far = deepcopy_msg(close)
    far.pose.position.x += .017
    assert '한도' in close_match(scan, [far], entries, .020)[1]      # the target itself may not move


def deepcopy_msg(m):
    from copy import deepcopy
    return deepcopy(m)


def test_reidentified_part_is_planned_and_moved_as_the_close_view_part():
    from pbl_task import real_vertical as rv
    n = make_node()
    n.status = Mock()
    scan, close, info = c1_scan_and_b2_close()
    n.close_entries = [dict(code='B2', accepted=True, close=info)]
    n.observe_close = Mock(return_value=[close])
    n.source_index = 0
    n.plan_grasp.side_effect = lambda obj, objects: (NS(obj=obj), '')
    refined = n.refine_grasp(NS(obj=scan), [scan]).obj
    assert (refined.code, refined.shape, refined.reason) == ('B2', 'box_side_length', rv.RECLASSIFIED_REASON)
    assert refined.grasp_width == pytest.approx(.042) and refined.accepted and rv.relaxed(refined)
    assert refined.pose.position.z == scan.pose.position.z and refined.height == pytest.approx(.082)
    assert 'C1 → B2 누움' in n.status.call_args.args[0]
    body, = n.apply_objects.call_args.args[0]
    assert list(body.primitives[0].dimensions)[:2] == pytest.approx([.042, .045])


def close_sequence(n, *views):
    """Successive close captures. Returns the targets sent to the estimator."""
    n.status, targets, views = Mock(), [], iter(views)

    def capture(client, target):
        targets.append(target)
        close, info = next(views)
        n.close_entries = [dict(code=close.code, accepted=close.accepted, close=info)]
        return [close]
    n.capture_at_rest = capture
    n.create_client.return_value.wait_for_service.return_value = True
    return targets


def test_alignment_at_its_limit_is_captured_again_at_the_corrected_position():
    # Seen in the virtual cell: an upright B3 scanned as a lying B6, 18.3 mm off.
    n = make_node()
    scan, close, info = c1_scan_and_b2_close()
    x = scan.pose.position.x
    first, final = deepcopy_msg(close), deepcopy_msg(close)
    first.pose.position.x, first.pose.position.y = x + .0148, scan.pose.position.y
    final.pose.position.x, final.pose.position.y = x + .0183, scan.pose.position.y
    targets = close_sequence(n, (first, info), (final, info))
    assert n.observe_close(NS(obj=scan, yaw=.3)) == [final]
    assert targets[0] is scan and scan.pose.position.x == x      # the scan itself stays unchanged
    assert targets[1].pose.position.x == pytest.approx(x + .0148)
    assert (targets[1].code, targets[1].shape) == (scan.code, scan.shape)      # identity judged again
    assert targets[1].pose.orientation == scan.pose.orientation
    aimed = n.move_for_close.call_args.args[0]
    assert n.move_for_close.call_count == 2 and aimed.obj is targets[1] and aimed.yaw == .3
    n.report_close.assert_called_once_with([final], 0, '')
    assert '재촬영 1/2' in n.status.call_args_list[0].args[0] and '18.3 mm' in n.status.call_args.args[0]


@pytest.mark.parametrize('shifts, problem', [
    ((.0145, .0002, .0050), ''),             # the second capture ends near its bound too, the third settles
    ((.0145, 0., .0145), '한도 15 mm 도달'),         # back and forth, never settled
    ((.0145, .0205), '20 mm 초과')])       # settled, but too far from the scan
def test_repeated_captures_settle_or_refuse(shifts, problem):
    n = make_node()
    info = aligned_info(top_iou={'B4': .9})
    targets = close_sequence(n, *((box(.600+x, .050, 3.), info) for x in shifts))
    if problem:
        with pytest.raises(pd.Failure, match=problem):
            n.observe_close(NS(obj=box(), yaw=0.))
        assert problem in n.report_close.call_args.args[2]
    else:
        final, = n.observe_close(NS(obj=box(), yaw=0.))
        assert final.pose.position.x == pytest.approx(.6050)
    assert len(targets) == len(shifts) and n.report_close.call_count == 1
    assert targets[1].pose.orientation == box(0., 0., 3.).pose.orientation      # same part: keep its turn


@pytest.mark.parametrize('close, problem', [(box(.6135, .050), ''), (box(.617, .050), '초과')])
def test_no_second_capture_inside_the_limit_or_after_a_failed_check(close, problem):
    n = make_node()
    targets = close_sequence(n, (close, aligned_info(top_iou={'B4': .9})))
    if problem:
        with pytest.raises(pd.Failure, match=problem):
            n.observe_close(NS(obj=box(), yaw=0.))
    else:
        assert n.observe_close(NS(obj=box(), yaw=0.)) == [close]
    assert len(targets) == 1 and n.move_for_close.call_count == 1


def test_a_buffered_part_keeps_its_own_tighter_bound():
    info = aligned_info(top_iou={'B4': .9})
    entries = [dict(code='B4', accepted=True, close=info)]
    for x, supply, buffer in ((.6095, '', ''), (.6120, '', '한도 10 mm'), (.6160, '한도 15 mm', '한도 10 mm')):
        for limit, flag in ((supply, False), (buffer, True)):
            problem = close_match(box(), [box(x, .050)], entries, .020, buffer=flag)[1]
            assert limit in problem if limit else not problem
