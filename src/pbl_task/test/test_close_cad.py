"""No ROS graph or hardware. Exercise the handoff from a scan to close verification."""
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


def make_node():
    n = RealVertical.__new__(RealVertical)
    n.refine_match, n.refine_height = .020, .30
    n.refine = True
    n.detection_report = '1/2 objects accepted\n3D cad_wrist'
    n.object_count = 1
    n.get_clock = Mock()
    n.get_clock.return_value.now.side_effect = [
        Time(seconds=x, clock_type=ClockType.ROS_TIME) for x in (9, 11)]
    for name in ('get_logger', 'pause', 'move_for_close', 'create_client', 'destroy_client',
                 'plan_grasp', 'report_close', 'pick'):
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
        info = dict(method='top_iou', targeted=True, top_iou={'C4': .93})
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
        n.plan_grasp.return_value = (NS(obj=scan), '')
        assert n.refine_grasp(grasp, [scan]).obj is scan
        n.report_close.assert_called_once_with([close], 0, '')
        assert n.plan_grasp.call_args.args[0] is scan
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
