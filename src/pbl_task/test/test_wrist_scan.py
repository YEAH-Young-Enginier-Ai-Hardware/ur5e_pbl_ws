"""One-command wrist scans with simulated feedback, no hardware."""
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from rclpy.clock import ClockType
from rclpy.time import Time

from pbl_task import pick_demo as pd, wrist_scan as scan
from pbl_task.real_feed import RealFeed


@pytest.mark.parametrize('view', ['auto', *scan.VIEWS])
def test_launch_view_does_not_replace_the_feeds_vertical_reference(view, monkeypatch):
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument
    from launch_ros.actions import Node

    path = Path(__file__).resolve().parents[1] / 'launch/real_vertical.launch.py'
    context = LaunchContext()
    context.launch_configurations.update(mode='scan', scan_pose=view)
    generate = runpy.run_path(str(path))['generate_launch_description']
    factory = Mock(wraps=Node)
    monkeypatch.setitem(generate.__globals__, 'Node', factory)
    for action in generate().entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    params, = factory.call_args.kwargs['parameters']
    assert params['observation_pose'].evaluate(context) == view
    assert params['execute'].evaluate(context) is False
    assert 'scan_pose' not in params


@pytest.fixture
def arm(monkeypatch):
    root = Path(__file__).resolve().parents[2] / 'ur5e_ag95_moveit_config'
    monkeypatch.setattr(scan, 'get_package_share_directory', lambda _: str(root))
    n = RealFeed.__new__(RealFeed)
    n.enabled, n.mode, n.speed = True, 'load', .15
    n.scan_joints = scan.target_joints('vertical_compact')
    n.cell_layout, n.check_cables = 'vertical_x340', True
    n.joints = dict(zip(pd.ARM_JOINTS, n.scan_joints))
    n.cable_centre = np.array(pd.SCAN_POSES['vertical'])
    n.cable_bounds = np.radians(np.fromstring(n.DEFAULT_CABLE_RANGE, sep=','))
    n.opening, n.last_arm = .095, 1.
    n.pending, n.attached = Mock(), Mock(return_value=set())
    n.pending.exists.return_value = False
    for name in ('check_drivers', 'check_layout', 'supply_scene', 'check_feedback',
                 'get_logger', 'get_clock', 'pick', 'cycle', 'go_to_scan', 'save_pallet'):
        setattr(n, name, Mock())
    n.get_clock.return_value.now.return_value = Time(seconds=10, clock_type=ClockType.ROS_TIME)
    n.objects = NS(header=NS(stamp=Time(seconds=11).to_msg()))
    n.tf = Mock()
    n.tf.can_transform.return_value = True
    n.tf.lookup_transform.return_value.transform.rotation = NS(
        x=np.cos(np.pi/12), y=0., z=0., w=np.sin(np.pi/12))
    n.detect_here = Mock(return_value=[NS(accepted=True), NS(accepted=False)])
    n.pause = Mock(side_effect=lambda _: setattr(n, 'last_arm', n.last_arm + 1))

    def arrive(joints, what, scaling):
        assert n.moving_cycle and scaling <= .10
        n.joints.update(zip(pd.ARM_JOINTS, joints))

    n.move_to = Mock(side_effect=arrive)
    return n


@pytest.mark.parametrize('view', ['scan_near', 'scan_detail'])
def test_near_is_separate_from_load_and_requires_explicit_return(arm, monkeypatch, view):
    monkeypatch.setattr(scan, 'check_camera', Mock())
    t = arm.tf.lookup_transform.return_value.transform
    t.rotation = NS(x=1., y=0., z=0., w=0.)
    t.translation = NS(**dict(zip('xyz', scan.NEAR_VIEWS[view])))
    arm.scan_step(view)
    assert not arm.at_scan() and arm.move_to.call_count == 1
    assert arm.at_near_scan()
    with pytest.raises(pd.Failure, match='수직 스캔'):
        arm.scan_step('scan_near' if view == 'scan_detail' else 'scan_detail')
    with pytest.raises(pd.Failure, match='requires scan pose'):
        arm.require_scan()
    with pytest.raises(pd.Failure, match='수직 스캔'):
        arm.scan_step('scan_45')
    arm.scan_step('vertical_compact')
    assert arm.at_scan() and arm.move_to.call_count == 2
    assert all(c.kwargs['scaling'] <= .08 for c in arm.move_to.call_args_list)
    arm.pick.assert_not_called()
    arm.cycle.assert_not_called()


def test_near_refuses_wrong_start_and_wrong_camera_height(arm, monkeypatch):
    monkeypatch.setattr(scan, 'check_camera', Mock())
    arm.joints[pd.ARM_JOINTS[0]] += .15
    with pytest.raises(pd.Failure, match='수직 스캔'):
        arm.scan_step('scan_near')
    arm.move_to.assert_not_called()
    arm.joints.update(zip(pd.ARM_JOINTS, arm.scan_joints))
    t = arm.tf.lookup_transform.return_value.transform
    t.rotation = NS(x=1., y=0., z=0., w=0.)
    t.translation = NS(x=.655, y=0., z=.520)
    with pytest.raises(pd.Failure, match='위치 오차'):
        arm.scan_step('scan_near')
    arm.pick.assert_not_called()


def test_move_then_detect_once_and_keep_observation_pose(arm, monkeypatch):
    camera = Mock()
    monkeypatch.setattr(scan, 'check_camera', camera)
    objects, tilt = arm.scan_step('scan_30')
    assert tilt == pytest.approx(30.) and sum(o.accepted for o in objects) == 1
    assert arm.arm() == scan.target_joints('scan_30')
    assert not arm.moving_cycle and not arm.at_scan()
    with pytest.raises(pd.Failure, match='requires scan pose'):
        arm.require_scan()
    arm.detect_here.assert_called_once_with(settle=1.)
    # Request another observation at the same target, including a zero-match result.
    arm.detect_here.return_value = []
    assert arm.scan_step('scan_30')[0] == []
    assert arm.detect_here.call_count == 2
    camera.assert_called_once_with(arm)
    arm.move_to.assert_called_once()
    for method in (arm.pick, arm.cycle, arm.go_to_scan, arm.save_pallet):
        method.assert_not_called()


@pytest.mark.parametrize('fault', ['disabled', 'pending', 'gripper', 'attached', 'scene', 'camera',
                                   'posture', 'unknown'])
def test_preflight_failure_never_dispatches(arm, fault):
    arm.enabled = fault != 'disabled'
    arm.pending.exists.return_value = fault == 'pending'
    arm.opening = .050 if fault == 'gripper' else .095
    arm.attached.return_value = {'part'} if fault == 'attached' else set()
    if fault == 'scene':
        arm.supply_scene.side_effect = pd.Failure('scene mismatch')
    if fault == 'posture':
        arm.cable_bounds[:] = .001
    arm.detect = Mock()
    arm.detect.service_is_ready.return_value = False
    with pytest.raises(pd.Failure):
        arm.scan_step('front90_C3' if fault == 'unknown' else 'scan_45')
    assert not arm.moving_cycle
    arm.move_to.assert_not_called()
    arm.detect_here.assert_not_called()


@pytest.mark.parametrize('fault', ['stale', 'position', 'feedback', 'tf', 'tilt', 'motion'])
def test_failed_scan_stops_without_return_or_grasp(arm, monkeypatch, fault):
    monkeypatch.setattr(scan, 'check_camera', Mock())
    if fault == 'stale':
        arm.objects.header.stamp = Time(seconds=9).to_msg()
    if fault == 'position':
        arm.move_to.side_effect = None
    if fault == 'feedback':
        arm.pause.side_effect = None
    if fault == 'tf':
        arm.tf.can_transform.return_value = False
    if fault == 'motion':
        arm.move_to.side_effect = pd.Failure('planning failed')
    with pytest.raises(pd.Failure):
        arm.scan_step('scan_45' if fault == 'tilt' else 'scan_30')
    if fault in ('motion', 'feedback', 'position'):
        arm.detect_here.assert_not_called()
    arm.move_to.assert_called_once()
    arm.cycle.assert_not_called()
    arm.go_to_scan.assert_not_called()
    assert not arm.moving_cycle


@pytest.fixture
def multi(arm, monkeypatch):
    arm.detector = False
    arm.check_cables, arm.cell_layout = True, 'vertical_x340'
    arm.create_client = Mock(side_effect=lambda _, name: Mock(srv_name=name))
    arm.wait, arm.destroy_client, arm.sync_supply = Mock(), Mock(), Mock()
    arm.wait.return_value = NS(success=True)
    arm.detection_report = '3D cad_wrist'
    arm.peripheral = NS(pose=NS(position=NS(x=.8, y=0.), orientation=NS(z=0., w=1.)),
                        accepted=True, code='C1', length=.05, width=.05)
    history = []

    def capture(node, view, joints, *, close_client=None):
        assert node.moving_cycle and scan.at_target(node, joints)
        assert scan.target_joints(view) == joints
        if close_client is None:
            assert view == 'vertical_compact'
            return [node.peripheral], 0.
        stage = close_client.srv_name.rsplit('/', 1)[1].removesuffix('_425')
        stamp = Time(seconds=10*(len(history)+1))
        history.append(stamp.nanoseconds)
        node.detected_frame = NS(header=NS(stamp=stamp.to_msg()))
        node.capture_history = (stage, history.copy())
        return [stage], 1.4

    monkeypatch.setattr(scan, 'check_camera', Mock())
    monkeypatch.setattr(scan, 'detect_at_rest', Mock(side_effect=capture))
    return arm


def test_multiview_wide_survey_then_four_detail_bursts_and_no_pick(multi):
    assert multi.multiview() == ['finish']
    assert [c.args[1] for c in scan.detect_at_rest.call_args_list] == [
        'vertical_compact', 'scan_detail', 'wrist_left35_425', 'wrist_right35_425', 'scan_detail']
    left, right = [scan.target_joints(v) for v in scan.SIDE_VIEWS]
    detail = scan.target_joints('scan_detail')
    assert [c.args[0] for c in multi.move_to.call_args_list] == [
        detail, left, detail, right, detail, multi.scan_joints]
    assert all(c.kwargs['scaling'] <= .08 for c in multi.move_to.call_args_list)
    assert not multi.moving_cycle and multi.scan_leg is None and multi.at_scan()
    assert multi.destroy_client.call_count == 7
    assert [c.args[0] for c in multi.sync_supply.call_args_list] == [
        [multi.peripheral], ['start', multi.peripheral], ['finish', *multi.multiview_context]]
    assert len(multi.multiview_context) == 1 and not multi.multiview_context[0].accepted
    multi.pick.assert_not_called()
    multi.cycle.assert_not_called()
    multi.save_pallet.assert_not_called()


@pytest.mark.parametrize('missing', ['/save', '/start_425'])
def test_old_estimator_stops_before_reset_or_motion(multi, missing):
    def client(_, name):
        return Mock(srv_name=name, wait_for_service=Mock(return_value=not name.endswith(missing)))
    multi.create_client.side_effect = client
    with pytest.raises(pd.Failure, match='real.launch.py'):
        multi.multiview()
    multi.move_to.assert_not_called()
    multi.wait.assert_not_called()
    multi.pick.assert_not_called()
    assert not multi.moving_cycle


@pytest.mark.parametrize('fault', ['service', 'start', 'wrong_frame', 'empty', 'failed_leg', 'cable'])
def test_mixed_or_failed_multiview_never_picks_or_auto_recovers(multi, fault):
    if fault == 'service':
        multi.create_client.side_effect = None
        multi.create_client.return_value.wait_for_service.return_value = False
    elif fault == 'start':
        multi.joints[pd.ARM_JOINTS[0]] += .1
    elif fault == 'wrong_frame':
        capture = scan.detect_at_rest.side_effect
        def wrong(*args, **kw):
            result = capture(*args, **kw)
            multi.capture_history = ('start', [1])
            return result
        scan.detect_at_rest.side_effect = wrong
    elif fault == 'empty':
        multi.opening = .070
    elif fault == 'failed_leg':
        multi.move_to.side_effect = pd.Failure('planning failed')
    else:
        multi.cable_bounds[:] = 0.
    with pytest.raises(pd.Failure):
        multi.multiview()
    assert not multi.moving_cycle
    assert multi.move_to.call_count == int(fault in ('wrong_frame', 'failed_leg'))
    multi.go_to_scan.assert_not_called()
    multi.pick.assert_not_called()
    multi.save_pallet.assert_not_called()


def test_registration_failure_holds_detail_pose(multi):
    multi.registration_error = 'overlap'
    assert multi.multiview() == ['finish']
    assert multi.move_to.call_count == 5
    assert scan.at_target(multi, scan.target_joints('scan_detail'))
    multi.pick.assert_not_called()


def test_side_view_with_wrong_height_is_rejected(arm):
    t = arm.tf.lookup_transform.return_value.transform
    a = np.radians(35.) / 2
    t.rotation = NS(x=np.cos(a), y=0., z=0., w=np.sin(a))
    t.translation = NS(x=.49, y=.324, z=.564)
    with pytest.raises(pd.Failure, match='위치 오차'):
        scan.detect_at_rest(arm, 'wrist_left35_425')


def test_context_obstacles_preserve_peripheral_and_missing_detections():
    def obj(x):
        return NS(pose=NS(position=NS(x=x, y=0.), orientation=NS(z=0., w=1.)),
                  accepted=True, code='C1', length=.050, width=.050)

    wide = [obj(.61), obj(.55), obj(.715)]
    retained = scan.context_obstacles(wide, [obj(.611), obj(.714)])
    assert [o.pose.position.x for o in retained] == [.55, .715]
    assert not any(o.accepted for o in retained) and all(o.accepted for o in wide)


def test_off_route_waypoint_is_blocked(arm):
    q = np.asarray(scan.target_joints('scan_detail'))
    target = np.asarray(scan.target_joints('wrist_left35_425'))
    middle = (q+target)/2
    traj = NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=a) for a in (q, middle, target)])
    scan.check_leg(traj, q, target)
    middle[2] += .2
    with pytest.raises(pd.Failure, match='기준 구간'):
        scan.check_leg(traj, q, target)
