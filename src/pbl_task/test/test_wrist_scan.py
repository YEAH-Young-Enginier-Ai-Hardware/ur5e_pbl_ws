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
    from scipy.spatial.transform import Rotation
    t = n.tf.lookup_transform.return_value.transform
    rot = Rotation.from_euler('y', -30., degrees=True).as_matrix() @ np.array(
        [[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
    t.rotation = NS(**dict(zip('xyzw', Rotation.from_matrix(rot).as_quat())))
    t.translation = NS(**dict(zip('xyz', scan.POSITIONS['scan_30'])))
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
    t.translation = NS(**dict(zip('xyz', scan.WIDE)))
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


@pytest.mark.parametrize('fault', ['disabled', 'gripper', 'attached', 'scene', 'camera',
                                   'posture', 'unknown'])
def test_preflight_failure_never_dispatches(arm, fault):
    arm.enabled = fault != 'disabled'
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
    arm.status = Mock()
    arm.capture_stages, arm.capture_followups = [], []
    arm.peripheral = NS(pose=NS(position=NS(x=.8, y=0.), orientation=NS(z=0., w=1.)),
                        accepted=True, code='C1', length=.05, width=.05)
    history = []

    def capture(node, view, joints, *, close_client=None):
        assert node.moving_cycle and scan.at_target(node, joints)
        assert scan.target_joints(view) == joints
        stage = close_client.srv_name.rsplit('/', 1)[1].removesuffix('_585')
        stamp = Time(seconds=10*(len(history)+1))
        history.append(stamp.nanoseconds)
        node.detected_frame = NS(header=NS(stamp=stamp.to_msg()))
        node.capture_history = (stage, history.copy())
        node.capture_stages.append(stage)
        return [node.peripheral if stage == 'start' else stage], 1.4

    monkeypatch.setattr(scan, 'check_camera', Mock())
    monkeypatch.setattr(scan, 'detect_at_rest', Mock(side_effect=capture))
    return arm


def test_multiview_wide_survey_then_front_30_and_no_pick(multi):
    assert multi.multiview() == ['finish']
    assert [c.args[1] for c in scan.detect_at_rest.call_args_list] == [
        'vertical_compact', 'wrist_left35', 'wrist_right35', 'scan_30', 'vertical_compact']
    left, right = [scan.target_joints(v) for v in scan.SIDE_VIEWS]
    home = multi.scan_joints
    assert [c.args[0] for c in multi.move_to.call_args_list] == [
        left, home, right, home, scan.target_joints('scan_30'), home]
    assert all(c.kwargs['scaling'] <= .08 for c in multi.move_to.call_args_list)
    assert not multi.moving_cycle and multi.scan_leg is None and multi.at_scan()
    assert multi.destroy_client.call_count == 10
    assert [c.args[0] for c in multi.sync_supply.call_args_list] == [
        [multi.peripheral], ['finish', *multi.multiview_context]]
    assert len(multi.multiview_context) == 1 and not multi.multiview_context[0].accepted
    multi.pick.assert_not_called()
    multi.cycle.assert_not_called()
    multi.save_pallet.assert_not_called()


@pytest.mark.parametrize('plan', scan.FOLLOWUPS)
def test_extra_legs_only_when_requested(multi, plan):
    multi.capture_followups = list(plan)
    assert multi.multiview() == ['finish']
    assert multi.capture_stages == ['start', 'left', 'right', 'tilt30', *plan, 'finish']
    expected = ['scan_30']
    if 'tilt45' in plan:
        expected.extend(['scan_45', 'scan_30'])
    expected.append('vertical_compact')
    if 'overhead480' in plan:
        expected.extend(['scan_near', 'vertical_compact'])
    assert [c.args[0] for c in multi.move_to.call_args_list[4:]] == [scan.target_joints(v) for v in expected]
    assert all(c.args[0] != scan.target_joints('scan_detail') and '425' not in c.args[1]
               for c in multi.move_to.call_args_list)
    assert all(c.kwargs['scaling'] <= .08 for c in multi.move_to.call_args_list)
    multi.cycle.assert_not_called()


@pytest.mark.parametrize('plan', [None, ['tilt45', 'tilt45'], ['scan_45'], ['overhead480', 'tilt45']])
def test_invalid_extra_command_holds_at_30(multi, plan):
    multi.capture_followups = plan
    with pytest.raises(pd.Failure, match='추가 촬영'):
        multi.multiview()
    assert scan.at_target(multi, scan.target_joints('scan_30'))
    multi.cycle.assert_not_called()


@pytest.mark.parametrize('missing', ['/save', '/start_585', '/tilt30', '/tilt45', '/overhead480'])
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
    assert multi.move_to.call_count == int(fault == 'failed_leg')
    multi.go_to_scan.assert_not_called()
    multi.pick.assert_not_called()
    multi.save_pallet.assert_not_called()


def test_registration_failure_holds_wide_pose(multi):
    multi.registration_error = 'overlap'
    assert multi.multiview() == ['finish']
    assert multi.move_to.call_count == 6
    assert scan.at_target(multi, multi.scan_joints)
    multi.pick.assert_not_called()


def test_side_view_with_wrong_height_is_rejected(arm):
    t = arm.tf.lookup_transform.return_value.transform
    a = np.radians(35.) / 2
    t.rotation = NS(x=np.cos(a), y=0., z=0., w=np.sin(a))
    t.translation = NS(x=.49, y=.324, z=.425)
    with pytest.raises(pd.Failure, match='위치 오차'):
        scan.detect_at_rest(arm, 'wrist_left35')


def test_context_obstacles_preserve_peripheral_and_missing_detections():
    def obj(x):
        return NS(pose=NS(position=NS(x=x, y=0., z=.065), orientation=NS(z=0., w=1.)),
                  accepted=True, code='C1', shape='cylinder', length=.050, width=.050)

    wide = [obj(.61), obj(.55), obj(.715)]
    retained = scan.context_obstacles(wide, [obj(.611), obj(.714)],
                                      [dict(consensus=dict(anchor=585)), {}])
    assert [o.pose.position.x for o in retained] == [.55, .715]
    assert not any(o.accepted for o in retained) and all(o.accepted for o in wide)
    verified = [dict(consensus=dict(anchor=585))]*2
    assert len(scan.context_obstacles(wide, [obj(.611), obj(.714)], verified)) == 1


def test_off_route_waypoint_is_blocked(arm):
    q = np.asarray(scan.target_joints('vertical_compact'))
    target = np.asarray(scan.target_joints('wrist_left35'))
    middle = (q+target)/2
    traj = NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=a) for a in (q, middle, target)])
    scan.check_leg(traj, q, target)
    middle[2] += .2
    with pytest.raises(pd.Failure, match='기준 구간'):
        scan.check_leg(traj, q, target)


@pytest.mark.parametrize('case', ['match', 'other', 'rejected', 'different_z', 'wrong_angle', 'no_proof', 'two'])
def test_wide_survey_retains_unverified_neighbours_of_480_candidate(case):
    def box():
        return NS(pose=NS(position=NS(x=.731, y=.133, z=.055), orientation=NS(z=0., w=1.)),
                  accepted=True, code='B4', shape='box', length=.066, width=.066)
    wide, candidate = box(), box()
    entries = [dict(consensus=dict(anchor=480, votes=['tilt30', 'overhead480']))]
    result = [candidate]
    if case == 'other':
        wide.code = 'B3'
    elif case == 'rejected':
        wide.accepted = False
    elif case == 'different_z':
        wide.pose.position.z += .012
    elif case == 'wrong_angle':
        wide.pose.orientation.z = .12
    elif case == 'no_proof':
        entries = [{}]
    elif case == 'two':
        result.append(box())
        entries.append({})
    retained = scan.context_obstacles([wide], result, entries)
    assert len(retained) == int(case != 'match')
    assert all(not o.accepted for o in retained)


@pytest.mark.parametrize('layer,top,guarded', [(4, .319, False), (4, .320, True), (5, .290, True)])
def test_scan_padding_covers_stack_and_cleans_up_after_rejection(layer, top, guarded):
    site = NS(layer=layer, base=top-.05, box=(.3, .4, .36, .46))
    part = NS(name='H2#14', height=.05, placement=site)
    body = NS(id='scan_guard_H2_14')
    node = NS(pallet=NS(top=.025, placed=[part]), scene_object=Mock(return_value=body),
              apply_objects=Mock(), supply_scene=Mock(return_value=NS(world=NS(collision_objects=[body]))),
              status=Mock())
    with pytest.raises(pd.PathRejected):
        with scan.scan_clearance(node):
            raise pd.PathRejected('blocked')
    if not guarded:
        node.apply_objects.assert_not_called()
        return
    name, shape, expanded, height = node.scene_object.call_args.args
    assert name == body.id and shape == 'box'
    assert expanded.box == pytest.approx((.275, .375, .385, .485))
    assert expanded.base == node.pallet.top
    assert expanded.base + height == pytest.approx(top + scan.SCAN_PADDING)
    assert site.box == (.3, .4, .36, .46)
    assert node.apply_objects.call_count == 2
    removal, = node.apply_objects.call_args.args[0]
    assert removal.id == name and removal.operation == removal.REMOVE
