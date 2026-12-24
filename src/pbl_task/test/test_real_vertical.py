"""Offline real-cell tests. No ROS graph, hardware or action goals required."""
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest
from moveit_msgs.msg import CollisionObject
from pbl_interfaces.msg import DetectedObject
from pbl_perception.catalog import CATALOG
from rclpy.clock import ClockType
from rclpy.time import Time
from sensor_msgs.msg import Image
from shape_msgs.msg import SolidPrimitive

from pbl_task import pick_demo as pd, vertical_packing as packing
from pbl_task.labels import rotation_matrix
from pbl_task.packing import Item, Pallet
from pbl_task.real_vertical import HELD, RealVertical, attachment, supply_object, drop_region


def test_capture_requires_a_full_second_after_last_motion_and_rejects_a_later_move(monkeypatch):
    from sensor_msgs.msg import JointState
    from pbl_task import real_vertical as rv

    n = RealVertical.__new__(RealVertical)
    n.stillness, n.joints = rv.ArmStillness(), {}
    n.get_clock, n.check_feedback, n.begin_capture = Mock(), Mock(), Mock()
    tick = 0
    monkeypatch.setattr(rv, 'time', NS(monotonic=lambda: tick * .125))
    n.get_clock.return_value.now.side_effect = lambda: Time(
        nanoseconds=tick * 125000000, clock_type=ClockType.ROS_TIME)
    events = []

    def sample(_):
        nonlocal tick
        tick += 1
        state = JointState(name=pd.ARM_JOINTS, position=[.01 if tick >= 10 else 0.]*6,
                           velocity=[.04 if tick in (5, 20) else 0.]*6)
        state.header.stamp = n.get_clock().now().to_msg()
        n.on_joints(state)

    def reset(*args):
        events.append(('flush', tick))
        return NS(success=True, message=str(tick * 125000000))

    n.pause, n.wait = sample, reset
    n.objects = NS(header=NS(frame_id=pd.WORLD, stamp=Time(nanoseconds=18 * 125000000 + 1).to_msg()))
    with patch.object(pd.PickDemo, 'detect_here', side_effect=lambda: events.append(('detect', tick))):
        n.detect_here()
    # Velocity at tick 5 and drift at tick 10 both reset the timer.
    assert events == [('flush', 18), ('detect', 18)]
    with pytest.raises(pd.Failure, match='촬영 중 관절 이동'):
        with n.stationary_capture():
            sample(None)
            sample(None)


def test_feedback_gaps_and_repeated_stamps_cannot_count_as_still_time():
    from pbl_task.real_vertical import ArmStillness
    watch = ArmStillness()
    for i in (0, 1, 1, 1, 7, 8, 9, 10):
        watch.update([0.]*6, [], i * 125000000, i / 8)
        assert not watch.ready(i * 125000000)
    for i in range(11, 16):
        watch.update([0.]*6, [], i * 125000000, i / 8)
    assert watch.ready(15 * 125000000)
    assert not watch.ready(21 * 125000000)


def test_capture_timeout_never_requests_images(monkeypatch):
    from pbl_task import real_vertical as rv
    n = RealVertical.__new__(RealVertical)
    n.stillness, n.get_clock, n.pause, n.begin_capture = rv.ArmStillness(), Mock(), Mock(), Mock()
    monkeypatch.setattr(rv, 'time', NS(monotonic=Mock(side_effect=[0., 6.])))
    with pytest.raises(pd.Failure, match='연속 정지 확인 실패'):
        n.detect_here()
    n.begin_capture.call_async.assert_not_called()


def test_depth_capture_requires_a_fresh_acknowledgement():
    n = RealVertical.__new__(RealVertical)
    n.begin_capture = Mock()
    n.wait = Mock(return_value=NS(success=True, message='999999999'))
    with pytest.raises(pd.Failure, match='시작 시각'):
        n.begin_depth_capture(Time(seconds=1))
    n.begin_capture.wait_for_service.return_value = False
    with pytest.raises(pd.Failure, match='begin_capture'):
        n.begin_depth_capture(Time(seconds=1))


def test_recent_detection_from_before_the_capture_window_is_rejected():
    n = RealVertical.__new__(RealVertical)
    n.stationary_capture = lambda: nullcontext(Time(seconds=10, clock_type=ClockType.ROS_TIME))
    n.begin_depth_capture = Mock()
    n.objects = NS(header=NS(frame_id=pd.WORLD, stamp=Time(seconds=9.99).to_msg()))
    with patch.object(pd.PickDemo, 'detect_here', return_value=[]), pytest.raises(pd.Failure, match='판정 폐기'):
        n.detect_here()


@pytest.mark.parametrize('frame,stage,age,display', [
    ('world', 'finish', 3.1, True), ('world', 'left', 2.7, False),
    ('camera', 'finish', 1.7, False), ('world', 'finish', -.2, False)])
def test_invalid_detection_never_reaches_motion(frame, stage, age, display):
    n = RealVertical.__new__(RealVertical)
    n.stationary_capture = lambda: nullcontext(Time(clock_type=ClockType.ROS_TIME))
    n.begin_depth_capture = Mock()
    n.capture_history = (stage, [])
    n.report_delayed = Mock()
    n.objects = NS(header=NS(frame_id=frame, stamp=Time(seconds=10).to_msg()))
    n.get_clock = Mock()
    n.get_clock.return_value.now.return_value = Time(seconds=10+age, clock_type=ClockType.ROS_TIME)
    with patch.object(pd.PickDemo, 'detect_here', return_value=[]), pytest.raises(
            pd.Failure, match='좌표계' if frame != 'world' else '시각 오류'):
        n.detect_here()
    assert n.report_delayed.called == display


@pytest.mark.parametrize('stage,age,ok', [
    ('finish', 1.666, True), ('finish', 2.99, True), ('finish', 3.01, False),
    ('left', 1.752, True), ('left', 2.51, False), (None, 2.49, True), (None, 2.51, False)])
def test_only_the_multiview_finish_may_take_three_seconds(stage, age, ok):
    n = RealVertical.__new__(RealVertical)
    n.stationary_capture = lambda: nullcontext(Time(clock_type=ClockType.ROS_TIME))
    n.begin_depth_capture = Mock()
    n.capture_history = (stage, []) if stage else None
    n.report_delayed = Mock()
    n.objects = NS(header=NS(frame_id='world', stamp=Time(seconds=10).to_msg()))
    n.get_clock = Mock()
    n.get_clock.return_value.now.return_value = Time(seconds=10, nanoseconds=int(age*1e9),
                                                     clock_type=ClockType.ROS_TIME)
    with patch.object(pd.PickDemo, 'detect_here', return_value=['part']):
        if ok:
            assert n.detect_here() == ['part']
        else:
            with pytest.raises(pd.Failure, match='2.500' if stage != 'finish' else '3.000'):
                n.detect_here()


def part(code='B4', label='N'):
    d = CATALOG[code]
    return Item(code+'#1', label, d.width, d.length, d.height, 0., .036, d.shape)


def board(layers=3):
    b = Pallet(*pd.CELL_LAYOUTS['vertical_x340']['pallet'], top=.025, max_layers=layers)
    b.GAP, b.MARGIN, b.carry_support = .010, .006, .85
    return b


def arm(inspection_pose='front', *, legacy_limits=False):
    n = RealVertical.__new__(RealVertical)
    n.cell_layout = n.scan_pose = 'vertical_x340'
    n.pallet = board()
    n.pallet_area = pd.CELL_LAYOUTS[n.cell_layout]['pallet']
    n.scan_joints = pd.SCAN_POSES[n.cell_layout].copy()
    n.vertical = n.check_cables = True
    n.declare_parameter = lambda name, value: NS(value=inspection_pose if name == 'inspection_pose' else value)
    n.wrist_speed = .4
    n.configure_cables()
    n.inspection_scaling = .05
    n.slow = n.carry_speed = .08
    if legacy_limits:
        # Preserve coverage for the original installation with a ±125 degree J4.
        n.cable_bounds[3] = np.radians(125.)
    n.arm = lambda: list(n.scan_joints)
    n.mode, n.enabled, n.detector = 'check', False, False
    n.show_before_load = False
    centre, tilt, azimuth = n.inspection_defaults()
    a = np.radians(azimuth)
    rz = np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
    n.inspection_centre, n.inspection_tilt = np.array(centre), rz @ pd.tilt(tilt)
    n.drop_region = None
    n.last_arm = n.last_gap = time.monotonic()
    n.program_running, n.opening = True, .095
    n.get_logger = Mock()
    return n


def test_default_geometry_and_raw_cable_angles():
    n = arm()
    assert n.pallet_area == (.19, .49, .30, .50)
    assert n.scan_joints == pd.SCAN_POSES['vertical_compact']
    n.check_feedback()
    for joint, degrees in [(3, np.degrees(n.cable_centre[3]-n.cable_bounds[3])-1.), (5, -182.), (5, 360.)]:
        q = n.scan_joints.copy()
        q[joint] = np.radians(degrees)
        n.arm = lambda: q
        with pytest.raises(pd.Failure, match='cable'):
            n.check_feedback()


def test_constrained_drop_does_not_fall_back_to_a_different_edge():
    n = arm()
    n.drop_region = drop_region('0.325,0.415,0.395,0.485', n.pallet_area)
    c3 = part('C3', '?')
    spot = n.placement(c3)
    assert spot is not None and spot.layer == 1
    x0, y0, x1, y1 = spot.box
    assert .325 <= x0 < x1 <= .415 and .395 <= y0 < y1 <= .485
    n.pallet.add(c3.name, '?', spot, c3.height, c3.shape)
    assert n.placement(c3) is None
    for bounds in ('0.10,0.25,0.32,0.4', '0.3,0.4,0.4,0.35', 'nan,0.4,0.3,0.5'):
        with pytest.raises(ValueError):
            drop_region(bounds, n.pallet_area)


def test_a_failed_yaw_does_not_hide_no_placement():
    n = arm()
    obj = DetectedObject(code='C3', accepted=True, shape='cylinder', height=.11,
                         width=.072, length=.072, grasp_width=.072)
    obj.pose.position.x, obj.pose.position.z = .676, pd.TABLE_Z+.11
    obj.pose.orientation.w = 1.
    n.fingers_free = Mock(return_value=True)
    n.solve_ik = Mock(side_effect=[n.scan_joints, n.scan_joints] + [None]*11)
    n.full_open = True
    grasp, reason = n.plan_grasp(obj, [obj])
    assert grasp and not reason


@pytest.mark.parametrize('height', [.076, .078112, .082])
def test_front90_matches_forward_simulation_at_any_grip_height(height):
    n = arm('front90')
    n.mode, n.auto_views = 'inspection_preview', True
    g = NS(obj=NS(code='C3'), tcp_z=pd.TABLE_Z+height)
    pose, seed, angles = n.inspection_entry(g)
    assert np.allclose(angles, [np.pi/2])
    assert np.allclose(np.degrees(seed), [-14., -51., 99., -228., -76., 0.])
    assert np.allclose(rotation_matrix(pose.orientation), pd.TILT @ pd.down(np.pi/2))
    p = pose.position
    assert np.allclose([p.x, p.y, p.z], [.84 - (height - .055), 0., .30])
    n.auto_views, n.inspect_views = False, 2
    with pytest.raises(pd.Failure, match='single view'):
        n.inspection_entry(g)


@pytest.mark.parametrize('height', [.070, .078112, .086])
def test_bottom90_horizontal_within_original_limits(height, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    from vertical_layout import vertical_ik
    n = arm('bottom90')
    n.auto_views = True
    grasp = NS(obj=NS(code='C3'), tcp_z=pd.TABLE_Z+height)
    pose, seed, angles = n.inspection_entry(grasp)
    assert len(angles) == 1
    r = rotation_matrix(pose.orientation)
    p = np.array([pose.position.x, pose.position.y, pose.position.z])
    assert abs(r[2, 0]) < 1e-9
    assert np.allclose(p+r[:, 0]*(height-.055), [.675, -.190, .260])
    assert np.dot(r[:, 0], [1.084, 0., .501] - p) > 0
    q = vertical_ik(p, r[:, 0], r[:, 1])
    assert not n.posture_issues(q)
    assert np.max(np.abs(q-seed)) < np.radians(6)


@pytest.mark.parametrize('view', ['front90', 'bottom90'])
def test_horizontal_inspection_requires_valid_return_before_entry(view):
    n = arm(view)
    n.carry_speed = n.slow = .08
    n.attached = Mock(return_value={HELD})
    n.check_held_gap, n.execute_straight = Mock(), Mock()
    goal = n.scan_joints.copy()
    goal[3] -= .1
    n.inspection_plan = Mock(return_value=(object(), goal, [-np.pi/2]))
    traj = NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=goal, time_from_start=NS(sec=2, nanosec=0))])
    n.plan_straight = Mock(side_effect=[NS(joint_trajectory=traj), pd.Failure('return blocked')])
    with patch('pbl_task.vertical_preview.tcp_pose', return_value=object()):
        with pytest.raises(pd.Failure, match='return blocked'):
            n.vertical_inspection(NS(obj=NS(code='C3', grasp_width=.072)), None)
    n.execute_straight.assert_not_called()


def test_front90_rejects_intermediate_j4_overtravel_before_dispatch():
    n = arm('front90', legacy_limits=True)
    n.carry_speed = n.slow = .08
    n.attached = Mock(return_value={HELD})
    n.check_held_gap, n.execute_straight = Mock(), Mock()
    n.inspection_plan = Mock(return_value=(object(), n.scan_joints, [np.pi/2]))
    outside = n.scan_joints.copy()
    outside[3] = np.radians(-229.9)
    traj = NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=outside), NS(positions=n.scan_joints, time_from_start=NS(sec=2, nanosec=0))])
    n.plan_straight = Mock(return_value=NS(joint_trajectory=traj))
    with patch('pbl_task.vertical_preview.tcp_pose', return_value=object()):
        with pytest.raises(pd.Failure, match='front90 entry: cable range exceeded at wrist_1_joint'):
            n.vertical_inspection(NS(obj=NS(code='C3', grasp_width=.072)), None)
    n.execute_straight.assert_not_called()


@pytest.mark.parametrize('arrived', [True, False])
def test_front90_checks_measured_pose_before_reading_and_returns_to_lift(arrived):
    n = arm('front90')
    n.carry_speed = n.slow = .08
    n.attached = Mock(return_value={HELD})
    n.check_held_gap, n.pause, n.check_feedback = Mock(), Mock(), Mock()
    # Synthetic in-range joint samples test sequencing, not physical reachability.
    start = n.scan_joints.copy()
    goal = start.copy()
    goal[3] -= .1
    measured = start.copy()
    n.arm = lambda: measured.copy()
    n.inspection_plan = Mock(return_value=(object(), goal, [np.pi/2]))
    events = []

    def plan(pose, avoid_collisions, name, speed, *, start, expect, max_duration, acceleration_scaling):
        assert avoid_collisions
        events.append(f'plan {name}')
        return NS(joint_trajectory=NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=expect, time_from_start=NS(sec=2, nanosec=0))]))

    def execute(path, name):
        events.append(name)
        if arrived:
            measured[:] = path.joint_trajectory.points[-1].positions

    n.plan_straight, n.execute_straight = plan, execute
    n.look_at_held = lambda g: events.append('image') or '?'
    with patch('pbl_task.vertical_preview.tcp_pose', return_value=object()):
        g = NS(obj=NS(code='C3', grasp_width=.072))
        if arrived:
            assert n.vertical_inspection(g, None) == '?'
        else:
            with pytest.raises(pd.Failure, match='measured endpoint mismatch'):
                n.vertical_inspection(g, None)
    assert events == ['plan front90 entry', 'plan front90 return', 'front90 entry'] + (
        ['image', 'front90 return'] if arrived else [])
    assert np.allclose(measured, start)


@pytest.mark.parametrize('mode', ['inspection_preview', 'inspect', 'load'])
@pytest.mark.parametrize('angle', [-229.8, 130.2])
def test_front90_blocks_overtravel_before_any_motion(mode, angle):
    n = arm('front90', legacy_limits=True)
    n.mode, n.target, n.auto_views = mode, 'C3', True
    n.check_moveit_tip = Mock()
    n.enabled = mode != 'inspection_preview'
    n.ik, n.scan, n.pick, n.run_action, n.check_drivers = [Mock() for _ in range(5)]
    n.request_ik = Mock(return_value=np.radians([-14., -52., 102., angle, -75., 0.]).tolist())
    limits = n.cable_bounds.copy()
    with pytest.raises(pd.Failure, match='front90 blocked before scan: J4 -229.8'):
        n.run()
    assert n.request_ik.call_args.args[1] is True
    assert np.array_equal(n.cable_bounds, limits)
    for method in (n.scan, n.pick, n.run_action, n.check_drivers):
        method.assert_not_called()


@pytest.mark.parametrize('mode', RealVertical.INSPECTION_PREVIEWS)
def test_inspection_preview_cannot_dispatch_goals(mode):
    n = arm('front90')
    n.mode, n.enabled = mode, True
    client = Mock()
    with pytest.raises(RuntimeError, match='motion disabled'):
        n.run_action(client, None, 10., 'test')
    client.send_goal_async.assert_not_called()


@pytest.mark.parametrize('j4,blocked', [(-150., False), (-229.64, True)])
def test_inspection_path_preview_queries_both_legs_without_execution(j4, blocked):
    from pbl_task.vertical_preview import preview_inspection_path
    n = arm('front90', legacy_limits=True)
    n.mode, n.slow = 'inspection_path_preview', .08
    n.attached, n.execute_straight, n.run_action = Mock(return_value=set()), Mock(), Mock()
    target = n.scan_joints.copy()
    target[3] = np.radians(j4)

    def trajectory(q):
        return NS(joint_trajectory=NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=q, time_from_start=NS(sec=2, nanosec=0))]))

    n.plan_straight = Mock(side_effect=[trajectory(target), trajectory(n.scan_joints)])
    with patch('pbl_task.vertical_preview.tcp_pose', return_value=object()):
        if blocked:
            with pytest.raises(pd.Failure, match='inspection entry: cable range.*return to scan: cable range'):
                preview_inspection_path(n, object(), target)
        else:
            preview_inspection_path(n, object(), target)
    assert [call.kwargs['start'] for call in n.plan_straight.call_args_list] == [n.scan_joints, target]
    assert all(call.args[1] is True for call in n.plan_straight.call_args_list)
    n.execute_straight.assert_not_called()
    n.run_action.assert_not_called()


def test_view_does_not_move_if_return_plan_fails():
    from pbl_task import pallet_view
    n = arm()
    n.saved, n.attached = [], Mock(return_value=set())
    n.execute_straight = Mock()
    point = NS(positions=n.scan_joints)
    arm_path = NS(joint_names=pd.ARM_JOINTS, points=[point])
    n.plan_straight = Mock(side_effect=[NS(joint_trajectory=arm_path), pd.Failure('return blocked')])
    with patch.object(pallet_view, 'tcp_pose', return_value=pd.tool_pose(.55, 0., .47, 0.)):
        with pytest.raises(pd.Failure, match='return blocked'):
            pallet_view.view_empty_deck(n)
    n.execute_straight.assert_not_called()


@pytest.mark.parametrize('name,value', [('program_running', False), ('last_gap', 0.), ('last_arm', 0.),
                                         ('opening', np.nan)])
def test_stale_feedback_or_stopped_program(name, value):
    n = arm()
    setattr(n, name, value)
    with pytest.raises(pd.Failure):
        n.check_feedback()


def test_check_never_sends_goals_and_mocks_are_rejected():
    n = arm()
    client = Mock()
    for n.mode, n.enabled in [('check', True), ('load', False)]:
        with pytest.raises(RuntimeError, match='motion disabled'):
            n.run_action(client, None, 10., 'test')
    client.send_goal_async.assert_not_called()
    n.create_client, n.destroy_client = Mock(), Mock()
    n.wait = Mock(return_value=NS(component=[NS(class_type='mock_components/GenericSystem',
                                              state=NS(label='active'))]))
    with pytest.raises(pd.Failure, match='URPositionHardwareInterface'):
        n.check_drivers()


@pytest.mark.parametrize('code', list(CATALOG))
def test_all_catalog_shapes_fit_on_deck_and_tcp(code):
    b = board(1)
    item = part(code, 'H')
    spot = packing.choose(b, item)
    assert spot.layer == 1 and spot.base == .025
    assert .19 < spot.box[0] < spot.box[2] < .49 and .3 < spot.box[1] < spot.box[3] < .5
    held = attachment(NS(obj=NS(code=code), tcp_z=pd.TABLE_Z + .036))
    assert held.link_name == held.object.header.frame_id == pd.TCP
    pose = held.object.primitive_poses[0]
    assert pose.position.x == pytest.approx(.036-item.height/2)
    shape = held.object.primitives[0]
    if code == 'B4':
        assert list(shape.dimensions) == [.070]*3
    elif item.shape == 'box':
        assert list(shape.dimensions) == [item.height, item.along_closing, item.along_other]
    else:
        assert shape.type == SolidPrimitive.CYLINDER
        assert abs(rotation_matrix(pose.orientation)[0, 2]) == pytest.approx(1.)


def test_stacking_rules_and_offset_support():
    for label in ('N', 'H', '?', 'F'):
        b, item = board(), part(label=label)
        first = packing.choose(b, item)
        b.add('base', label, first, item.height)
        second = packing.choose(b, part())
        assert second.layer == (2 if label in ('H', 'N') else 1)
        assert packing.choose(b, part(label='H')).layer == 1
        assert packing.choose(b, part(label='?')).layer == 1
        if second.layer == 2:
            assert packing.supported(b, item, second)
            x0, y0, x1, y1 = second.box
            offset = replace(second, x=first.x+.011, y=first.y, box=(x0+.011, y0, x1+.011, y1))
            assert not packing.supported(b, item, offset)
            assert packing.descent_gap(b, item, replace(first, x=first.x+.070)) == pytest.approx(.004)


def test_staging_neighbour_and_rejected_contour():
    obj = DetectedObject(code='B1', accepted=True, height=.04, width=.045, length=.07)
    obj.pose.position.z = pd.TABLE_Z + .04
    obj.pose.orientation.w = 1.
    body = supply_object(1, obj)
    assert body.header.frame_id == pd.WORLD
    assert body.primitives[0].type == SolidPrimitive.BOX
    obj.accepted = False
    assert supply_object(1, obj).primitives[0].type == SolidPrimitive.CYLINDER


@pytest.mark.parametrize('views', [1, 2, 3, 4])
def test_front_pose_and_roll_limits(views, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    from vertical_layout import vertical_ik

    n = arm(legacy_limits=True)
    assert n.inspection_pose == 'front'
    n.mode, n.auto_views, n.inspect_views = 'inspect', False, views
    g = NS(obj=NS(code='C3'), tcp_z=pd.TABLE_Z+.07838)

    def ik(pose, avoid_collisions, seed):
        assert avoid_collisions
        r = rotation_matrix(pose.orientation)
        p = pose.position
        q = vertical_ik(np.array([p.x, p.y, p.z]), r[:, 0], r[:, 1])
        assert np.max(np.abs(q-seed)) < np.radians(3)
        return n.in_cable_range(q)

    n.solve_ik = ik
    target, joints, angles = n.inspection_plan(g)
    p = target.position
    r = rotation_matrix(target.orientation)
    assert np.allclose([p.x, p.y, p.z] + r[:, 0] * .02338, [.840, 0., .300])
    assert np.allclose(r[:, 0], -pd.tilt(52.)[:, 2])
    assert len(angles) == views and np.all(np.abs(np.diff(angles)) <= np.pi/2 + 1e-8)
    if views == 1:
        assert np.allclose(r[:, 1], [0., 1., 0.])
    for yaw in angles:
        q = np.array(joints)
        q[5] += angles[0] - yaw
        assert np.all(abs(q-n.cable_centre) < n.cable_bounds)
    # The simulation-only 90 degree pose must stay outside the hardware envelope.
    r = pd.TILT @ pd.down(np.pi/2)
    assert n.in_cable_range(vertical_ik(n.inspection_centre-.02338*r[:, 0], r[:, 0], r[:, 1])) is None


def test_front_inspection_ik_failure_precedes_pick():
    n = arm()
    n.mode, n.refine, n.auto_views = 'inspect', False, True
    obj = NS(code='C3', length=.072, width=.072)
    n.choose_part = Mock(return_value=NS(obj=obj, tcp_z=pd.TABLE_Z+.07838))
    n.front_ready = Mock(return_value=True)
    n.solve_ik, n.pick = Mock(return_value=None), Mock()
    assert n.inspection_count('C3') == 1
    with pytest.raises(pd.Failure, match='no IK'):
        n.cycle([obj])
    n.pick.assert_not_called()


def test_front_no_sticker_is_inconclusive():
    n = arm()
    n.top_checked, n.auto_views, n.detector = True, True, True
    n.prelabel = Mock(return_value=None)
    n.inspect_held = Mock(side_effect=[None, 'F', 'H'])
    g = NS(obj=NS(code='C3'))
    assert [n.inspect_label(g) for _ in range(3)] == ['?', 'F', 'H']


def test_partial_inspection_never_promotes_unknown_to_normal():
    n = arm()
    n.declare_parameter = lambda _, value: NS(value='oblique')
    assert n.inspection_defaults() == ([.730, .190, .255], 57., -43.)
    n.detector, n.auto_views, n.top_checked = True, True, False
    n.inspect_held, n.prelabel = Mock(return_value=None), Mock(return_value=None)
    g = NS(obj=NS(code='B4'))
    assert n.inspect_label(g) == '?'
    n.top_checked = True
    assert n.inspect_label(g) == 'N'
    n.auto_views, n.inspect_views = False, 1
    assert n.inspect_label(g) == '?'
    n.prelabel.return_value = 'H'
    assert n.inspect_label(g) == 'H'
    assert n.inspect_held.call_count == 3


@pytest.mark.parametrize('camera', ['ready', 'missing', 'stale'])
def test_c3_is_presented_before_unknown_deck_placement(camera):
    n = arm()
    n.mode, n.refine, n.show_before_load, n.auto_views = 'load', True, True, True
    n.pallet = board(1)
    obj = NS(code='C3', length=.072, width=.072, grasp_width=.072)
    grasp = NS(obj=obj, tcp_z=pd.TABLE_Z+.080, open_angle=0.)
    n.choose_part = n.refine_grasp = Mock(return_value=grasp)
    n.label_for = Mock(return_value='?')
    n.front_ready = Mock(return_value=camera != 'missing')
    events = []
    n.inspection_plan = lambda g: events.append('check')
    n.check_closed_grasp = lambda g: events.append('closed')
    n.preview_delivery = lambda g: events.append('carry preview')
    n.pick = lambda g: events.append('pick')

    def present(g):
        events.append('show')
        n.presentation_ok = camera != 'stale'
        return '?'

    n.inspect_held = present
    n.deliver = lambda g, label=None: events.append(label)
    assert n.inspection_count('C3') == 1
    assert packing.choose(n.pallet, n.item(grasp, '?')).layer == 1
    if camera == 'ready':
        n.cycle([obj])
        assert events == ['check', 'closed', 'carry preview', 'pick', 'show', '?']
    else:
        with pytest.raises(pd.Failure, match='unavailable'):
            n.cycle([obj])
        assert events == ([] if camera == 'missing' else ['check', 'closed', 'carry preview', 'pick', 'show', None])


def test_manual_presentation_needs_a_new_fixed_camera_frame(tmp_path):
    n = arm()
    n.show_before_load, n.presentation_ok, n.view_hold = True, True, 2.
    n.state_path = str(tmp_path/'state.json')
    n.check_held_gap, n.status = Mock(), Mock()
    n.get_clock = Mock()
    start = Time(seconds=10, clock_type=ClockType.ROS_TIME)
    end = Time(seconds=12, clock_type=ClockType.ROS_TIME)
    n.get_clock.return_value.now.side_effect = [start, end, end, end]
    im = Image(height=2, width=2, step=6, encoding='rgb8', data=bytes(12))
    im.header.stamp = end.to_msg()
    n.pause = Mock(side_effect=lambda seconds: n.on_front_image(im))
    g = NS(obj=NS(code='C3', grasp_width=.072))
    assert n.look_at_held(g) == '?'
    assert n.presentation_ok and (tmp_path/'inspect_C3_12000000000.png').is_file()
    assert n.look_at_held(g) == '?'
    assert not n.presentation_ok


def test_scene_updates_fail_closed_and_force_collision_checks():
    n = arm()
    n.apply_scene, n.wait = Mock(), Mock(return_value=NS(success=False))
    with pytest.raises(pd.Failure, match='rejected'):
        n.apply_objects([CollisionObject(id='part')])
    with patch.object(pd.PickDemo, 'plan_straight') as plan:
        n.plan_straight(None, False, 'test')
        plan.assert_called_once_with(None, True, 'test')


def test_state_restored_and_mismatched_height_refused(tmp_path):
    n = arm()
    n.state_path, n.reset_pallet, n.apply_objects = str(tmp_path / 'state.json'), False, Mock()
    spot = packing.choose(n.pallet, part())
    n.save_pallet([dict(name='B4#1', scene_id='pallet_B4_1', shape='box', height=.07, label='N',
                        placement=asdict(spot))])
    n.load_pallet()
    assert n.pallet.placed[0].placement == spot
    assert packing.choose(n.pallet, part()).layer == 2
    n.pallet.top += .01
    with pytest.raises(pd.Failure, match='different layout'):
        n.load_pallet()


@pytest.fixture
def reset_node(tmp_path):
    n = arm()
    n.state_path, n.pending = str(tmp_path / 'state.json'), tmp_path / 'pending'
    n.reset_pallet = True
    n.pending.write_text('H2\n')
    n.save_pallet([dict(name=f'{code}#{i}', scene_id=f'pallet_{code}_{i}', shape='cylinder')
                   for i, code in enumerate(('C3', 'C1', 'C4'), 1)])
    n.check_drivers, n.check_layout, n.pause = Mock(), Mock(), Mock()
    n.tf, n.attached, n.detect_here = Mock(), Mock(return_value=set()), Mock(return_value=[])
    n.scene, n.apply_scene, n.run_action, n.wait = Mock(), Mock(), Mock(), Mock()
    with patch.object(pd.PickDemo, 'wait_for_servers'):
        yield n
    n.run_action.assert_not_called()


def scene_reply(*ids, attached=False):
    return NS(scene=NS(world=NS(collision_objects=[CollisionObject(id=i) for i in ids]),
                       robot_state=NS(attached_collision_objects=['held'] if attached else [])))


def test_connected_pallet_reset_clears_packing_grid_and_saved_records(reset_node):
    n = reset_node
    spot = packing.choose(n.pallet, part())
    n.pallet.add('B4#1', '?', spot, .070, 'box')
    assert np.any(n.pallet.owner != -1)
    n.wait.return_value = scene_reply('pallet_deck')
    n.clear_pallet_records([{'scene_id': 'pallet_B4_1'}])
    assert n.pallet.placed == n.saved == json.loads(Path(n.state_path).read_text())['placed'] == []
    assert np.all(n.pallet.height == n.pallet.top)
    assert not np.any(n.pallet.layer) and not np.any(n.pallet.no_stack)
    assert np.all(n.pallet.owner == -1)
    assert packing.choose(n.pallet, part()) == spot


@pytest.mark.parametrize('present', [(), ('pallet_C1_2',), ('pallet_C3_1', 'pallet_C1_2', 'pallet_C4_3')])
def test_check_reset_only_removes_recorded_objects_still_present(reset_node, present):
    n = reset_node
    fixed = ('pallet_deck', 'floor', 'real_vertical_supply_0')
    replies = [scene_reply(*fixed, *present)]
    if present:
        replies += [NS(success=True), scene_reply(*fixed)]
    n.wait.side_effect = replies
    assert n.run()
    if present:
        n.apply_scene.call_async.assert_called_once()
        diff = n.apply_scene.call_async.call_args.args[0].scene
        assert diff.is_diff and diff.robot_state.is_diff
        assert {(o.id, o.operation) for o in diff.world.collision_objects} == {
            (name, CollisionObject.REMOVE) for name in present}
    else:
        n.apply_scene.call_async.assert_not_called()
    assert json.loads(Path(n.state_path).read_text())['placed'] == n.saved == []
    assert not n.pending.exists()


@pytest.mark.parametrize('failure', ['missing deck', 'unrecorded', 'attached', 'rejected', 'remaining', 'timeout'])
def test_failed_check_reset_keeps_records_and_pending(reset_node, failure):
    n = reset_node
    before = Path(n.state_path).read_bytes()
    present = scene_reply('pallet_deck', 'pallet_C3_1')
    n.wait.side_effect = {
        'missing deck': [scene_reply()],
        'unrecorded': [scene_reply('pallet_deck', 'pallet_C3_1', 'pallet_other')],
        'attached': [scene_reply('pallet_deck', attached=True)],
        'rejected': [present, NS(success=False)],
        'remaining': [present, NS(success=True), present],
        'timeout': [present, NS(success=True), pd.Failure('timeout')],
    }[failure]
    with pytest.raises(pd.Failure):
        n.run()
    if failure in ('missing deck', 'unrecorded', 'attached'):
        n.apply_scene.call_async.assert_not_called()
    assert Path(n.state_path).read_bytes() == before
    assert n.pending.read_text() == 'H2\n'


def test_interruption_and_failed_retreat_preserve_state(tmp_path):
    n = arm()
    n.mode, n.saved = 'load', []
    n.state_path, n.pending = str(tmp_path / 'state.json'), tmp_path / 'pending'
    n.pending.touch()
    n.transfer_plan = Mock(return_value=('path', 'release', 'above'))
    n.execute_straight = n.check_held_gap = n.check_gap = n.apply_objects = n.set_gripper = Mock()
    n.attached = Mock(side_effect=[{HELD}, set()])
    n.straight = Mock(side_effect=[None, pd.Failure('retreat blocked')])
    g = NS(obj=NS(code='B4', grasp_width=.066), open_angle=0., tcp_z=pd.TABLE_Z+.036)
    with pytest.raises(pd.Failure, match='retreat blocked'):
        n.deliver(g, 'N')
    assert n.pending.exists() and Path(n.state_path).exists()
    n.check_drivers = n.check_layout = n.pause = n.check_feedback = Mock()
    n.attached = Mock(return_value=set())
    # The part is still in the closed AG95: the restart keeps the marker.
    n.reset_pallet, n.scan, n.opening = False, Mock(), .060
    with patch.object(pd.PickDemo, 'wait_for_servers'), pytest.raises(pd.Failure):
        n.run()
    n.scan.assert_not_called()
    assert n.pending.exists()
    # Emptied and opened by hand: cleared with a warning, pallet records kept.
    n.opening, n.get_logger = .095, Mock()
    n.clear_interrupted()
    assert not n.pending.exists() and Path(n.state_path).exists()
    n.get_logger.return_value.warning.assert_called_once()


def test_preview_cannot_send_any_goals_or_change_the_scene():
    n = arm()
    n.mode, n.enabled = 'preview', True
    client = Mock()
    with pytest.raises(RuntimeError, match='motion disabled'):
        n.run_action(client, None, 1., 'test')
    client.send_goal_async.assert_not_called()
    n.enabled, n.reset_pallet = False, False
    n.check_drivers = n.check_layout = n.pause = Mock()
    n.pending = Mock()
    n.pending.exists.return_value = False
    n.attached = Mock(return_value=set())
    n.load_pallet, n.apply_objects, n.move_to = Mock(), Mock(), Mock()
    with patch.object(pd.PickDemo, 'wait_for_servers'), patch('pbl_task.vertical_preview.preview_entry') as preview:
        assert n.run()
        preview.assert_called_once_with(n)
    n.load_pallet.assert_not_called()
    n.apply_objects.assert_not_called()
    n.move_to.assert_not_called()


def test_previous_start_reports_all_violations_and_vertical_passes():
    n = arm(legacy_limits=True)
    n.arm = lambda: np.radians([-168.8, -123.3, -77.2, 110.4, -91.1, 191.2])
    with pytest.raises(pd.Failure) as reason:
        n.check_feedback()
    assert all(f'J{i} ' in str(reason.value) for i in [1, 3, 4, 6])
    n.arm = lambda: pd.SCAN_POSES['vertical']
    n.check_feedback()


def test_preview_interpolates_full_turn_and_stops_at_first_contact():
    from pbl_task.vertical_preview import samples, preview_entry
    raw = np.radians([[191.], [-14.]])
    checks = np.array(list(samples(raw)))
    assert np.allclose(checks[[0, -1]], raw)
    assert np.max(np.abs(np.diff(np.degrees(checks), axis=0))) <= .500001
    n = arm()
    n.validity = Mock()
    n.wait = Mock(return_value=NS(valid=False, contacts=[NS(contact_body_1='arm', contact_body_2='tool')]))
    with patch('pbl_task.vertical_preview.tcp_pose', return_value=NS(position=NS(z=.40))):
        with pytest.raises(pd.Failure, match='arm/tool'):
            preview_entry(n)
    n.wait.assert_called_once()


@pytest.mark.parametrize('width,proceed', [(.048, False), (.060, True), (np.nan, False)])
def test_close_view_checks_measured_sides_not_catalog_grip(width, proceed):
    n = arm()
    n.mode, n.refine = 'approach', True
    obj = NS(code='B6', length=.071, width=.048, grasp_width=.060)
    n.choose_part = Mock(return_value=NS(obj=obj))
    n.refine_grasp = Mock(return_value=NS(obj=NS(code='B6', width=width, length=.06, grasp_width=.060),
                                         above_joints=n.scan_joints))
    n.move_to, n.pause, n.hold_seconds = Mock(), Mock(), 1.
    if proceed:
        n.cycle([obj])
        n.move_to.assert_called_once()
    else:
        with pytest.raises(pd.Failure, match='top measured'):
            n.cycle([obj])
        n.move_to.assert_not_called()


@pytest.mark.parametrize("speed", ["standard", "fast"])
@pytest.mark.parametrize('mode', [None, 'inspection_path_preview', 'inspect', 'load'])
def test_front90_launch_parameters_without_starting_node(mode, speed):
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetLaunchConfiguration
    from launch.launch_description_sources import PythonLaunchDescriptionSource

    context = LaunchContext()
    context.launch_configurations["speed"] = speed
    if mode:
        context.launch_configurations['mode'] = mode
    path = Path(__file__).resolve().parents[1] / 'launch' / 'real_front90.launch.py'
    launch = PythonLaunchDescriptionSource(str(path)).get_launch_description(context)
    for action in launch.entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
        elif isinstance(action, IncludeLaunchDescription):
            for child in action.execute(context):
                if isinstance(child, SetLaunchConfiguration):
                    child.execute(context)
    params = context.launch_configurations
    assert params['mode'] == (mode or 'inspection_preview')
    scales = tuple(float(params[k]) for k in ('velocity_scaling', 'cartesian_scaling', 'inspection_scaling'))
    assert scales == ((.15, .10, .08) if speed == 'fast' else (.10, .08, .08))
    assert params['view_hold'] == '0.8'
    assert params['execute'] == 'false'
    assert params['target'] == 'C3' and params['inspection_pose'] == 'front90'
    assert params['views'] == params['count'] == params['max_layers'] == '1'
    assert params['show_before_load'] == ('true' if mode == 'load' else 'false')
    assert params['label'] == '?' and params['detector'] == 'false'


@pytest.mark.parametrize('angle', [-229.64, 130.36])
def test_front90_uses_negative_j4_turn_for_actual_grasp(angle):
    n = arm('front90', legacy_limits=True)
    n.auto_views = True
    g = NS(obj=NS(code='C3'), tcp_z=pd.TABLE_Z+.078)
    n.request_ik = Mock(return_value=np.radians([-14., -52., 102., angle, -75., 0.]))
    with pytest.raises(pd.Failure, match='no IK solution'):
        n.inspection_plan(g)
    # Check both equivalent IK answers with the current real-cell settings.
    n.configure_cables()
    _, joints, _ = n.inspection_plan(g)
    assert np.degrees(joints[3]) == pytest.approx(-229.64)


@pytest.mark.parametrize('returning', [False, True])
def test_front90_rejects_reversal_even_when_endpoint_matches(returning):
    n = arm('front90')
    start = n.scan_joints.copy()
    step = .1 if returning else -.1
    points = []
    for delta in (step, step/2, 2*step):
        q = start.copy()
        q[3] += delta
        points.append(NS(positions=q))
    traj = NS(joint_names=pd.ARM_JOINTS, points=points)
    with pytest.raises(pd.Failure, match='expected J4'):
        n.check_inspection_leg(traj, 'test', start, returning=returning)


@pytest.mark.parametrize('view,requested,cartesian,expected', [
    ('front90', .08, .08, .08), ('front90', .05, .08, .05),
    ('front90', .08, .04, .04), ('bottom90', .08, .08, .05),
])
def test_inspection_speed_limits(view, requested, cartesian, expected):
    n = arm(view)
    n.inspection_scaling, n.slow = requested, cartesian
    point = NS(time_from_start=NS(sec=3, nanosec=0))
    n.plan_straight = Mock(return_value=NS(joint_trajectory=NS(points=[point])))
    n.plan_inspection_leg(object(), 'entry', n.scan_joints, n.scan_joints)
    call = n.plan_straight.call_args
    assert call.args[1] is True and call.args[3] == expected
    assert call.kwargs['acceleration_scaling'] == min(.05, expected)


@pytest.mark.parametrize('direction', [-1, 1])
def test_current_front90_limits_reject_outside_raw_trajectory(direction):
    n = arm('front90')
    start = n.scan_joints.copy()
    start[3] = n.cable_centre[3] + direction * (n.cable_bounds[3] - .01)
    q = start.copy()
    q[3] += direction * .02
    traj = NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=q)])
    with pytest.raises(pd.Failure, match='cable range exceeded at wrist_1_joint'):
        n.check_inspection_leg(traj, 'test', start, returning=direction > 0)


def test_c1_new_grasp_raises_real_tcp_and_keeps_full_cylinder():
    n = arm('front90')
    z = n.grasp_tcp_z('C1', pd.TABLE_Z+.083, .05)
    assert z-pd.TABLE_Z == pytest.approx(.060)
    g = NS(obj=NS(code='C1', grasp_width=.05), tcp_z=z, above_joints=n.scan_joints)
    body = attachment(g)
    assert list(body.object.primitives[0].dimensions) == [.08, .025]
    assert body.object.primitive_poses[0].position.x == pytest.approx(.020)
    assert not any('knuckle' in link for link in body.touch_links)
    n.validity = Mock()
    n.wait = Mock(return_value=NS(valid=False, contacts=[]))
    with pytest.raises(pd.Failure, match='closed-gripper preflight'):
        n.check_closed_grasp(g)
    n.wait.return_value = NS(valid=True)
    n.check_closed_grasp(g)
    assert n.validity.call_async.call_count == 6


def test_j6_approach_checks_raw_endpoint_and_full_path_travel():
    n = arm()
    n.full_open = True
    b3 = DetectedObject(code='B3', accepted=True, shape='box', height=.055,
                        width=.058, length=.072, grasp_width=.058, yaw_symmetry=np.pi)
    b3.pose.position.x, b3.pose.position.z = .676, pd.TABLE_Z + b3.height
    b3.pose.orientation.w = 1.
    start = n.scan_joints.copy()
    start[5] = np.radians(-143.)
    n.arm = Mock(return_value=start)
    target = start.copy()
    target[5] = np.radians(39.)
    # Only the long way is reachable. Wrapping 182 to 178 would admit it.
    n.solve_ik = Mock(side_effect=[target, target, None])
    grasp, reason = n.plan_grasp(b3, [b3])
    assert grasp is None and 'J6' in reason and '182.0° > 한도 180°' in reason
    # A legal endpoint can still require too much accumulated motion.
    via = start.copy()
    via[5] = np.radians(-51.)
    target[5] = np.radians(-141.)
    trajectory = NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=q) for q in (via, target)])
    with pytest.raises(pd.Failure, match='cable travel exceeded at wrist_3_joint .*182° > 180°'):
        n.check_arm_path(trajectory, 'above B3', start)


def test_grasp_prefers_the_j6_side_nearest_the_cable_centre_on_near_ties():
    """Real run 2026-12-19: from the close view (J6 -87 deg) both flips of a B2 grip were
    about 90 deg away; the J6 -177 deg one was taken and the front90 entry was refused."""
    import math
    n = arm()
    here = np.radians([-4., -70., 80., -95., -90., -87.])
    n.arm = Mock(return_value=list(here))
    far = np.radians([-4., -59., 68., -99., -90., -176.9])
    near = np.radians([-4., -59., 68., -99., -90., 3.1])
    assert n.grasp_cost(near) < n.grasp_cost(far)
    assert pd.PickDemo.grasp_cost(n, far) < pd.PickDemo.grasp_cost(n, near) + math.radians(1)
