"""Injected AG95 reports only. No ROS graph, serial port or motion."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from control_msgs.msg import DynamicJointState, InterfaceValue
from rclpy.time import Time

from pbl_perception import side_box
from pbl_task import gripper, real_vertical as rv


H3 = NS(code='H3', shape=side_box.HEX_SIDE)


def sample(ms, seq, state=2., gap=.06897):
    msg = DynamicJointState()
    msg.header.stamp = Time(nanoseconds=ms * 1_000_000).to_msg()
    msg.joint_names = ['left_outer_knuckle_joint']
    msg.interface_values = [InterfaceValue(
        interface_names=['grip_sample', 'position', 'grip_state'],
        values=[float(seq), .93*(1-gap/.095), float(state)])]
    return msg


def robot(gap=.06897, state=2):
    node = rv.RealVertical.__new__(rv.RealVertical)
    node.opening = gap
    node.ms = 1000
    node.check_feedback = node.status = node.get_logger = Mock()
    node.get_clock = lambda: NS(now=lambda: Time(nanoseconds=node.ms*1_000_000))
    node.settled_opening = lambda: node.opening
    node.create_subscription = Mock(return_value=object())
    node.destroy_subscription = Mock()

    def report(_):
        for _ in range(4):
            node.ms += 60
            node.create_subscription.call_args.args[2](sample(node.ms, node.ms, state, node.opening))

    node.pause = report
    return node


def test_transverse_h3_can_hold_69_only_with_recent_contact():
    n = robot()
    assert n.check_held_gap(H3, initial=True) == pytest.approx(.06897)
    assert n.check_held_gap(H3) == pytest.approx(.06897)
    n.opening = .0857
    with pytest.raises(rv.Failure):
        n.check_held_gap(H3)
    n.end_grip_contact()
    n.destroy_subscription.assert_called_once()
    assert n._grip_contact is None


@pytest.mark.parametrize('state', [-1, 0, 1, 3])
def test_69_needs_object_caught(state):
    with pytest.raises(rv.Failure):
        robot(state=state).check_held_gap(H3, initial=True)


@pytest.mark.parametrize('gap', [.013, .090, .095, float('nan')])
def test_h3_rejects_empty_open_or_unverified_stroke(gap):
    with pytest.raises(rv.Failure):
        robot(gap).check_held_gap(H3, initial=True)


@pytest.mark.parametrize('gap', [.069, .0857])
def test_missing_status_cannot_confirm_any_hold(gap):
    n = robot(gap)
    n.pause = Mock()
    with pytest.raises(rv.Failure):
        n.check_held_gap(H3, initial=True)


def test_duplicate_stale_and_dropped_reports_do_not_count():
    contact = rv.GripContact(0, .069)
    for t in (20, 80, 140, 200):
        contact.observe(sample(t, 1), t*1_000_000)
    assert not contact.confirmed(.069, 200_000_000)
    contact.observe(sample(210, 2), 210_000_000)
    contact.observe(sample(270, 3), 270_000_000)
    assert contact.confirmed(.069, 270_000_000)
    assert not contact.confirmed(.069, 500_000_000)
    contact.observe(sample(510, 4, state=3), 510_000_000)
    for t in (540, 600, 660):
        contact.observe(sample(t, t), t*1_000_000)
    assert not contact.confirmed(.069, 660_000_000)


@pytest.mark.parametrize('gap', [.0368, .051])
def test_b1_uses_caught_stroke_instead_of_prediction(gap):
    obj = NS(code='B1', shape='box')
    n = robot(gap)
    n.expected_gap = Mock(side_effect=AssertionError)
    assert n.check_held_gap(obj, initial=True) == gap
    assert n.check_held_gap(obj) == gap
    n.opening -= .002
    with pytest.raises(rv.Failure):
        n.check_held_gap(obj)


@pytest.mark.parametrize('state', [-1, 0, 1, 3])
def test_b1_rejects_missing_contact_even_at_nominal_width(state):
    with pytest.raises(rv.Failure):
        robot(.051, state).check_held_gap(NS(code='B1'), initial=True)


def test_h3_preflight_checks_new_strokes_with_payload():
    n = robot()
    n.validity = Mock()
    strokes = []

    def check(request):
        assert request.robot_state.attached_collision_objects
        strokes.append(gripper.gap_for_angle(request.robot_state.joint_state.position[-1]))
        return NS(valid=True)

    n.validity.call_async.side_effect = check
    n.wait = lambda result, *_: result
    n.check_closed_grasp(NS(obj=H3, tcp_z=.021, above_joints=[0.]*6))
    assert strokes[-3:] == pytest.approx([.068, .069, .070])


@pytest.mark.parametrize('state', [2, 3])
def test_69_checks_for_drop_after_breaking_contact_before_lift(state):
    n = robot()
    n.source_index = 0
    n._check_strokes = Mock()
    n.pending = Mock()
    n.set_gripper = n.move_to = n.apply_objects = Mock()
    n.check_gap = Mock(return_value=.095)
    n.attached = Mock(return_value={rv.HELD})
    n.carry_height = Mock(return_value=.2)
    obj = NS(**vars(H3), pose=NS(position=NS(x=.65, y=0.)), width=.080, grasp_width=.080)
    grasp = NS(obj=obj, above_joints=[0.]*6, open_angle=0., tcp_z=.031, yaw=0.)
    steps = []

    def move(pose, check, step):
        steps.append(step)
        if step == 'break contact':
            n.ms += 50
            n.create_subscription.call_args.args[2](sample(n.ms, n.ms, state))

    n.straight = move
    n.arm = Mock(return_value=[0.]*6)
    n.plan_pick_descent = Mock(side_effect=['preview', 'measured'])
    n.preview_pick_lift = Mock()
    n.execute_straight = lambda solution, step: move(solution, True, step)
    if state == 3:
        with pytest.raises(rv.Failure, match='상태 3'):
            n.pick(grasp)
        assert steps == ['descend', 'break contact']
    else:
        n.pick(grasp)
        assert n._check_strokes.call_args.args[-1] == (.06897,)
        assert steps == ['descend', 'break contact', 'lift']
