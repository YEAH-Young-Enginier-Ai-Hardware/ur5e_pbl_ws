"""Real feed grasp checks, using ROS messages without any robot connection."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from shape_msgs.msg import SolidPrimitive

from pbl_interfaces.msg import DetectedObject
from pbl_perception.catalog import CATALOG, RESIDUAL_BOX
from pbl_task import feed_panel, pick_demo as pd, real_vertical as rv, wrist_scan
from pbl_task.real_feed import RealFeed


@pytest.fixture
def arm(monkeypatch):
    monkeypatch.setattr(pd, 'TABLE_Z', -.015)
    node = RealFeed.__new__(RealFeed)
    node.cell_layout, node.full_open = 'vertical_x340', True
    node.refine_match, node.close_entries = .020, None
    node.solve_ik = Mock(side_effect=AssertionError('unexpected IK'))
    node.get_logger = Mock()
    return node


def target(code='C3', x=.610):
    p = CATALOG[code]
    obj = DetectedObject(code=code, shape=p.shape, accepted=True, length=p.length,
                         width=p.width, height=p.height, grasp_width=p.grip)
    obj.pose.position.x, obj.pose.position.z = x, pd.TABLE_Z+p.height
    obj.pose.orientation.w = 1.
    return obj


def column(x=.650, h=.035):
    obj = DetectedObject(shape=RESIDUAL_BOX, length=.004, width=.006, height=h)
    obj.pose.position.x, obj.pose.position.z = x, pd.TABLE_Z+h
    obj.pose.orientation.w = 1.
    return obj


def test_distinct_supply_keeps_target_id_and_one_covering_column(monkeypatch):
    monkeypatch.setattr(pd, 'TABLE_Z', -.015)
    small, large = column(.619), column(.620, .060)
    large.length, large.width = .012, .012
    objects = [small, large, target(), large]
    kept = rv.distinct_supply(objects)
    assert [i for i, _ in kept] == [1, 2]
    assert [b.id for b in rv.supply_bodies(objects)] == [rv.SUPPLY+'1', rv.SUPPLY+'2']
    assert rv.lift_blocked(objects[2], [o for _, o in kept])
    assert len(objects) == 4


@pytest.mark.parametrize('axis', ['x', 'y', 'z'])
def test_distinct_supply_keeps_uncovered_extent(monkeypatch, axis):
    monkeypatch.setattr(pd, 'TABLE_Z', -.015)
    first, second = column(.610), column(.610, .030)
    setattr(second.pose.position, axis, getattr(first.pose.position, axis) + .0001)
    objects = [first, second, target()]
    assert len(rv.distinct_supply(objects)) == len(rv.supply_bodies(objects)) == 3


def test_obstacle_in_moveit_is_not_a_pick_target(arm):
    cell = column()
    body = rv.supply_object(2, cell)
    primitive, = body.primitives
    assert primitive.type == SolidPrimitive.BOX
    assert primitive.dimensions == pytest.approx([.004, .006, .035])
    assert body.primitive_poses[0].position.z == pytest.approx(pd.TABLE_Z+.035/2)
    assert arm.plan_grasp(cell, [cell])[0] is None
    cell.accepted = True
    with pytest.raises(pd.Failure):
        rv.supply_object(2, cell)


@pytest.mark.parametrize('code, count', [('C3', 12), ('H3', 6)])
def test_scan_reports_geometry_only_and_high_obstacle_blocks(arm, code, count):
    obj, high = target(code), column(h=.110)
    log = Mock()
    feed_panel.report_clearance(arm, [obj], log)
    assert f'{count}/{count}' in log.call_args.args[1]
    assert len(arm.finger_directions(obj, [obj, high])[0]) < count
    arm.solve_ik.assert_not_called()


def test_low_obstacle_kept_across_close_crop_rechecks_payload(arm):
    obj, cell, close = target(), column(), target(x=.614)
    assert not rv.lift_blocked(obj, [obj, cell])
    assert rv.lift_blocked(close, [close, cell])
    assert len(arm.finger_directions(obj, [obj, cell])[0]) == 12
    # A nearby detection in a different crop must not erase the original cell.
    arm.observe_close = Mock(return_value=[close, column(.656)])
    with pytest.raises(pd.Failure, match='잔여 장애물'):
        arm.refine_grasp(SimpleNamespace(obj=obj), [obj, cell])
    arm.solve_ik.assert_not_called()


def test_grouped_residual_is_reported_once_and_both_checks_are_visible(arm):
    from pbl_perception.cad_viewer import reason
    from pbl_perception.fragments import from_messages

    obj, cell = target(), column(.644, .110)
    cell.reason, cell.num_points = 'raised green surface', 5
    objects = [obj, cell]
    lines = []
    def report(_, text):
        lines.append(text)

    feed_panel.report_detections(arm, objects, report)
    feed_panel.report_clearance(arm, objects, report)
    assert any('잔여 5점/1칸 [02]' in line for line in lines)
    assert not any('별도 충돌 공간' in line or '병합' in line for line in lines)
    assert any('상승 시' in line and '[02]' in line for line in lines)
    assert any('간섭 원인' in line and '02 잔여 5점' in line for line in lines)
    assert any('잔여 칸·조각 전체 제외 가정' in line and '→ 12/12' in line and '비교 전용' in line
               for line in lines)
    assert rv.lift_blocked(obj, objects) and len(rv.supply_bodies(objects)) == 2
    assert '초록 경계 잔여 5점' in reason(from_messages([cell])[0])
    arm.solve_ik.assert_not_called()


def test_noise_comparison_keeps_wide_survey_and_other_parts(arm):
    obj, cell = target(), column(.644, .110)
    wide = fragment(.636)
    wide.reason = 'wide scan obstacle'
    other = target('H3', x=.655)
    for neighbour in (other, wide):
        lines = []
        expected = len(arm.finger_directions(obj, [obj, neighbour])[0])
        assert expected < 12
        feed_panel.report_clearance(arm, [obj, cell, neighbour], lambda _, text: lines.append(text))
        assert any('01 C3' in line and '비교 전용' in line and f'→ {expected}/12' in line
                   for line in lines)
    arm.solve_ik.assert_not_called()


def test_box_footprint_checked_on_both_axes(arm):
    obj = target('B3')
    assert rv.lift_blocked(obj, [column(.639)])
    assert not rv.lift_blocked(obj, [column(.650)])


def test_b4_reserves_largest_face_in_supply_carry_and_deck(arm):
    obj = target('B4')
    obj.yaw_symmetry = 1.5707963267948966
    arm.pallet = SimpleNamespace(placed=[])
    grasp = SimpleNamespace(obj=obj, tcp_z=.025, open_angle=0.)
    bounds = list(zip(*pd.outline(obj)))
    assert [max(axis)-min(axis) for axis in bounds] == pytest.approx((.070, .070))
    assert arm.grasp_geometry(obj)[0] == .070
    assert list(rv.supply_object(1, obj).primitives[0].dimensions) == pytest.approx([.070]*3)
    assert list(rv.attachment(grasp).object.primitives[0].dimensions) == pytest.approx([.070]*3)
    item = arm.item(grasp, '?')
    assert (item.along_closing, item.along_other, item.height) == pytest.approx([.070]*3)


def test_small_residual_never_replaces_wide_obstacle(arm):
    wide = target()
    kept, = wrist_scan.context_obstacles([wide], [column(.612)])
    assert not kept.accepted and kept.reason == 'wide scan obstacle'


def fragment(x):
    obj = column(x, .085)
    obj.shape = ''
    obj.reason = 'unconfirmed side surface'
    return obj


def test_wide_survey_does_not_restore_a_contained_patch(arm):
    obj = target(x=.731)
    inside, outside, above = fragment(.733), fragment(.765), fragment(.733)
    above.pose.position.z = obj.pose.position.z+.004
    kept = wrist_scan.context_obstacles([inside, outside, above], [obj])
    assert [o.pose.position.x for o in kept] == [.765, .733]
    assert kept[1].pose.position.z == above.pose.position.z
    assert len(rv.supply_bodies([obj, *kept])) == 3


def test_report_names_the_patch_blocking_every_yaw(arm):
    other = fragment(.6324)
    other.reason = 'raised green surface'
    other.length = .071
    lines = []
    feed_panel.report_clearance(arm, [target(), other], lambda _, text: lines.append(text))
    assert any('초록 경계' in s and '22.4 mm' in s and '45.5 mm' in s for s in lines)
    assert any('→ 12/12' in s and '비교 전용' in s for s in lines)


def test_close_report_identifies_intersecting_cards_from_recorded_geometry(arm):
    obj = target(x=.670)
    obj.pose.position.y = -.172
    cells = []
    for x, y, length, width in [(.715, -.020, .0836, .0841), (.701, .133, .0441, .0294),
                                 (.706, -.179, .0053, .0087), (.690, -.202, .0089, .0075)]:
        cell = column(x)
        cell.pose.position.y, cell.length, cell.width = y, length, width
        cells.append(cell)
    log = Mock()
    feed_panel.report_close_obstacles([obj, *cells], 0, log)
    assert '[04, 05]' in log.call_args.args[1]


def test_compound_keeps_all_geometry_and_target_id(arm):
    rejected = target()
    rejected.accepted = False
    original = [fragment(.648), rejected, fragment(.574), target('H3', .750), column()]
    bodies = rv.supply_bodies(original)
    assert [b.id for b in bodies] == [rv.SUPPLY+str(i) for i in (1, 3, 4)]
    assert [len(b.primitives) for b in bodies] == [3, 1, 1]
    for i, index in enumerate((1, 0, 2)):
        individual = rv.supply_object(index, original[index])
        assert bodies[0].primitives[i] == individual.primitives[0]
        assert bodies[0].primitive_poses[i] == individual.primitive_poses[0]
    assert feed_panel.report_detections(arm, original, Mock()) == 2


def test_target_removal_never_removes_ambiguous_or_unconfirmed_obstacles(arm):
    obj = target()
    other = target(x=.700)
    other.accepted = False
    obstacles = [obj, other, fragment(.575), fragment(.655), fragment(.800)]
    assert len(rv.supply_bodies(obstacles)) == len(obstacles)
    assert feed_panel.report_detections(arm, obstacles, Mock()) == 0
    log = Mock()
    feed_panel.report_clearance(arm, obstacles, log)
    assert any('간섭 원인' in call.args[1] and '03 조각' in call.args[1]
               for call in log.call_args_list)
    arm.solve_ik.assert_not_called()


@pytest.mark.parametrize('code', ['C3', 'B6'])
def test_tall_part_preflight_keeps_source_and_checks_two_states(arm, code):
    obj = target(code)
    above, raised = [0.]*6, [.1]*6
    grasp = pd.Grasp(obj, .4, .0, .067, above)
    arm.validity, arm.wait = Mock(), Mock(return_value=SimpleNamespace(valid=True))
    arm.solve_ik = Mock(return_value=raised)
    arm.posture_issues = Mock(return_value=[])
    arm.apply_objects = Mock(side_effect=AssertionError('preflight must not change the world'))
    arm.move_to = Mock(side_effect=AssertionError('no physical motion'))
    arm.check_closed_grasp(grasp)
    assert arm.validity.call_async.call_count == 10
    requests = [call.args[0].robot_state for call in arm.validity.call_async.call_args_list]
    for state in requests[:5]:
        assert not state.attached_collision_objects
        assert list(state.joint_state.position[:6]) == above
    for state in requests[5:]:
        assert len(state.attached_collision_objects) == 1
        assert list(state.joint_state.position[:6]) == raised
    pose, = arm.solve_ik.call_args.args
    assert pose.position.z == pytest.approx(grasp.tcp_z+.130)
    assert arm.solve_ik.call_args.kwargs == dict(avoid_collisions=True, seed=above)
    assert grasp.above_joints is above


@pytest.mark.parametrize('failure', ['approach', 'ik', 'posture', 'attached'])
def test_tall_part_preflight_never_ignores_a_failed_check(arm, failure):
    grasp = pd.Grasp(target(), .4, .0, .067, [0.]*6)
    arm.validity = Mock()
    arm.solve_ik = Mock(return_value=None if failure == 'ik' else [.1]*6)
    arm.posture_issues = Mock(return_value=['range'] if failure == 'posture' else [])
    arm.wait = Mock(side_effect=[SimpleNamespace(valid=failure != 'approach', contacts=[])]*5 +
                    [SimpleNamespace(valid=False, contacts=[])])
    with pytest.raises(pd.Failure, match='closed-gripper preflight'):
        arm.check_closed_grasp(grasp)
