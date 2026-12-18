"""Real feed grasp checks, using ROS messages without any robot connection."""
from queue import Queue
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
    # Most checks below cover the residual handling itself. The closed-world
    # tests at the end switch this on, as the real task does by default.
    node.closed_world = False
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


def test_loading_logs_the_obstacle_after_grasp_is_deferred(arm, monkeypatch):
    obj, wide = target(), fragment(.6324)
    wide.length, wide.width = .071, .009
    wide.reason = 'wide scan obstacle'
    events = Queue()

    def run_panel_node(node_type, args, on_error):
        node = node_type.__new__(node_type)
        node.__dict__.update(arm.__dict__)
        node.detector = False
        node.report_scene = Mock()
        assert node.select_part([obj, wide], preview=False) is None
        node.solve_ik.assert_not_called()

    monkeypatch.setattr(rv, 'main', run_panel_node)
    feed_panel.worker('standard', 'photo', Queue(), events)
    logs = [line for kind, line in events.queue if kind == 'log']
    i = logs.index('01 C3 파지 보류 · 모든 방향에서 주변 장애물과 간섭')
    assert '간섭 원인 · 02 조각' in logs[i+1]
    assert '585 mm 촬영' in logs[i+1] and '71 × 9 × 85 mm' in logs[i+1]
    assert '12/12방향' in logs[i+1]


def test_lift_rejection_logs_only_the_retained_obstacle_card(arm):
    obj, large, small = target(), column(.638, .100), column(.638, .045)
    large.length, large.width, large.num_points = .015, .015, 10
    objects = [obj, small, large]
    grasp, reason = arm.plan_grasp(obj, objects)
    assert grasp is None and reason == rv.LIFT_COLLISION_REASON
    log = Mock()
    feed_panel.report_grasp_skip(arm, obj, reason, objects, log)
    assert log.call_args.args[1] == '01 C3 · 간섭 원인 · 03 잔여 10점'
    arm.solve_ik.assert_not_called()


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


def test_closed_world_ignores_residuals_in_moveit_planner_and_report(arm):
    """The default real task: one CAD obstacle list for MoveIt, fingers, lift and the panel."""
    arm.closed_world = True
    obj, cell, patch = target(), column(.638, .110), fragment(.6324)
    cell.length, cell.width, cell.num_points = .015, .015, 10
    objects = [obj, cell, patch]
    assert all(map(rv.residual, (cell, patch))) and not rv.residual(obj)
    assert [i for i, _ in rv.collision_supply(objects, True)] == [0]
    assert [b.id for b in rv.supply_bodies(objects, True)] == [rv.SUPPLY+'0']
    assert len(rv.supply_bodies(objects)) == 3   # the open-world default is unchanged
    planned = [o for _, o in rv.collision_supply(objects, True)]
    assert not rv.lift_blocked(obj, planned)
    assert len(arm.finger_directions(obj, planned)[0]) == 12
    lines = []
    feed_panel.report_clearance(arm, objects, lambda _, text: lines.append(text))
    assert any('닫힌 세계' in s and '2개' in s for s in lines)
    assert any('12/12' in s for s in lines)
    assert not any('상승 시' in s or '간섭 원인' in s or '잔여 칸·조각 전체 제외 가정' in s for s in lines)
    arm.solve_ik = Mock(return_value=None)
    assert arm.plan_grasp(obj, objects)[1] == 'no IK solution above or at the object'
    arm.closed_world = False
    assert arm.plan_grasp(obj, objects)[1] == rv.LIFT_COLLISION_REASON


def test_closed_world_keeps_parts_failed_detections_and_wide_survey(arm):
    arm.closed_world = True
    rejected, side = target(x=.700), target('B4', x=.760)
    rejected.accepted = False
    side.accepted, side.shape = False, 'box_side_width'
    unknown = fragment(.800)
    unknown.reason = 'unstable vertical fragment'
    wide = fragment(.636)
    wide.reason = 'wide scan obstacle'
    objects = [target(), rejected, side, unknown, wide, column(.650)]
    assert [i for i, _ in rv.collision_supply(objects, True)] == [0, 1, 2, 3, 4]
    assert not any(map(rv.residual, objects[:5]))


def test_closed_world_sync_removes_previous_residual_bodies(arm):
    arm.closed_world = True
    obj, cell = target(), column()
    stale = [SimpleNamespace(id=rv.SUPPLY+'1'), SimpleNamespace(id=rv.SUPPLY+'0'),
             SimpleNamespace(id='pallet_deck')]
    arm.supply_scene = Mock(return_value=SimpleNamespace(world=SimpleNamespace(collision_objects=stale)))
    arm.apply_objects = Mock()
    arm.sync_supply([obj, cell])
    sent, = arm.apply_objects.call_args.args
    assert [(o.id, o.operation) for o in sent] == [
        (rv.SUPPLY+'1', rv.CollisionObject.REMOVE), (rv.SUPPLY+'0', rv.CollisionObject.ADD)]


def wide_duplicate(obj, dx=.003, code='B6', dz=0.):
    """The 585 mm survey rejected a part that the multi-view result verified."""
    p = CATALOG[code]
    wide = DetectedObject(code=code, shape=p.shape, accepted=False, length=.070, width=.065,
                          height=obj.height+dz, reason='wide scan obstacle')
    wide.pose.position.x, wide.pose.position.y = obj.pose.position.x+dx, obj.pose.position.y
    wide.pose.position.z = obj.pose.position.z+dz
    wide.pose.orientation.w = 1.
    return wide


def test_closed_world_drops_rejected_survey_part_on_verified_part(arm):
    """Real failure: a 585 mm B6 left on C3 blocked the MoveIt descent at 75%."""
    arm.closed_world = True
    obj, other = target(x=.540), target('B4', x=.529)
    obj.pose.position.y, other.pose.position.y = -.069, .089
    wide = wide_duplicate(obj)
    objects = [other, obj, wide]
    assert rv.duplicate(wide, rv.verified_parts(objects))
    assert [i for i, _ in rv.collision_supply(objects, True)] == [0, 1]
    assert [b.id for b in rv.supply_bodies(objects, True)] == [rv.SUPPLY+'0', rv.SUPPLY+'1']
    assert [i for i, _ in rv.collision_supply(objects, False)] == [0, 1, 2]
    assert rv.closed_world_excluded(objects) == (0, 1)
    lines = []
    feed_panel.report_detections(arm, objects, lambda _, text: lines.append(text))
    assert any(s.startswith('B6') and '인식 부품과 중복' in s for s in lines)


@pytest.mark.parametrize('case', ['off_footprint', 'stacked', 'accepted', 'no_part'])
def test_closed_world_keeps_obstacles_that_are_not_the_same_part(arm, case):
    arm.closed_world = True
    obj = target(x=.540)
    wide = wide_duplicate(obj, dx=.045 if case == 'off_footprint' else .003,
                          dz=.020 if case == 'stacked' else 0.)
    if case == 'accepted':
        obj.accepted = False   # no verified part to explain the survey detection
    objects = [obj, wide] if case != 'no_part' else [wide]
    kept = [o for _, o in rv.collision_supply(objects, True)]
    assert wide in kept


def test_supply_boundary_is_shown_not_enforced(arm):
    """Real run: C4 centred at Y +241 mm reaches Y +281 mm, 31 mm past the +250 mm edge."""
    obj = target('C4', x=.700)
    obj.pose.position.y = .241
    area = pd.CELL_LAYOUTS['vertical_x340']['staging']
    assert rv.supply_overhang(obj, area) == pytest.approx(.031)
    arm.solve_ik = Mock(return_value=None)
    grasp, reason = arm.plan_grasp(obj, [obj])
    assert reason == 'no IK solution above or at the object'      # reached the real checks
    arm.solve_ik.assert_called()
    lines = []
    feed_panel.report_detections(arm, [obj], lambda _, text: lines.append(text))
    assert 'C4 · 공급 영역 경계 밖 31 mm · 표시만 · 파지 판정 계속' in lines
    inside = target('C4', x=.700)
    assert rv.supply_overhang(inside, area) == 0.
    lines.clear()
    feed_panel.report_detections(arm, [inside], lambda _, text: lines.append(text))
    assert not any('경계 밖' in line for line in lines)


def test_a_centre_beyond_the_supply_area_is_not_a_supply_part(arm):
    obj = target('C4', x=.700)
    obj.pose.position.y = .260               # e.g. standing on the neighbouring pallet
    assert arm.plan_grasp(obj, [obj]) == (None, rv.CENTRE_OUTSIDE_REASON)
    log = Mock()
    feed_panel.report_grasp_skip(arm, obj, rv.CENTRE_OUTSIDE_REASON, [obj], log)
    assert '중심이 공급 영역 밖' in log.call_args.args[1]


def test_real_planner_grasps_a_posed_lying_b2_and_its_top_is_checked(arm):
    import math
    from pbl_task import ba_tip
    from pbl_task.real_feed import RealFeed
    obj = DetectedObject(code='B2', shape='box_side_length', accepted=False,
                         reason='possible side-lying box, check oblique views', length=.0608, width=.0529, height=.0828)
    obj.pose.position.x, obj.pose.position.y, obj.pose.position.z = .606, -.157, pd.TABLE_Z+.0828
    obj.pose.orientation.z, obj.pose.orientation.w = math.sin(.05), math.cos(.05)
    assert arm.plan_grasp(obj, [obj]) == (None, 'side-lying box is an obstacle only')
    arm.status = Mock()
    RealFeed.relax(arm, [obj])
    arm.solve_ik = Mock(return_value=[0.]*6)
    arm.arm = Mock(return_value=[0.]*6)
    grasp, reason = arm.plan_grasp(obj, [obj])
    assert grasp is not None, reason
    assert arm.expected_gap(obj) == pytest.approx(ba_tip.contact_gap('B2', side_box_part(obj)))
    # Fingers grip the 42 mm sides below the measured 82.8 mm top (posed contact geometry),
    # about as deep below the top as for an upright part.
    top = obj.pose.position.z
    assert grasp.tcp_z == pytest.approx(ba_tip.grasp_z('B2', top, pd.TABLE_Z, side_box_part(obj)))
    assert .020 < top - grasp.tcp_z < .030
    yaw = 2*math.atan2(obj.pose.orientation.z, obj.pose.orientation.w)
    assert abs(math.remainder(grasp.yaw - yaw, math.pi)) < 1e-6


def side_box_part(obj):
    from pbl_perception import side_box
    return side_box.part_of(obj)
