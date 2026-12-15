"""No hardware, running ROS graph or simulator required."""
import json
import math
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
from unittest.mock import Mock

from launch import LaunchContext
import numpy as np
from pbl_cell.cell_layouts import LAYOUTS
from pbl_task import gripper, pick_demo as pd
import pytest

from pbl_forward_sim import capacity_layout as cl, placement, routes, supply
from pbl_forward_sim.capacity_pick import CapacityPick, ScanFrames
from pbl_forward_sim.forward_pick import require_simulation


def task_for_test():
    task = CapacityPick.__new__(CapacityPick)
    task.cell_layout, task.flow = cl.CELL, 'sort'
    task.observed, task.label_camera = {}, object()
    task.pallet_area = cl.choose_layout('auto').rect
    task.pallet = pd.Pallet(*task.pallet_area, top=pd.PALLET_TOP)
    task.areas = LAYOUTS[cl.CELL]['buffers']
    bounds = [fn(values) for fn, values in zip((min, max, min, max), zip(*task.areas.values()))]
    task.buffers = pd.Pallet(*bounds, top=0., max_layers=1, keep_grip=True, check_repick=True, fill='rows')
    return task


def grip(code):
    it = pd.CATALOG[code]
    angle = gripper.angle_for_gap(min(gripper.MAX_GAP, it.width+.016))
    z = max(pd.TIP_CLEARANCE, it.height-.003-gripper.PAD_LENGTH)
    z += gripper.tip_for_angle(gripper.angle_for_gap(it.width))
    return NS(obj=NS(code=code), open_angle=angle, tcp_z=z)


@pytest.mark.parametrize('domain, local', [('92', '1'), ('93', '1'), ('94', '1'), ('95', '0')])
def test_capacity_domain(monkeypatch, domain, local):
    monkeypatch.setenv('ROS_DOMAIN_ID', domain)
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', local)
    with pytest.raises(RuntimeError):
        cl.check_session()


@pytest.mark.parametrize('selected, actual, local, accepted', [
    ('96', '96', '1', True), ('95', '96', '1', False), ('96', '95', '1', False),
    ('96', '96', '0', False), ('92', '92', '1', False), ('94', '94', '1', False),
])
def test_separate_capacity_domain(monkeypatch, selected, actual, local, accepted):
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', local)
    monkeypatch.setenv('ROS_DOMAIN_ID', actual)
    monkeypatch.setenv('PBL_CAPACITY_DOMAIN', selected)
    if accepted:
        cl.check_session()
    else:
        with pytest.raises(RuntimeError):
            cl.check_session()


def test_old_modes_refuse_new_domain(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', '95')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    cl.check_session()
    with pytest.raises(RuntimeError):
        require_simulation()


@pytest.mark.parametrize('limit', ['0', '31', '-1', '1.5'])
def test_input_bounds(limit):
    with pytest.raises(ValueError):
        cl.check_limit(limit)


def test_layout_preserves_size_and_stationary_clearance():
    modes = cl.layouts()
    assert len(modes) == 31
    for option in modes:
        xa, xb, ya, yb = option.rect
        assert (xb-xa, yb-ya) == pytest.approx((.3, .2))
        assert cl.fits(option.rect)
        assert all(xa < x < xb and ya < y < yb for x, y in cl.centres(option.rect))
    original, proposed = cl.choose_layout('original'), cl.choose_layout('auto')
    assert original.rect == tuple(LAYOUTS[cl.CELL]['pallet'])
    assert proposed.reachable == proposed.probes and proposed.minimum_elbow > 20.
    assert original.reachable < proposed.reachable
    with pytest.raises(ValueError):
        cl.choose_layout('elsewhere')


def test_stream_keeps_original_prefix_and_avoids_duplicate_ids():
    initial = [('B1', 'B1', 'N', .7, .1, 0.)]
    later = [('B1_2', 'B1', 'F')]
    scene = NS(CATALOG=('B1',), feed_plan=lambda seed, mode: (initial, later))
    assert supply.supply(scene, 7, 1) == (initial, [])
    plan = supply.supply(scene, 7, 30)
    assert plan == supply.supply(scene, 7, 30)
    assert plan[0] == initial and plan[1][:1] == later
    assert len({row[0] for row in sum(plan, [])}) == 30
    supply.configure(scene, 7, 30, cl.ORIGINAL)
    first, queue = scene.feed_plan(7)
    queue.pop(0)
    assert scene.feed_plan(7) == plan and len(later) == 1
    with pytest.raises(ValueError):
        scene.feed_plan(8)


def test_x290_has_one_table_and_preserves_auto():
    assert cl.choose_layout('auto').rect == (.190, .490, .300, .500)
    assert cl.choose_layout('original').rect == (.350, .650, .300, .500)
    near = cl.choose_layout('x290')
    assert near.rect == (.140, .440, .300, .500)
    assert near.reachable == near.probes == 84
    assert near.minimum_elbow > 20 and near.worst_j4 <= 180
    assert all(np.degrees(cl.upright(x, y, .480)[2]) > 20 for x, y in cl.centres(near.rect))
    assert cl.fits(near.rect) and near not in cl.layouts()
    assert cl.evaluate(-.210, -.010) is None  # too close to the supply


def test_large_queue_has_floor_under_every_waiting_part():
    scene = NS(CATALOG=('C3',), FEED_PARK=(-1., -1.2, .15),
               feed_plan=lambda *_: ([], []))
    _, queue = supply.configure(scene, 13, 30, cl.X290)
    start, y, step = scene.FEED_PARK
    assert len(queue) == 30 and step > .10 and abs(y)+.05 < 2.
    assert all(abs(start+i*step)+.05 < 2. for i in range(len(queue)))


@pytest.mark.parametrize('mode,limit', [('auto', 30), ('original', 8), ('x290', 30)])
def test_isolated_launch(monkeypatch, mode, limit):
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    monkeypatch.setenv('ROS_DOMAIN_ID', '95')
    path = Path(__file__).parents[1]/'launch/maximize.launch.py'
    launch = runpy.run_path(str(path))
    context = LaunchContext()
    for action in launch['generate_launch_description']().entities[:-1]:
        action.execute(context)
    context.launch_configurations.update(limit=str(limit), pallet=mode)
    monkeypatch.setitem(launch['start'].__globals__, 'Node', lambda **kw: kw)
    task = launch['start'](context)[-1]
    params = task['parameters'][0]
    assert task['executable'] == 'capacity_pick'
    assert params['max_picks'] == params['total_objects'] == limit
    assert tuple(params['pallet']) == cl.choose_layout(mode).rect
    assert params['scan_pose'] == params['cell_layout'] == cl.CELL
    assert params['flow'] == 'sort' and params['read_labels'] and params['square_inspection']


def test_wait_for_mujoco_discovery_only(monkeypatch):
    task = task_for_test()
    ok = [NS(node_name='pbl_mujoco')]
    task.get_publishers_info_by_topic = Mock(side_effect=[[NS(node_name='_NODE_NAME_UNKNOWN_')], [], ok, ok])
    spin = Mock()
    monkeypatch.setattr('pbl_forward_sim.capacity_pick.rclpy.spin_once', spin)
    task.wait_for_bridge_names()
    spin.assert_called_once()
    for nodes in (ok+ok, [NS(node_name='other')], [NS(node_name=''), *ok]):
        task.get_publishers_info_by_topic = Mock(return_value=nodes)
        with pytest.raises(RuntimeError, match='unexpected publishers'):
            task.wait_for_bridge_names()
    spin.assert_called_once()


def test_wait_for_mujoco_discovery_has_deadline(monkeypatch):
    task = task_for_test()
    task.get_publishers_info_by_topic = Mock(return_value=[])
    monkeypatch.setattr('pbl_forward_sim.capacity_pick.time', NS(monotonic=Mock(side_effect=[0., 4.1])))
    with pytest.raises(RuntimeError, match='timed out'):
        task.wait_for_bridge_names()


def exit_task(mode='x290', x=.202, z=.4264):
    task = task_for_test()
    task.pallet_area = cl.choose_layout(mode).rect
    task.pallet = NS(placed=[object()], max_height=.450)
    task.tf = Mock()
    task.tf.lookup_transform.return_value.transform = NS(
        translation=NS(x=x, y=.452, z=z), rotation=pd.Pose().orientation)
    task.straight = Mock()
    task.get_logger = Mock()
    task.wait_attached = Mock(return_value=True)
    return task


def test_x290_return_uses_checked_empty_vertical_lift():
    task = exit_task()
    task.clear_stack_before_return()
    task.wait_attached.assert_called_once_with(False, timeout=2.)
    task.straight.assert_called_once()
    target, checked, _ = task.straight.call_args.args
    assert checked is True
    assert task.straight.call_args.kwargs['max_duration'] == 5.5
    assert (target.position.x, target.position.y, target.position.z) == pytest.approx((.202, .452, .480))
    assert target.orientation == task.tf.lookup_transform.return_value.transform.rotation
    task.straight.side_effect = pd.Failure('blocked')
    with pytest.raises(pd.Failure, match='blocked'):
        task.clear_stack_before_return()


def test_x290_never_lifts_with_an_attached_part():
    task = exit_task()
    task.wait_attached.return_value = False
    with pytest.raises(RuntimeError, match='attached'):
        task.clear_stack_before_return()
    task.straight.assert_not_called()


@pytest.mark.parametrize('mode,shape,delta', [('auto', 'cylinder', 0.), ('x290', 'box', 0.),
                                             ('x290', 'cylinder', .005)])
def test_x290_cylinder_tcp_is_adjusted_once_and_preserved_in_buffer(monkeypatch, mode, shape, delta):
    task = exit_task(mode)
    target = NS(pose=pd.Pose(), shape=shape, code='C1' if shape == 'cylinder' else 'B1')
    initial = pd.Grasp(target, 0., .28, .03, [0.]*6)
    monkeypatch.setattr(pd.PickDemo, 'plan_grasp', Mock(return_value=(initial, '')))
    task.solve_ik = Mock(return_value=[1.]*6)
    grasp, _ = task.plan_grasp(target, [target])
    assert initial.tcp_z == .03 and grasp.tcp_z == pytest.approx(.03+delta)
    if delta:
        above, at = task.solve_ik.call_args_list
        assert above.args[0].position.z == pytest.approx(.035+pd.APPROACH)
        assert above.args[1] is True and at.args[0].position.z == pytest.approx(.035)
        assert grasp.above_joints == [1.]*6
    else:
        task.solve_ik.assert_not_called()
    stored = task.stored_at(grasp, 'F', .34, .15, 0., 'test')
    assert stored.grasp.tcp_z == pytest.approx(.03+delta)
    assert target.pose.position.x == 0.
    assert stored.grasp.obj.pose.position.x == .34


def test_tall_cylinder_uses_lower_grip_to_limit_tilt(monkeypatch):
    task = exit_task()
    obj = NS(pose=pd.Pose(), shape='cylinder', code='C3')
    initial = pd.Grasp(obj, 0., .28, .081, [0.]*6)
    monkeypatch.setattr(pd.PickDemo, 'plan_grasp', Mock(return_value=(initial, '')))
    task.solve_ik = Mock(return_value=[1.]*6)
    grasp, _ = task.plan_grasp(obj, [obj])
    assert grasp.tcp_z == pytest.approx(.083)
    assert task.stored_at(grasp, 'F', .34, .15, 0., 'test').grasp.tcp_z == pytest.approx(.083)


@pytest.mark.parametrize('ik', [[None], [[.1]*6, None]])
def test_x290_never_executes_an_unverified_offset(monkeypatch, ik):
    task = exit_task()
    obj = NS(pose=pd.Pose(), shape='cylinder', code='C1')
    initial = pd.Grasp(obj, 0., .28, .03, [0.]*6)
    monkeypatch.setattr(pd.PickDemo, 'plan_grasp', Mock(return_value=(initial, '')))
    task.solve_ik = Mock(side_effect=ik)
    grasp, reason = task.plan_grasp(obj, [obj])
    assert grasp is None and 'no IK' in reason and task._grasp_limit is None


def test_jaw_motion_intervals_include_only_changing_commands():
    from pbl_forward_sim.capacity_bridge import Contacts
    model = NS(ngeom=0, geom_bodyid=[])
    monitor = Contacts(model, set(), record_pairs=True, drive=0)
    for angle in (.3, .3, .6, .7, .93, .93, .93, .8, .4, .4):
        monitor.sample(NS(ncon=0, ctrl=[angle]))
    assert monitor.jaw_moves == [[3, 5, .3, .93], [8, 9, .93, .4]]


@pytest.mark.parametrize('stamps', [(0, 0), (10, 0), (-1, 30)])
def test_invalid_cartesian_timing_is_refused_before_execution(monkeypatch, stamps):
    task = exit_task()
    trajectory = NS(points=[NS(time_from_start=NS(sec=0, nanosec=t)) for t in stamps])
    path = NS(joint_trajectory=trajectory)
    monkeypatch.setattr(pd.PickDemo, 'plan_straight', Mock(return_value=path))
    with pytest.raises(pd.Failure, match='timestamps'):
        task.plan_straight(None, True, 'forward inspection')
    trajectory.points[0].time_from_start.nanosec = 0
    trajectory.points[1].time_from_start.nanosec = 100000000
    assert task.plan_straight(None, True, 'forward inspection') is path


def test_pair_intervals_merge_only_adjacent_samples(tmp_path):
    from pbl_forward_sim.capacity_bridge import Contacts
    labels = ['world', 'ag95_right_finger_pad', 'B1', 'C1']
    model = NS(ngeom=4, geom_bodyid=list(range(4)), geom=lambda i: NS(name='deck'),
               body=lambda i: NS(name=labels[i]))
    monitor = Contacts(model, {'B1', 'C1'}, record_pairs=True)
    both = np.array([[0, 2], [2, 1], [1, 2], [2, 3], [0, 1]])
    distances = np.array([-.0002, -.0005, -.0001, -.0003, -.0004])
    tick = NS(ncon=5, contact=NS(geom=both, dist=distances))
    for state in (tick, tick, NS(ncon=0), tick):
        monitor.sample(state)
    assert monitor.pairs[('ag95_right_finger_pad', 'B1')] == [[1, 2, .5, 4], [4, 4, .5, 2]]
    assert ('deck', 'B1') not in monitor.pairs
    assert ('deck', 'ag95_right_finger_pad') in monitor.pairs
    assert ('B1', 'C1') in monitor.pairs
    monitor.save_pairs(tmp_path/'arm.npy')
    saved = json.loads((tmp_path/'arm.contacts.json').read_text())
    assert saved['samples'] == 4 and len(saved['contacts']) == 6


@pytest.mark.parametrize('kw', [dict(mode='auto'), dict(mode='original'), dict(z=.48), dict(x=.6)])
def test_exit_lift_only_when_low_and_over_near_pallet(kw):
    task = exit_task(**kw)
    task.clear_stack_before_return()
    task.straight.assert_not_called()
    task.wait_attached.assert_not_called()


@pytest.mark.parametrize('label', ['?', 'F'])
def test_support_and_heavy_rules(label):
    task = task_for_test()
    it = task.item(grip('B4'), label)
    spot = task.spot(grip('B4'), 'pallet', label)
    task.pallet.add(it.name, label, spot, it.height, it.shape)
    assert not task.candidates(grip('B6'), 'N', upper=True)
    assert all(c.spot.layer == 1 for c in task.candidates(grip('B6'), 'H'))
    assert not task.pallet.check()


def test_measured_stack_and_skip():
    task = task_for_test()
    it = task.item(grip('C4'), 'H')
    first = task.spot(grip('C4'), 'pallet', 'H')
    task.pallet.add(it.name, it.label, first, it.height, it.shape)
    task.observed = {it.name: (first.x+.005, first.y)}
    top = task.spot(grip('C4'), 'pallet', 'N')
    assert top.layer == 2 and top.on == [it.name] and top.support >= .85
    assert top.x == pytest.approx(first.x+.005)
    rotated = task.spot(grip('C4'), 'pallet', 'N', skip=[(top.x, top.y, top.closing)])
    assert rotated.closing != top.closing or abs(rotated.x-top.x) > .15
    other = task.spot(grip('C4'), 'pallet', 'N', skip=[(top.x, top.y, c) for c in ('x', 'y')])
    assert other.layer == 1 and abs(other.x-top.x) > .15


def test_x290_preserves_gap_to_displaced_deck_cylinder():
    task = task_for_test()
    task.pallet_area = cl.X290
    task.pallet = pd.Pallet(*cl.X290, top=pd.PALLET_TOP)
    first = task.item(grip('C3'), 'H')
    stand = placement.near(task.pallet, first, .251, .341)
    task.pallet.add(first.name, 'H', stand, first.height, first.shape)
    small = task.item(grip('C1'), 'H')
    old = placement.near(task.pallet, small, .175, .335)
    measured = {first.name: (.237, .342, 0.)}
    assert placement.deck_cylinder_gap(task.pallet, small, old, measured) < .002
    task.observed = measured
    new = next(c.spot for c in task.candidates(grip('C1'), 'H') if c.station == 0)
    assert new.x == pytest.approx(.170)
    assert placement.deck_cylinder_gap(task.pallet, small, new, measured) >= task.pallet.GAP
    assert new.box[0] >= task.pallet.x_min+task.pallet.MARGIN
    assert placement.separate_cylinders(task.pallet, small, old, {first.name:(.228, .340)}) is None
    assert placement.separate_cylinders(task.pallet, small, old, {first.name:(.251, .341)}) is old


def test_x290_excludes_hexagon_beside_displaced_cylinder():
    task = task_for_test()
    task.pallet_area = cl.X290
    board = task.pallet = pd.Pallet(*cl.X290, top=pd.PALLET_TOP)
    first = task.item(grip('C3'), 'N')
    board.add(first.name, 'N', placement.near(board, first, .251, .341), first.height, first.shape)
    upper = task.item(grip('H1'), 'N')
    proposed = placement.near(board, upper, .175, .336)
    task.observed = {first.name: (.242, .341, 0.)}
    assert 0 < placement.descent_gap(board, upper, proposed, task.observed) < .002
    choices = task.candidates(grip('H1'), 'N')
    assert choices and all(c.station != 0 for c in choices)
    assert all(placement.descent_gap(board, upper, c.spot, task.observed) >= board.GAP for c in choices)
    task.observed[first.name] = (.251, .341, 0.)
    assert any(c.station == 0 for c in task.candidates(grip('H1'), 'N'))


def test_x290_adjusts_upper_site_without_changing_support():
    from pbl_task.packing import Placement
    task = task_for_test()
    task.pallet_area = cl.X290
    board = task.pallet = pd.Pallet(*cl.X290, top=pd.PALLET_TOP)
    for name, x, y, z, level, label, observed in (
            ('B6', .330, .340, .025, 1, 'N', (.3318, .3399, 0.)),
            ('B1', .255, .3375, .19, 3, 'F', (.2604, .3375, 0.)),
            ('C1', .405, .335, .095, 2, 'N', (.4044, .335, 0.))):
        item = task.item(grip(name), label)
        dx, dy = item.along_other/2, item.along_closing/2
        site = Placement(x, y, 'y', z, level, 1., (x-dx, y-dy, x+dx, y+dy))
        board.add(name, label, site, item.height, item.shape)
        task.observed[name] = observed
    box = task.item(grip('B1'), 'F')
    original = placement.near(board, box, .330, .3375)
    assert original.on == ['B6']
    assert placement.descent_gap(board, box, original, task.observed) == 0.
    refined = next(c.spot for c in task.candidates(grip('B1'), 'F') if c.station == 2)
    assert refined.on == original.on and refined.layer == original.layer == 2
    assert refined.x == pytest.approx(.3375)
    assert placement.supported(board, box, refined, task.observed)
    assert placement.descent_gap(board, box, refined, task.observed) >= board.GAP
    assert [(a.name, a.placement.x) for a in board.placed] == [('B6', .33), ('B1', .255), ('C1', .405)]


def test_polygon_gap_includes_crossings_and_rotated_edges():
    from pbl_forward_sim.support import footprint_gap
    rect = np.float32([[-5, -1], [5, -1], [5, 1], [-5, 1]])
    assert footprint_gap(rect, rect[:, ::-1].copy()) == 0.
    assert footprint_gap(rect, rect+np.float32([0., 8.])) == pytest.approx(6.)
    assert footprint_gap(rect, rect+np.float32([13., 6.])) == pytest.approx(5.)


def test_assess_rejects_slow_path_and_cumulative_travel():
    start, end = np.zeros(6), np.radians([10, 20, 30, 30, 10, 20])
    travel = np.degrees(end)
    assert routes.assess(start, end, travel, 6.2) == pytest.approx(0.)
    for motion, sec in [(travel, 8.01), (travel*2., 7.), (np.full(6, 110.), 4.),
                        (np.full(6, 153.), 3.), (np.zeros(6), np.nan)]:
        with pytest.raises(pd.Failure):
            routes.assess(start, end, motion, sec)
    spot = NS(x=.30, y=.46, closing='x')
    assert routes.windings(spot, 0.)[0] == math.pi


def test_route_rejected_before_execution_and_second_position_selected():
    task = task_for_test()
    task.tf = Mock()
    task.arm = Mock(return_value=[0.]*6)
    task.check_cables = True
    task.execute_straight = Mock()
    task.get_logger = Mock()
    candidates = task.candidates(grip('H1'), 'H')[:2]
    second = NS(candidate=candidates[1], score=5., record={'score': 5.})
    task.plan_option = Mock(side_effect=[pd.Failure('blocked descent'), second])
    assert task.select_route(grip('H1'), 'pallet', candidates) is second
    task.execute_straight.assert_not_called()
    event = json.loads(task.get_logger().info.call_args.args[0].split(' ', 1)[1])
    assert event['selected'] == 1 and 'reject' in event['trials'][0]
    assert task._planning_until is None


def test_timeout_and_unusable_options_do_not_execute():
    task = task_for_test()
    task.tf = Mock()
    task.arm = Mock(return_value=[0.]*6)
    task.check_cables = True
    task.execute_straight = Mock()
    task.get_logger = Mock()
    task.plan_option = Mock()
    with pytest.raises(routes.NoRoute):
        task.select_route(grip('C3'), 'pallet', task.candidates(grip('C3'), 'H'), deadline=-1.)
    task.plan_option.assert_not_called()
    task.execute_straight.assert_not_called()
    assert task._planning_until is None
    task._planning_until = -1.
    call = Mock()
    with pytest.raises(pd.Failure):
        task.wait(call, 4., 'preview')
    call.cancel.assert_called_once()


def test_scan_frames_never_reuse_moving_or_unmatched_images():
    cam = Mock()
    frames = ScanFrames(cam)
    frames.after_ns = 102
    cam.key.return_value = 101
    cam.depths = {101: 'old', 104: 'new'}
    with pytest.raises(TimeoutError):
        frames.snapshot(timeout=0)
    cam.key.return_value = 103
    with pytest.raises(TimeoutError):
        frames.snapshot(timeout=0)
    cam.key.return_value = 104
    frames.snapshot(timeout=0)
    cam.locate.assert_called_once_with(cam.boxes, 'new')
    frames.snapshot(check_edges=True)
    cam.snapshot.assert_called_once_with(8., check_edges=True)


def test_no_early_high_stack_next_to_an_open_column():
    task = task_for_test()
    site = cl.centres(task.pallet_area)[1]
    spot = NS(x=site[0], y=site[1], base=.185)
    option = placement.Candidate(spot, 1., 1)
    assert placement.blocks_open_column(task.pallet, task.pallet_area, option, .110)
    spot.base = .135
    assert not placement.blocks_open_column(task.pallet, task.pallet_area, option, .05)
    spot.base = .185
    for k in (0, 2):
        x, y = cl.centres(task.pallet_area)[k]
        task.pallet.placed.append(NS(label='H', height=.11, placement=NS(x=x, y=y, base=.025)))
    assert not placement.blocks_open_column(task.pallet, task.pallet_area, option, .11)


def test_far_preference_only_breaks_close_ties():
    def route(x, travel, score):
        return NS(candidate=placement.Candidate(NS(x=x, y=.4), .4, 1), score=score,
                  record=dict(carry=6., travel=travel, wrist=30.))
    near = route(.31, 320., 9.)
    far = route(.47, 323., 9.1)
    expensive = route(.53, 371., 9.2)
    assert routes.prefer_far([far, near, expensive]) is far
    assert routes.prefer_far([near, expensive]) is near


def test_between_grid_centres_can_keep_a_round_support_available():
    task = task_for_test()
    box = task.item(grip('B1'), 'H')
    start = task.spot(grip('B1'), 'pallet', 'H')
    task.pallet.add(box.name, box.label, start, box.height, box.shape)
    # The measured supporting part has settled slightly off the 5 mm grid.
    observed = (start.x+.0043, start.y+.0007, math.pi-.0017)
    task.observed[box.name] = observed
    upper = task.item(grip('B2'), 'N')
    coarse = placement.near(task.pallet, upper, *observed[:2])
    assert coarse.on == [box.name]
    assert not placement.supported(task.pallet, upper, coarse, task.observed)
    options = task.candidates(grip('B2'), 'N', upper=True)
    top = options[0].spot
    assert top.on == [box.name] and top.layer == 2
    assert abs(top.y-observed[1]) < .0015
    assert placement.supported(task.pallet, upper, top, task.observed)
    assert task.pallet.CELL == .005 and len(task.pallet.placed) == 1
    assert not task.candidates(grip('B2'), 'N', upper=True, skip=[(top.x, top.y, top.closing)])
    assert not task.candidates(grip('B2'), 'H', upper=True)


def test_grid_rounding_does_not_allow_large_cylinder_on_narrow_box():
    from pbl_forward_sim.support import supported
    task = task_for_test()
    base = task.item(grip('B3'), 'N')
    placed = task.spot(grip('B3'), 'pallet', 'N')
    task.pallet.add(base.name, base.label, placed, base.height, base.shape)
    large = task.item(grip('C4'), 'N')
    rough = placement.find(task.pallet, large, upper=True)
    assert rough.layer == 2 and rough.support >= .80
    assert not supported(task.pallet, large, rough, {})
    assert all(c.spot.layer == 1 for c in task.candidates(grip('C4'), 'N'))


def test_camera_sweep_covers_final_contact_zone_and_changes_with_yaw():
    from pbl_forward_sim.support import mount_blocker
    task = task_for_test()
    # B3 beside the B2 column in the first trial. The final descent into
    # contact would leave the housing below the neighbouring B3 top.
    x, y = .501, .454
    neighbour = NS(x=x, y=y, base=.205, closing='y', box=(x-.036, y-.029, x+.036, y+.029))
    task.pallet.placed = [NS(placement=neighbour, name='B3', height=.055, shape='box')]
    target = NS(x=.405, y=.466)
    assert not mount_blocker(task.pallet, {}, target, math.pi/2, .110)
    assert 'd435' in mount_blocker(task.pallet, {}, target, math.pi/2, .090)
    assert not mount_blocker(task.pallet, {}, target, -math.pi/2, .090)


def test_height_only_counts_towers_in_the_transfer_corridor():
    here = NS(translation=NS(x=.84, y=0., z=.30))
    target = NS(x=.50, y=.455)
    low = NS(placement=NS(x=.52, y=.44, base=.11), height=.1)
    high = NS(placement=NS(x=.30, y=.34, base=.29), height=.1)
    assert routes.clearance(NS(placed=[low, high]), here, target, .11) == pytest.approx(.21)


def test_blending_is_limited_to_front_camera_departure():
    goal = pd.tool_pose(.30, .46, .36, math.pi/2)
    here = NS(translation=NS(x=.84, y=0., z=.3), rotation=pd.Pose().orientation)
    here.rotation.w = 1.
    via = routes.lift_waypoint(here, goal)
    assert .70 < via.position.x < .84 and 0. < via.position.y < .15
    assert via.position.z == goal.position.z
    assert sum(getattr(via.orientation, a)**2 for a in 'xyzw') == pytest.approx(1.)
    here.translation = NS(x=.38, y=.062, z=.17)
    via = routes.lift_waypoint(here, goal)
    assert (via.position.x, via.position.y) == (.38, .062)
    assert via.orientation == here.rotation


@pytest.mark.parametrize('z,dx,rot', [(.328, .35, .40), (.440, .50, .50), (.477, .50, .50)])
def test_x290_lift_stays_outside_pallet_and_buffer(z, dx, rot):
    here = NS(translation=NS(x=.84, y=0., z=.30), rotation=pd.Pose().orientation)
    here.rotation.w = 1.
    for x, y in cl.centres(cl.X290):
        goal = pd.tool_pose(x, y, z, math.pi/2)
        via = routes.lift_waypoint(here, goal, near_pallet=True)
        assert via.position.x == pytest.approx(.84 + dx*(x-.84))
        assert via.position.y == pytest.approx(.55*y)
        assert via.position.z == pytest.approx(z)
        assert via.position.x > cl.X290[1]+.040 and via.position.y < cl.X290[2]-.040
        q = np.array([getattr(goal.orientation, a) for a in 'xyzw'])
        wanted = (1.-rot)*np.array([0., 0., 0., 1.])+rot*(q if q[3] >= 0. else -q)
        assert [getattr(via.orientation, a) for a in 'xyzw'] == pytest.approx(
            wanted/np.linalg.norm(wanted))
    here.translation = NS(x=.38, y=.062, z=.17)
    via = routes.lift_waypoint(here, goal, near_pallet=True)
    assert (via.position.x, via.position.y, via.position.z) == (.38, .062, z)
    assert via.orientation == here.rotation


def test_tall_transfer_finishes_lift_before_crossing_the_pallet():
    rect = cl.choose_layout('auto').rect
    for x, y in cl.centres(rect):
        goal = pd.tool_pose(x, y, .465, math.pi/2)
        here = NS(translation=NS(x=.845, y=0., z=.3), rotation=pd.Pose().orientation)
        here.rotation.w = 1.
        via = routes.lift_waypoint(here, goal)
        assert via.position.x > rect[1] + .040
        assert via.position.y < rect[2] - .090
        assert via.position.z == pytest.approx(.465)
        assert sum(getattr(via.orientation, a)**2 for a in 'xyzw') == pytest.approx(1.)
        assert cl.approach_z(x, y, .410) == pytest.approx(.465)


def low_release(layout='auto'):
    """A middle column with a camera footprint crossing its right neighbour."""
    item = NS(obj=NS(code='B2'), name='box@F', label='F',
              grasp=NS(tcp_z=.020, yaw=math.pi/2))
    stations = cl.centres(cl.choose_layout(layout).rect)
    cx, cy = stations[5]
    spot = NS(x=cx+.010, y=cy, closing='y', base=.150, layer=4)
    candidate = placement.Candidate(spot, 0., 5)
    neighbours = []
    for idx, (x, y) in enumerate(stations):
        where = NS(x=x, y=y, closing='y', base=.025, layer=1,
                   box=(x-.035, y-.025, x+.035, y+.025))
        neighbours.append(NS(name=f'base_{idx}', placement=where, shape='box', height=.07))
    neighbours[6].height = .235
    return item, candidate, NS(placed=neighbours)


@pytest.mark.parametrize('layout', ['auto', 'original'])
def test_protect_buffer_exit_before_side_towers_grow(layout):
    from pbl_forward_sim.buffer_plan import access, threatened
    item, option, board = low_release(layout)
    # Both windings fit now, one will close with the next ordinary layer.
    assert access(board, {}, item.grasp, option) == {math.pi/2: True, -math.pi/2: False}
    assert threatened(board, {}, item, [option])
    item.grasp.yaw = -math.pi/2
    assert not threatened(board, {}, item, [option])
    item.grasp.yaw = math.pi/2
    assert not threatened(NS(placed=board.placed[1:]), {}, item, [option])
    board.placed[6].height = .34
    assert list(access(board, {}, item.grasp, option)) == [-math.pi/2]
    board.placed[4].height = .34
    assert not access(board, {}, item.grasp, option)


def test_no_second_pick_when_the_buffer_exit_is_blocked():
    item, option, board = low_release()
    task = task_for_test()
    task.pallet = board
    task.tried_buffers = set()
    task.candidates = Mock(return_value=[option])
    task.get_logger = Mock()
    task.aim, task.status, task.pick, task.place, task.recover = [Mock() for _ in range(5)]
    task.stored = {'F': [item, NS(name='other')]}
    board.placed[6].height = board.placed[4].height = .34
    assert task.unload('F', item, 'low') is None
    task.pick.assert_not_called()
    board.placed[6].height = .22
    task.place.side_effect = routes.NoRoute('no short checked route')
    assert task.unload('F', item, 'low') is None
    assert task.unload('F', item, 'low') is None
    task.pick.assert_called_once()
    task.recover.assert_called_once()
    assert task.stored['F'][0] is item


def test_buffer_load_happens_before_fresh_scan_and_is_counted_once():
    item, option, board = low_release()
    task = task_for_test()
    task.pallet = board
    task.stored = {'F': [item], 'N': []}
    task.tried_buffers = set()
    task.loaded_early = []
    task.candidates = Mock(return_value=[option])
    task.get_logger, task.move_to = Mock(), Mock()
    task.scan_joints = [0.]*6
    task.unload = Mock(return_value='B2:F')
    task.load_before_blocked()
    task.unload.assert_called_once_with('F', item, 'low')
    task.stored['F'].clear()
    assert task.load() == ['B2:F']


def test_capture_pairs_after_physics_tick():
    from pbl_forward_sim.capacity_bridge import CapturedSteps
    monitor = Mock()
    state = NS(time=0.)
    stamps = []
    monitor.sample.side_effect = lambda data: stamps.append(data.time)
    trace = CapturedSteps(monitor, state)
    for tick in range(1, 11):
        state.time = .01*tick
        trace.append((state.time, 1., 2., 3., 4., 5., 6.))
    assert [sample[0] for sample in trace] == stamps
    assert np.asarray(trace).shape == (10, 7)
    assert trace.scene is None


def test_scene_trace_preserves_poses_independently_of_arm_trace(tmp_path):
    from pbl_forward_sim.capacity_bridge import CapturedSteps
    state = NS(qpos=np.arange(22, dtype=float))
    trace = CapturedSteps(Mock(), state, record_scene=True)
    for i in range(3):
        state.qpos[0] = .01*i
        trace.append((1., *state.qpos[:6]))
    trace.save_scene(tmp_path/'arm.npy')
    data = np.load(tmp_path/'arm.scene.npy', allow_pickle=False)
    assert data.shape == (3, 22) and data.dtype == np.float32
    np.testing.assert_allclose(data[:, :6], np.asarray(trace)[:, 1:])
    with pytest.raises(FileExistsError):
        trace.save_scene(tmp_path/'arm.npy')


def test_high_approach_preserves_vertical_entry_and_clearance():
    # The unrestricted pre-place target of the seventh layer was over
    # 13 mm outside geometric reach even with a completely straight elbow.
    x, y = .503, .453
    assert not np.isfinite(cl.upright(x, y, .478)[2])
    z = cl.approach_z(x, y, .378)
    assert .378+.055 <= z <= max(cl.HEIGHTS)
    assert cl.upright(x, y, z)[2] >= math.radians(20)
    assert cl.approach_z(x, y, .378, minimum=.478) is None
    assert cl.approach_z(.473, .453, .383) == pytest.approx(.44)
    assert cl.approach_z(.473, .453, .428) is None
    assert cl.approach_z(.36, .34, .145) == pytest.approx(.245)


def test_load_scarce_support_first_even_if_that_part_was_buffered_last():
    task = task_for_test()
    small, big = [NS(name=k, grasp=grip(k), obj=NS(code=k), label='F') for k in ('C1', 'C2')]
    task.stored = {'F': [big, small], 'N': []}
    task.tried_buffers = set()
    task.loaded_early = []

    def option(name):
        return NS(station=1, spot=NS(on=[name], x=.35, y=.34, closing='y', base=.18))
    task.candidates = lambda g, _: [option('H2')] if g.obj.code == 'C1' else [option('H2'), option('B6')]
    task.unload = Mock(side_effect=lambda buf, item, pref: item.name)
    assert task.load() == ['C1', 'C2']
