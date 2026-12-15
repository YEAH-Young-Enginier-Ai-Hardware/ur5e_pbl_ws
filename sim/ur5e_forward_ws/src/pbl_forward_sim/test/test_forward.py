"""Pure control and pose checks. No ROS graph or arm commands."""
import math
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest
from pbl_task import pick_demo as pd
from pbl_forward_sim import forward_pick as f


def arm_fixture(cls=f.ForwardPick):
    arm = cls.__new__(cls)
    arm.cell_layout = arm.scan_pose = f.CELL
    arm.vertical = arm.check_cables = arm.auto_views = arm.square_inspection = True
    arm.top_checked = True
    arm.label_camera = object()
    arm.wrist_speed = 3.
    arm.declare_parameter = lambda name, value: Obj(value=value)
    arm.configure_cables()
    return arm


def test_temporary_sim_bounds_and_continuous_winding():
    base, sim = arm_fixture(pd.PickDemo), arm_fixture()
    low = base.cable_centre - base.cable_bounds
    high = base.cable_centre + base.cable_bounds
    assert np.degrees(low[3]) == pytest.approx(-168.36, abs=.01)
    assert sim.cable_travel == base.cable_travel == 180.
    q = np.radians(f.SEED_DEG)
    assert base.in_cable_range(q) is None
    wrapped = q.copy()
    wrapped[3] += 2 * math.pi
    with sim.simulation_limit(3, f.J4_MIN_DEG):
        low[3] = np.radians(f.J4_MIN_DEG)
        np.testing.assert_allclose(sim.in_cable_range(wrapped), q)
        with sim.simulation_limit(5, f.J6_MIN_DEG):
            low[5] = np.radians(f.J6_MIN_DEG)
            np.testing.assert_allclose(sim.cable_centre - sim.cable_bounds, low)
            np.testing.assert_allclose(sim.cable_centre + sim.cable_bounds, high)
            for index in (3, 5):
                outside = q.copy()
                outside[index] = low[index] - .01
                assert sim.in_cable_range(outside) is None
        assert base.in_cable_range(q) is None
    np.testing.assert_array_equal(sim.cable_centre, base.cable_centre)
    np.testing.assert_array_equal(sim.cable_bounds, base.cable_bounds)


def test_pose_is_level_and_compensates_grasp_height():
    for code, item in pd.CATALOG.items():
        for up in (-.01, 0., .025):
            target = f.forward_pose(Obj(obj=Obj(code=code), tcp_z=pd.TABLE_Z+item.height/2+up))
            p = target.position
            r = pd.rotation_matrix(target.orientation)
            np.testing.assert_allclose(r[:, 0], [1., 0., 0.], atol=1e-10)
            np.testing.assert_allclose(r[:, 1], [0., 1., 0.], atol=1e-10)
            np.testing.assert_allclose([p.x, p.y, p.z] + up*r[:, 0], f.CENTRE, atol=1e-10)


@pytest.mark.parametrize('domain,local', [('92', '1'), ('93', '0'), ('0', '0'), ('', '1')])
def test_refuse_other_domains(monkeypatch, domain, local):
    monkeypatch.setenv('ROS_DOMAIN_ID', domain)
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', local)
    with pytest.raises(RuntimeError):
        f.require_simulation()


def test_refuse_absent_foreign_or_duplicate_publishers():
    arm = arm_fixture()
    sim = Obj(node_name='pbl_mujoco')
    for sources in ([], [Obj(node_name='driver')], [sim, sim]):
        arm.get_publishers_info_by_topic = lambda topic: sources
        with pytest.raises(RuntimeError):
            arm.run_action(None, None, 1., 'blocked')
    arm.get_publishers_info_by_topic = lambda topic: [sim]
    arm.check_bridge()


@pytest.mark.parametrize('code,previous,observations,expected', [
    ('B4', None, [None]*4, 'N'),
    ('B4', None, [None, 'H'], 'H'),
    ('B6', None, ['?', None, None, None], '?'),
    ('C2', None, ['H'], 'H'),
    ('C1', 'F', [None], 'F'),
    ('C1', 'F', ['H'], '?'),
    ('H2', None, [None, None, None, 'F'], 'F'),
])
def test_forward_views_and_label_policy(code, previous, observations, expected):
    arm = arm_fixture()
    grasp = Obj(obj=Obj(code=code, shape=pd.CATALOG[code].shape))
    arm.prelabel = lambda obj: previous
    arm.present = Mock()
    arm.status = Mock()
    arm.get_logger = Mock()
    q = np.radians(f.SEED_DEG)
    arm.arm = lambda: q.tolist()
    views = []

    def move(step):
        assert abs(step) <= math.pi/2 + 1e-10
        q[5] += step
        assert arm.in_cable_range(q) is not None

    def read(held):
        views.append(math.degrees(q[5]))
        return observations[len(views)-1]

    arm.checked_inspection_turn, arm.look_at_held = move, read
    result, _, same = arm.read_label(grasp, [])
    assert result == expected and same is grasp
    arm.present.assert_called_once_with(grasp)
    np.testing.assert_allclose(views, f.ROLLS_DEG[:len(observations)], atol=1e-8)
    assert abs(math.degrees(q[5])) <= 60.01


def test_no_fallback_after_execution_error():
    arm = arm_fixture()
    arm.speed = .6
    arm.arm = lambda: np.radians(f.SEED_DEG).tolist()
    arm.solve_ik = Mock(return_value=arm.arm())
    arm.plan_straight = Mock(return_value=Obj(joint_trajectory=object()))
    arm.check_arm_path = Mock()
    arm.execute_straight = Mock(side_effect=pd.Failure('execution error'))
    arm.move_to = Mock()
    with pytest.raises(pd.Failure, match='execution error'):
        arm.present(Obj(obj=Obj(code='B4'), tcp_z=.035))
    arm.check_arm_path.assert_called_once()
    arm.move_to.assert_not_called()


def test_no_classification_when_held_camera_times_out():
    camera = Mock()
    camera.snapshot.side_effect = TimeoutError('missing depth')
    with pytest.raises(pd.Failure):
        f.SimFrames(camera).snapshot(check_edges=True)
    camera.snapshot.assert_called_once_with(8., check_edges=True)


def test_entry_exit_and_travel_limits():
    arm = arm_fixture()
    upright, camera = np.radians(f.SEED_DEG), np.radians(f.SEED_DEG)
    upright[3] = math.radians(-102.)

    def path(*rows):
        return Obj(joint_names=pd.ARM_JOINTS, points=[Obj(positions=q) for q in rows])

    with pytest.raises(pd.Failure, match='range'):
        arm.check_arm_path(path(camera), 'outside inspection', upright)
    with arm.simulation_limit(3, f.J4_MIN_DEG):
        arm.check_arm_path(path(camera), 'inspection', upright)
        with pytest.raises(pd.Failure, match='travel'):
            arm.check_arm_path(path(camera, upright), 'excessive winding', upright)
    arm.check_arm_path(path(upright), 'leave inspection', camera)
    with pytest.raises(pd.Failure, match='range'):
        arm.check_arm_path(path(camera), 'after exit', upright)


def test_camera_failure_unwinds_before_recovery():
    arm = arm_fixture()
    normal = arm.cable_bounds.copy()
    arm.prelabel = lambda obj: None
    arm.present = Mock()
    arm.status, arm.get_logger = Mock(), Mock()
    arm.look_at_held = Mock(side_effect=[None, None, pd.Failure('camera timeout')])
    q = np.radians(f.SEED_DEG)
    arm.arm = lambda: q.tolist()

    def move(step):
        q[5] += step
        assert arm.in_cable_range(q) is not None

    arm.checked_inspection_turn = move
    with pytest.raises(pd.Failure, match='camera timeout'):
        arm.vertical_inspection(Obj(obj=Obj(code='B4')))
    assert abs(q[5]) < 1e-8
    np.testing.assert_array_equal(arm.cable_bounds, normal)
