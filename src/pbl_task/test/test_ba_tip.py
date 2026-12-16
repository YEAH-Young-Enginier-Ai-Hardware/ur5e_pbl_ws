"""Offline checks for the real V tips. No ROS graph, action or hardware."""
from copy import deepcopy
import importlib.util
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from rclpy.action import GoalResponse
from scipy.spatial.transform import Rotation

from pbl_perception.catalog import CATALOG
from pbl_task import ba_tip, gripper, pick_demo as pd
from pbl_task.real_vertical import RealVertical, attachment

CONFIG = Path(__file__).resolve().parents[2] / 'ur5e_ag95_moveit_config'


@pytest.fixture(scope='module')
def description():
    return subprocess.check_output(['xacro', str(CONFIG/'urdf/ag95_cell.xacro')], text=True)


def vec(element, key):
    return np.fromstring(element.get(key, '0 0 0'), sep=' ')


def test_tip_mount_and_collision_envelope(description):
    assert ba_tip.model_matches(description)
    assert not ba_tip.model_matches(description.replace('0.2151', '0.19'))
    assert not ba_tip.model_matches(description.replace('0.060', '0.021'))
    mesh = CONFIG/'urdf/B_A_Gripper_Tip.stl'
    faces = np.fromfile(mesh, dtype=[('n', '3f'), ('v', '(3,3)f'), ('attr', 'u2')], offset=84)['v']
    samples = faces.reshape(-1, 3).astype(float)
    np.testing.assert_allclose(np.ptp(samples, axis=0), [60., 23., 59.], atol=.001)
    for side in ('left', 'right'):
        pad = ET.fromstring(description).find(f"./link[@name='ag95_{side}_finger_pad']")
        origin = pad.find('visual/origin')
        scale = vec(pad.find('visual/geometry/mesh'), 'scale')
        rotate = Rotation.from_euler('xyz', vec(origin, 'rpy'))
        def mounted(points):
            return rotate.apply(points * scale) + vec(origin, 'xyz')
        holes = mounted(np.array([[5., 10., 34.5], [-5., 10., 34.5]]))
        np.testing.assert_allclose(holes, [[0., .005, -.0042], [0., -.005, -.0042]], atol=1e-8)
        vertices = mounted(samples)
        np.testing.assert_allclose(vertices.min(axis=0), [-.010, -.030, -.0087], atol=1e-7)
        np.testing.assert_allclose(vertices.max(axis=0), [.013, .030, .0503], atol=1e-7)
        # All three vertices in one convex box implies the entire triangle fits.
        inside = np.zeros(len(faces), dtype=bool)
        for box in pad.findall('collision'):
            delta = vertices - vec(box.find('origin'), 'xyz')
            half = vec(box.find('geometry/box'), 'size')/2
            inside |= (abs(delta.reshape(-1, 3, 3)) <= half + 1e-7).all(axis=(1, 2))
        assert inside.all(), faces[~inside][:4]


def test_full_stroke_and_both_inward_lips(description):
    root = ET.fromstring(description)
    for side, direction in [('left', 1.), ('right', -1.)]:
        # Transform the lowest point on the flat into the common hand frame.
        for angle in np.linspace(0., .82, 100):
            p = np.array([-.010, .025, .0503])
            for name in [f'{side}_finger_pad_mount', f'{side}_finger_joint',
                         f'{side}_outer_knuckle_joint', 'ag95_body_mount']:
                j = root.find(f"./joint[@name='ag95_{name}']")
                origin = j.find('origin')
                if j.get('type') == 'revolute':
                    assert float(j.find('limit').get('upper')) == ba_tip.CLOSED_ANGLE
                    p = Rotation.from_rotvec(angle*vec(j.find('axis'), 'xyz')).apply(p)
                p = Rotation.from_euler('xyz', vec(origin, 'rpy')).apply(p) + vec(origin, 'xyz')
            assert direction*p[0] > .003
            assert direction*p[0] == pytest.approx(gripper.gap_for_angle(angle)/2-.003, abs=.00012)
            assert p[2] - ba_tip.TCP_Z <= ba_tip.TIP_SWEEP
            assert p[2] - ba_tip.TCP_Z == pytest.approx(gripper.tip_for_angle(angle), abs=.00012)
    srdf = ET.parse(CONFIG/'config/real/robot.srdf')
    assert float(srdf.find("./group_state[@name='closed']/joint").get('value')) == ba_tip.CLOSED_ANGLE
    assert gripper.CLOSED_ANGLE == .93 and 'B_A_Gripper_Tip' not in (CONFIG/'config/robot.urdf').read_text()


@pytest.mark.parametrize('code', CATALOG)
def test_contact_gap_vs_sampled_cross_section(code):
    part = CATALOG[code]
    u = np.linspace(0, min(.030, part.length/2), 20001)
    r = part.width/2
    if part.shape == 'cylinder':
        surface = np.sqrt(np.maximum(0., r*r-u*u))
    elif part.shape == 'hex':
        surface = np.minimum(r, 2*r-math.sqrt(3)*u)
    else:
        surface = r
    gap = 2*np.max(surface+.003-np.maximum(0., .022-u)/math.sqrt(3))
    assert ba_tip.contact_gap(code) == pytest.approx(gap, abs=3e-6)
    assert gripper.gap_for_angle(ba_tip.CLOSED_ANGLE) + pd.GAP_TOLERANCE < gap < .095
    for dz in (0., .005):
        z = max(ba_tip.grasp_z(code, part.height, 0.), ba_tip.min_tcp_z(dz))
        assert z - ba_tip.TIP_SWEEP >= dz + .010 - 1e-9


def test_c4_collision_regression_and_attachment(monkeypatch):
    monkeypatch.setattr(pd, 'TABLE_Z', -.015)
    n = RealVertical.__new__(RealVertical)
    obj = NS(code='C4', grasp_width=.080)
    old = max(pd.PickDemo.grasp_tcp_z(n, 'C4', .030, .080),
              pd.TABLE_Z+.00395+pd.TIP_CLEARANCE+gripper.tip_for_angle(gripper.angle_for_gap(.080)))
    assert old - .0251 - gripper.tip_for_angle(0.) < pd.TABLE_Z - .010
    new = max(n.grasp_tcp_z('C4', .030, .080), ba_tip.min_tcp_z(pd.TABLE_Z+.00395))
    assert new == pytest.approx(.00995)
    assert n.expected_gap(obj) == pytest.approx(.072973, abs=1e-6)
    assert pd.PickDemo.expected_gap(obj) == .080
    body = attachment(NS(obj=obj, tcp_z=new))
    assert list(body.object.primitives[0].dimensions) == [.045, .040]
    assert body.object.primitive_poses[0].position.x == pytest.approx(.00245)
    assert ba_tip.reach(0., 0.) > .067
    board = pd.Pallet(.19, .49, .30, .50, .025, fingers=ba_tip)
    board.height[board.window(.325+.067, .350+.030, .003, .003)] = .10
    assert not deepcopy(board).fingers_clear(.325, .350, .040, .040, 'x', .025, 0., new-pd.TABLE_Z)


def test_stale_tf_or_moveit_stops_before_planning(description):
    n = RealVertical.__new__(RealVertical)
    n.tf, n.wait, n.create_client, n.destroy_client = Mock(), Mock(), Mock(), Mock()
    t = n.tf.lookup_transform.return_value.transform
    t.translation = NS(x=0., y=0., z=.190)
    with pytest.raises(pd.Failure, match='stale AG95 TF'):
        n.check_tip_model()
    n.create_client.assert_not_called()
    t.translation.z = .2151
    n.wait.return_value = NS(values=[NS(string_value='<robot/>')])
    with pytest.raises(pd.Failure, match='collision model'):
        n.check_tip_model()
    n.wait.return_value = NS(values=[NS(string_value=description)])
    n.check_tip_model()
    assert n.destroy_client.call_count == 2


def test_bridge_stroke_is_nominal_and_rejects_overclose():
    spec = importlib.util.spec_from_file_location('bridge', CONFIG/'scripts/ag95_bridge.py')
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    assert bridge.gap_for_dh_angle(0.) == pytest.approx(.095)
    for angle, allowed in [(0., True), (.82, True), (.93, False), (np.nan, False), (-.01, False)]:
        target = NS(trajectory=NS(joint_names=[gripper.JOINT], points=[NS(positions=[angle])]))
        response = bridge.Ag95Bridge.accept(Mock(), target)
        assert (response == GoalResponse.ACCEPT) == allowed


def test_insufficient_real_opening_blocks_before_arm_motion():
    n = RealVertical.__new__(RealVertical)
    n.get_logger, n.check_feedback, n.set_gripper, n.move_to = Mock(), Mock(), Mock(), Mock()
    n.settled_opening = Mock(return_value=.0933)
    obj = NS(code='C4', width=.083, grasp_width=.080, pose=NS(position=NS(x=.786, y=.092)))
    with pytest.raises(pd.Failure, match='measured B_A opening'):
        n.pick(NS(obj=obj, open_angle=0., tcp_z=pd.TABLE_Z+.025))
    n.move_to.assert_not_called()


def test_front90_states_match_calibrated_hand_and_part_centres():
    doc = subprocess.check_output([
        'xacro', str(CONFIG/'urdf/ur5e_ag95_real.urdf.xacro'), 'ur_type:=ur5e', 'name:=ur5e',
        f'kinematics_params:={CONFIG}/config/real/ur5e_kinematics.yaml', 'robot_ip:=127.0.0.1',
    ], text=True)
    assert ba_tip.model_matches(doc)
    joints = {j.find('child').get('link'): j for j in ET.fromstring(doc).findall('joint')}
    n = RealVertical.__new__(RealVertical)
    for code in ('C1', 'C3'):
        srdf = ET.parse(CONFIG/'config/real/robot.srdf')
        q = {j.get('name'): float(j.get('value'))
             for j in srdf.findall(f"./group_state[@name='front90_{code}']/joint")}
        part = CATALOG[code]
        tcp = n.grasp_tcp_z(code, pd.TABLE_Z+part.height, part.grip)
        centre = np.array([tcp-pd.TABLE_Z-part.height/2, 0., 0.])
        axis = np.array([1., 0., 0.])
        link = pd.TCP
        while link != pd.WORLD:
            joint = joints[link]
            origin = joint.find('origin')
            rotation = Rotation.from_euler('xyz', vec(origin, 'rpy'))
            if joint.get('type') != 'fixed':
                rotation *= Rotation.from_rotvec(q[joint.get('name')]*vec(joint.find('axis'), 'xyz'))
            centre = rotation.apply(centre)+vec(origin, 'xyz')
            axis = rotation.apply(axis)
            link = joint.find('parent').get('link')
        np.testing.assert_allclose(centre, [.84, 0., .30], atol=1e-6)
        np.testing.assert_allclose(axis, [1., 0., 0.], atol=1e-6)
