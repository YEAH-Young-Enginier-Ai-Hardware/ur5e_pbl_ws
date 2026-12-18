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
from pbl_task import ba_tip, gripper, pick_demo as pd, vertical_packing
from pbl_task.packing import footprint_mask
from pbl_task.real_vertical import RealVertical, attachment

CONFIG = Path(__file__).resolve().parents[2] / 'ur5e_ag95_moveit_config'


@pytest.fixture(scope='module')
def description():
    return subprocess.check_output(['xacro', str(CONFIG/'urdf/ag95_cell.xacro')], text=True)


def vec(element, key):
    return np.fromstring(element.get(key, '0 0 0'), sep=' ')


@pytest.mark.parametrize('code,shape', [('B4', 'box_side_width'), ('B1', 'box_side_length')])
def test_unaccepted_side_box_is_never_a_grasp_and_keeps_its_clearance(code, shape):
    # A side box becomes a grasp only after the real feed accepts it at its
    # posed size (real_vertical.pose_lying_box); see test_real_feed.
    from pbl_perception.side_box import dimensions
    from pbl_task.real_vertical import supply_object

    axis = .37
    obj = hex_object(code, axis)
    obj.shape = shape
    obj.length, obj.width, height = dimensions(code, shape)
    obj.height = height - .004
    obj.pose.position.z = pd.TABLE_Z + obj.height
    n = RealVertical.__new__(RealVertical)
    for accepted in (False,):
        obj.accepted = accepted
        assert n.plan_grasp(obj, [obj])[0] is None
        assert pd.PickDemo.plan_grasp(n, obj, [obj])[0] is None
        bound = supply_object(0, obj).primitives[0].dimensions
        assert bound[0] >= height and bound[1] >= math.hypot(obj.width, obj.length)/2
        xy = (np.array(pd.outline(obj)) - [.63, .02]) @ Rotation.from_euler('z', axis).as_matrix()[:2, :2]
        np.testing.assert_allclose(np.ptp(xy, axis=0), [obj.length+.020, obj.width+.020])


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
        surface = np.where(u <= r, part.length/2-u/math.sqrt(3), 0.)
    else:
        surface = r
    gap = 2*np.max(surface+.003-np.maximum(0., .022-u)/math.sqrt(3))
    assert ba_tip.contact_gap(code) == pytest.approx(gap, abs=3e-6)
    assert gripper.gap_for_angle(ba_tip.CLOSED_ANGLE) + pd.GAP_TOLERANCE < gap < .095
    for dz in (0., .005):
        z = max(ba_tip.grasp_z(code, part.height, 0.), ba_tip.min_tcp_z(dz))
        assert z - ba_tip.TIP_SWEEP >= dz + .010 - 1e-9


def hex_object(code, yaw):
    from pbl_interfaces.msg import DetectedObject
    p = CATALOG[code]
    obj = DetectedObject(accepted=True, code=code, shape='hex', grasp_width=p.grip,
                         width=p.width, length=p.length, height=p.height, yaw_symmetry=math.pi/3)
    obj.pose.position.x, obj.pose.position.y, obj.pose.position.z = .63, .02, pd.TABLE_Z+p.height
    obj.pose.orientation.z, obj.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
    return obj


@pytest.mark.parametrize('code', ['H1', 'H2', 'H3'])
def test_hexagon_seats_against_all_four_stl_walls(code):
    def section(path):
        vertices = np.fromfile(path, dtype=[('n', '3f'), ('v', '(3,3)f'), ('attr', 'u2')],
                               offset=84)['v'].reshape(-1, 3)
        return np.unique(vertices[vertices[:, 2] == vertices[:, 2].min(), :2], axis=0)
    tip = section(CONFIG/'urdf/B_A_Gripper_Tip.stl')
    lips = tip[tip[:, 1] == 0]
    root = tip[tip[:, 0] == 0][0]
    face = section(CONFIG.parents[1]/'stl/objects'/f'{code}.stl')
    # Source mesh has two vertices on +/-Y. Put these on the closing axis.
    stroke = ba_tip.contact_gap(code)*1000
    for sign in (-1., 1.):
        corner = face[face[:, 1]*sign > 0]
        corner = corner[corner[:, 0].argsort()]
        for side in (-1., 1.):
            lip = lips[lips[:, 0]*side > 0]
            lip = lip[np.argmin(np.abs(lip[:, 0]))]
            u, depth = np.linspace(root, lip, 50).T
            wall = stroke/2 - 3. + depth
            surface = np.interp(u, corner[:, 0], sign*corner[:, 1])
            np.testing.assert_allclose(wall, surface, atol=.001)


@pytest.mark.parametrize('code', ['H1', 'H2', 'H3'])
def test_real_hex_only_plans_corner_axes_and_keeps_detection(code):
    n = RealVertical.__new__(RealVertical)
    n.cell_layout, n.full_open = 'vertical_x340', False
    n.arm = lambda: [0.]*6
    n.solve_ik = Mock(return_value=[0.]*6)
    n.fingers_free = Mock(return_value=True)
    yaw = math.radians(-29.8)
    obj = hex_object(code, yaw)
    original = deepcopy(obj)
    grasp, error = n.plan_grasp(obj, [obj])
    assert grasp and not error and obj == original
    axes = [call.args[2] for call in n.fingers_free.call_args_list]
    assert len(set(np.round(axes, 6))) == 6
    for angle in axes:
        assert math.cos(6*(angle-yaw)) == pytest.approx(-1.)
    assert math.degrees(grasp.yaw) == pytest.approx(.2)
    assert gripper.gap_for_angle(grasp.open_angle) - .006 >= obj.length + 2*pd.MIN_MARGIN
    assert n.expected_gap(obj) == pytest.approx(ba_tip.contact_gap(code))
    assert pd.PickDemo.grasp_geometry(n, obj) == pytest.approx((obj.width, yaw, math.pi/3))
    n.fingers_free.return_value = False
    assert n.plan_grasp(obj, [obj])[0] is None
    obj.length = .085
    assert '89 mm' in n.plan_grasp(obj, [obj])[1]


@pytest.mark.parametrize('axis', ['x', 'y'])
def test_hex_release_uses_actual_axes_and_restores_flat_first_records(axis):
    n = RealVertical.__new__(RealVertical)
    n.pallet = pd.Pallet(.19, .49, .30, .50, .025, fingers=ba_tip)
    obj = hex_object('H2', 0.)
    grasp = NS(obj=obj, open_angle=0., tcp_z=pd.TABLE_Z+.025)
    it = n.item(grasp, '?')
    assert (it.along_closing, it.along_other) == (obj.length, obj.width)
    assert vertical_packing.choose(n.pallet, it) is not None
    for old in (True, False):
        x_long = (axis == 'x') != old
        dx, dy = (obj.length, obj.width) if x_long else (obj.width, obj.length)
        spot = NS(x=0., y=0., closing=axis, box=(-dx/2, -dy/2, dx/2, dy/2))
        polygon = vertical_packing.outline(spot, 'hex')
        np.testing.assert_allclose(np.ptp(polygon, axis=0), [dx*1000, dy*1000], atol=.001)
        mask = footprint_mask('hex', axis, dx/2, dy/2, .001)
        # The long axis ends in a point, the short axis in a flat.
        if not x_long:
            mask = mask.T
        assert mask[:, 0].sum() < mask[0].sum() / 5


def test_close_hex_replans_from_latest_yaw_and_checks_measured_opening():
    from pbl_task.real_feed import RealFeed
    n = RealFeed.__new__(RealFeed)
    n.cell_layout, n.full_open, n.refine_match = 'vertical_x340', True, .020
    n.get_logger, n.move_to, n.set_gripper = Mock(), Mock(), Mock()
    n.arm = lambda: [0.]*6
    n.solve_ik = Mock(return_value=[0.]*6)
    scan, near = hex_object('H2', math.radians(28.)), hex_object('H2', math.radians(-29.83))
    n.observe_close = Mock(return_value=[near])
    initial, _ = n.plan_grasp(scan, [scan])
    final = n.refine_grasp(initial, [scan])
    assert final.obj is near and math.degrees(final.yaw) == pytest.approx(.17)
    assert '52.2 mm' in ba_tip.hex_grasp_summary(final)
    # After subtracting both lips, this would clear the flats but not the corners.
    n.check_gap = Mock(return_value=.076)
    with pytest.raises(pd.Failure, match='insufficient measured'):
        n.pick(final)
    n.move_to.assert_not_called()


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


@pytest.mark.parametrize('code', ['H1', 'H2', 'H3'])
def test_unaccepted_side_hex_is_an_obstacle_and_only_turns_in_offline_model(code):
    from pbl_task.real_vertical import supply_object

    path = Path(__file__).resolve().parents[1]/'tools/side_hex_review/review.py'
    spec = importlib.util.spec_from_file_location('side_hex_review', path)
    review = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(review)
    axis = .37
    part = CATALOG[code]
    obj = hex_object(code, axis)
    obj.shape, obj.accepted, obj.grasp_width = 'hex_side', False, 0.
    obj.length, obj.width, obj.height = part.height, part.length, part.width
    obj.pose.position.z = pd.TABLE_Z+part.width
    n = RealVertical.__new__(RealVertical)
    assert n.plan_grasp(obj, [obj])[0] is None
    bound = supply_object(0, obj).primitives[0].dimensions
    assert bound[0] >= part.width and bound[1] >= math.hypot(obj.width, obj.length)/2
    xy = (np.array(pd.outline(obj)) - [.63, .02]) @ Rotation.from_euler('z', axis).as_matrix()[:2, :2]
    np.testing.assert_allclose(np.ptp(xy, axis=0), [obj.length+.020, obj.width+.020])
    # Once the real feed accepts it (pose_lying_box) it is gripped along its
    # axis: test_real_feed.test_lying_hexagon_is_gripped_along_its_axis_on_the_flat_ends.

    angle, offset = review.contact(code)
    stroke = gripper.gap_for_angle(angle)
    assert stroke-2*ba_tip.LIP_INSET == pytest.approx(part.length)
    assert stroke > ba_tip.contact_gap(code)
    assert gripper.tip_for_angle(angle)-offset > 0.
    for sign in (1., -1.):
        poses = list(review.poses(code, .61, 0., axis, sign))
        start, = [t for stage, _, t in poses if stage == 'contact']
        direction = np.array([math.cos(axis), math.sin(axis), 0.])
        assert abs(start[:, 2] @ direction) == pytest.approx(1.)
        assert start[:, 2] @ start[:, 1] == pytest.approx(0.)
        assert start[2, 3]+offset*start[2, 0] == pytest.approx(review.TABLE+part.width/2)
        final = poses[-1][2]
        assert abs(final[2, 2]) == pytest.approx(1.)
        np.testing.assert_allclose(final[:, 3]+offset*final[:, 0], [.84, 0., .3], atol=1e-8)
