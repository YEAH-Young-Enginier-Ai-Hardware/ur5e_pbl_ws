"""Check wrist observation targets without a ROS graph or a robot."""
from io import BytesIO
from itertools import product
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

from pbl_task import pick_demo as pd
from pbl_task.real_pick import CABLE_RANGE

SRC = Path(__file__).resolve().parents[2]
ROOT = SRC / 'ur5e_ag95_moveit_config'


@pytest.mark.parametrize('real', [False, True])
def test_wrist_observation_targets(real, monkeypatch):
    monkeypatch.syspath_prepend(str(SRC / 'pbl_task/tools'))
    import layout_reach as reach

    config = ROOT / 'config'
    deck = 0.
    mount = 'd435_mount'
    offset, optical = np.zeros(3), np.eye(3)
    # Simulated RGB-D uses the mount origin, 640 x 360 and 42 degrees vertical FOV.
    size = np.array([640, 360])
    focal, principal = 180 / np.tan(np.deg2rad(21)), (size - 1) / 2
    if real:
        config /= 'real'
        deck = -.015
        xml = subprocess.check_output([
            'xacro', str(ROOT / 'urdf/ur5e_ag95_real.urdf.xacro'), 'ur_type:=ur5e',
            'name:=ur5e', 'robot_ip:=127.0.0.1',
            f'kinematics_params:={config / "ur5e_kinematics.yaml"}'])
        monkeypatch.setattr(reach, 'URDF', BytesIO(xml))
        wrist = yaml.safe_load((config / 'cameras.yaml').read_text())['cameras']['wrist']
        mount = wrist['parent']
        offset = wrist['optical_pose']['xyz']
        optical = Rotation.from_quat(wrist['optical_pose']['quat_xyzw']).as_matrix()
        # Intrinsics measured on the real 1920 x 1080 aligned depth stream.
        size = np.array([1920, 1080])
        focal, principal = [1365.705, 1365.373], [989.267, 545.047]

    monkeypatch.setattr(reach, 'CHAIN', reach.load_chain(mount))
    states = ET.parse(config / 'robot.srdf')
    x0, x1, y0, y1 = pd.CELL_LAYOUTS['vertical_x340']['staging']
    corners = np.array(list(product([x0, x1], [y0, y1], [deck, deck + .110])))
    target = np.array([(x0+x1)/2, (y0+y1)/2, deck + .055])
    poses = [('scan_30', 30), ('scan_45', 45)]
    if real:
        poses.extend([('wrist_left35', 35), ('wrist_right35', 35), ('vertical_compact', 0),
                      ('wrist_left35_425', 35), ('wrist_right35_425', 35),
                      ('scan_near', 0), ('scan_detail', 0)])
    for name, angle in poses:
        if name != 'vertical_compact':
            assert name not in pd.SCAN_POSES  # no automatic pick or refill from this view
        state, = states.findall(f'group_state[@group="ur_manipulator"][@name="{name}"]')
        q = np.array([float(state.find(f'joint[@name="{j}"]').get('value')) for j in pd.ARM_JOINTS])
        assert pd.PickDemo.vertical_branch(q)
        assert np.all(abs(q - pd.SCAN_POSES['vertical']) < np.radians(np.fromstring(CABLE_RANGE, sep=',')))
        r, p = reach.fk(q)
        p, r = p + r @ offset, r @ optical
        assert np.degrees(np.arccos(np.clip(-r[2, 2], -1., 1.))) == pytest.approx(angle, abs=.01)
        if angle:
            assert r[0, 2] > 0
        if angle == 0:
            centers = {'vertical_compact': [.655, 0., .585], 'scan_near': [.655, 0., .480],
                       'scan_detail': [.610, .024, .425]}
            np.testing.assert_allclose(p, centers[name], atol=.0005)
        elif angle == 35:
            sign = 1 if name.startswith('wrist_left') else -1
            assert sign*p[1] > .25 and sign*r[1, 2] < -.40
            expected = ([.490, .024+sign*.300, .425] if name.endswith('_425')
                        else [.4877, sign*.375, .5643])
            np.testing.assert_allclose(p, expected, atol=.0005)
        else:
            distance = {30: .600, 45: .500}[angle] if real else .650
            np.testing.assert_allclose(p + distance * r[:, 2], target, atol=.0005)
            if real:
                from pbl_perception.wrist_views import EXTRA, aligned
                preset = EXTRA[f'tilt{angle}']
                np.testing.assert_allclose(p, preset.xyz, atol=.0005)
                np.testing.assert_allclose(r[:, 0], [0., -1., 0.], atol=.0001)
                assert aligned(preset, r)
        roi = (np.array(list(product([.525, .785], [-.22, .22], [deck, deck+.110])))
               if name == 'scan_near' else corners)
        if name == 'scan_detail' or name.endswith('_425') or (real and angle == 45):
            roi = np.array(list(product([.500, .720], [-.170, .215], [deck, deck+.110])))
        points = (roi - p) @ r
        assert np.all(points[:, 2] > 0)
        uv = points[:, :2] / points[:, 2:] * focal + principal
        margin = [.08, .065] if angle == 35 else .08
        if angle == 0:
            margin = [.06, .04]
        if real and angle == 45:
            margin = [.075, .05]  # The front 45° view covers the common 425 mm ROI.
        assert np.all(np.minimum(uv, size - 1 - uv) > margin * size)
