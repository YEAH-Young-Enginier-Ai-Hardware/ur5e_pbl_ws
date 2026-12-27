"""The parts of the virtual drivers that need no simulation."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from sensor_msgs.msg import Image

SCRIPTS = Path(__file__).resolve().parents[2]/'ur5e_ag95_moveit_config/scripts'


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('encoding', ['rgb8', 'bgr8'])
def test_fast_colour_conversion_equals_the_real_node(encoding):
    module = load('virtual_estimator')
    pixels = np.random.default_rng(0).integers(0, 256, (9, 7, 3), np.uint8)
    padded = np.zeros((9, 24), np.uint8)
    padded[:, :21] = pixels.reshape(9, 21)
    image = Image(height=9, width=7, step=24, encoding=encoding)
    image.data.frombytes(padded.tobytes())
    expected = module.REAL_COLOUR(image)
    assert np.array_equal(module.colour_bgr(image), expected)
    assert np.array_equal(expected, pixels[..., ::-1] if encoding == 'rgb8' else pixels)


def test_drivers_refuse_the_real_ros_domain(monkeypatch):
    pytest.importorskip('mujoco', reason='MuJoCo is only in the simulation venv')
    module = load('virtual_hardware')
    monkeypatch.setattr(sys, 'argv', ['virtual_hardware'])
    for domain, local, cell, allowed in (('77', '1', '77', True), ('0', '1', '0', False), ('77', '0', '77', False),
                                         ('5', '1', '77', False), ('', '1', '', False)):
        monkeypatch.setenv('ROS_DOMAIN_ID', domain)
        monkeypatch.setenv('ROS_LOCALHOST_ONLY', local)
        monkeypatch.setenv('PBL_VIRTUAL_CELL', cell)
        assert module.isolated() is allowed


@pytest.mark.parametrize('virtual, rate, moving, accepted', [
    (False, 10., False, True), (False, 3., False, False),       # the real rule: five frames in 0.6 s
    (True, 3., False, True), (True, 1.5, False, True), (True, 3., True, False)])
def test_only_the_virtual_node_waits_for_a_slow_still_burst(monkeypatch, virtual, rate, moving, accepted):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    from geometry_msgs.msg import TransformStamped
    from pbl_perception import object_node
    from rclpy.clock import ClockType
    from rclpy.time import Time
    from std_msgs.msg import Header
    assert object_node.BURST_PERIOD == .12
    if virtual:
        monkeypatch.setattr(object_node, 'BURST_PERIOD', load('virtual_estimator').BURST_PERIOD)
    node = object_node.ObjectEstimator.__new__(object_node.ObjectEstimator)
    node.world, node.detector, node.cad_green = 'world', 'cad_wrist', False
    node.max_age, node.max_motion, node.frames_wanted = 6. if virtual else 1.5, .002, 5
    node.get_clock = lambda: NS(now=lambda: Time(seconds=100., clock_type=ClockType.ROS_TIME))
    node.frames = [dict(header=Header(stamp=Time(seconds=99.9-i/rate).to_msg(), frame_id='camera'),
                        depth=np.full((2, 2), .5, np.float32)) for i in reversed(range(6))]

    def lookup(world, source, stamp):
        pose = TransformStamped()
        pose.transform.rotation.w = 1.
        pose.transform.translation.x = .01*stamp.nanoseconds*1e-9 if moving else 0.
        return pose
    node.tf = Mock(can_transform=Mock(return_value=True), lookup_transform=lookup)
    if accepted:
        assert node.capture()[-1] == 5
    else:
        with pytest.raises(object_node.StillBurstError):
            node.capture()
