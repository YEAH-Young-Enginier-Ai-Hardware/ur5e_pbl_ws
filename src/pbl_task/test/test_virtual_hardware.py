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
