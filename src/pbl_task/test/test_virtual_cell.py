"""Isolation of the virtual cell and its comparison against the true poses."""
import math
import time
from types import SimpleNamespace

import pytest
from geometry_msgs.msg import Pose
from pbl_perception import side_box
from pbl_task import virtual_operator as vo
from pbl_task.feed_panel import listening
from pbl_task.pick_demo import Failure
from pbl_task.real_feed import task_args, virtual_domain


def environment(monkeypatch, **values):
    for name in ('PBL_VIRTUAL_CELL', 'ROS_DOMAIN_ID', 'ROS_LOCALHOST_ONLY'):
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


INSIDE = dict(PBL_VIRTUAL_CELL='77', ROS_DOMAIN_ID='77', ROS_LOCALHOST_ONLY='1')


def test_real_task_and_isolated_virtual_task_are_allowed(monkeypatch):
    environment(monkeypatch)
    virtual_domain(None)
    environment(monkeypatch, **INSIDE)
    virtual_domain('/tmp/cell')


@pytest.mark.parametrize('folder, change', [
    ('/tmp/cell', dict(PBL_VIRTUAL_CELL='')), (None, {}), ('/tmp/cell', dict(ROS_DOMAIN_ID='0')),
    ('/tmp/cell', dict(ROS_LOCALHOST_ONLY='0')), ('/tmp/cell', dict(PBL_VIRTUAL_CELL='0', ROS_DOMAIN_ID='0'))])
def test_mixed_real_and_virtual_settings_are_refused(monkeypatch, folder, change):
    environment(monkeypatch, **{**INSIDE, **change})
    with pytest.raises(Failure):
        virtual_domain(folder)


def test_only_the_virtual_task_changes_the_record_path():
    options = dict(speed='standard', inspection='yolo', execute=True, detector=False, panel=True)
    real = task_args(SimpleNamespace(**options))
    assert not any('pallet_state' in a for a in real)
    assert task_args(SimpleNamespace(**options, virtual_dir=None)) == real
    virtual = task_args(SimpleNamespace(**options, virtual_dir='/tmp/cell'))
    assert virtual[-1] == 'pallet_state:=/tmp/cell/pallet_state.json' and virtual[:-2] == real


def part(code, x, y, yaw=0., top=.05):
    c, s = math.cos(yaw), math.sin(yaw)
    return dict(name=code+'_01', code=code, x=x, y=y, top=top, stand='upright',
                rotation=[c, -s, 0, s, c, 0, 0, 0, 1])


def detection(code, x, y, yaw=0., z=.05, accepted=True):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = x, y, z
    pose.orientation.z, pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
    return SimpleNamespace(code=code, shape=vo.CATALOG[code].shape, pose=pose, accepted=accepted, reason='')


def test_errors_missing_parts_and_false_detections():
    parts = [part('B2', .60, 0., .3), part('C1', .70, .10)]
    rows, extra = vo.compare(parts, [detection('B2', .603, .004, .3+math.pi/2+math.radians(2), .051),
                                     detection('H1', .55, -.15), detection('H2', .55, .20, accepted=False)])
    assert rows[0]['right'] and rows[0]['xy'] == pytest.approx(5.) and rows[0]['top'] == pytest.approx(1.)
    assert rows[0]['turn'] == pytest.approx(2.)
    assert rows[1]['found'] is None
    assert [o.code for o in extra] == ['H1']


def test_wrong_code_is_reported_as_wrong():
    rows, extra = vo.compare([part('C1', .6, 0.)], [detection('C2', .6, 0.)])
    assert rows[0]['found'] == 'C2' and not rows[0]['right'] and not extra


def test_a_slow_sticker_reading_keeps_reading_feedback():
    pauses = []
    node = SimpleNamespace(pause=lambda seconds: (pauses.append(seconds), time.sleep(seconds)))

    def slow(image):
        time.sleep(.1)
        if image is None:
            raise ValueError('no image')
        return image

    run = listening(node, slow)
    assert run('boxes') == 'boxes' and len(pauses) > 3
    with pytest.raises(ValueError):
        run(None)


@pytest.mark.parametrize('accepted', [True, False])
def test_lying_h3_is_compared_along_its_axis(accepted):
    # Rotated about X by 90 deg: the former vertical axis lies along -Y.
    lying = dict(part('H3', .6, .0), stand='hex_side', rotation=[1, 0, 0, 0, 0, -1, 0, 1, 0])
    axis = -math.pi/2
    yaw = side_box.closing_yaw('H3', 'hex_side', axis) if accepted else axis
    obj = detection('H3', .6, .0, yaw, accepted=accepted)
    obj.shape = 'hex_side'
    assert vo.turn_error(lying, obj) == pytest.approx(0., abs=1e-6)


@pytest.mark.parametrize('folder', [None, '/tmp/cell'])
def test_only_the_virtual_panel_keeps_collecting_frames_at_rest(monkeypatch, folder):
    from queue import Queue
    from unittest.mock import Mock
    from pbl_task import feed_panel, pick_demo, real_vertical
    for module, name in ((real_vertical, 'DETECTION_AGE'), (real_vertical, 'FINISH_AGE'),
                         (pick_demo, 'FRAME_RETRIES_AT_REST'), (pick_demo, 'PATIENCE')):
        monkeypatch.setattr(module, name, getattr(module, name))        # restored after the test
    main = Mock()
    monkeypatch.setattr(real_vertical, 'main', main)
    feed_panel.worker('standard', 'yolo', Queue(), Queue(), virtual_dir=folder)
    detect = Mock(return_value=[])
    monkeypatch.setattr(real_vertical.RealVertical, 'detect_here', detect)
    node = main.call_args.args[0].__new__(main.call_args.args[0])
    from rclpy.clock import ClockType
    from rclpy.time import Time
    now = Time(seconds=5, clock_type=ClockType.ROS_TIME)
    node.get_clock = lambda: SimpleNamespace(now=lambda: now)
    node.objects = SimpleNamespace(header=SimpleNamespace(stamp=now.to_msg()))
    node.detect_here(settle=1., raise_on_frame_loss=True)
    assert ('raise_on_frame_loss' in detect.call_args.kwargs) == (folder is None)
    assert pick_demo.FRAME_RETRIES_AT_REST == (feed_panel.VIRTUAL_WAITS if folder else 5)
    assert pick_demo.patience(10.) == (10. * feed_panel.VIRTUAL_PATIENCE if folder else 10.)
    assert real_vertical.DETECTION_AGE == (feed_panel.VIRTUAL_AGE if folder else feed_panel.REAL_AGES[0])


@pytest.mark.parametrize('text, cores', [('12-19\n', set(range(12, 20))), ('4,6-7', {4, 6, 7}), ('', set()), (None, set())])
def test_efficiency_cores_are_read_from_the_system(tmp_path, text, cores):
    import importlib.util
    from pathlib import Path
    file = Path(__file__).parents[1]/'launch/virtual_cell.launch.py'
    spec = importlib.util.spec_from_file_location('virtual_cell_launch', file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if text is not None:
        (tmp_path/'cpus').write_text(text)
    assert module.efficiency_cores(tmp_path/'cpus') == cores
