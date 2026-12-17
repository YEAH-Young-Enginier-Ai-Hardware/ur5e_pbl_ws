import json
from types import SimpleNamespace

import numpy as np
import pytest

from pbl_perception.cad import View, summary
from pbl_perception.cad_viewer import reason, wrist_tilt
from pbl_perception.front_calibration import validate
from pbl_perception.scene_alignment import estimate, preview


def test_cards_only_show_applied_floor_corrections():
    from unittest.mock import Mock
    from pbl_perception.cad_viewer import Viewer
    from pbl_perception.geometry import Estimate

    obj = Estimate('cylinder', (0.,)*4, code='C3', center=np.array([.6, 0., .095]),
                   length=.072, width=.072, height=.110, ok=True)
    panel = SimpleNamespace(list=Mock(), current=([obj],), groups={}, expanded=False,
                            fragments_button=Mock(), count=Mock(), row_height=123, selected=None,
                            scroll_to_selection=Mock())
    for issue, offset in [('insufficient local floor coverage', 0.), ('', 4.25)]:
        obj.floor_info = dict(reason=issue, offset_mm=offset)
        panel.list.reset_mock()
        Viewer.cards(panel)
        texts = [call.kwargs['text'] for call in panel.list.create_text.call_args_list]
        assert [t for t in texts if '바닥' in t] == ([] if issue else ['바닥 +4.25 mm'])


def test_task_scene_pairs_exact_frame_and_preserves_rejections():
    from pbl_interfaces.msg import DetectedObject, DetectedObjectArray
    from std_msgs.msg import Header
    from pbl_perception.cad_runtime import cloud_message
    from pbl_perception.cad_viewer import task_scene

    hdr = Header(frame_id='world')
    hdr.stamp.sec = 50
    obj = DetectedObject(code='H2', accepted=False, reason='poor 3D surface agreement')
    obj.pose.position.x = .724
    obj.pose.orientation.w = 1.
    result = DetectedObjectArray(header=hdr, objects=[obj])
    points = np.array([[.72, .03, .04], [.65, .02, .07]])
    cloud = cloud_message(hdr, points, np.array([0, 1]))
    estimates, xyz, ids, error = task_scene(result, cloud)
    assert not error and not estimates[0].ok and estimates[0].center[0] == .724
    assert '일치도' in reason(estimates[0])
    np.testing.assert_allclose(xyz, points*1000)
    np.testing.assert_array_equal(ids, [0, 1])
    stale = cloud_message(Header(frame_id='world'), points, np.array([0, 1]))
    for invalid in (None, stale):
        retained, xyz, ids, error = task_scene(result, invalid)
        assert error and xyz.shape == (0, 3) and len(ids) == 0 and retained[0].code == 'H2'


def test_unmatched_fixed_points_have_a_display_only_colour():
    from pbl_perception.cad_viewer import with_front_preview, FIXED_ONLY_ID, BLEND, VIEW_RGB
    scene = [], np.zeros((2, 3)), np.array([0, 3]), ''
    extra = np.array([[560., 0., 40.]])
    combined = with_front_preview(scene, extra)
    assert FIXED_ONLY_ID == len(VIEW_RGB)
    assert not np.array_equal(BLEND[1 << FIXED_ONLY_ID], BLEND[1 << 3])
    assert combined[2].tolist() == [0, 3, FIXED_ONLY_ID]
    np.testing.assert_array_equal(combined[1][-1], extra[0])
    assert scene[2].tolist() == [0, 3]


def test_wrist_only_save_reopens_without_front_or_control(tmp_path, monkeypatch):
    from pbl_perception import cad_viewer as viewer
    path = tmp_path / 'wrist.npz'
    np.savez(path, stamps=[2.5], depth=np.ones((3, 4)), rotation=np.eye(3),
             translation=np.zeros(3), intrinsics=[1., 1., 2., 1.])
    wrist, front, stamp = viewer.read_pair(path)
    assert front is None and stamp == 2500000000
    monkeypatch.setattr(viewer, 'detect_cad', lambda *args: args[-1].update(
        cloud=np.zeros((0, 3)), view_ids=np.empty(0)) or [])
    modes, _ = viewer.analyse(wrist, front, None)
    assert len(modes) == 1 and not modes[0][-1]


@pytest.mark.parametrize('degrees', [0, 30, 45])
def test_wrist_tilt_is_measured_from_down(degrees):
    a = np.radians(degrees)
    rotation = np.array([[0., -np.cos(a), np.sin(a)], [-1., 0., 0.],
                         [0., -np.sin(a), -np.cos(a)]])
    assert wrist_tilt(rotation) == pytest.approx(degrees)


def test_markerless_view_is_independent_of_control_tf(tmp_path):
    v = View(np.ones((24, 32)), (500., 500., 16., 12.), np.eye(3), np.array([1.084, 0., .501]))
    w = np.array([[650., -100., 45.], [560., -100., 33.], [803., 180., 54.], [704., 55., 33.]])
    d = [4., -30., 1.]
    moved = w.copy()
    moved[3, 0] -= 50
    record = estimate((w, w-d), (moved, moved-d), v, [10, 20])
    assert record['rms_mm'][1] == pytest.approx(0.)
    with pytest.raises((ValueError, KeyError)):
        validate(record)
    path = tmp_path/'preview.json'
    path.write_text(json.dumps(record))
    after, _ = preview(v, path)
    np.testing.assert_allclose(after.translation, [1.088, -.030, .502])
    np.testing.assert_allclose(v.translation, [1.084, .0, .501])
    with pytest.raises(ValueError):
        preview(after, path)
    with pytest.raises(ValueError):
        estimate((w, w-d), (moved, moved+d), v, [10, 20])


def test_viewer_shows_actual_reason_near_rounding_boundary():
    f = SimpleNamespace(code='C4', score=2.91, median=2.24, inliers=.6496, per_view=(.72,))
    e = SimpleNamespace(ok=False, reason='poor 3D surface agreement', cad=[f], num_points=1613)
    assert '64.96%' in summary(e)
    assert '전체 10 mm' in reason(e) and '시점별' not in reason(e)
    f.inliers = .651
    f.per_view = (.698,)
    assert '시점별 10 mm' in reason(e) and '전체' not in reason(e)


def test_close_overlay_retains_world_delta_and_reports_rejection():
    from pbl_perception.cad_viewer import close_detail, close_scene

    first = SimpleNamespace(center=np.array([.787, .092, .031]), height=.046, code='C4', range_mm=606.)
    second = SimpleNamespace(center=np.array([.786, .092, .030]), height=.045,
                             ok=False, reason='poor 3D surface agreement')
    scan = ([first], first.center[None, :]*1000, np.array([0]), '')
    near = ([second], second.center[None, :]*1000, np.array([0]), '')
    metrics = [dict(fit=dict(median=3.6, inliers=.15, per_view=[.67], score=3.0),
                    close=dict(raw_height_mm=48.6, raw={}, range_mm=297., floor_mm=None))]
    _, merged, ids, error = close_scene(scan, near, metrics)
    assert not error
    np.testing.assert_allclose(merged[1]-merged[0], [-1., 0., -1.])
    np.testing.assert_array_equal(ids, [0, 1])
    assert '전체 10 mm' in reason(second)
    detail = close_detail(first, second)
    assert '606 → 297' in detail and '측정 불가' in detail and 'X -1.0' in detail
    _, points, _, error = close_scene((*scan[:3], 'missing'), near, metrics)
    assert error and len(points) == 1


def test_fragment_groups_preserve_raw_ids_and_rejections():
    from pbl_perception import cad_viewer as cv
    from pbl_perception.geometry import Estimate

    def item(x, *, code='', reason='raised green surface', z=.055):
        return Estimate(shape='box' if code else '', box=(0,)*4, code=code, ok=bool(code),
                        center=np.array([x, .03, z]), height=z+.015, width=.010, length=.026,
                        reason='' if code else reason)

    scene = [item(.565), item(.6, code='B4'), item(.747, reason='unconfirmed side surface'),
             item(.710, code='B4'), item(.60, z=.110), item(.610, reason='unstable vertical fragment'),
             item(.45), item(.600, reason='insufficient 3D top support or merged objects')]
    original = [(e.code, e.reason, e.ok, e.center.tolist()) for e in scene]
    groups = cv.fragment_groups(scene)
    assert groups == {1: [0], 3: [2], None: [4, 6]}
    assert cv.display_rows(scene, groups, False) == [1, 3, 5, 7, None]
    assert cv.display_rows(scene, groups, True) == list(range(len(scene)))
    assert [(e.code, e.reason, e.ok, e.center.tolist()) for e in scene] == original


def test_fragment_between_two_parts_or_long_fold_stays_separate():
    from pbl_perception import cad_viewer as cv
    from pbl_perception.geometry import Estimate

    parts = [Estimate(shape='cylinder', box=(0,)*4, code='C3', center=np.array([x, 0., .095]),
                      height=.110, ok=True) for x in (.6, .7)]
    def fragment(x, length):
        return Estimate(shape='', box=(0,)*4, center=np.array([x, 0., .082]), height=.097,
                        length=length, width=.018, reason='unconfirmed side surface')
    scene = [*parts, fragment(.65, .03), fragment(.6, .22)]
    assert cv.fragment_groups(scene) == {None: [2, 3]}
    assert cv.display_rows(parts, cv.fragment_groups(parts), False) == [0, 1]
