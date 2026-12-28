"""Synthetic depth, actual catalog meshes, stamped service results. No robot."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import open3d as o3d
import pytest
from std_msgs.msg import Header
from std_srvs.srv import Trigger

from pbl_perception import cad, multiview as mv, side_box
from pbl_perception.cad_runtime import CadRuntime
from pbl_perception.cad_replay import replay
from pbl_perception.cad_viewer import recorded_scene, task_scene
from pbl_perception.geometry import Params
from pbl_perception.object_node import ObjectEstimator
from pbl_perception.segmentation import Workspace

P = Params(table_z=-.015, min_top_area=.0011)
W = Workspace(.46, .85, -.27, .27)


def render(side, *, shifted=False, detail=False, wide=False, objects=None, extra=None):
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    hexagon = ('H2', .555, .12, .2) if detail else ('H2', .775, -.111, .2)
    if objects is None:
        objects = [hexagon, ('B6', .665, .055, .1), ('C1', .59 if shifted else .64, -.125, 0.)]
    for code, x, y, yaw in objects:
        code, _, face = code.partition('/')
        lying = code.endswith('_side')
        code = code.removesuffix('_side')
        _, verts = cad.model(code)
        v = verts.copy()/1000
        if face:
            # Independent rendering with a physical quarter turn of the STL.
            from scipy.spatial.transform import Rotation
            rot = Rotation.from_euler('y' if face == 'width' else 'x', 90, degrees=True)
            v = rot.apply(v)
            v -= (v.max(axis=0)+v.min(axis=0))/2
            v[:, 2] -= v[:, 2].min()
        if lying:
            # Rotate the actual team mesh independently of the recogniser.
            v = v @ np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
            v[:, 0] -= v[:, 0].max()/2
            v[:, 2] -= v[:, 2].min()
        v[:, :2] = v[:, :2] @ cad.rotation(yaw).T
        v += [x, y, P.table_z]
        scene.add_triangles(v.astype('f'), np.arange(len(v), dtype='uint32').reshape(-1, 3))
    t = np.array([.55866, side*.37459, .60931]) if side else np.array([.6569, .0326, .6358])
    axis = (np.array([.695, 0., .04])-t) if side else np.array([-.023, -.007, -1.])
    axis /= np.linalg.norm(axis)
    u = np.cross(axis, [1., 0., 0.])
    u /= np.linalg.norm(u)
    r = np.column_stack((u, np.cross(axis, u), axis))
    if detail:
        # Optical frames from the calibrated real URDF and the 425 mm SRDF poses.
        t = np.array([.490, .024+side*.300, .425]) if side else np.array([.610, .024, .425])
        r = (np.array([[-.053159*side, -.956518, .286788],
                       [-.862004, -.101027*side, -.496732*side],
                       [.504106*side, -.273618, -.819152]]) if side else
             np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]]))
    if wide:
        # Optical frames from the existing real vertical_compact and wrist_*35 poses.
        t = np.array([.487709, side*.375, .564311]) if side else np.array([.655, 0., .585])
        r = (np.array([[-side*.0531586, -.956518, .2867882],
                       [-.8620042, -side*.1010267, -side*.4967318],
                       [side*.5041061, -.2736182, -.819152]])
             if side else np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]]))
    if extra:
        angle = np.radians({'tilt30': 30., 'tilt45': 45., 'overhead480': 0.}[extra])
        c, s = np.cos(angle), np.sin(angle)
        r = np.array([[0., -c, s], [-1., 0., 0.], [0., -s, -c]])
        distance = {'tilt30': .6, 'tilt45': .5, 'overhead480': .44}[extra]
        t = np.array([.655, 0., .040])-distance*r[:, 2]
    k = np.array([1365.705, 1365.373, 989.267, 545.047])/2
    yy, xx = np.indices((540, 960))
    dirs = np.stack([(xx-k[2])/k[0], (yy-k[3])/k[1], np.ones_like(xx)], axis=-1) @ r.T
    rays = np.concatenate([np.broadcast_to(t, dirs.shape), dirs], axis=2)
    z = scene.cast_rays(rays.astype('f'), nthreads=1)['t_hit'].numpy()
    z = np.minimum(z, (P.table_z-t[2])/dirs[..., 2])
    view = cad.View(z, k, r, t)
    if not side and not detail and not wide:
        # Occlude the hexagon's perimeter and most of the box only from above.
        p = view.points()
        z[((p[..., 0]-.775)**2+(p[..., 1]+.111)**2 > .025**2) & (p[..., 0] > .72)] = 0
        z[(p[..., 1] > 0) & (p[..., 0] < .68)] = 0
    return view


@pytest.fixture(scope='module')
def views():
    top = render(0)
    return (top, render(1), render(-1), top)


def request(node, view, i, stage=None):
    t = 10*i+1
    frame = dict(header=Header(frame_id='camera'), intrinsics=view.intrinsics, cloth=view.cloth,
                 stamps=[t, t-.07, t-.14, t-.21, t-.28])
    frame['header'].stamp.sec = t
    node.capture = lambda: (frame, view.depth, view.rotation, view.translation, 5)
    response = node.on_detect(None, Trigger.Response(), stage=stage or mv.STAGES[i])
    assert response.success, response.message
    return json.loads(response.message)


def estimator():
    node = ObjectEstimator.__new__(ObjectEstimator)
    node.world, node.detector, node.debug_image = 'world', 'cad_wrist', False
    node.params, node.workspace = P, W
    node.get_logger, node.objects, node.markers = Mock(), Mock(), Mock()
    node.cad = CadRuntime.__new__(CadRuntime)
    node.cad.node, node.cad.dual, node.cad.cloud = node, False, Mock()
    node.cad.sequence = mv.Sequence()
    return node


@pytest.fixture
def recording_node(tmp_path):
    node = estimator()
    node.get_parameter = Mock(return_value=NS(value=True))
    node.cad.directory = tmp_path
    node.cad.pending_scans = deque()
    with ThreadPoolExecutor(1) as node.cad.record_pool:
        yield node


def test_scan_recording_single_replay_and_no_background_files(recording_node, views, tmp_path):
    node = recording_node
    request(node, views[0], 0)
    node.on_timer()
    node.get_parameter.return_value.value = False
    assert node.on_detect(None, Trigger.Response()).success
    node.get_parameter.assert_called_with('save_scans')
    node.get_parameter.return_value.value = True
    response = node.on_detect(None, Trigger.Response())
    assert response.success
    node.cad.record_pool.shutdown()
    path, = tmp_path.rglob('*.npz')
    assert path.parent.name == 'scans' and '_single_' in path.name
    with np.load(path, allow_pickle=False) as data:
        assert json.loads(str(data['scan_result']))['report'] == response.message
        objects, points, ids, error = recorded_scene(data)
        assert not error and len(points) == len(ids) > 0
        assert any(not e.ok for e in objects)
    assert [(e.code, e.ok, e.reason) for e in objects] == [(e.code, e.ok, e.reason) for e in replay(path)]


def test_scan_recording_empty_and_failed_start(recording_node, views, tmp_path):
    node = recording_node
    empty = replace(views[0], depth=np.zeros_like(views[0].depth))
    request(node, views[0], 0)
    node.capture = Mock(return_value=(node.capture()[0], empty.depth, empty.rotation, empty.translation, 5))
    result = node.on_detect(None, Trigger.Response())
    assert result.success and result.message.startswith('0/0')
    failed = node.on_detect(None, Trigger.Response(), stage='start')
    assert not failed.success and '수직 기준 점' in failed.message
    node.cad.record_pool.shutdown()
    single, = tmp_path.rglob('*_single_0of0.npz')
    assert replay(single) == []
    path, = tmp_path.rglob('*_multi_error.npz')
    with np.load(path, allow_pickle=False) as data:
        assert json.loads(str(data['scan_result']))['error'] == failed.message
        assert not data['depth'].any() and data['stages'].tolist() == ['start']
    with pytest.raises(ValueError, match='수직 기준 점'):
        replay(path)


def test_scan_write_failure_does_not_change_response(recording_node, views, tmp_path, monkeypatch):
    node = recording_node
    monkeypatch.setattr('pbl_perception.cad_runtime.shutil.disk_usage', lambda path: NS(free=10))
    request(node, views[0], 0)
    assert node.on_detect(None, Trigger.Response()).success
    node.cad.record_pool.shutdown()
    assert '디스크 여유' in node.get_logger().warning.call_args.args[0]
    assert not list(tmp_path.rglob('*.*'))


def test_scan_recording_retains_both_views_on_failed_dual_fit(recording_node, views, tmp_path):
    node = recording_node
    request(node, views[0], 0)
    node.detector, node.cad.dual, node.cad.calibration = 'cad_dual', True, True
    front = replace(views[1], depth=np.zeros_like(views[1].depth))
    node.cad.fixed_burst = Mock(return_value=(front, node.capture()[0]['stamps']))
    failed = node.on_detect(None, Trigger.Response())
    assert not failed.success and 'no matching foreground' in failed.message
    node.cad.record_pool.shutdown()
    path, = tmp_path.rglob('*_single_error.npz')
    with np.load(path, allow_pickle=False) as data:
        assert data['depth'].any() and not data['front_depth'].any()
    with pytest.raises(ValueError, match='no matching foreground'):
        replay(path)


def test_four_view_snapshot_replay_and_missing_front(tmp_path, recording_node):
    node = recording_node
    top = render(0, detail=True)
    frames = (top, render(1, detail=True), render(-1, detail=True), top)
    node.cad.multi_front, node.cad.calibration = True, None
    node.cad.fixed_burst = Mock(return_value=(frames[1], [30.72, 30.79, 30.86, 30.93, 31.]))
    for i, view in enumerate(frames):
        payload = request(node, view, i)
    node.cad.fixed_burst.assert_called_once()
    assert '고정 융합' in payload['report']
    assert '하단 실측점' in payload['report'] and '화면 표시 전용' in payload['report']
    assert '정합 한도 20 mm' in payload['report'] and 'per-view 10 mm' in payload['report']
    assert 'STL 표면 거리 기준 10 mm' in payload['report']
    assert 'STL 10 mm 이내' in payload['report'] and 'within 10 mm' in payload['report']
    assert '수직 기준 20 mm 이내 25% 이상' in payload['report']
    assert 'ICP 직후 공통 영역' in payload['report'] and '5 mm 이내' in payload['report']
    objects = node.objects.publish.call_args.args[0]
    _, shown, ids, err = task_scene(objects, node.cad.cloud.publish.call_args.args[0])
    assert not err and set(ids) == {0, 1, 2, 3}
    assert {o.code for o in objects.objects if o.accepted} == {'C1', 'H2', 'B6'}
    node.cad.record_pool.shutdown()
    auto, = tmp_path.rglob('*.npz')
    assert '_multi_' in auto.name
    with np.load(auto, allow_pickle=False) as data:
        assert json.loads(str(data['scan_result']))['report'] == payload['report']
        assert data['stages'].tolist() == list(mv.STAGES) and 'front_depth' in data
        original, cloud, sources, error = recorded_scene(data)
        assert not error and {e.code for e in original if e.ok} == {'C1', 'H2', 'B6'}
        np.testing.assert_allclose(cloud[:len(shown)], shown, atol=.001)
        np.testing.assert_array_equal(sources[:len(ids)], ids)
    assert {e.code for e in replay(auto) if e.ok} == {'C1', 'H2', 'B6'}
    node.cad.directory = tmp_path
    path = node.cad.save_multiview(None, Trigger.Response()).message
    with np.load(path) as data:
        assert data['view_tolerance_mm'] == 20.
        assert data['stl_tolerance_mm'] == 10.
        assert data['min_view_overlap'] == .25
        assert data['overlap_stats'].shape == (2, 2)
        debug = {}
        estimates = mv.replay_views(data, P, W, debug)
        assert 3 in debug['view_ids']
        assert {e.code for e in estimates if e.ok} == {'C1', 'H2', 'B6'}
        # The estimator keeps its original cutoff. Only the two display endpoints
        # append the same lower measurements, including the registered fixed view.
        assert (debug['cloud'][:, 2]-P.table_z).min() > .014
        lower = debug['lower_cloud'][:, 2]-P.table_z
        assert .004 < lower.min() < .010 and lower.max() < .018
        assert set(debug['lower_view_ids']) == {1, 2, 3}
        assert data['lower_points'] == len(lower)
        xyz, replay_ids = mv.lower_preview.display_cloud(debug)
        np.testing.assert_allclose(xyz*1000, shown, atol=.001)
        np.testing.assert_array_equal(replay_ids, ids)
        assert len(data['front_stamps']) == 5
    node.cad.fixed_burst.side_effect = ValueError('missing depth')
    for i, view in enumerate(frames):
        payload = request(node, view, i)
    assert '고정 제외' in payload['report']
    assert 'front_depth' not in node.cad.last_multiview


def test_lower_display_requires_floor_registration_and_same_view_wall():
    from pbl_perception.geometry import Estimate

    view = render(1, wide=True, objects=[('B2/length', .619, -.150, 0.)])
    debug = {}
    raw = cad._cloud(view, P, W, debug, min_z=mv.MIN_SIDE_Z)
    sample = mv.Sample(view, raw, (), 0, stage='left', floor_plane=debug['floor_plane'],
                       alignment=(np.eye(3), np.zeros(3)))
    part = Estimate(side_box.LENGTH, (0.,)*4, code='B2', center=np.array([.619, -.15, P.table_z+.08]),
                    length=.045, width=.042, height=.080, yaw=0., ok=False, reason=side_box.UNCERTAIN)
    part.cad = [True]
    cloud = raw/1000+[0., 0., P.table_z]
    debug.update(cloud=cloud.copy(), view_ids=np.ones(len(raw), dtype=int))

    def display():
        mv.lower_preview.collect([part], [sample], None, debug, P.table_z, mv.MIN_SIDE_Z)
        assert not part.ok and part.reason == side_box.UNCERTAIN
        np.testing.assert_array_equal(debug['cloud'], cloud)
        return mv.lower_preview.display_cloud(debug)[0]

    assert len(display()) > len(raw)
    debug['view_ids'][:] = 2
    assert len(display()) == len(raw)
    debug['view_ids'][:] = 1
    view.cloth = view.points()[..., 2] <= P.table_z+.017
    assert len(display()) == len(raw)
    view.cloth[:] = False
    debug['registration_error'] = 'failed'
    assert len(display()) == len(raw)
    del debug['registration_error']
    sample.floor_plane = None
    assert len(display()) == len(raw)


def test_disconnected_low_returns_do_not_grow_the_preview():
    xy = np.indices((20, 4)).reshape(2, -1).T
    anchors = np.c_[xy[:, 0], np.zeros(len(xy)), xy[:, 1]+17.]
    floating = np.c_[xy[:, 0], np.zeros(len(xy)), xy[:, 1]+6.]
    assert not len(mv.lower_preview._connected(floating, anchors))
    wall = np.vstack([floating, floating+[0., 0., 4.], floating+[0., 0., 8.]])
    assert len(mv.lower_preview._connected(wall, anchors))


def test_wide_real_route_and_saved_replay(tmp_path):
    node = estimator()
    parts = [('C3', .670, -.172, 0.), ('H3', .635, .125, .2), ('B4', .695, -.02, 0.)]
    def take(stage, index):
        view = render({'left': 1, 'right': -1}.get(stage, 0), wide=True, objects=parts,
                      extra=stage if stage in mv.EXTRA else None)
        return request(node, view, index, stage)
    for i, stage in enumerate(('start_585', 'left', 'right', 'tilt30')):
        payload = take(stage, i)
    plan = payload['followups']
    for i, stage in enumerate([*plan, 'finish'], 4):
        payload = take(stage, i)
    assert not payload['registration_error'] and '425 mm' not in payload['report']
    assert payload['stages'] == ['start', 'left', 'right', 'tilt30', *plan, 'finish']
    assert any(e['code'] == 'C3' and e['accepted'] and e['consensus']['anchor'] == 585
               for e in payload['entries'])
    node.cad.directory = tmp_path
    saved = node.cad.save_multiview(None, Trigger.Response())
    assert saved.success and any(o.ok and o.code == 'C3' for o in replay(saved.message))
    with pytest.raises(AssertionError, match='585 mm'):
        request(node, render(0, detail=True), 0, 'start_585')
    take('start_585', 0)
    with pytest.raises(AssertionError, match='585 mm'):
        request(node, render(1, detail=True), 1, 'left')
    assert not node.cad.sequence.samples


def test_425_real_optical_frames_and_mixed_heights():
    node = estimator()
    top = render(0, detail=True)
    for i, view in enumerate([top, render(1, detail=True), render(-1, detail=True), top]):
        payload = request(node, view, i)
    assert not payload.get('registration_error')
    assert {e['code'] for e in payload['entries'] if e['accepted']} == {'H2', 'B6', 'C1'}
    request(node, top, 0)
    with pytest.raises(ValueError, match='425 mm'):
        mv.validate('left', mv.Sample(render(1), None, (10., 11., 12.), 12000000000),
                    node.cad.sequence.samples)


def test_masked_multiview_floor_and_fixed_validation_replay(tmp_path):
    node = estimator()
    node.scan_floor = True
    node.cad.multi_front, node.cad.calibration = True, {'validated': True}
    frames = [render(side, detail=True) for side in (0, 1, -1, 0)]
    for view in frames:
        view.cloth = view.points()[..., 2] < P.table_z+.005
        view.translation[2] += .0038
    node.cad.fixed_burst = Mock(return_value=(frames[1], [30.72, 30.79, 30.86, 30.93, 31.]))
    for i, view in enumerate(frames):
        payload = request(node, view, i)
    assert '초록 천 마스크' in payload['report'] and '고정 융합' in payload['report']
    entries = [e for e in payload['entries'] if e['accepted']]
    assert any(e['floor']['offset_mm'] == pytest.approx(3.8, abs=.01) for e in entries)
    node.cad.directory = tmp_path
    path = node.cad.save_multiview(None, Trigger.Response()).message
    with np.load(path, allow_pickle=False) as data:
        for prefix, view in zip(('start_', 'left_', 'right_', '', 'front_'), [*frames, frames[1]]):
            np.testing.assert_array_equal(data[prefix+'cloth'], view.cloth)
    result = [e for e in replay(path) if e.ok]
    assert {e.code for e in result} == {e['code'] for e in entries}
    assert any(e.floor_info['offset_mm'] == pytest.approx(3.8, abs=.01) for e in result)


def test_three_view_recovery_cloud_save_and_replay(tmp_path, views):
    node = estimator()
    for i, view in enumerate(views):
        payload = request(node, view, i)
        assert payload['stage'] == mv.STAGES[i]
        assert payload['history_ns'] == [(j*10+1)*10**9 for j in range(i+1)]
        objects = node.objects.publish.call_args.args[0]
        if not i:
            assert {o.code for o in objects.objects if o.accepted} == {'C1'}
    assert not node.cad.sequence.samples
    assert {o.code for o in objects.objects if o.accepted} == {'H2', 'B6', 'C1'}
    assert all(len(e['fit']['per_view']) == 3 for e in payload['entries'] if e['accepted'])
    _, points, ids, err = task_scene(objects, node.cad.cloud.publish.call_args.args[0])
    assert not err and set(ids) == {0, 1, 2}
    assert np.min(points[:, 2]) < 10  # added lower sidewalls above the cloth
    node.cad.directory = tmp_path
    saved = node.cad.save(None, Trigger.Response())
    assert saved.success
    assert {e.code for e in replay(saved.message) if e.ok} == {'C1', 'B6', 'H2'}
    assert node.on_detect(None, Trigger.Response()).success
    assert 'stage' not in node.cad.snapshot
    previous = node.cad.save_multiview(None, Trigger.Response())
    assert previous.success
    with np.load(previous.message) as s:
        assert s['stage'] == 'finish' and s['side_stats'].shape == (2, 3)
        np.testing.assert_array_equal(s['history_ns'], payload['history_ns'])
    assert node.cad.reset(None, Trigger.Response()).success and node.cad.snapshot is None
    assert not node.cad.save_multiview(None, Trigger.Response()).success


def test_side_tails_do_not_stretch_the_footprint_or_remove_confirmed_walls():
    xy = np.indices((30, 30)).reshape(2, -1).T * 2.
    top = np.c_[xy, np.full(len(xy), 45.)]
    wall = top[:30]-[0., 0., 22.]
    left = np.vstack([top, wall, top[:240]-[20., 0., 15.]])
    right = np.vstack([top, top[-240:]+[20., 0., -15.]])
    debug = {}
    kept, rejected = mv.supported_clouds(top, left, right, debug)
    assert len(rejected) > 300 and np.all(debug['side_stats'][:, 2] > 0)
    assert np.ptp(np.vstack(kept)[:, 0]) <= 66.
    assert (kept[1][:, 2] == 23.).sum() == len(wall)
    np.testing.assert_allclose(debug['side_stats'][:, 0], 0.)


def test_changed_vertical_capture_discarded(views):
    s = mv.Sequence()
    with pytest.raises(ValueError, match='공급 영역'):
        for i, v in enumerate((*views[:3], render(0, shifted=True))):
            t = i*10+1
            s.capture(mv.STAGES[i], v, (t, t-.07, t-.14), t*10**9, P, W, {})
    assert not s.samples


@pytest.mark.parametrize('which', [0, 3])
def test_thin_depth_dropout_kept_as_obstacle_in_both_directions(views, which):
    batch = [mv.Sample(v, cad._cloud(v, P, W, None), (), 0) for v in views]
    # Narrow sliver next to C1. It does not touch the other two parts.
    grid = np.indices((16, 4)).reshape(2, -1).T * 2 + [625, -92]
    sliver = np.vstack([np.c_[grid, np.full(len(grid), z)] for z in (60., 65.)])
    batch[which].points = np.vstack([batch[which].points, sliver])
    debug = {}
    objects = mv.reconstruct(batch, P, W, debug)
    assert {e.code for e in objects if e.ok} == {'H2', 'B6'}
    assert any(not e.ok and e.reason == mv.UNSTABLE and e.height >= .065
               and e.center[1] < -.09 for e in objects)
    assert '분리한 조각 1개' in debug['quality']
    assert set(debug['view_ids']) == {0, 1, 2}


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('matched', [749, 750, 762, 764])
def test_vertical_agreement_threshold_in_each_direction(matched, reverse):
    grid = np.indices((40, 25)).reshape(2, -1).T * 2.
    full = np.c_[grid, np.full(len(grid), 60.)]
    # Keep a single connected footprint. Move a strip beyond the 5 mm band.
    partial = full.copy()
    partial[matched:, 2] += 10.
    first, last = (partial, full) if reverse else (full, partial)
    if matched < 750:
        with pytest.raises(mv.RegistrationError, match='74.9% < 75%'):
            mv._unchanged(first, last, P, None, None)
    else:
        fragments, report = mv._unchanged(first, last, P, None, None)
        assert not fragments and f'전체 {matched/1000:.1%} (기준 75%)' in report


def test_wide_local_change_blocks_even_with_strong_global_overlap(views):
    grid = np.indices((60, 60)).reshape(2, -1).T * 2
    stable = np.c_[grid, np.full(len(grid), 60.)]
    changed = stable.reshape(60, 60, 3)[:20, :20].reshape(-1, 3)+[200., 0., 0.]
    with pytest.raises(mv.RegistrationError, match='부근'):
        mv._unchanged(np.vstack([stable, changed]), stable, P, views[0], views[0])


def test_cutoff_support_requires_real_depth_in_same_pixel():
    view = cad.View(np.array([[.573, .580, .0, np.nan, .571, .573]]),
                    (573., 573., 0., 0.), np.diag([1., -1., -1.]), np.array([.6, 0., .6]))
    points = np.array([[600.+x, 0., 29.] for x in (0, 1, 2, 3, 4, 6, -1, 5)])
    points[-1, 2] = 34.
    assert mv._cutoff_support(points, view, 0.).tolist() == [True]+[False]*7


def test_low_returns_survive_cutoff_but_a_missing_surface_still_blocks():
    depth = np.full((80, 80), .573)
    view = cad.View(depth, (573., 573., 0., 0.), np.diag([1., -1., -1.]), np.array([.6, 0., .585]))
    grid = np.indices((50, 50)).reshape(2, -1).T * 2
    stable = np.c_[grid, np.full(len(grid), 60.)]
    edge = np.c_[grid[:600]*[1, -1]+[600., 0.], np.full(600, 29.)]
    first = np.vstack([stable, edge])
    fragments, report = mv._unchanged(first, stable, P, view, view)
    assert not fragments and '경계 재확인' in report
    depth[:] = .6
    with pytest.raises(mv.RegistrationError, match='부근'):
        mv._unchanged(first, stable, P, view, view)


@pytest.mark.parametrize('with_front', [False, True])
def test_diagnostic_capture_has_no_grasp_and_saves_raw_views(tmp_path, views, with_front, recording_node):
    node = recording_node
    node.cad.multi_front, node.cad.calibration = with_front, None
    node.cad.fixed_burst = Mock(return_value=(views[1], [30.72, 30.79, 30.86, 30.93, 31.]))
    node.cad.directory = tmp_path
    for i, v in enumerate((*views[:3], render(0, shifted=True))):
        result = request(node, v, i)
    assert '공급 영역' in result['registration_error']
    assert ('고정 촬영 완료 · 손목 정합 보류로 고정 정합 생략' in result['report']) == with_front
    assert '파지 차단' in result['report'] and 'ICP 이동량' not in result['report']
    assert not result['entries'] and not node.cad.sequence.samples
    objects = node.objects.publish.call_args.args[0]
    assert not objects.objects
    _, points, ids, err = task_scene(objects, node.cad.cloud.publish.call_args.args[0])
    assert not err and set(ids) == {0, 1, 2}
    node.cad.record_pool.shutdown()
    auto, = tmp_path.rglob('*.npz')
    assert auto.name.endswith('_multi_error.npz')
    with np.load(auto, allow_pickle=False) as data:
        assert recorded_scene(data)[3] == result['registration_error']
        assert 'start_depth' in data and 'left_depth' in data and 'right_depth' in data
        assert ('front_depth' in data) == with_front
    saved = node.cad.save(None, Trigger.Response())
    assert saved.success
    with np.load(saved.message, allow_pickle=False) as data:
        assert 'shifts_mm' not in data
        debug = {}
        assert mv.replay_views(data, P, W, debug, diagnostic=True) == []
        assert ('고정 정합 생략' in debug.get('front_status', '')) == with_front
        assert 'front_shift' not in debug
        assert debug['registration_error'] == result['registration_error']
        np.testing.assert_allclose(debug['cloud']*1000, points, atol=.001)
    with pytest.raises(mv.RegistrationError):
        replay(saved.message)
    for i, v in enumerate(views):
        result = request(node, v, i)
    assert not result['registration_error'] and any(e['accepted'] for e in result['entries'])


def test_reject_wrong_order_pose_stream_or_age(views):
    start = mv.Sample(views[0], None, (1., .9, .8), 10**9)
    left = mv.Sample(views[1], None, (2., 1.9, 1.8), 2*10**9)
    mv.validate('left', left, [start])
    for stage, sample in [('right', left), ('left', replace(left, view=views[2])),
                          ('left', replace(left, view=replace(views[1], intrinsics=np.ones(4)))),
                          ('left', replace(left, stamps=(2., 1., .9))),
                          ('left', replace(left, stamp_ns=100*10**9, stamps=(100., 99.9, 99.8)))]:
        with pytest.raises(ValueError):
            mv.validate(stage, sample, [start])
    with pytest.raises(ValueError, match='처음과 마지막'):
        mv.validate('finish', replace(left, view=replace(views[0], translation=np.zeros(3))),
                    [start, start, start])


def test_icp_stays_anchored_to_overhead():
    grid = np.indices((30, 30)).reshape(2, -1).T
    points = np.c_[grid, np.full(len(grid), 50.)]
    for offset in (2.5, 5., 12., 20.):
        np.testing.assert_allclose(mv._register(points, points+[0., 0., offset]), [0, 0, -offset])
    for shift in ([0., 0., 20.1], [50., 50., 0.]):
        with pytest.raises(ValueError):
            mv._register(points, points+shift)


@pytest.mark.parametrize('shared', [99, 100])
def test_wrist_top_and_fixed_require_one_quarter_within_20_mm(shared):
    # 80 points anchor the ICP at zero. A gap prevents these close matches
    # from covering adjacent patches at exactly 20 mm and just beyond it.
    grid = np.indices((20, 20)).reshape(2, -1).T * 2.
    grid[80:, 0] += 30.
    ref = np.c_[grid+[540., 10.], np.full(len(grid), 70.)]
    raw = ref.copy()
    raw[80:shared, 2] += 20.
    raw[shared:, 2] += 20.1
    debug = dict(cloud=ref/1000+[0., 0., P.table_z], view_ids=np.zeros(len(ref), dtype=int))
    mv.fuse_front(None, P, W, debug, [], raw=raw)
    assert mv.consensus.top_overlaps(ref, raw, 50) == (shared == 100)
    if shared == 99:
        with pytest.raises(mv.RegistrationError, match='20 mm 이내 공통 표면 .* < 25%'):
            mv._register(ref, raw)
        assert '고정 제외' in debug['front_status'] and '< 25%' in debug['front_status']
        assert 3 not in debug['view_ids']
    else:
        stats = []
        np.testing.assert_allclose(mv._register(ref, raw, stats=stats), 0.)
        assert stats == [(.25, .20)]
        assert '하한 25%' in debug['front_status']
        assert np.sum(debug['view_ids'] == 3) == 100
        np.testing.assert_allclose(debug['front_unshared'], raw[100:]/1000+[0., 0., P.table_z])


@pytest.mark.parametrize('offset', [4.5, 12., 20., 20.1])
@pytest.mark.parametrize('calibrated', [False, True])
def test_fixed_and_wrist_share_limit_only_calibrated_may_veto(offset, calibrated, monkeypatch):
    grid = np.indices((12, 10)).reshape(2, -1).T * 2.
    ref = np.c_[grid+[540., 10.], np.full(len(grid), 70.)]
    raw = np.vstack([ref+[0., 0., offset], [780., 0., 90.]])
    debug = dict(cloud=ref/1000+[0., 0., P.table_z], view_ids=np.zeros(len(ref), dtype=int))
    part = NS(cad=[True], code='C3', ok=True, shape='cylinder', reason='')
    monkeypatch.setattr(mv.supplement, 'surface', lambda *args: dict(fraction=.2))
    mv.fuse_front(None, P, W, debug, [part], calibrated=calibrated, raw=raw)
    assert mv.MAX_SHIFT == cad.VIEW_TOLERANCE_MM == 20.
    if offset > 20.:
        assert part.ok and not part.reason
        assert '고정 제외' in debug['front_status'] and 3 not in debug['view_ids']
        np.testing.assert_allclose(debug['front_unshared'], raw/1000+[0., 0., P.table_z])
    else:
        assert '한도 20 mm' in debug['front_status']
        assert ('미리보기' in debug['front_status']) == (not calibrated)
        assert part.ok == (not calibrated)
        np.testing.assert_allclose(debug['front_shift'], [0., 0., -offset], atol=1e-8)
        assert np.sum(debug['view_ids'] == 3) == len(ref)
        np.testing.assert_allclose(debug['front_unshared']*1000, [[780., 0., 90.-offset+P.table_z*1000]])


def test_fixed_bidirectional_icp_corrects_a_corner_and_preserves_the_wrist_frame():
    # A regular 2 mm grid on three perpendicular faces traps one-way median
    # ICP at zero because two faces have a zero residual in each coordinate.
    grid = np.indices((26, 26)).reshape(2, -1).T * 2.
    plane = np.c_[grid, np.zeros(len(grid))]
    ref = np.vstack([np.roll(plane, i, axis=1) for i in range(3)]) + [550., 0., 40.]
    error = np.array([6., 2., 2.])
    raw = ref + error
    np.testing.assert_allclose(mv._register(ref, raw), 0.)
    anchor = ref/1000 + [0., 0., P.table_z]
    debug = dict(cloud=anchor.copy(), view_ids=np.zeros(len(ref), dtype=int), wide_primary=True)
    sample = mv.fuse_front(None, P, W, debug, [], raw=raw)
    assert '양방향 ICP' in debug['front_status']
    assert np.linalg.norm(debug['front_shift'] + error) < 2.
    np.testing.assert_array_equal(debug['cloud'][:len(ref)], anchor)
    rotation, translation = sample.alignment
    fixed = (debug['cloud'][debug['view_ids'] == 3] - [0., 0., P.table_z])*1000
    np.testing.assert_allclose(fixed, raw @ rotation.T + translation)
    assert np.median(mv.cKDTree(fixed).query(ref)[0]) < 1.


def test_fixed_refinement_cannot_exceed_the_total_displacement_limit():
    grid = np.indices((30, 30)).reshape(2, -1).T * 2.
    ref = np.c_[grid + [550., 0.], np.full(len(grid), 50.)]
    raw = ref + [0., 0., 22.]
    shift = np.array([0., 0., -20.])
    assert mv._refine_front(ref, mv.cKDTree(ref), raw, raw+shift, shift, np.full(len(ref), 2.), False) is None


def test_upper_agreement_needs_walls_and_keeps_outliers():
    e = NS(code='C3', shape='cylinder', center=np.array([.610, 0., .095]), height=.110,
           yaw=0., consensus=dict(anchor=425))
    ids = np.repeat([0, 1, 2], 100)
    pts = np.tile([610., 0., 110.], (len(ids), 1))
    mv.supplement.upper_agreement(e, pts, ids, P.table_z)
    assert 'upper_pass' not in e.consensus
    pts[100:, :] = [646., 0., 80.]
    pts[:61, 2] = 120.
    mv.supplement.upper_agreement(e, pts, ids, P.table_z)
    assert e.consensus['upper_fraction'] == 1. and not e.consensus['upper_echo_support']
    pts[:60, 2] = 120.1
    mv.supplement.upper_agreement(e, pts, ids, P.table_z)
    assert e.consensus['upper_pass'] and e.consensus['upper_fraction'] == pytest.approx(.8)
    pts[60, 2] = 120.1
    mv.supplement.upper_agreement(e, pts, ids, P.table_z)
    assert not e.consensus['upper_pass']


def test_calibrated_fixed_view_keeps_original_veto(monkeypatch):
    grid = np.indices((12, 10)).reshape(2, -1).T * 2.
    ref = np.c_[grid+[540., 10.], np.full(len(grid), 70.)]
    debug = dict(cloud=ref/1000+[0., 0., P.table_z], view_ids=np.zeros(len(ref), dtype=int))
    part = NS(cad=[True], code='C3', ok=True, shape='cylinder', reason='')
    monkeypatch.setattr(mv.supplement, 'surface', lambda *args: dict(fraction=.2))
    mv.fuse_front(None, P, W, debug, [part], calibrated=True, raw=ref+[0., 0., 3.])
    assert not part.ok and part.reason == 'inconsistent fixed surface'
    assert '한도 20 mm' in debug['front_status'] and '실측 보정' in debug['front_status']


@pytest.mark.parametrize('calibrated', [True, False])
def test_fixed_preview_can_keep_a_smaller_rigid_shift(calibrated):
    # Full ICP fixes two patches but pushes the third past 5 mm.
    grid = np.indices((12, 10)).reshape(2, -1).T * 2.
    ref = np.c_[grid + [540., 10.], np.full(len(grid), 70.)]
    raw = ref.copy()
    raw[:, 2] += np.where(grid[:, 0] < 16., -2., 3.75)
    shift = mv._register(ref, raw)
    np.testing.assert_allclose(shift, [0., 0., 2.])
    selected, delta, angle, before, after, _ = mv._front_alignment(
        ref, raw, raw+shift, shift, 0., calibrated=calibrated)
    np.testing.assert_allclose(delta, [0., 0., 0. if calibrated else 1.])
    np.testing.assert_allclose(selected, raw+delta)
    np.testing.assert_allclose(after, mv.cKDTree(selected).query(ref)[0])
    assert angle == 0. and np.all(after <= 5.)
    if calibrated:
        np.testing.assert_array_equal(after, before)
    else:
        assert np.median(after) < np.median(before)


def test_fixed_preview_rejects_steps_with_lost_coverage():
    ref = np.array([[550., 0., 70.], [575., 0., 70.], [600., 0., 70.]])
    raw = ref.copy()
    raw[:, 2] += [-2., -2., 4.9]
    shift = np.array([0., 0., 2.])
    selected, delta, angle, before, after, _ = mv._front_alignment(
        ref, raw, raw+shift, shift, 0., calibrated=False)
    np.testing.assert_array_equal(raw, selected)
    np.testing.assert_array_equal(after, before)
    assert angle == 0. and not delta.any()


def test_single_capture_invalidates_incomplete_session(views):
    node = estimator()
    request(node, views[0], 0)
    assert node.cad.sequence.samples
    assert node.on_detect(None, Trigger.Response()).success
    assert not node.cad.sequence.samples
    assert not node.on_detect(None, Trigger.Response(), stage='finish').success


def test_empty_reference_stops_before_first_side(views):
    start = replace(views[0], depth=np.zeros_like(views[0].depth))
    seq = mv.Sequence()
    with pytest.raises(ValueError, match='수직 기준 점'):
        seq.capture('start', start, (1., .9, .8), 10**9, P, W, {})
    assert not seq.samples


@pytest.mark.parametrize('code,face', [(f'B{i}', f) for i in range(1, 7) for f in ('width', 'length')])
def test_boxes_on_either_side(code, face):
    from pbl_perception.cad_viewer import end_faces, reason
    objects = [(code+'/'+face, .61, .025, .32)]
    samples = []
    for side in (0, 1, -1):
        v = render(side, detail=True, objects=objects)
        pts = cad._cloud(v, P, W, None, min_z=.016 if side else .028)
        samples.append(mv.Sample(v, pts, (), 0))
    estimates = mv.reconstruct([*samples, samples[0]], P, W, {})
    obj, = [e for e in estimates if e.code]
    if code == 'B4':
        assert obj.code == code and obj.ok and obj.grip == .066
        assert obj.shape == 'box' and obj.height == pytest.approx(.066, abs=.002)
        # Compare the measured rim with the real face, with the same
        # tolerance as for every other rendered part.
        assert obj.length == pytest.approx(.070, abs=cad.SIDE_TOLERANCE)
        assert obj.width == pytest.approx(.066, abs=cad.SIDE_TOLERANCE)
        return
    assert obj.code == code and obj.reason == side_box.CONFIRMED, cad.summary(obj)
    assert not obj.ok and obj.grip == 0. and '파지 보류' in reason(obj)
    expected = getattr(cad.CATALOG[code], face)
    assert side_box.dimensions(code, obj.shape)[2] == expected
    assert obj.height == pytest.approx(expected, abs=.002)
    a, b = end_faces(obj)
    assert np.ptp(a[:, 2]) == pytest.approx(1000*expected)
    assert np.linalg.norm((a-b).mean(axis=0)) == pytest.approx(1000*cad.CATALOG[code].height)
    assert np.allclose(obj.center, [.61, .025, P.table_z+expected], atol=.002)


def test_box_side_requires_oblique_confirmation_and_blocks_grasp():
    v = render(0, detail=True, objects=[('B1/length', .61, .025, .27)])
    obj, = cad.detect_cad(v, P, W)
    assert obj.shape == side_box.LENGTH and obj.reason == side_box.UNCERTAIN
    assert not obj.ok and obj.grip == 0.


@pytest.mark.parametrize('winning_pose', ['', side_box.WIDTH])
def test_b4_pose_tie_keeps_the_best_mesh_without_vetoing_the_part(monkeypatch, winning_pose):
    from visualization_msgs.msg import MarkerArray
    from pbl_perception.cad_runtime import add_stl
    from pbl_perception.cad_viewer import reason

    original = cad._fit
    def tied(*args):
        f = original(*args)
        if f.code == 'B4':
            f.score = .1 if f.pose == winning_pose else .31
        return f

    monkeypatch.setattr(cad, '_fit', tied)
    v = render(0, detail=True, objects=[('B4', .61, .025, .16)])
    obj, = cad.detect_cad(v, P, W)
    assert obj.code == 'B4' and obj.shape == 'box' and obj.ok and obj.grip == .066
    assert sum(f.code == 'B4' for f in obj.cad) == 1
    assert '모든 면' in cad.summary(obj) and reason(obj) == '형상 통과'
    markers = MarkerArray()
    add_stl(markers, Header(), [obj], P.table_z)
    body, label = markers.markers
    assert 'pose?' not in label.text and cad.fit_metrics(obj)['pose'] == winning_pose
    assert max(p.z for p in body.points) == pytest.approx(66. if winning_pose else 70.)


def test_multi_floor_requires_repeated_vertical_and_oblique_support(tmp_path):
    node = estimator()
    node.scan_floor = True
    obj = [('H3', .610, .025, .25)]
    for i, side in enumerate((0, 1, -1, 0)):
        view = render(side, detail=True, objects=obj)
        view.cloth = view.points()[..., 2] < P.table_z+.005
        view.translation[2] += .006
        payload = request(node, view, i)
    value = payload['entries'][0]['floor']
    assert value['offset_mm'] == pytest.approx(6., abs=.01)
    assert set(value['checks_mm']) == {'start', 'left', 'right'}
    result = node.objects.publish.call_args.args[0].objects[0]
    assert result.accepted and result.height == pytest.approx(.090, abs=.001)
    assert result.pose.position.z == pytest.approx(P.table_z+.096, abs=.001)
    node.cad.directory = tmp_path
    saved = node.cad.save_multiview(None, Trigger.Response())
    restored, = replay(saved.message)
    assert restored.ok and restored.floor_info['offset_mm'] == pytest.approx(6., abs=.01)


@pytest.mark.parametrize('yaw', [0., .36, .78, 1.56, 2.2, 2.81])
def test_horizontal_hexes_at_425mm(yaw):
    from pbl_perception import side_hex
    from pbl_perception.cad_viewer import end_faces, reason
    from pbl_perception.geometry import wrap

    objects = [(code+'_side', .61, y, yaw) for code, y in zip(('H1', 'H2', 'H3'), (-.102, .025, .15))]
    samples = []
    for side in (0, 1, -1):
        v = render(side, detail=True, objects=objects)
        pts = cad._cloud(v, P, W, None, min_z=.016 if side else .028)
        samples.append(mv.Sample(v, pts, (), 0))
    estimates = mv.reconstruct([*samples, samples[0]], P, W, {})
    assert len(estimates) == 3
    for obj, (code, x, y, _) in zip(sorted(estimates, key=lambda e: e.center[1]), objects):
        assert obj.shape == side_hex.SHAPE and obj.reason == side_hex.CONFIRMED, cad.summary(obj)
        assert not obj.ok and obj.grip == 0. and '파지 보류' in reason(obj)
        assert obj.code == code[:2] and abs(wrap(obj.yaw-yaw, np.pi)) < .06
        assert obj.symmetry == np.pi and '양 경사면' in cad.summary(obj)
        part = cad.CATALOG[obj.code]
        np.testing.assert_allclose(obj.center, [x, y, P.table_z+part.width], atol=.002)
        a, b = end_faces(obj)
        assert np.ptp(a[:, 2]) == pytest.approx(part.width*1000)
        assert np.linalg.norm((a-b).mean(axis=0)) == pytest.approx(part.height*1000)


def test_horizontal_mixed_scene_service_markers_and_replay(tmp_path):
    from pbl_perception import side_hex

    objects = [('H2_side', .61, .025, .31), ('B2', .61, -.105, .2), ('H2', .61, .145, .2)]
    top, left, right = [render(s, detail=True, objects=objects) for s in (0, 1, -1)]
    for v in (top, left, right):
        v.cloth = v.points()[..., 2] < P.table_z+.005
        v.translation[2] += .0038
    node = estimator()
    node.scan_floor = True
    node.cad.multi_front, node.cad.calibration = True, None
    node.cad.fixed_burst = Mock(return_value=(left, [30.72, 30.79, 30.86, 30.93, 31.]))
    for i, view in enumerate((top, left, right, top)):
        payload = request(node, view, i)
    assert 'H2 누움' in payload['report'] and '고정 융합' in payload['report']
    result = node.objects.publish.call_args.args[0]
    assert sorted(o.code for o in result.objects if o.accepted) == ['B2', 'H2']
    i, = [i for i, o in enumerate(result.objects) if o.shape == side_hex.SHAPE]
    obj = result.objects[i]
    assert obj.code == 'H2' and not obj.accepted and obj.grasp_width == 0.
    assert obj.reason == side_hex.CONFIRMED and obj.height == pytest.approx(.062, abs=.001)
    assert obj.pose.position.z == pytest.approx(P.table_z+.0658, abs=.001)
    markers = node.markers.publish.call_args.args[0].markers
    body, = [m for m in markers if m.ns == 'stl' and m.id == i]
    np.testing.assert_allclose(np.ptp([[p.x, p.y, p.z] for p in body.points], axis=0),
                               [50., 62*2/np.sqrt(3.), 62.], atol=.01)
    node.cad.directory = tmp_path
    saved = node.cad.save_multiview(None, Trigger.Response())
    assert saved.success
    side, = [e for e in replay(saved.message) if e.shape == side_hex.SHAPE]
    assert side.reason == side_hex.CONFIRMED and not side.ok


@pytest.mark.parametrize('missing', ['both', 'one', 'single_view', 'wall'])
def test_rectangular_top_is_not_enough_to_confirm_a_horizontal_hex(missing):
    from pbl_perception import side_hex

    v = render(0, detail=True, objects=[('H1_side', .61, .025, 0.)])
    pts = cad._cloud(v, P, W, None)
    below = pts[:, 2] < 51.9
    if missing == 'both':
        pts = pts[~below]
    elif missing == 'one':
        pts = pts[~below | (pts[:, 1] > 25.)]
    elif missing == 'wall':
        pts[below, 1] = 25. + 22.*np.sign(pts[below, 1]-25.)
        assert not any(side_hex.slope_views(pts-[610, 25, 0], np.zeros(len(pts), int), 'H1'))
    n = 1 if missing == 'single_view' else 3
    e = cad._estimate(np.vstack([pts]*n), np.repeat(np.arange(n), len(pts)), v, P, False)
    assert not e.ok and e.reason != side_hex.CONFIRMED
    if missing != 'wall':
        assert e.reason == side_hex.UNCERTAIN


def test_front_30_confident_scene_ends_without_extra_motion(tmp_path):
    node = estimator()
    stages = ('start', 'left', 'right', 'tilt30', 'finish')
    for i, (stage, side) in enumerate(zip(stages, (0, 1, -1, 0, 0))):
        v = render(side, detail=True, extra=stage if stage in mv.EXTRA else None)
        result = request(node, v, i, stage)
        if stage == 'tilt30':
            assert result['followups'] == [] and not result['entries']
    assert result['stages'] == list(stages) and not result['registration_error']
    assert '정면 30°' in result['report'] and '윗면 ΔZ' in result['report']
    assert {o['code'] for o in result['entries'] if o['accepted']} == {'H2', 'B6', 'C1'}
    node.cad.directory = tmp_path
    saved = node.cad.save_multiview(None, Trigger.Response())
    assert saved.success
    assert {e.code for e in replay(saved.message) if e.ok} == {'H2', 'B6', 'C1'}


@pytest.mark.parametrize('depth_error,followups', [
    (.009, ['overhead480']), (.028, ['tilt45', 'overhead480'])])
def test_box_error_and_truncated_cylinder_select_views_and_replay(tmp_path, depth_error, followups):
    node = estimator()
    node.scan_floor = True
    parts = [('B4/width', .590, -.080, .1), ('C3', .728, -.032, 0.), ('H3', .595, .11, .5)]
    stages = ['start', 'left', 'right', 'tilt30', *followups, 'finish']
    node.cad.multi_front, node.cad.calibration = True, None
    fixed = render(1, detail=True, objects=parts)
    fixed.cloth = fixed.points()[..., 2] < P.table_z+.005
    t = 10*(len(stages)-1)+1
    node.cad.fixed_burst = Mock(return_value=(fixed, [t-.28, t-.21, t-.14, t-.07, t]))
    for i, key in enumerate(stages):
        v = render({'left': 1, 'right': -1}.get(key, 0), detail=True,
                   objects=parts, extra=key if key in mv.EXTRA else None)
        xyz = v.points()
        v.cloth = xyz[..., 2] < P.table_z+.005
        if key == 'tilt30':
            # Only the larger B4 depth error requires a second oblique view.
            box = (np.linalg.norm(xyz[..., :2]-[.590, -.080], axis=2) < .055) & ~v.cloth
            v.depth[box] -= depth_error
        payload = request(node, v, i, key)
        if key == 'tilt30':
            assert payload['followups'] == followups
        if key in mv.EXTRA:
            assert not payload['entries']
    assert not payload['registration_error'] and payload['stages'] == stages
    assert ('정면 45°' in payload['report']) == ('tilt45' in followups)
    assert '480 mm' in payload['report']
    objects = node.objects.publish.call_args.args[0]
    _, _, ids, err = task_scene(objects, node.cad.cloud.publish.call_args.args[0])
    assert not err and set(ids) == {0, 1, 2, 3, 4, *(mv.EXTRA[k].cloud_id for k in followups)}
    expected = {'H3', 'C3'} if 'tilt45' in followups else {'H3', 'C3', 'B4'}
    assert {o.code for o in objects.objects if o.accepted} == expected
    c3, = [e for e in payload['entries'] if e['code'] == 'C3']
    assert c3['consensus']['anchor'] == 480
    assert c3['consensus']['original'] in mv.supplement.CROPPED
    assert c3['consensus']['votes'] == ['tilt30', *followups]
    node.cad.directory = tmp_path
    saved = node.cad.save_multiview(None, Trigger.Response())
    assert saved.success
    with np.load(saved.message, allow_pickle=False) as s:
        assert list(s['stages']) == stages
        for key in ('tilt30', *followups):
            assert s[key+'_cloth'].shape == s[key+'_depth'].shape
            assert len(s[key+'_stamps']) == 5
        damaged = dict(s, stages=stages[:-2]+['tilt30', 'finish'])
        with pytest.raises(ValueError, match='순서'):
            mv.replay_views(damaged, P, W, {})
    results = {e.code: e for e in replay(saved.message, scan_floor=False) if e.code}
    assert results['H3'].ok
    assert results['C3'].ok and results['C3'].consensus['anchor'] == 480
    box = results['B4']
    if 'tilt45' in followups:
        assert not box.ok and box.reason == mv.supplement.DISAGREEMENT
        assert box.extra['tilt45']['fraction'] > .95
        assert box.extra['tilt30']['fraction'] < .70
    else:
        assert box.ok and box.shape == 'box'
        assert box.extra['tilt30']['fraction'] >= .70


@pytest.mark.parametrize('bad', ['yaw', 'roll', 'position', 'order', 'time'])
def test_supplement_pose_and_sequence_rejection(bad):
    start = mv.Sample(render(0, detail=True), None, (.8, .9, 1.), 10**9)
    v = render(0, detail=True, extra='tilt30')
    sample = mv.Sample(v, None, (1.8, 1.9, 2.), 2*10**9)
    history = [start, start, start]
    mv.validate('tilt30', sample, history)
    stage = 'tilt30'
    if bad == 'yaw':
        from scipy.spatial.transform import Rotation
        v.rotation = Rotation.from_euler('z', 20, degrees=True).as_matrix() @ v.rotation
    elif bad == 'roll':
        v.rotation = v.rotation @ np.diag([-1, -1, 1])
    elif bad == 'position':
        v.translation[1] += .006
    elif bad == 'order':
        stage = 'tilt45'
    else:
        sample.stamps, sample.stamp_ns = (90., 91., 92.), 92*10**9
    with pytest.raises(ValueError):
        mv.validate(stage, sample, history)


def test_supplement_veto_is_per_object_and_never_replaces_held_pose():
    from pbl_perception import supplement

    v = render(0, detail=True, objects=[('B4', .610, .025, .2)])
    e, = cad.detect_cad(v, P, W)
    assert e.ok
    pts = cad._cloud(v, P, W, None)
    original = e.center.copy()
    supplement.verify(e, {'tilt30': pts, 'tilt45': pts+[0., 0., 8.]}, P.table_z)
    assert e.ok and e.extra['tilt45']['fraction'] >= .70
    supplement.verify(e, {'tilt30': pts, 'tilt45': pts+[0., 0., 22.]}, P.table_z)
    assert not e.ok and e.reason == supplement.DISAGREEMENT
    supplement.verify(e, {'tilt30': pts, 'tilt45': pts}, P.table_z)
    assert not e.ok
    np.testing.assert_array_equal(e.center, original)
    e, = cad.detect_cad(v, P, W)
    supplement.verify(e, {'tilt30': pts[:30]}, P.table_z)
    assert not e.ok and e.reason == supplement.MISSING
    assert supplement.followups([e]) == ('tilt45',)
    e.center[0] = .71
    assert supplement.followups([e]) == ('tilt45', 'overhead480')
    assert supplement.followups([NS(reason='unconfirmed side surface')]) == ()
    assert supplement.followups([NS(reason=side_box.AMBIGUOUS)]) == ('tilt45',)
    assert supplement.followups([NS(reason='outside 425 mm scan region')]) == ('overhead480',)


@pytest.fixture(scope='module')
def edge_scene():
    # A complete 480 mm observation of three upright parts and a horizontal box.
    # Preserve the real camera poses. Only the final exposure may promote a fit.
    parts = [('B4/width', .59, -.08, .1), ('C3', .728, -.032, 0.),
             ('B4', .730, .133, -.04), ('H3', .595, .11, .5)]
    seq = mv.Sequence()
    for i, key in enumerate(('start', 'left', 'right', 'tilt30', 'tilt45', 'overhead480', 'finish')):
        view = render({'left': 1, 'right': -1}.get(key, 0), detail=True,
                      objects=parts, extra=key if key in mv.EXTRA else None)
        t = 10*i + 1
        res, batch = seq.capture(key, view, (t-.1, t-.05, t), t*10**9, P, W, {}, replay=True)
        if key in mv.EXTRA:
            assert not res
    return batch


def test_two_boxes_on_different_faces_keep_separate_identities(edge_scene):
    from pbl_perception import cad_viewer
    objects = mv.reconstruct(edge_scene, P, W, {})
    assert sorted(e.code for e in objects if e.ok) == ['B4', 'B4', 'C3', 'H3']
    side, upright = sorted((e for e in objects if e.ok and e.code == 'B4'), key=lambda o: o.center[0])
    assert side.shape == 'box' and side.grip == .066 and side.center[0] < .6
    assert upright.consensus['anchor'] == 480 and upright.center[0] > .72
    assert '480 mm' in cad_viewer.reason(upright)
    assert 0 < upright.roi[1] < 10  # clipped final image, not the 480 mm pixel box
    assert upright.mask.shape == (upright.roi[3]-upright.roi[1], upright.roi[2]-upright.roi[0])
    assert any(e.ok and e.code == 'H3' and e.consensus['anchor'] == 425 for e in objects)


@pytest.mark.parametrize('bad', ['absent', 'unconfirmed', 'wrong_part', 'duplicate', 'shift',
                                 'height', 'yaw', 'side', 'no_front', 'no_current_support'])
def test_480_never_promotes_without_consistent_evidence(edge_scene, bad):
    from copy import copy
    samples = [copy(s) for s in edge_scene]
    for sample in samples[3:-1]:
        sample.estimates = [copy(o) for o in sample.estimates]
    near = samples[-2]
    obj, = [o for o in near.estimates if o.code == 'B4' and o.ok and o.center[0] > .72]
    if bad == 'absent':
        del samples[-2]
    elif bad == 'unconfirmed':
        obj.ok = False
    elif bad == 'wrong_part':
        obj.code = 'B3'
    elif bad == 'duplicate':
        near.estimates.append(copy(obj))
    elif bad == 'shift':
        obj.center = obj.center+[.023, 0., 0.]
    elif bad == 'height':
        obj.center = obj.center+[0., 0., .023]
    elif bad == 'yaw':
        obj.yaw += np.radians(20.)
    elif bad == 'side':
        obj.ok, obj.reason = False, side_box.CONFIRMED
    elif bad == 'no_front':
        for sample in samples[3:5]:
            sample.estimates = [o for o in sample.estimates if o.code != 'B4']
    else:
        # Remove most of the visible patch in BOTH vertical images. A stable
        # scene and two good oblique exposures are insufficient on their own.
        for sample in [samples[0], samples[-1]]:
            p = sample.points
            sample.points = p[~((p[:, 0] > 686) & (p[:, 1] > 85))]
    results = mv.reconstruct(samples, P, W, {}, diagnostic=True)
    assert not any(o.ok and o.code == 'B4' and o.center[0] > .72 for o in results)
    assert any(o.ok and o.code == 'H3' for o in results)


def test_conflicting_independent_code_blocks_even_a_strong_primary(edge_scene):
    from copy import copy
    samples = [copy(s) for s in edge_scene]
    samples[3].estimates = [copy(o) for o in samples[3].estimates]
    good, = [o for o in samples[3].estimates if o.code == 'H3' and o.ok]
    good.code = 'C3'
    results = mv.reconstruct(samples, P, W, {})
    held, = [e for e in results if e.code == 'H3']
    assert not held.ok and held.reason == mv.consensus.CONFLICT
    assert any(o.ok and o.code == 'C3' for o in results)


@pytest.fixture(scope='module')
def upright_h2_scene():
    seq = mv.Sequence()
    stages = ('start', 'left', 'right', 'tilt30', 'tilt45', 'overhead480', 'finish')
    for i, stage in enumerate(stages):
        side = {'left': 1, 'right': -1}.get(stage, 0)
        view = render(side, wide=True, objects=[('H2', .737, .015, .20)],
                      extra=stage if stage in mv.EXTRA else None)
        t = 10*i + 1
        _, samples = seq.capture(stage, view, (t-.1, t-.05, t), t*10**9, P, W, {}, replay=True)
    return samples


@pytest.mark.parametrize('wrong_pose,anchor', [('near', 585), ('primary', 480), ('near_no_wall', None)])
def test_h2_overhead_yaw_conflict_rechecked_against_both_walls(upright_h2_scene, monkeypatch,
                                                            wrong_pose, anchor):
    turn = np.radians(20.61)
    samples = list(upright_h2_scene)
    if wrong_pose.startswith('near'):
        near = samples[-2]
        h2, = [o for o in near.estimates if o.ok and o.code == 'H2']
        samples[-2] = replace(near, estimates=[replace(h2, yaw=h2.yaw+turn)])
        if wrong_pose == 'near_no_wall':
            resolve = mv.consensus._resolve_h2_yaw

            def resolve_without_right_wall(primary, near, samples, pts, ids, clouds, table):
                left_and_top = ids != 2
                return resolve(primary, near, samples, pts[left_and_top], ids[left_and_top], clouds, table)

            monkeypatch.setattr(mv.consensus, '_resolve_h2_yaw', resolve_without_right_wall)
    else:
        original = cad._estimate

        def estimate(points, ids, *args, **kwargs):
            obj = original(points, ids, *args, **kwargs)
            if obj.ok and obj.code == 'H2' and np.max(ids) == 2:
                obj.yaw += turn
            return obj

        monkeypatch.setattr(cad, '_estimate', estimate)
    h2, = [o for o in mv.reconstruct(samples, P, W, {}) if o.code == 'H2']
    if anchor is None:
        assert not h2.ok and h2.reason == mv.consensus.CONFLICT
        return
    assert h2.ok, (h2.reason, h2.consensus)
    assert h2.consensus['anchor'] == anchor
    assert h2.consensus['checked_yaw_deg'] > cad.VIEW_YAW_TOLERANCE_DEG
    assert abs(cad.wrap(h2.yaw-.20, np.pi/3)) < np.radians(5.)


@pytest.mark.parametrize('conflict', [False, True])
def test_clipped_primary_uses_480_rim_and_oblique_surface_without_oblique_size(edge_scene, conflict):
    from copy import copy
    samples = [copy(s) for s in edge_scene]
    for sample in samples[3:5]:
        sample.estimates = [copy(o) for o in sample.estimates]
        for o in sample.estimates:
            if o.code == 'C3':
                o.ok, o.reason = False, 'measured dimensions outside catalog tolerance'
                o.width = .041
                if conflict:
                    o.center = o.center+[0., 0., .022]
    obj, = [o for o in mv.reconstruct(samples, P, W, {}) if o.code == 'C3']
    assert obj.ok == (not conflict)
    if obj.ok:
        assert obj.consensus['anchor'] == 480
        assert obj.consensus['surface_views']
        assert obj.width == pytest.approx(.072, abs=.008)


@pytest.mark.parametrize('dz,expected', [(5.4, True), (20., True), (20.1, False)])
def test_cross_view_centre_and_height_use_inclusive_mm_limit(dz, expected):
    e = NS(code='C3', shape='cylinder', center=np.array([.610, .0, .095]), cad=[object()],
           ok=True, reason='', yaw=0.)
    other = NS(**vars(e))
    other.center = e.center + [.020, 0., dz/1000]
    sample = NS(stage='tilt30', estimates=[other])
    mv.consensus.decide(e, [None, None, None, sample, None], None, None, {}, P.table_z)
    assert e.ok == expected and e.consensus['xy_mm'] == pytest.approx(20.)
    assert e.consensus['z_mm'] == pytest.approx(dz)


@pytest.mark.parametrize('code,stage', [('B4', 'tilt30'), ('B4', 'overhead480'), ('H3', 'overhead480')])
@pytest.mark.parametrize('deg,accepted', [(7.09, True), (10., True), (10.01, False)])
def test_independent_object_yaw_limit(code, stage, deg, accepted):
    e = NS(code=code, shape=cad.CATALOG[code].shape, center=np.array([.610, 0., .055]),
           cad=[object()], ok=True, reason='', yaw=0.)
    other = NS(**vars(e))
    other.yaw = np.radians(deg - (90. if code == 'B4' else 60.))
    sample = NS(stage=stage, estimates=[other])
    mv.consensus.decide(e, [None, None, None, sample, None], None, None, {}, P.table_z, anchor=585)
    assert e.ok == accepted and e.consensus['checked_yaw_deg'] == pytest.approx(deg)
    assert f'회전 차이 {deg:.2f}° (한도 10°)' in mv.supplement.vote_summary(e.consensus)


def test_surface_threshold_is_inclusive_and_separate_from_registration():
    assert cad.STL_TOLERANCE_MM == 10.
    assert mv.MATCH_MM == mv.MAX_SHIFT == 20.
    d = np.array([2., 4.1, 10., 10.01])
    fit = cad._score('C3', np.zeros(2), 0., 0., d, np.array([0, 0, 1, 1]), d < 0, 0.)
    assert fit.per_view == (1., .5)
    assert fit.inliers == .75
    assert not cad._good_surface(fit, P)  # The second view lacks support.
    good = replace(fit, score=3., median=10., per_view=(1., .70))
    assert cad._good_surface(good, P)
    assert not cad._good_surface(replace(good, median=10.01), P)
    assert not cad._good_surface(replace(good, inliers=.64), P)


def test_supplemental_and_fixed_surface_use_ten_mm():
    part = NS(code='C3', shape='cylinder', center=np.array([.610, 0., .095]), height=.110, yaw=0.)
    pts = np.tile([610., 0., 120.], (100, 1))
    pts[70:, 2] += .1
    result = mv.supplement.surface(part, pts, P.table_z)
    assert result['fraction'] == pytest.approx(.70)


def test_one_overhead_fit_cannot_validate_two_clusters():
    items = [NS(code='B4', center=np.array([x, .13, .06]), ok=True, reason='',
                consensus={'anchor': 480}) for x in (.725, .730, .6)]
    mv.consensus.check_unique(items)
    assert [o.ok for o in items] == [False, False, True]
