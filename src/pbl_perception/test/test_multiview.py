"""Synthetic depth, actual catalog meshes, stamped service results. No robot."""
from dataclasses import replace
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import open3d as o3d
import pytest
from std_msgs.msg import Header
from std_srvs.srv import Trigger

from pbl_perception import cad, multiview as mv
from pbl_perception.cad_runtime import CadRuntime
from pbl_perception.cad_replay import replay
from pbl_perception.cad_viewer import task_scene
from pbl_perception.geometry import Params
from pbl_perception.object_node import ObjectEstimator
from pbl_perception.segmentation import Workspace

P = Params(table_z=-.015, min_top_area=.0011)
W = Workspace(.46, .85, -.27, .27)


def render(side, *, shifted=False, detail=False):
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    hexagon = ('H2', .555, .12, .2) if detail else ('H2', .775, -.111, .2)
    for code, x, y, yaw in [hexagon, ('B6', .665, .055, .1),
                            ('C1', .59 if shifted else .64, -.125, 0.)]:
        _, verts = cad.model(code)
        v = verts.copy()/1000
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
    k = np.array([1365.705, 1365.373, 989.267, 545.047])/2
    yy, xx = np.indices((540, 960))
    dirs = np.stack([(xx-k[2])/k[0], (yy-k[3])/k[1], np.ones_like(xx)], axis=-1) @ r.T
    rays = np.concatenate([np.broadcast_to(t, dirs.shape), dirs], axis=2)
    z = scene.cast_rays(rays.astype('f'), nthreads=1)['t_hit'].numpy()
    z = np.minimum(z, (P.table_z-t[2])/dirs[..., 2])
    view = cad.View(z, k, r, t)
    if not side and not detail:
        # Occlude the hexagon's perimeter and most of the box only from above.
        p = view.points()
        z[((p[..., 0]-.775)**2+(p[..., 1]+.111)**2 > .025**2) & (p[..., 0] > .72)] = 0
        z[(p[..., 1] > 0) & (p[..., 0] < .68)] = 0
    return view


@pytest.fixture(scope='module')
def views():
    top = render(0)
    return (top, render(1), render(-1), top)


def request(node, view, i):
    t = 10*i+1
    frame = dict(header=Header(frame_id='camera'), intrinsics=view.intrinsics,
                 stamps=[t, t-.07, t-.14, t-.21, t-.28])
    frame['header'].stamp.sec = t
    node.capture = lambda: (frame, view.depth, view.rotation, view.translation, 5)
    response = node.on_detect(None, Trigger.Response(), stage=mv.STAGES[i])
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


def test_four_view_snapshot_replay_and_missing_front(tmp_path):
    node = estimator()
    top = render(0, detail=True)
    frames = (top, render(1, detail=True), render(-1, detail=True), top)
    node.cad.multi_front, node.cad.calibration = True, None
    node.cad.fixed_burst = Mock(return_value=(frames[1], [30.72, 30.79, 30.86, 30.93, 31.]))
    for i, view in enumerate(frames):
        payload = request(node, view, i)
    node.cad.fixed_burst.assert_called_once()
    assert '고정 융합' in payload['report']
    objects = node.objects.publish.call_args.args[0]
    _, _, ids, err = task_scene(objects, node.cad.cloud.publish.call_args.args[0])
    assert not err and set(ids) == {0, 1, 2, 3}
    assert {o.code for o in objects.objects if o.accepted} == {'C1', 'H2', 'B6'}
    node.cad.directory = tmp_path
    path = node.cad.save_multiview(None, Trigger.Response()).message
    with np.load(path) as data:
        debug = {}
        mv.replay_views(data, P, W, debug)
        assert 3 in debug['view_ids']
        assert len(data['front_stamps']) == 5
    node.cad.fixed_burst.side_effect = ValueError('missing depth')
    for i, view in enumerate(frames):
        payload = request(node, view, i)
    assert '고정 제외' in payload['report']
    assert 'front_depth' not in node.cad.last_multiview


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


def test_diagnostic_capture_has_no_grasp_and_saves_four_raw_views(tmp_path, views):
    node = estimator()
    node.cad.directory = tmp_path
    for i, v in enumerate((*views[:3], render(0, shifted=True))):
        result = request(node, v, i)
    assert '공급 영역' in result['registration_error']
    assert '파지 차단' in result['report'] and 'ICP 이동량' not in result['report']
    assert not result['entries'] and not node.cad.sequence.samples
    objects = node.objects.publish.call_args.args[0]
    assert not objects.objects
    _, points, ids, err = task_scene(objects, node.cad.cloud.publish.call_args.args[0])
    assert not err and set(ids) == {0, 1, 2}
    saved = node.cad.save(None, Trigger.Response())
    assert saved.success
    with np.load(saved.message, allow_pickle=False) as data:
        assert 'shifts_mm' not in data
        debug = {}
        assert mv.replay_views(data, P, W, debug, diagnostic=True) == []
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
    np.testing.assert_allclose(mv._register(points, points+[0., 0., 2.5]), [0, 0, -2.5])
    for shift in ([0., 0., 5.], [50., 50., 0.]):
        with pytest.raises(ValueError):
            mv._register(points, points+shift)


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
