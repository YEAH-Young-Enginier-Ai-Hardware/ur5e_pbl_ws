
import numpy as np
import open3d as o3d
import pytest
from std_msgs.msg import Header

from pbl_perception import cad, front_calibration as cal
from pbl_perception.cad_runtime import add_stl, cloud_message, matched_frames
from pbl_perception.catalog import CATALOG, yaw_symmetry
from pbl_perception.geometry import Params, wrap
from pbl_perception.object_node import ObjectEstimator
from pbl_perception.segmentation import Workspace

W = Workspace(.46, .85, -.27, .27)
P = Params(table_z=-.015, min_top_area=.0011)


def render(objects, front=False, *, wrist_z=.64):
    # Orthogonal wrist, oblique fixed view. Render nearest surfaces, including occlusion.
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    for code, x, y, yaw in objects:
        _, verts = cad.model(code)
        v = verts.copy()/1000
        v[:, :2] = v[:, :2] @ cad.rotation(yaw).T
        v += [x, y, P.table_z]
        scene.add_triangles(v.astype('f'), np.arange(len(v), dtype='uint32').reshape(-1, 3))
    k = (560., 560., 240., 160.)
    t = np.array([1.084, 0., .501]) if front else np.array([.655, 0., wrist_z])
    axis = np.array([.655, 0., P.table_z])-t
    axis /= np.linalg.norm(axis)
    u = np.array([0., 1., 0.])
    r = np.stack([u, np.cross(axis, u), axis], axis=1)
    yy, xx = np.indices((320, 480))
    dirs = np.stack([(xx-240)/560, (yy-160)/560, np.ones_like(xx)], axis=-1) @ r.T
    rays = np.concatenate([np.broadcast_to(t, dirs.shape), dirs], axis=2)
    z = scene.cast_rays(rays.astype('f'), nthreads=1)['t_hit'].numpy()
    z = np.minimum(z, (P.table_z-t[2])/dirs[..., 2])
    return cad.View(z, k, r, t)


def close_view(bias=.0038):
    v = render([('C4', .655, 0., 0.)], wrist_z=.330)
    v.translation[2] += bias
    return v


@pytest.mark.parametrize('hole_mm', [0, 17])
def test_ambiguous_h2_is_refit_after_floor_correction(hole_mm):
    # Reported near reading: 53.47 mm over global table, local floor +3.38 mm.
    from pbl_perception.cad_viewer import close_detail
    v = render([('H2', .655, 0., .17)], wrist_z=.3262)
    v.translation[2] += .00338
    v.depth[v.depth < .32] -= .00009
    y, x = np.indices(v.depth.shape)
    v.depth[np.hypot(y-160, x-240) < hole_mm*.001*560/.2912] = 0.
    raw, = cad.detect_cad(v, P, W)
    assert not raw.ok and [fit.code for fit in raw.cad[:2]] == ['H2', 'B3']
    corrected, = cad.detect_cad(v, P, W, close=True)
    info = corrected.close
    assert info['raw_gap'] < cad.MIN_FIT_GAP <= info['gap']
    assert info['raw_height_mm'] == pytest.approx(53.47, abs=.01)
    assert info['offset_mm'] == pytest.approx(3.38, abs=.01)
    assert corrected.height == pytest.approx(.05009, abs=.00001)
    assert corrected.code == 'H2' and corrected.cad[0].median < .2
    assert 'C2' not in info['top_iou']
    assert '윗면 겹침률' in close_detail(None, corrected)
    if hole_mm:
        assert info['top_iou']['H2'] < cad.MIN_TOP_IOU
        assert not corrected.ok and corrected.reason == 'insufficient close top agreement'
    else:
        assert info['top_iou']['H2'] - info['top_iou']['B3'] > cad.MIN_TOP_LEAD
        assert corrected.ok


def test_clear_hexagon_with_no_floor_is_not_promoted():
    v = render([('H2', .655, 0., .17)], wrist_z=.3262)
    v.translation[2] += .00338
    v.depth[v.depth > .32] = 0.
    obj, = cad.detect_cad(v, P, W, close=True)
    assert not obj.ok and obj.reason == 'insufficient local floor coverage'
    assert obj.close['offset_mm'] == 0.


@pytest.mark.parametrize('bias', [.0038, -.0038, 0.])
def test_close_only_compensates_independent_support(bias, tmp_path):
    from pbl_perception.cad_replay import replay
    v = close_view(bias)
    before, after = {}, {}
    raw, = cad.detect_cad(v, P, W, debug=before)
    corrected, = cad.detect_cad(v, P, W, debug=after, close=True)
    if bias:
        assert not raw.ok and raw.reason == 'poor 3D surface agreement'
    assert not hasattr(raw, 'close')
    assert corrected.ok and corrected.code == 'C4'
    assert corrected.close['offset_mm'] == pytest.approx(bias*1000, abs=.01)
    np.testing.assert_allclose(corrected.center, [.655, 0., .030], atol=.001)
    np.testing.assert_allclose(before['cloud']-after['cloud'],
                               np.tile([0., 0., bias], (len(after['cloud']), 1)), atol=1e-6)
    assert v.translation[2] == .330+bias and P.table_z == -.015
    path = tmp_path/'close.npz'
    np.savez(path, **vars(v), close=True)
    assert replay(path)[0].ok
    assert replay(path, close=False)[0].ok == raw.ok


@pytest.mark.parametrize('problem', ['missing', 'uneven', 'too_high', 'wrong_part_height', 'far'])
def test_close_never_snaps_a_surface_to_the_catalog(problem):
    v = close_view(.007 if problem == 'too_high' else 0.)
    if problem == 'missing':
        v.depth[v.depth > .32] = 0
    if problem == 'uneven':
        v.depth[:, :210][v.depth[:, :210] > .32] += .005
    if problem == 'wrong_part_height':
        v.depth[v.depth < .32] -= .004
    if problem == 'far':
        v = render([('C4', .655, 0., 0.)])
    obj, = cad.detect_cad(v, P, W, close=True)
    assert not obj.ok
    if problem == 'wrong_part_height':
        assert obj.close['floor_mm'] == pytest.approx(0., abs=.01)
        assert obj.height == pytest.approx(.049, abs=.0001)
        assert obj.reason in ('ambiguous 3D fit', 'poor 3D surface agreement')
        return
    assert {'uneven': 'uneven local floor', 'missing': 'insufficient local floor coverage',
            'too_high': 'local floor offset exceeds 5 mm',
            'far': 'invalid close view distance or tilt'}[problem] == obj.reason


def test_close_ignores_off_axis_neighbour_and_refuses_dual_correction():
    v = render([('C4', .655, 0., 0.), ('C1', .655, .098, 0.)], wrist_z=.33)
    v.translation[2] += .0038
    observations = cad.detect_cad(v, P, W, close=True)
    assert any(e.code == 'C4' and e.ok for e in observations)
    assert any(e.code == 'C1' and not hasattr(e, 'close') for e in observations)
    with pytest.raises(ValueError, match='wrist-only'):
        cad.detect_cad(v, P, W, v, close=True)


def test_close_service_keeps_raw_capture_and_matches_cloud_and_object_stamps():
    import json
    from unittest.mock import Mock
    from std_srvs.srv import Trigger
    from pbl_perception.cad_runtime import CadRuntime

    view = close_view()
    raw_depth = view.depth.copy()
    frame = dict(header=Header(frame_id='camera'), intrinsics=view.intrinsics,
                 stamps=[10., 9.93, 9.86, 9.79, 9.72])
    frame['header'].stamp.sec = 10
    node = ObjectEstimator.__new__(ObjectEstimator)
    node.world, node.detector, node.debug_image = 'world', 'cad_wrist', False
    node.params, node.workspace = P, W
    node.get_logger, node.objects, node.markers = Mock(), Mock(), Mock()
    node.capture = lambda: (frame, view.depth, view.rotation, view.translation, 5)
    node.cad = CadRuntime.__new__(CadRuntime)
    node.cad.node, node.cad.dual, node.cad.cloud = node, False, Mock()
    normal = node.on_detect(None, Trigger.Response())
    assert normal.message.startswith('0/1') and not node.cad.snapshot['close']
    response = node.on_detect(None, Trigger.Response(), close=True)
    payload = json.loads(response.message)
    objects = node.objects.publish.call_args.args[0]
    assert objects.header == node.cad.cloud.publish.call_args.args[0].header
    assert objects.header.frame_id == 'world' and objects.objects[0].accepted
    assert payload['stamp_ns'] == 10_000_000_000 and payload['oldest_ns'] == 9_720_000_000
    assert payload['report'].startswith('1/1') and payload['entries'][0]['accepted']
    assert payload['entries'][0]['close']['offset_mm'] == pytest.approx(3.8, abs=.01)
    assert node.cad.snapshot['close']
    np.testing.assert_array_equal(node.cad.snapshot['depth'], raw_depth)


@pytest.mark.parametrize('code', list(CATALOG))
def test_dual_mesh(code):
    parts = [(code, .65, .0, .39)]
    debug = {}
    estimates = cad.detect_cad(render(parts), P, W, render(parts, True), debug)
    assert len(estimates) == 1
    e = estimates[0]
    assert e.ok and e.code == code, (cad.summary(e), e.reason)
    assert abs(wrap(e.yaw-.39, yaw_symmetry(code))) < .12
    np.testing.assert_allclose(e.center, [.65, 0., P.table_z+CATALOG[code].height], atol=.003)
    assert ObjectEstimator.to_message(e).accepted
    header = Header(frame_id='world')
    markers = ObjectEstimator.to_markers(header, [])
    add_stl(markers, header, estimates, P.table_z)
    assert len(markers.markers[1].points) == len(cad.model(code)[1])
    msg = cloud_message(header, debug['cloud'], debug['view_ids'])
    assert msg.width*16 == len(msg.data)
    assert set(np.frombuffer(msg.data, dtype='<u4')[3::4]) == {0x48D8FF, 0xFFB341}


def test_close_objects_and_occlusion():
    parts = [('C1', .64, .065, 0.), ('B6', .64, -.065, .2)]
    ee = cad.detect_cad(render(parts), P, W, render(parts[:1], True))
    assert [e.code for e in ee if e.ok] == ['C1']
    assert any('fixed view' in e.reason for e in ee)
    pair = [('B4', .65, .033, 0.), ('B4', .65, -.033, 0.)]
    assert not any(e.ok for e in cad.detect_cad(render(pair), P, W))


def test_stale_duplicate_or_missing_depth_is_not_reused():
    stamps = [2., 2.07, 2.14]
    frames = [(s+.02, i) for i, s in enumerate(stamps)]
    assert matched_frames(stamps, frames, 2.2, .5) == [0, 1, 2]
    for bad in [frames[:2], [(2.035, 0)]*3, [(1., 0)], []]:
        with pytest.raises(ValueError):
            matched_frames(stamps, bad, 2.2, .5)
    with pytest.raises(ValueError):
        matched_frames(stamps, frames, 4., .5)


def test_bad_inputs_and_blank():
    v = render([('C1', .66, .0, 0.)])
    black = cad.View(np.zeros_like(v.depth), v.intrinsics, v.rotation, v.translation)
    assert cad.detect_cad(black, P, W) == []
    with pytest.raises(ValueError):
        cad.detect_cad(v, P, W, black)
    with pytest.raises(ValueError):
        cad.View(v.depth, v.intrinsics, np.zeros((3, 3)), v.translation).points()


def test_board_and_validation():
    target = cal.board()
    k = np.array([[1100., 0., 640.], [0., 1100., 360.], [0., 0., 1.]])
    d = np.zeros(5)
    image = np.pad(target.generateImage((840, 600)), ((60, 60), (220, 220)), constant_values=255)
    assert len(cal.detect(image, k, d)[1]) == 24
    xyz = target.getChessboardCorners().astype(float)
    camera = np.eye(4)
    camera[:3, :3] = np.diag([1., -1., -1.])
    camera[:3, 3] = [.7, .0, .7]
    samples = []
    for x, y in ((.5, .05), (.65, .05), (.52, -.18), (.65, -.18)):
        world = np.eye(4)
        world[:3, 3] = [x, y, 0.]
        fb = np.linalg.inv(camera) @ world
        px = cal.transform(xyz, fb) @ k.T
        samples.append(dict(k=k, d=d, size=np.array([1280, 720]), world_board=world, front_board=fb,
                            xyz=xyz, pixels=px[:, :2]/px[:, 2:]))
    rec = cal.solve(samples)
    np.testing.assert_allclose(rec['xyz'], camera[:3, 3], atol=1.e-5)
    samples[-1]['front_board'][0, 3] += .01
    with pytest.raises(ValueError, match='calibration failed'):
        cal.solve(samples)
    with pytest.raises(ValueError):
        cal.solve(samples[:3])
    with pytest.raises(ValueError):
        cal.load('')


def test_optical_tf_mismatch_blocks_fusion():
    from geometry_msgs.msg import Transform
    from pbl_perception.cad_runtime import verified_pose
    reference = dict(xyz=[1.084, 0., .501], quat_xyzw=[0., 0., 0., 1.])
    tr = Transform()
    tr.rotation.w = 1.
    tr.translation.x, tr.translation.z = 1.084, .501
    np.testing.assert_allclose(verified_pose(reference, tr)[1], reference['xyz'])
    tr.translation.x += .002
    with pytest.raises(ValueError, match='TF differs'):
        verified_pose(reference, tr)
    tr.translation.x = 1.084
    tr.rotation.y = .005
    with pytest.raises(ValueError, match='TF differs'):
        verified_pose(reference, tr)
