
from concurrent.futures import ThreadPoolExecutor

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


def test_noisy_floor_mask_is_repeatable_across_camera_workers():
    view = render([('B4', .61, .05, .2)])
    view.depth[:] += np.random.default_rng(348).normal(0., .003, view.depth.shape)
    view.depth[100:145, 100:150] -= .017

    def sample(_):
        debug = {}
        cad._cloud(view, P, W, debug, min_z=.016)
        return debug['above']

    with ThreadPoolExecutor(max_workers=2) as pool:
        masks = list(pool.map(sample, range(6)))
    assert masks[0].any()
    for mask in masks[1:]:
        np.testing.assert_array_equal(mask, masks[0])


def close_view(bias=.0038):
    v = render([('C4', .655, 0., 0.)], wrist_z=.330)
    v.translation[2] += bias
    return v


def test_local_scan_floor_is_per_part_preserves_world_and_replays(tmp_path):
    from pbl_perception.cad_replay import replay
    v = render([('C4', .655, -.11, 0.), ('C4', .655, .11, 0.)])
    # Two separate, uniformly supported objects with opposite local biases.
    v.cloth = v.depth > .64
    v.depth[:, :240] -= .0038
    v.depth[:, 240:] += .0035
    before = {}
    raw = cad.detect_cad(v, P, W, debug=before)
    v.scan_floor = True
    after = {}
    objects = cad.detect_cad(v, P, W, debug=after)
    assert len(objects) == len(raw) == 2
    assert all(e.ok and e.code == 'C4' for e in objects)
    np.testing.assert_allclose(before['cloud'], after['cloud'])
    for e, bias in zip(sorted(objects, key=lambda o: o.center[1]), (.0038, -.0035)):
        assert e.floor_info['offset_mm'] == pytest.approx(bias*1000, abs=.01)
        assert e.height == pytest.approx(.045, abs=.0001)
        assert e.center[2] == pytest.approx(P.table_z+.045+bias, abs=.0001)
        assert cad.applied_scan_floor(e) is e.floor_info
        assert '바닥' in cad.summary(e)
    path = tmp_path/'masked.npz'
    np.savez_compressed(path, **vars(v))
    assert sorted(e.floor_info['offset_mm'] for e in replay(path)) == pytest.approx([-3.5, 3.8], abs=.01)
    assert not any(hasattr(e, 'floor_info') for e in replay(path, scan_floor=False))


@pytest.mark.parametrize('sign', [-1., 1.])
def test_extended_floor_rejects_missing_conflicting_and_uneven_evidence(sign):
    xy = np.mgrid[-100:101:3, -100:101:3].reshape(2, -1).T
    def at(z):
        return np.column_stack((xy, np.full(len(xy), z*sign)))

    final, center, empty = at(6.), np.zeros(2), np.empty((0, 3))
    assert cad.local_floor(final, center)[1]
    assert cad.scan_datum(final, center, (at(5.5), at(5.), empty))[1] == ''
    assert cad.scan_datum(at(6.5), center, (final, empty, final))[1] == ''
    folded = final.copy()
    folded[xy[:, 0] < 0, 2] += 4.
    for shots in ((empty, final, final), (final, empty, empty), (at(5.), final, final),
                  (final, at(4.4), final), (at(6.6), final, final), (folded, final, final)):
        assert cad.scan_datum(final, center, shots)[1]
    for invalid in (folded, at(6.6), final[xy[:, 0] > 0]):
        assert cad.scan_datum(invalid, center, (final, final, final))[1]
    assert cad.scan_datum(at(4.), center, (at(4.), at(1.), empty))[1]


@pytest.mark.parametrize('problem', ['missing', 'wrinkle', 'too_high'])
def test_scan_without_reliable_cloth_keeps_raw_height(problem):
    v = render([('C4', .655, 0., 0.)])
    v.translation[2] += .006 if problem == 'too_high' else .0038
    v.cloth = v.depth > .64
    if problem == 'missing':
        v.cloth[:] = False
    if problem == 'wrinkle':
        v.depth[:, :200] -= .007
    raw, = cad.detect_cad(v, P, W)
    v.scan_floor = True
    obj, = cad.detect_cad(v, P, W)
    assert obj.floor_info['reason'] and obj.floor_info['offset_mm'] == 0.
    assert cad.applied_scan_floor(obj) is None
    assert '바닥' not in cad.summary(obj)
    assert (obj.height, obj.ok, obj.reason) == (raw.height, raw.ok, raw.reason)


def test_green_cloud_retains_obstacles_and_close_is_corrected_once():
    v = close_view()
    v.scan_floor = True
    v.cloth = v.depth > .32
    e, = cad.detect_cad(v, P, W, close=True)
    assert e.ok and e.close['offset_mm'] == pytest.approx(3.8, abs=.01)
    assert not hasattr(e, 'floor_info')
    v.cloth[:] = True
    d = {}
    blocked, = cad.detect_cad(v, P, W, debug=d)
    assert not blocked.ok and blocked.reason == 'raised green surface'
    assert not len(d['cloud']) and d['cloth_pixels'] > 0
    assert not d['above'].any()
    v.cloth = v.cloth[::2]
    with pytest.raises(ValueError, match='cloth mask'):
        cad.detect_cad(v, P, W)


def test_green_alignment_and_temporal_majority():
    from sensor_msgs.msg import Image
    from pbl_perception.object_node import aligned_cloth
    from pbl_perception.green_screen import fuse_cloth
    depth = Image(header=Header(frame_id='camera'), height=1, width=3)
    rgb = Image(header=Header(frame_id='camera'), height=1, width=3, step=9, encoding='rgb8',
                data=bytes([20, 160, 50, 10, 42, 20, 200, 200, 200]))
    valid = aligned_cloth(depth, rgb)
    np.testing.assert_array_equal(valid, [[True, False, False]])
    np.testing.assert_array_equal(fuse_cloth([valid, ~valid, valid, ~valid, valid]), valid)
    assert not fuse_cloth([valid, ~valid]).any()
    rgb.header.stamp.nanosec = 35000000
    with pytest.raises(ValueError, match='synchronised'):
        aligned_cloth(depth, rgb)
    rgb.header.stamp.nanosec = 0
    rgb.header.frame_id = 'wrong'
    with pytest.raises(ValueError, match='same optical frame'):
        aligned_cloth(depth, rgb)


def test_wrist_and_front_fuse_only_the_selected_rgbd_burst():
    from collections import deque
    from unittest.mock import Mock
    from geometry_msgs.msg import TransformStamped
    from rclpy.clock import ClockType
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image
    from pbl_perception.cad_runtime import CadRuntime

    node = ObjectEstimator.__new__(ObjectEstimator)
    node.world, node.detector, node.noise = 'world', 'cad_wrist', False
    node.cad_green, node.max_age, node.max_motion = True, 1.5, .002
    node.frames, node.frames_wanted = deque(), 5
    node.tf, node.get_clock = Mock(), Mock()
    node.get_clock.return_value.now.return_value = Time(seconds=1.4, clock_type=ClockType.ROS_TIME)
    node.tf.lookup_transform.return_value = TransformStamped()
    runtime = CadRuntime.__new__(CadRuntime)
    runtime.node, runtime.frames = node, deque()
    runtime.k, runtime.size = np.array([100., 100., 0., 0.]), (1, 1)
    runtime.calibration = dict(xyz=[0., 0., 0.], quat_xyzw=[0., 0., 0., 1.])
    for frame in ('camera_color_optical_frame', cal.FRONT):
        for i in range(6):
            header = Header(frame_id=frame)
            header.stamp.sec, header.stamp.nanosec = 1, 65000000*i
            depth = Image(header=header, width=1, height=1, encoding='16UC1',
                          step=2, data=(400+i).to_bytes(2, 'little'))
            rgb = Image(header=header, width=1, height=1, encoding='bgr8', step=3,
                        data=bytes([10, 160 if i >= 3 else 10, 10]))
            info = CameraInfo(header=header, width=1, height=1)
            info.k[0] = info.k[4] = 100.
            if frame == cal.FRONT:
                runtime.on_front(depth, info, rgb)
            else:
                node.on_frame(depth, info, colour=rgb)
    depth_image = depth
    frame, depth, _, _, _ = node.capture()
    assert frame['cloth'].item() and depth.item() == pytest.approx(.403)
    fixed, stamps = runtime.fixed_burst(frame['stamps'])
    assert fixed.cloth.item() and fixed.depth.item() == pytest.approx(.403)
    assert stamps == sorted(frame['stamps'])

    # Reset both live buffers without losing already verified multiview stages.
    from std_srvs.srv import Trigger
    from copy import deepcopy
    node.cad = runtime
    runtime.sequence = ['start']
    ack = node.begin_capture(None, Trigger.Response())
    assert ack.success and int(ack.message) == 1400000000
    assert not node.frames and not runtime.frames and runtime.sequence == ['start']
    for name in ('camera_color_optical_frame', cal.FRONT):
        for late in range(4):
            messages = [deepcopy(m) for m in (depth_image, info, rgb)]
            for index, msg in enumerate(messages):
                msg.header.frame_id = name
                msg.header.stamp = Time(nanoseconds=1400000000 if index == late else 1410000000).to_msg()
            if name == cal.FRONT:
                runtime.on_front(*messages)
                assert len(runtime.frames) == int(late == 3)
            else:
                node.on_frame(*messages[:2], colour=messages[2])
                assert len(node.frames) == int(late == 3)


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
    # A 3.8 mm bias now fits the 10 mm surface band. The close pass must
    # still measure the local floor and remove the bias independently.
    assert raw.ok and raw.code == 'C4'
    assert raw.cad[0].median == pytest.approx(abs(bias)*1000, abs=.01)
    assert raw.height == pytest.approx(.045+bias, abs=.0001)
    assert corrected.cad[0].median < .01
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
    # Keep the raw C4 fit so that the independent 5 mm floor limit is exercised.
    v = close_view(.0055 if problem == 'too_high' else 0.)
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


@pytest.mark.parametrize('green', [True, False])
def test_close_keeps_actual_arc_without_filling_empty_space(green):
    from pbl_perception.close_top import _clearance
    from pbl_perception.geometry import Estimate
    from pbl_perception.catalog import RESIDUAL_BOX

    obj = Estimate('cylinder', (0.,)*4, ok=True, code='C3',
                   center=np.array([.670, -.172, .095]), length=.072, width=.072, height=.110)
    obj.close = dict(targeted=True)
    # One connected depth component. The bounding box of this arc covers
    # the target axis even though the arc itself is outside the cylinder.
    angle = np.linspace(-np.pi/2, np.pi/2, 140)
    radii = np.array([.030, .046, .047])
    xyz = np.zeros((len(radii), len(angle), 3))
    xyz[:, :, 0] = .670 + radii[:, None]*np.cos(angle)
    xyz[:, :, 1] = -.172 + radii[:, None]*np.sin(angle)
    xyz[:, :, 2] = .075
    valid = np.ones(xyz.shape[:2], dtype=bool)
    cloth, face = np.full_like(valid, green), np.zeros_like(valid)
    cells = list(_clearance(xyz, valid, cloth, face, valid, obj, P, W, {}))
    assert obj.close['contained_points'] == len(angle)
    assert 1 < len(cells) <= 64 and sum(c.num_points for c in cells) == 2*len(angle)
    for cell in cells:
        assert cell.shape == RESIDUAL_BOX and not cell.ok
        delta = np.abs(cell.center[:2]-obj.center[:2]) - np.array([cell.length, cell.width])/2
        assert np.linalg.norm(np.maximum(delta, 0.)) > .036
    # Keep even a single point above the top. Never drop the whole cluster.
    xyz[0, 0, 2] = .113
    cells = list(_clearance(xyz, valid, cloth, face, valid, obj, P, W, {}))
    assert sum(c.num_points for c in cells) == 2*len(angle)+1
    assert max(c.center[2] for c in cells) == pytest.approx(.115)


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
    assert normal.message.startswith('1/1') and not node.cad.snapshot['close']
    assert 'within 10 mm 100.00%, per-view 10 mm 100.00%' in normal.message
    # RGB verification must not fall back to fitting the available depth.
    missing = node.on_detect(None, Trigger.Response(), close=True)
    assert not missing.success and 'green_screen' in missing.message
    frame['cloth'] = view.depth > .33
    response = node.on_detect(None, Trigger.Response(), close=True)
    assert response.success, response.message
    payload = json.loads(response.message)
    objects = node.objects.publish.call_args.args[0]
    assert objects.header == node.cad.cloud.publish.call_args.args[0].header
    assert objects.header.frame_id == 'world' and objects.objects[0].accepted
    assert payload['stamp_ns'] == 10_000_000_000 and payload['oldest_ns'] == 9_720_000_000
    assert payload['report'].startswith('1/1') and payload['entries'][0]['accepted']
    info = payload['entries'][0]['close']
    assert info['method'] == 'top_iou' and not info['targeted']
    assert info['top_iou']['C4'] >= cad.MIN_TOP_IOU
    assert node.cad.snapshot['close']
    np.testing.assert_array_equal(node.cad.snapshot['depth'], raw_depth)


@pytest.mark.parametrize('code', [code for code in CATALOG if CATALOG[code].shape == 'box'])
def test_box_icp_closest_xy_matches_all_mesh_poses(code):
    from pbl_perception import side_box
    rng = np.random.default_rng(43)
    for pose in ('', *side_box.poses(code)):
        scene, vertices = cad.model(code, pose) if pose else cad.model(code)
        bounds = vertices.max(axis=0)
        pts = rng.uniform([-75., -75., -10.], [75., 75., 120.], (2000, 3)).astype('f')
        expected = scene.compute_closest_points(pts, nthreads=1)['points'].numpy()
        # Float32 raycasting can snap to a triangle seam on a flat face.
        xy = cad._box_nearest_xy(pts, bounds)
        np.testing.assert_allclose(xy, expected[:, :2], atol=.01)
        exterior = (pts[:, 2] > bounds[2]) | (pts[:, 2] < 0)
        np.testing.assert_allclose(xy[exterior], np.clip(pts[exterior, :2], -bounds[:2], bounds[:2]))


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


@pytest.mark.parametrize(('code', 'height_error'), [('C1', -.003), ('C2', .005)])
def test_upright_cylinder_circular_top_resolves_lateral_box_fit(code, height_error):
    v = render([(code, .655, .0, 0.)])
    v.translation[2] += height_error
    obj, = cad.detect_cad(v, P, W)
    assert obj.ok and obj.code == code, cad.summary(obj)


@pytest.mark.parametrize(('stretch', 'height_error'), [(1.12, -.0025), (1.18, -.002)])
def test_winning_c1_ignores_lateral_box_gap_with_distorted_top(stretch, height_error):
    v = render([('C1', .655, .0, 0.)])
    fx, fy, cx, cy = v.intrinsics
    v.intrinsics = fx/stretch, fy, cx, cy
    v.translation[2] += height_error
    obj, = cad.detect_cad(v, P, W)
    assert obj.ok and obj.code == 'C1', cad.summary(obj)
    assert all(not fit.pose for fit in obj.cad)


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


def close_top_view(code, x=.655, y=0., yaw=.3):
    v = render([(code, x, y, yaw)], wrist_z=.33)
    v.cloth = v.depth > .335   # only the floor is green
    return v


def scan_reference(code, x, y, yaw):
    part = CATALOG[code]
    return dict(code=code, center=[x, y, P.table_z+part.height], yaw=yaw,
                length=part.length, width=part.width, height=part.height)


@pytest.mark.parametrize('code, dx, dy, turn', [
    ('B4', .005, -.004, 6.), ('B5', -.004, .003, -7.), ('C3', -.006, .004, 0.)])
def test_close_top_moves_scan_pose_onto_close_outline(code, dx, dy, turn):
    """The scan decides identity. The close outline corrects XY and yaw for the grasp."""
    import math
    x, y, yaw = .655, 0., .3
    v = close_top_view(code, x, y, yaw)
    reference = scan_reference(code, x-dx, y-dy, yaw-math.radians(turn))
    obj, = cad.detect_cad(v, P, W, close=True, top_only=True, reference=reference)
    info = obj.close
    assert obj.ok, obj.reason
    assert info['aligned'] and info['targeted'] and info['method'] == 'top_iou'
    assert info['top_iou'][code] >= cad.MIN_TOP_IOU and info['top_iou'][code] > info['scan_iou']
    assert np.hypot(*(obj.center[:2]-[x, y])) < .0012
    assert obj.center[2] == reference['center'][2]   # the scan keeps the top Z
    period = yaw_symmetry(code)
    if period:
        assert abs(wrap(obj.yaw-yaw, period)) < math.radians(1.)
    assert info['shift_mm'] == pytest.approx(np.hypot(*(obj.center[:2]-reference['center'][:2]))*1000)


@pytest.mark.parametrize('off, buffer, bound', [(.025, False, .015), (.018, True, .010)])
def test_close_top_never_moves_beyond_the_bound(off, buffer, bound):
    """Far from the scan is another object or a bad scan. Search only the bound and reject."""
    import math
    from pbl_perception import close_top
    x, yaw = .655, .3
    v = close_top_view('B4', x, 0., yaw)
    reference = dict(scan_reference('B4', x-off, 0., yaw), buffer=buffer)
    obj, *_ = cad.detect_cad(v, P, W, close=True, top_only=True, reference=reference)
    assert close_top.shift_limit(reference) == bound and obj.close['max_shift_mm'] == bound*1000
    assert obj.close['shift_mm'] <= bound*1000+1e-6
    assert abs(obj.close['turn_deg']) <= math.degrees(close_top.MAX_TURN)+1e-6
    assert np.hypot(*(obj.center[:2]-reference['center'][:2])) <= bound+1e-9
    assert not obj.ok and f'{cad.MIN_TOP_IOU:.0%}' in obj.reason


def test_close_top_reidentifies_a_scan_code_another_top_explains_better():
    """A B6 (60 x 60 x 110) scanned as a C3 (72 x 110) is grasped as B6, never as C3."""
    v = close_top_view('B6')
    obj, = cad.detect_cad(v, P, W, close=True, top_only=True, reference=scan_reference('C3', .655, 0., .3))
    assert obj.ok and obj.code == 'B6' and obj.shape == 'box'
    assert obj.close['reclassified'] == {'scan': 'C3', 'close': 'B6'}
    assert obj.close['top_iou']['B6'] - obj.close['top_iou']['C3'] >= cad.MIN_TOP_LEAD
    assert (obj.length, obj.width, obj.grip) == pytest.approx((.060, .060, .060))
    assert '판정 변경 C3 → B6' in cad.close_summary(obj)
    right, = cad.detect_cad(close_top_view('C3'), P, W, close=True, top_only=True,
                            reference=scan_reference('C3', .655, 0., .3))
    assert right.ok and right.close['top_iou']['C3']-right.close['top_iou']['B6'] >= cad.MIN_TOP_LEAD
    assert 'B6' in cad.close_summary(right) and '근접 정렬' in cad.close_summary(right)


@pytest.mark.parametrize('b2, c1, winner', [
    (.821, .815, 'B2'),  # Competition run, 0.6 percentage points apart.
    (.815, .821, 'C1'),
    (.821, .821, 'B2'),
    (.750, .749, 'B2'),
    (.749, .748, 'B2'),
    (.643, .725, 'B2'),
    (.600, .725, 'B2'),
    (.599, .725, None),
])
def test_close_top_selects_highest_overlap_even_for_small_leads(monkeypatch, b2, c1, winner):
    from pbl_perception import close_top, side_box

    view = close_top_view('C1')
    part = side_box.posed('B2', side_box.LENGTH)
    scan = dict(code='B2', pose=side_box.LENGTH, center=[.643, 0., P.table_z+part.height],
                yaw=0., length=part.length, width=part.width, height=part.height)

    def align(ref, face, camera, *, full_turn=False):
        return {'B2': b2, 'C1': c1}.get(ref['code'], .3), .009, 0., 0.

    monkeypatch.setattr(close_top, '_align', align)
    obj, _, _ = close_top._verify_rgb(view, scan)
    assert obj.close['top_iou']['B2 누움'] == b2
    assert obj.close['top_iou']['C1'] == c1
    if winner is None:
        assert not obj.ok and '60%' in obj.reason
        return
    assert obj.ok and obj.code == winner
    if winner == 'C1':
        assert obj.close['reclassified'] == {'scan': 'B2 누움', 'close': 'C1'}
        assert obj.shape == 'cylinder' and obj.grip == pytest.approx(.050)
    else:
        assert 'reclassified' not in obj.close
        assert obj.shape == side_box.LENGTH and obj.grip == pytest.approx(.042)


@pytest.mark.parametrize('buffer', [False, True])
def test_close_top_verifies_a_posed_lying_box(buffer):
    """B2 on its 45 x 42 mm end, 80 mm tall: the task grasps it as it stands."""
    import math
    from pbl_perception import side_box
    pose, x, y, axis = side_box.LENGTH, .655, 0., .3
    _, verts = cad.model('B2', pose)
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    v = verts.copy()/1000
    v[:, :2] = v[:, :2] @ cad.rotation(axis).T
    v += [x, y, P.table_z]
    scene.add_triangles(v.astype('f'), np.arange(len(v), dtype='uint32').reshape(-1, 3))
    view = render([], wrist_z=.33)
    t, r, k = view.translation, view.rotation, view.intrinsics
    yy, xx = np.indices(view.depth.shape)
    dirs = np.stack([(xx-k[2])/k[0], (yy-k[3])/k[1], np.ones_like(xx)], axis=-1) @ r.T
    rays = np.concatenate([np.broadcast_to(t, dirs.shape), dirs], axis=2)
    z = scene.cast_rays(rays.astype('f'), nthreads=1)['t_hit'].numpy()
    view.depth = np.minimum(z, (P.table_z-t[2])/dirs[..., 2]).astype('f')
    view.cloth = view.depth > .335
    part = side_box.posed('B2', pose)
    closing = side_box.closing_yaw('B2', pose, axis)
    reference = dict(code='B2', pose=pose, buffer=buffer,
                     center=[x+.004, y-.003, P.table_z+part.height], yaw=closing+math.radians(4),
                     length=part.length, width=part.width, height=part.height)
    obj, = cad.detect_cad(view, P, W, close=True, top_only=True, reference=reference)
    assert obj.ok, obj.reason
    assert obj.shape == pose and obj.grip == pytest.approx(.042)
    if buffer:
        assert set(obj.close['top_iou']) == {'B2 누움'}
        assert '버퍼 저장 모델 고정' in cad.close_summary(obj)
        assert 'reclassified' not in obj.close
        assert obj.center[2] == reference['center'][2]
    else:
        assert 'C1' in obj.close['top_iou']                   # the 80 mm tall rival
    assert np.hypot(*(obj.center[:2]-[x, y])) < .0015
    assert abs(wrap(obj.yaw-closing, math.pi)) < math.radians(1.5)


def test_close_top_turns_a_c1_scan_of_a_b2_on_its_end_into_that_box():
    """Real run, 2026-12-18: B2 standing on its 45 x 42 end was scanned as C1 (50 x 80)."""
    import math
    import time
    from pbl_perception import side_box
    pose, x, y, axis = side_box.LENGTH, .655, 0., .6
    _, verts = cad.model('B2', pose)
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    v = verts.copy()/1000
    v[:, :2] = v[:, :2] @ cad.rotation(axis).T
    v += [x, y, P.table_z]
    scene.add_triangles(v.astype('f'), np.arange(len(v), dtype='uint32').reshape(-1, 3))
    view = render([], wrist_z=.33)
    t, r, k = view.translation, view.rotation, view.intrinsics
    yy, xx = np.indices(view.depth.shape)
    dirs = np.stack([(xx-k[2])/k[0], (yy-k[3])/k[1], np.ones_like(xx)], axis=-1) @ r.T
    rays = np.concatenate([np.broadcast_to(t, dirs.shape), dirs], axis=2)
    z = scene.cast_rays(rays.astype('f'), nthreads=1)['t_hit'].numpy()
    view.depth = np.minimum(z, (P.table_z-t[2])/dirs[..., 2]).astype('f')
    view.cloth = view.depth > .335
    c1 = dict(code='C1', center=[x+.003, y, P.table_z+.082], yaw=0., length=.05, width=.05, height=.082)
    start = time.monotonic()
    obj, = cad.detect_cad(view, P, W, close=True, top_only=True, reference=c1)
    assert time.monotonic()-start < 5.
    assert obj.ok, obj.reason
    assert (obj.code, obj.shape) == ('B2', pose)
    assert obj.close['reclassified'] == {'scan': 'C1', 'close': 'B2 누움'}
    assert obj.close['identity'] == 'B2 누움' and obj.grip == pytest.approx(.042)
    assert np.hypot(*(obj.center[:2]-[x, y])) < .002
    assert abs(wrap(obj.yaw-side_box.closing_yaw('B2', pose, axis), math.pi)) < math.radians(2.)
    # The upright scan identity loses clearly to the square top.
    assert obj.close['top_iou']['B2 누움'] - obj.close['top_iou']['C1'] >= cad.MIN_TOP_LEAD


@pytest.mark.parametrize('height,included', [(.059, True), (.079, True), (.0589, False), (.0791, False)])
def test_close_top_candidate_height_limit(height, included):
    from pbl_perception import close_top
    scan = dict(code='B6', height=height)
    candidates = {close_top.identity(ref) for ref in close_top._candidates(scan)}
    assert ('H3 누움' in candidates) == included


def test_sloped_top_includes_all_prisms_even_for_an_upright_hex_scan():
    from pbl_perception import close_top
    scan = scan_reference('H3', .655, 0., .3)
    candidates = close_top._candidates(scan, sloped=True)
    assert [close_top.identity(ref) for ref in candidates] == ['H1 누움', 'H2 누움', 'H3 누움']


def test_sloped_top_rejects_weak_prisms_even_if_box_outline_matches(monkeypatch):
    from pbl_perception import close_top
    view = close_top_view('B3')
    scan = scan_reference('B3', .655, 0., .3)
    monkeypatch.setattr(close_top, 'top_flatness', lambda wrist, face: .48)
    monkeypatch.setattr(close_top, '_align', lambda ref, *args, **kwargs: (.749, 0., 0., 0.))
    obj, _, _ = close_top._verify_rgb(view, scan)
    assert obj.close['top_iou']['B3'] > cad.MIN_TOP_IOU
    assert not obj.ok and 'reclassified' not in obj.close


def lying_hex_view(code, x, y, axis):
    """Render the horizontal prism independently from the planned closing direction."""
    from pbl_perception import side_hex
    _, verts = cad.model(code)
    v = side_hex.from_stl(code, verts.copy())/1000
    v[:, :2] = v[:, :2] @ cad.rotation(axis).T
    v += [x, y, P.table_z]
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(v.astype('f'), np.arange(len(v), dtype='uint32').reshape(-1, 3))
    view = render([], wrist_z=.33)
    t, r, k = view.translation, view.rotation, view.intrinsics
    yy, xx = np.indices(view.depth.shape)
    dirs = np.stack([(xx-k[2])/k[0], (yy-k[3])/k[1], np.ones_like(xx)], axis=-1) @ r.T
    rays = np.concatenate([np.broadcast_to(t, dirs.shape), dirs], axis=2)
    z = scene.cast_rays(rays.astype('f'), nthreads=1)['t_hit'].numpy()
    view.depth = np.minimum(z, (P.table_z-t[2])/dirs[..., 2]).astype('f')
    view.cloth = view.depth > .335
    return view


@pytest.mark.parametrize('code,box_height', [('H1', None), ('H2', None), ('H3', None),
                                            ('H3', .064), ('H3', .061), ('H3', .055)])
def test_close_top_verifies_a_lying_hexagon_and_its_axis(code, box_height):
    import math
    from pbl_perception import side_box
    x, y, axis = .655, 0., .4
    view = lying_hex_view(code, x, y, axis)
    part = side_box.posed(code, side_box.HEX_SIDE)
    closing = axis + (math.pi/2 if code == 'H3' else 0.)
    reference = dict(code=code, pose=side_box.HEX_SIDE, center=[x+.004, y, P.table_z+part.height],
                     yaw=closing+math.radians(3), length=part.length, width=part.width, height=part.height)
    if box_height is not None:
        reference.update(code='B6', pose=side_box.WIDTH, height=box_height, length=.110, width=.060,
                         center=[x+.004, y, P.table_z+box_height])
    obj, = cad.detect_cad(view, P, W, close=True, top_only=True, reference=reference)
    assert obj.ok, obj.reason
    assert obj.shape == 'hex_side' and obj.close['identity'] == f'{code} 누움'
    assert obj.grip == pytest.approx({'H1': .070, 'H2': .050, 'H3': .069*2/math.sqrt(3)}[code])
    assert abs(wrap(obj.yaw-closing, math.pi)) < math.radians(1.5)
    if box_height is not None:
        assert obj.close['reclassified'] == {'scan': 'B6 누움', 'close': 'H3 누움'}
    scan_height = box_height or part.height
    assert obj.center[2] == pytest.approx(P.table_z + part.height, abs=.0001)
    assert obj.height == pytest.approx(part.height, abs=.0001)
    if box_height is not None:
        assert obj.close['hex_height']['scan_z'] == pytest.approx(P.table_z + scan_height)
        assert obj.close['hex_height']['top_z'] == pytest.approx(obj.center[2])
        assert obj.close['hex_height']['points'] >= 150
        assert 'slope_z' not in obj.close['hex_height']
        assert f'{code} 누움 높이 재검증' in cad.close_summary(obj)
    else:
        assert 'hex_height' not in obj.close
        assert f'{code} 누움 스캔 높이' in cad.close_summary(obj)
    assert reference['center'][2] == pytest.approx(P.table_z + scan_height)
    if code == 'H3':
        assert obj.width == pytest.approx(part.width, abs=.002)
        assert obj.width == max(obj.close['h3_width']['sections'])
    else:
        assert 'h3_width' not in obj.close
    assert {'H1 누움', 'H2 누움', 'H3 누움'} <= obj.close['top_iou'].keys()
    summary = cad.close_summary(obj)
    assert all(f"{c} {obj.close['top_iou'][c + ' 누움']:.1%}" in summary for c in ('H1', 'H2', 'H3'))
    assert np.hypot(*(obj.center[:2]-[x, y])) < .002
    # The outline alone matches a B3 top (72 x 58); the sloped top decides.
    assert obj.close['top_shape'] == 'sloped' and obj.close['top_flat'] < .75


@pytest.mark.parametrize('condition', ['noise', 'missing', 'too_low', 'too_high', 'uneven'])
def test_reclassified_h3_requires_measured_height(condition):
    from pbl_perception import side_box
    view = lying_hex_view('H3', .655, 0., 0.)
    scan = dict(code='B6', pose=side_box.WIDTH, center=[.655, 0., P.table_z+.055],
                yaw=np.pi/2, length=.110, width=.060, height=.055)
    xyz = view.points()
    flat = (np.abs(xyz[..., 0]-.655) < .044) & (np.abs(xyz[..., 1]) < .018)
    if condition == 'noise':
        view.depth[flat] += np.random.default_rng(35).normal(.002, .001, flat.sum())
        view.depth[flat & (np.indices(flat.shape)[0] % 19 == 0)] -= .025
    elif condition == 'missing':
        view.depth[flat & (xyz[..., 0] > .665)] = 0.
    elif condition == 'uneven':
        view.depth[flat & (xyz[..., 0] > .665)] -= .012
    else:
        view.depth[~view.cloth] += .014 if condition == 'too_low' else -.014
    obj, = cad.detect_cad(view, P, W, close=True, top_only=True, reference=scan)
    assert obj.close['reclassified']['close'] == 'H3 누움'
    if condition == 'missing':
        assert obj.ok, obj.reason
        assert obj.height == pytest.approx(.069, abs=.001)
        assert '양쪽 경사면' in cad.close_summary(obj)
    elif condition == 'noise':
        assert obj.ok, obj.reason
        assert obj.height == pytest.approx(.067, abs=.0004)
        msg = ObjectEstimator.to_message(obj)
        assert msg.pose.position.z == pytest.approx(P.table_z + msg.height)
    else:
        assert not obj.ok and '높이 재검증 실패' in obj.reason
        assert 'hex_height' not in obj.close
        assert obj.center[2] == pytest.approx(scan['center'][2])


@pytest.mark.parametrize('code', ['H1', 'H2', 'H3'])
def test_close_prism_keeps_scan_height_with_sparse_top_and_incomplete_slope(code, monkeypatch):
    from pbl_perception import close_top, side_box
    axis = .37
    view = lying_hex_view(code, .655, 0., axis)
    part = side_box.posed(code, side_box.HEX_SIDE)
    closing = side_box.closing_yaw(code, side_box.HEX_SIDE, axis)
    ref = dict(code=code, pose=side_box.HEX_SIDE, center=[.655, 0., P.table_z+part.height-.006],
               yaw=closing, length=part.length, width=part.width, height=part.height-.006)
    # One end has under 50% top coverage and the far slope lacks its
    # lower band. The remaining surface still identifies a lying prism.
    xyz = view.points()
    along, across = np.moveaxis((xyz[..., :2]-[.655, 0.]) @ cad.rotation(axis), -1, 0)
    view.depth[(along < -.25 * CATALOG[code].height) | (across > .37 * CATALOG[code].length)] = 0.
    monkeypatch.setattr(close_top, '_verify_hex_height', lambda *args: pytest.fail('unexpected height check'))
    obj, = cad.detect_cad(view, P, W, close=True, top_only=True, reference=ref)
    assert obj.ok, obj.reason
    assert obj.shape == side_box.HEX_SIDE and obj.close['top_shape'] == 'sloped'
    assert obj.height == pytest.approx(ref['height'])
    assert obj.center[2] == pytest.approx(ref['center'][2])
    assert 'hex_height' not in obj.close and 'flat_coverage' not in obj.close
    assert ('h3_width' in obj.close) == (code == 'H3')
    assert obj.grip == pytest.approx(part.grip)


@pytest.mark.parametrize('fault', ['one_side', 'opposite_bias', 'no_ends', 'too_high', 'false_slope'])
def test_reclassified_prism_cannot_promote_unverified_slopes(fault):
    from pbl_perception import side_box
    view = lying_hex_view('H3', .655, 0., 0.)
    ref = dict(code='B6', pose=side_box.WIDTH, center=[.655, 0., P.table_z+.061],
               yaw=np.pi/2, length=.110, width=.060, height=.061)
    xyz = view.points()
    view.depth[xyz[..., 2] > P.table_z + .068] = 0.
    if fault == 'one_side':
        view.depth[xyz[..., 1] > 0] = 0.
    elif fault == 'opposite_bias':
        view.depth[(xyz[..., 1] > 0) & (view.depth > 0)] -= .008
    elif fault == 'no_ends':
        view.depth[np.abs(xyz[..., 0]-.655) > .012] = 0.
    elif fault == 'too_high':
        view.translation[2] += .015
    else:
        # Two narrow parallel terraces cannot support the inclined faces.
        view.depth[(view.depth > 0) & ~view.cloth] = .290
        view.depth[(xyz[..., 1] > 0) & (view.depth > 0) & ~view.cloth] = .280
    obj, = cad.detect_cad(view, P, W, close=True, top_only=True, reference=ref)
    assert not obj.ok and 'hex_height' not in obj.close
    assert '높이 재검증 실패' in obj.reason


def test_flat_box_top_is_never_taken_for_a_lying_hexagon():
    v = close_top_view('B3')
    obj, = cad.detect_cad(v, P, W, close=True, top_only=True, reference=scan_reference('B3', .655, 0., .3))
    assert obj.ok and obj.code == 'B3' and obj.close['top_shape'] == 'flat'
    assert 'H1 누움' not in obj.close['top_iou'] or obj.close['top_iou']['B3'] >= cad.MIN_TOP_IOU


def test_close_top_turns_a_lying_hexagon_scan_of_a_flat_b2_into_b2():
    """Real run, 2026-12-19: B2 on its 80 x 45 face (42 tall) scanned as H1 lying."""
    import math
    from pbl_perception import side_box
    x, y, axis = .655, 0., .5
    _, verts = cad.model('B2', side_box.WIDTH)
    v = verts.copy()/1000
    v[:, :2] = v[:, :2] @ cad.rotation(axis).T
    v += [x, y, P.table_z]
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(v.astype('f'), np.arange(len(v), dtype='uint32').reshape(-1, 3))
    view = render([], wrist_z=.33)
    t, r, k = view.translation, view.rotation, view.intrinsics
    yy, xx = np.indices(view.depth.shape)
    dirs = np.stack([(xx-k[2])/k[0], (yy-k[3])/k[1], np.ones_like(xx)], axis=-1) @ r.T
    rays = np.concatenate([np.broadcast_to(t, dirs.shape), dirs], axis=2)
    z = scene.cast_rays(rays.astype('f'), nthreads=1)['t_hit'].numpy()
    view.depth = np.minimum(z, (P.table_z-t[2])/dirs[..., 2]).astype('f')
    view.cloth = view.depth > .335
    h1 = side_box.posed('H1', side_box.HEX_SIDE)
    reference = dict(code='H1', pose=side_box.HEX_SIDE, center=[x+.004, y, P.table_z+.047], yaw=axis+.2,
                     length=h1.length, width=h1.width, height=.047)
    obj, = cad.detect_cad(view, P, W, close=True, top_only=True, reference=reference)
    assert obj.ok, obj.reason
    assert obj.code == 'B2' and obj.close['top_shape'] == 'flat'
    assert obj.close['reclassified']['scan'] == 'H1 누움'


def test_buffer_repick_uses_actual_depth_on_non_green_table_and_requires_the_recorded_height():
    reference = dict(scan_reference('B4', .655, 0., .3), buffer=True)
    view = render([('B4', .655, 0., .3), ('C1', .655, .095, 0.)], wrist_z=.33)
    # A buffer is outside the supply workspace, without a green backdrop.
    view.cloth = np.zeros_like(view.depth, dtype=bool)
    target, *neighbours = cad.detect_cad(view, P, Workspace(.2, .3, .4, .5), close=True,
                                         top_only=True, reference=reference)
    assert target.ok and target.code == 'B4'
    assert abs(target.close['buffer_dz']) < .001 and neighbours
    view.translation[2] += .012
    with pytest.raises(ValueError, match='저장 높이 불일치'):
        cad.detect_cad(view, P, W, close=True, top_only=True, reference=reference)
    empty = render([], wrist_z=.33)
    with pytest.raises(ValueError):
        cad.detect_cad(empty, P, W, close=True, top_only=True, reference=reference)


@pytest.mark.parametrize('buffer', [False, True])
def test_only_supply_compares_b2_side_to_other_models(monkeypatch, buffer):
    from pbl_perception import close_top, side_box

    part = side_box.posed('B2', side_box.WIDTH)
    scan = dict(code='B2', pose=side_box.WIDTH, center=[.646, 0., P.table_z+part.height],
                yaw=0., length=part.length, width=part.width, height=part.height, buffer=buffer)
    scores = {'B2 누움': .926, 'B1': .933}

    def align(ref, face, camera, *, full_turn=False):
        if buffer:
            assert not full_turn and close_top.identity(ref) == 'B2 누움'
        return scores.get(close_top.identity(ref), .3), .009, 0., 0.

    monkeypatch.setattr(close_top, '_align', align)
    view = close_top_view('B1', yaw=0.)
    obj, *_ = cad.detect_cad(view, P, W, close=True, top_only=True, reference=scan)
    assert obj.ok
    if buffer:
        assert obj.close['top_iou'] == {'B2 누움': .926}
        assert obj.code == 'B2' and obj.shape == side_box.WIDTH and 'reclassified' not in obj.close
        assert '기준 60%' in cad.close_summary(obj)
    else:
        assert obj.code == 'B1' and obj.close['reclassified'] == {'scan': 'B2 누움', 'close': 'B1'}


@pytest.mark.parametrize('off, enabled', [(.004, True), (.030, True), (None, True), (.004, False)])
def test_every_targeted_close_check_is_recorded_for_replay(tmp_path, monkeypatch, off, enabled):
    """Passed, rejected and failed checks all replay to the decision made live."""
    import json
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    from pbl_perception import cad_runtime, close_top
    from pbl_perception.cad_replay import replay
    view = close_top_view('B4', .655, 0., .3)
    reference = scan_reference('B4', .655-(off or 0.), 0., .3)
    if off is None:
        view.cloth = np.empty(0, dtype=bool)        # no mask: the check raises
    monkeypatch.setattr(close_top, 'scan_reference', lambda target: reference)
    runtime = cad_runtime.CadRuntime.__new__(cad_runtime.CadRuntime)
    runtime.node, runtime.dual, runtime.directory = Mock(params=P, workspace=W, world='world'), False, tmp_path
    runtime.node.get_parameter.return_value.value = enabled
    runtime.record_pool = ThreadPoolExecutor(1)
    live = error = None
    try:
        live = runtime.estimate(view, [1., 2.], dict(cloth_pixels=0), close=True, target=NS())[0]
    except ValueError as exc:
        error = str(exc)
    runtime.record_pool.shutdown(wait=True)
    files = list(tmp_path.rglob('*'))
    if not enabled:
        assert files == []
        return
    path, = (f for f in files if f.is_file())
    assert path.parent.name == 'close' and path.name.startswith('close_') and path.name.endswith('_B4.npz')
    with np.load(path, allow_pickle=False) as data:
        saved = json.loads(str(data['close_result']))
        np.testing.assert_array_equal(data['depth'], view.depth)
    if error:
        assert not saved['ok'] and saved['reason'] == error
        with pytest.raises(ValueError):
            replay(path)
        return
    again = replay(path)[0]
    assert (saved['ok'], saved['reason'], saved['code']) == (live.ok, live.reason, live.code)
    assert (again.ok, again.code, again.close['shift_mm']) == (live.ok, live.code, live.close['shift_mm'])
    assert live.ok == (off < .015)


def test_a_failed_close_recording_never_stops_the_check(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from pbl_perception import cad_runtime
    runtime = cad_runtime.CadRuntime.__new__(cad_runtime.CadRuntime)
    runtime.node, runtime.directory = Mock(), tmp_path
    runtime.record_pool = Mock(submit=Mock(side_effect=RuntimeError('shutdown')))
    runtime.record_close({}, close_view(), dict(code='B4'))
    monkeypatch.setattr(cad_runtime.shutil, 'disk_usage', lambda p: Mock(free=1e9))
    runtime._write_record(tmp_path/'close/close_x.npz', dict(a=1))
    assert runtime.node.get_logger().warning.call_count == 2 and not list(tmp_path.rglob('*.*'))
