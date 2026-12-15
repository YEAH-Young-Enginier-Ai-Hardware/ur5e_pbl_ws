#!/usr/bin/env python3
"""Offline checks of the compact cell. Source ROS and install/local_setup.bash,
then run with MUJOCO_GL=egl and the MuJoCo interpreter. No ROS traffic.
"""
import argparse
from io import BytesIO
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

import layout_reach as reach
from vertical_layout import HOME, CABLE, down, fk, vertical_ik
from layout_reach import apart, DECK, overlaps_base

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC), str(SRC/'pbl_task'), str(SRC/'pbl_perception')]
os.environ.setdefault('PBL_CELL_LAYOUT', 'vertical_compact')
import scene  # noqa: E402
from sim_detections import SegmentationDetector  # noqa: E402
from builtin_interfaces.msg import Time  # noqa: E402
from geometry_msgs.msg import Quaternion, Transform, Vector3  # noqa: E402
from pbl_task import gripper, pick_demo as pd  # noqa: E402
from pbl_task.labels import LabelCamera, held_box  # noqa: E402
from pbl_perception.catalog import CATALOG  # noqa: E402


def model(fixtures):
    # A controlled fixture: park parts outside both views, each with a single
    # sticker. Move only the item being inspected into the gripper.
    parts = [(name, code, (-1 + .15*(i % 12), -3.-.15*(i//12), -.8), 'HF'[i % 2] if face else 'N', 0.)
             for i, (name, code, face) in enumerate(fixtures)]
    with patch.object(scene, 'object_placements', return_value=parts), \
            patch.object(scene, 'sticker_faces', side_effect=[[face] for _, _, face in fixtures if face]):
        xml = scene.build('random', 13)
    spec = mj.MjSpec.from_string(ET.tostring(xml.getroot(), encoding='unicode'))
    spec.meshdir, spec.texturedir = str(scene.ROOT/'assets'), str(scene.ROOT)
    return spec.compile()


def regions():
    return {'staging': scene.STAGING, 'pallet': scene.PALLET, **scene.BUFFERS}


def sample_grid(name, rect, deck=0.):
    heights = ([.036, .08, .14, .18, .24, .27, .31] if name == 'pallet' else
               [h+deck for h in (.009, .04, .08, .10, .14, .18)] + [.22])
    xs, ys = [np.linspace(rect[i]+.025, rect[i+1]-.025, 5) for i in (0, 2)]
    return xs, ys, heights, np.radians([0., 45., 90., 135.])


def check_areas():
    assert np.allclose(HOME, pd.SCAN_POSES['vertical'])
    assert np.allclose(CABLE, np.radians(np.fromstring(pd.CABLE_RANGE, sep=',')))
    m = model([])
    data = mj.MjData(m)
    areas = regions()
    scan = pd.SCAN_POSES[scene.CELL_LAYOUT]
    data.qpos[:6] = scan
    mj.mj_forward(m, data)
    assert data.ncon == 0
    assert np.allclose(fk(scan)[1], data.body(pd.TCP).xpos, atol=1e-6)
    assert np.allclose(fk(scan)[0], data.body(pd.TCP).xmat.reshape(3, 3), atol=1e-6)
    for name, rect in areas.items():
        assert not overlaps_base(rect)
        assert all(apart(rect, other, .05 - 1e-9) for key, other in areas.items() if key != name)
        assert all(DECK[i] <= rect[i] < rect[i+1] <= DECK[i+1] for i in (0, 2))
        xs, ys, heights, yaws = sample_grid(name, rect)
        x, y = np.meshgrid(xs, ys)
        count, cap = 0, 0.
        for yaw in yaws:
            qs = down(x[..., None], y[..., None], np.array(heights), yaw)
            for i, j in np.ndindex(x.shape):
                q = qs[i, j]
                # One symmetric finger direction must work for the whole column.
                for turn in sorted([0., -np.pi, np.pi], key=lambda v: abs(q[0, 5]+v-HOME[5])):
                    path = q.copy()
                    path[:, 5] += turn
                    if not (np.abs(path-HOME) <= CABLE).all() or not pd.PickDemo.vertical_branch(path).all():
                        continue
                    for joints, z in zip(path, heights):
                        data.qpos[:6] = joints
                        mj.mj_forward(m, data)
                        assert np.allclose(data.body(pd.TCP).xpos, [x[i, j], y[i, j], z], atol=1e-6)
                        if any(c.dist < -1e-5 for c in data.contact):
                            break
                    else:
                        cap = max(cap, np.max(abs(path-HOME)/CABLE))
                        count += len(path)
                        break
                else:
                    raise AssertionError((name, x[i, j], y[i, j], yaw))
        print(f'{name}: {count} poses, peak cable fraction {cap:.3f}', flush=True)


def read_stickers(model, data, cam, detections, depth, held, check_edges=True):
    """Run the same box, depth, metric-size and 3-D ownership filters as ROS."""
    obj = SimpleNamespace
    rotation = data.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.])
    transform = Transform(translation=Vector3(**dict(zip('xyz', data.cam_xpos[cam]))),
                          rotation=Quaternion(**dict(zip('xyzw', pd.quaternion(rotation)))))
    tf = obj(can_transform=lambda *_: True, lookup_transform=lambda *_: obj(transform=transform))
    h, w = depth.shape
    f = h / (2*np.tan(np.radians(model.cam_fovy[cam]/2)))
    camera = obj(tf=tf, world='world', info=obj(k=[f, 0, (w-1)/2, 0, f, (h-1)/2]))
    boxes = obj(header=obj(stamp=Time(), frame_id=scene.FRONT_CAMERA), detections=[])
    for d in detections:
        if not d['class_id'].startswith('label_'):
            continue
        x, y, u, v = d['box']
        bbox = obj(center=obj(position=obj(x=(x+u)/2, y=(y+v)/2)), size_x=u-x, size_y=v-y)
        boxes.detections.append(obj(bbox=bbox, results=[obj(hypothesis=obj(**d))]))
    image = obj(height=h, width=w, data=np.rint(depth*1000).astype('<u2').tobytes())
    return LabelCamera.labels_of(LabelCamera.locate(camera, boxes, image, check_edges=check_edges), held)


def inspection_target(square=False):
    if square:
        return np.array(pd.FRONT_INSPECTION_CENTRE), reach.rot_rpy(
            0., -np.radians(pd.FRONT_TILT), np.radians(pd.FRONT_AZIMUTH))
    centre, tilt = pd.PickDemo.INSPECTION_POSES[scene.CELL_LAYOUT]
    b = np.radians(pd.PickDemo.VERTICAL_AZIMUTH)
    return np.array(centre), reach.rot_rpy(0., -np.radians(tilt), b)


def inspection_views(code, count, square):
    return pd.front_views(count, 0.) if square else pd.vertical_views(count, 0., code=code)


def grasp_parameters(item):
    gap = gripper.angle_for_gap(item.width)
    up = (max(pd.TIP_CLEARANCE, item.height-.003-gripper.PAD_LENGTH)
          + gripper.tip_for_angle(gap) - item.height/2)
    return gap, up


def buffer_board():
    bounds = np.array(list(scene.BUFFERS.values()))
    rect = [bounds[:, i].min() if i % 2 == 0 else bounds[:, i].max() for i in range(4)]
    return pd.Pallet(*rect, top=0., max_layers=1, keep_grip=True, fill='rows',
                     check_repick=scene.CELL_LAYOUT in pd.COMPACT_LAYOUTS)


def check_capacity():
    """Pack a single type repeatedly with the fully open gripper in each buffer."""
    for area, region in scene.BUFFERS.items():
        counts = {}
        for code, item in CATALOG.items():
            board = buffer_board()
            _, up = grasp_parameters(item)
            while True:
                spot = board.find(item.width, item.length, item.height, 'N', gripper.OPEN_ANGLE,
                                  up + item.height/2, item.shape, region=region)
                if spot is None:
                    break
                board.add(f'{code}_{len(board.placed)}', 'N', spot, item.height, item.shape)
            counts[code] = len(board.placed)
        print(f'{area} single-type buffer capacities: {counts}', flush=True)


def sticker_offset(code, face, corner):
    """Move a square sticker 96% of the way to the boundary that it fits in.

    The offset is in the object frame. For circular and hexagonal ends use
    the farthest admissible centre on each diagonal, accounting for all four
    corners of the 35 mm square.
    """
    dims = scene.object_dimensions(code)
    half = scene.STICKER/2
    x, y = corner
    if face[0] == 'side':
        a = face[1]
        width = (dims[0]/np.sqrt(3) if code.startswith('H') else
                 dims[1] if abs(np.cos(a)) > .5 else dims[0])
        offset = x*(width/2-half)*np.array([-np.sin(a), np.cos(a), 0.])
        offset[2] = y*(dims[-1]/2-half)
    elif code.startswith('B'):
        offset = np.array([x*(dims[0]/2-half), y*(dims[1]/2-half), 0.])
    else:
        direction = np.array([x, y, 0.])
        if code.startswith('C'):
            limit = dims[0]/(2*np.sqrt(2))-half
        else:
            angles = np.pi/6 + np.arange(6)*np.pi/3
            normals = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(6)])
            dot = normals @ direction
            room = dims[0]/2 - half*np.abs(normals).sum(axis=1)
            limit = np.min(room[dot > 0]/dot[dot > 0])
        assert limit >= 0
        offset = limit*direction
    return .96*offset


def image_detections(renderer, detector, m, data, cam):
    renderer.enable_depth_rendering()
    depth = renderer.render()
    renderer.disable_depth_rendering()
    renderer.enable_segmentation_rendering()
    seg = renderer.render()
    renderer.disable_segmentation_rendering()
    forward = -data.cam_xmat[cam].reshape(3, 3)[:, 2]
    found = detector.detect(seg, depth=depth, geom_depth=(data.geom_xpos-data.cam_xpos[cam]) @ forward)
    return depth, seg, found


def check_occlusion(square=False):
    """Replay the B3/B2 overlap recorded during the seed 7 refill trial."""
    m = model([('B2_2', 'B2', ('top',)), ('B3', 'B3', None)])
    data = mj.MjData(m)
    detector = SegmentationDetector(m)
    cam = m.camera(scene.FRONT_CAMERA).id
    centre, t = inspection_target(square)
    item = CATALOG['B3']
    gap, up = grasp_parameters(item)
    data.joint('B2_2_free').qpos[:] = [.5760374, .325831, .0473922, -.0003799, 0., 0., .9999999]
    tested = ghosts = 0
    with mj.Renderer(m, height=720, width=1280) as renderer:
        for yaw in inspection_views('B3', pd.views_after_top('B3', square), square):
            r = t @ pd.down(yaw)
            tcp = centre + t[:, 2]*up
            data.qpos[:6] = vertical_ik(tcp, r[:, 0], r[:, 1])
            data.qpos[6:12] = gap
            item_pose = data.joint('B3_free').qpos
            mj.mju_mat2Quat(item_pose[3:], np.column_stack([r[:, 2], r[:, 1], -r[:, 0]]).ravel())
            for slip in (-.002, 0., .002, .004, .006):
                item_pose[:3] = centre + slip*r[:, 0]
                mj.mj_forward(m, data)
                renderer.update_scene(data, camera=scene.FRONT_CAMERA)
                depth, _, found = image_detections(renderer, detector, m, data, cam)
                box = held_box(r, tcp, item, up)
                ghosts += read_stickers(m, data, cam, found, depth, box, check_edges=False) is not None
                assert read_stickers(m, data, cam, found, depth, box) is None, (yaw, slip)
                tested += 1
    print(f'Background sticker assigned to B3: {ghosts}/{tested} before, 0/{tested} with edge check')


def check_camera(output, all_faces=False, corner=None, square=False):
    # The top is read while standing. The team attaches stickers only to flat
    # faces (no cylindrical walls). Names are unique for the repeated bodies.
    if all_faces:
        fixtures = [(f'{code}_{k}', code, face) for code in CATALOG
                    for k, face in enumerate(scene.sticker_faces(code)) if face[0] in ('bottom', 'side')]
    else:
        fixtures = [(code, code, ('bottom',)) for code in CATALOG]
    m = model(fixtures)
    if corner is not None:
        for name, code, face in fixtures:
            m.geom(name+'_sticker').pos[:] += sticker_offset(code, face, corner)
    data = mj.MjData(m)
    detector = SegmentationDetector(m)
    centre, t = inspection_target(square)
    cam = m.camera(scene.FRONT_CAMERA).id
    pixels, confirmed = [], 0
    with mj.Renderer(m, height=720, width=1280) as renderer:
        for i, (name, code, face) in enumerate(fixtures):
            item = CATALOG[code]
            gap, up = grasp_parameters(item)
            count = pd.views_after_top(code, square) if all_faces else 2
            angles = inspection_views(code, count, square)
            readings = []
            for view, yaw in enumerate(angles):
                mj.mj_resetData(m, data)
                r = t @ pd.down(yaw)
                tcp = centre + t[:, 2]*up
                q = vertical_ik(tcp, r[:, 0], r[:, 1])
                assert (abs(q-HOME) < CABLE).all()
                assert pd.PickDemo.vertical_branch(q)
                data.qpos[:6], data.qpos[6:12] = q, gap
                xyzw = data.joint(name+'_free').qpos
                xyzw[:3] = centre
                # Hex prism closing axis is a flat normal, 30° from its local X.
                part = np.column_stack([r[:, 2], r[:, 1], -r[:, 0]])
                if item.shape == 'hex':
                    c, s = .5, np.sqrt(3)/2
                    part = part @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                mj.mju_mat2Quat(xyzw[3:], part.ravel())
                mj.mj_forward(m, data)
                assert np.allclose(fk(q)[0], r, atol=1e-6)
                assert np.allclose(data.body(pd.TCP).xpos, tcp, atol=1e-6)
                renderer.update_scene(data, camera=scene.FRONT_CAMERA)
                if output and code == 'B6' and face[0] == 'bottom':
                    import cv2
                    output.mkdir(exist_ok=True, parents=True)
                    prefix = 'auto' if all_faces else 'manual'
                    cv2.imwrite(str(output / f'B6-{prefix}-{view+1}.png'), renderer.render()[..., ::-1])
                depth, seg, found = image_detections(renderer, detector, m, data, cam)
                readings.append(read_stickers(m, data, cam, found, depth, held_box(r, tcp, item, up)))
                box = next(d['box'] for d in found if d['source'] == name)
                assert min(box[0], box[1], 1279-box[2], 719-box[3]) > 10, (code, box)
                pixels.append(int((seg[..., 0] == m.geom(name+'_sticker').id).sum()))
            expected = 'HF'[i % 2]
            if corner is None or expected not in readings:
                print(name, face[0], pixels[-len(angles):], readings, flush=True)
            assert set(readings) <= {None, '?', expected}, (name, readings)
            if not all_faces:
                assert readings == [expected]*len(angles)
            confirmed += expected in readings
    print(f'{confirmed}/{len(fixtures)} labels read in {len(pixels)} frames')
    if not all_faces:
        print(f'Minimum visible bottom sticker area: {min(pixels)} pixels')
    if corner is None:
        assert confirmed == len(fixtures)
    return confirmed, len(fixtures)


def check_calibrated(snapshot, square=False):
    """Offline reach and corner projection with the calibrated URDF. No drivers."""
    root = SRC / 'ur5e_ag95_moveit_config'
    config = root / 'config/real'
    xml = subprocess.check_output(['xacro', str(root/'urdf/ur5e_ag95_real.urdf.xacro'),
                                   'ur_type:=ur5e', 'name:=ur5e', 'robot_ip:=127.0.0.1',
                                   f'kinematics_params:={config / "ur5e_kinematics.yaml"}'])

    def chain(tip):
        with patch.object(reach, 'URDF', BytesIO(xml)):
            return reach.load_chain(tip)

    def fraction(rotation, position, seed):
        # The analytic solution of the nominal model seeds a numerical solve
        # with the measured link transforms. This checks IK, not collisions.
        q = reach.ik(rotation, position, seed, steps=1)
        assert q is not None and pd.PickDemo.vertical_branch(q), (position, seed)
        assert (abs(q-HOME) < CABLE).all(), q
        return max(abs(q-HOME)/CABLE)

    scan = pd.SCAN_POSES[scene.CELL_LAYOUT]
    with patch.object(reach, 'CHAIN', chain(pd.TCP)):
        print('Calibrated scan TCP (m)', fk(scan)[1].round(5))
        for name, rect in regions().items():
            usage = []
            for x, y, z, yaw in product(*sample_grid(name, rect, deck=-.015)):
                q = down(x, y, z, yaw)
                flip = min([0., np.pi, -np.pi], key=lambda a: abs(q[5]+a-HOME[5]))
                q[5] += flip
                usage.append(fraction(pd.down(yaw+flip), np.array([x, y, z]), q))
            print(f'Calibrated {name}: {len(usage)} poses, peak cable fraction {max(usage):.3f}')
        centre, t = inspection_target(square)
        usage = []
        for code, item in CATALOG.items():
            _, up = grasp_parameters(item)
            tcp = centre + t[:, 2]*up
            for count in range(1, 5):
                for yaw in inspection_views(code, count, square):
                    r = t @ pd.down(yaw)
                    usage.append(fraction(r, tcp, vertical_ik(tcp, r[:, 0], r[:, 1])))
        print(f'Calibrated inspection: {len(usage)} poses, peak cable fraction {max(usage):.3f}')

    if snapshot is None:
        return
    import yaml
    from scipy.spatial.transform import Rotation

    wrist = yaml.safe_load((config/'cameras.yaml').read_text())['cameras']['wrist']
    with patch.object(reach, 'CHAIN', chain(wrist['parent'])):
        r, p = fk(scan)
    extrinsic = wrist['optical_pose']
    p = p + r @ extrinsic['xyz']
    r = r @ Rotation.from_quat(extrinsic['quat_xyzw']).as_matrix()
    with np.load(snapshot) as data:
        fx, fy, cx, cy = data['intrinsics']
        h, w = data['depth'].shape[-2:]
    x0, x1, y0, y1 = scene.STAGING
    for deck in [-.015, 0.]:
        corners = np.array(list(product([x0, x1], [y0, y1], [deck, deck+.110])))
        points = (corners-p) @ r
        assert np.all(points[:, 2] > 0.)
        uv = points[:, :2]/points[:, 2:] * [fx, fy] + [cx, cy]
        margin = min(uv.min(), (np.array([w-1, h-1])-uv).min())
        print(f'Wrist projection, deck {deck:+.3f} m: {margin:.1f} pixels to nearest edge')
        assert margin > 0.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--square', action='store_true', help='use the compact simulator side-and-bottom views')
    parser.add_argument('--calibrated', action='store_true', help='also check IK with the calibrated URDF offline')
    parser.add_argument('--output', type=Path, help='save the B6 camera frames')
    parser.add_argument('--faces', action='store_true', help='also test every flat side and bottom in automatic mode')
    parser.add_argument('--offsets', action='store_true',
                        help='also measure detection at four near-edge positions per flat face')
    parser.add_argument('--wrist-snapshot', type=Path, help='check calibrated IK and projection with real_snapshot NPZ')
    args = parser.parse_args()
    if scene.CELL_LAYOUT not in pd.COMPACT_LAYOUTS:
        parser.error(f'PBL_CELL_LAYOUT must be one of {pd.COMPACT_LAYOUTS}')
    print('Layout:', scene.CELL_LAYOUT)
    check_areas()
    check_capacity()
    check_camera(args.output, square=args.square)
    if args.faces:
        check_camera(args.output, all_faces=True, square=args.square)
        check_occlusion(args.square)
    if args.calibrated or args.wrist_snapshot:
        check_calibrated(args.wrist_snapshot, args.square)
    if args.offsets:
        total = np.zeros(2, dtype=int)
        for corner in product((-1, 1), repeat=2):
            print('Sticker offset signs', corner, flush=True)
            total += check_camera(None, all_faces=True, corner=corner, square=args.square)
        print(f'Near-edge stickers read: {total[0]}/{total[1]}')
