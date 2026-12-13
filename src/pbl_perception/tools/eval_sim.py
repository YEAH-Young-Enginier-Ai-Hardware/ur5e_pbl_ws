#!/usr/bin/env python3
"""Measure the perception pipeline against MuJoCo ground truth, without ROS.

Each trial builds a random staging batch (4-6 white or black PLA objects with
random yaw and labels), renders the wrist D435 from the layout's scan pose, adds
D435-like depth noise over several frames (more on black objects) and runs
one of two detectors:

  depth  objects found from depth alone (segmentation.py); no labels
  boxes  YOLO stand-in boxes from the simulator's segmentation + depth (geometry.py)

Run from the workspace root with the MuJoCo Python:

    MUJOCO_GL=egl /home/taehyun/venvs/fr5_mujoco/bin/python \
        src/pbl_perception/tools/eval_sim.py --trials 100

Set PBL_CELL_LAYOUT=vertical_compact to evaluate the lower vertical scan.
"""
import argparse
import math
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC / 'pbl_cell'), str(SRC / 'pbl_perception')]

import scene  # noqa: E402
from cell_layouts import COMPACT_LAYOUTS, VERTICAL_POSES  # noqa: E402
from scene import D435_CAMERA, ROOT as CELL, build  # noqa: E402
from sim_detections import SegmentationDetector  # noqa: E402
from pbl_perception.catalog import CATALOG, yaw_symmetry  # noqa: E402
from pbl_perception.depth_noise import d435_like  # noqa: E402
from pbl_perception.geometry import Params, estimate_all, fuse, wrap  # noqa: E402
from pbl_perception.segmentation import Workspace, detect_objects  # noqa: E402

PAINT = {'N': (215, 100, 25), 'H': (25, 140, 240), 'F': (40, 40, 215),
         'box': (215, 100, 25), 'cylinder': (25, 140, 240), 'hex': (60, 170, 60), '': (150, 150, 150)}
MATCH_RADIUS = .025  # an estimate within this XY distance of a true object counts as finding it


def compile_scene(seed):
    tree = build('random', seed)
    spec = mujoco.MjSpec.from_string(ET.tostring(tree.getroot(), encoding='unicode'))
    spec.meshdir, spec.texturedir = str(CELL / 'assets'), str(CELL)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('scan').id)
    if scene.CELL_LAYOUT in VERTICAL_POSES:
        data.qpos[:6] = VERTICAL_POSES[scene.CELL_LAYOUT]
    mujoco.mj_forward(model, data)
    names = [body.get('name') for body in tree.findall('worldbody/body') if body.find('freejoint') is not None]
    return model, data, names


def camera(model, data):
    cam = model.camera(D435_CAMERA)
    width, height = map(int, model.cam_resolution[cam.id])
    focal = height / (2 * math.tan(math.radians(float(cam.fovy[0])) / 2))
    intrinsics = (focal, focal, (width - 1) / 2, (height - 1) / 2)
    # MuJoCo cameras look along -Z with +Y up; the ROS optical frame is +Z forward, +Y down.
    rotation = data.cam_xmat[cam.id].reshape(3, 3) @ np.diag([1., -1., -1.])
    return (width, height), intrinsics, rotation, data.cam_xpos[cam.id].copy()


def truth(model, data, name):
    code = name.split('_')[0]
    body = data.body(name)
    item = CATALOG[code]
    w, _, _, z = body.xquat
    body_yaw = 2 * math.atan2(z, w)
    # Closing axis in the body frame: box short side (+Y), hexagon flat normal (30 deg).
    closing = body_yaw + {'box': math.pi / 2, 'hex': math.pi / 6, 'cylinder': 0.}[item.shape]
    try:
        sticker = model.geom(name + '_sticker')
    except KeyError:
        label = 'N'  # N objects carry no sticker
    else:
        # Material N/H/F (older layouts) or a real design such as H3_4636_2.
        label = model.material(int(model.geom_matid[sticker.id])).name[0]
    shape = model.geom(name + '_shape')
    colour = model.material(int(model.geom_matid[shape.id])).name.replace('pla_', '')
    top = body.xpos + np.array([0, 0, item.height / 2])
    return dict(name=name, code=code, label=label, top=top, closing=closing, colour=colour)


def project(points, intrinsics, rotation, translation):
    fx, fy, cx, cy = intrinsics
    camera_points = (np.asarray(points) - translation) @ rotation
    return np.stack((fx * camera_points[:, 0] / camera_points[:, 2] + cx,
                     fy * camera_points[:, 1] / camera_points[:, 2] + cy), axis=1)


def draw(color, estimates, intrinsics, rotation, translation, path):
    image = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
    overlay = image.copy()
    for e in estimates:
        paint = PAINT.get(e.label or e.shape, PAINT[''])
        if e.mask is not None:
            u0, v0, u1, v1 = e.roi
            overlay[v0:v1, u0:u1][e.mask] = paint
        x0, y0, x1, y1 = (int(round(b)) for b in e.box)
        cv2.rectangle(image, (x0, y0), (x1, y1), paint, 1)
        if not e.ok:
            cv2.putText(image, f'X {e.code}', (x0 + 2, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 255), 1)
            continue
        half = e.grip / 2 + .01
        axis = np.array([math.cos(e.yaw), math.sin(e.yaw), 0.])
        ends = project([e.center - half * axis, e.center + half * axis], intrinsics, rotation, translation)
        cv2.line(image, *(tuple(int(round(c)) for c in p) for p in ends), (0, 220, 255), 2)
        text = f'{e.code} {e.label}' if e.label else e.code
        cv2.putText(image, text, (x0, max(y0 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 220, 255), 1)
    cv2.imwrite(str(path), cv2.addWeighted(overlay, .45, image, .55, 0))


def pair(estimates, truths):
    """Greedy nearest pairing in XY. Returns {truth index: estimate} and unpaired estimates."""
    candidates = sorted(
        (np.linalg.norm(e.center[:2] - t['top'][:2]), i, j)
        for i, t in enumerate(truths) for j, e in enumerate(estimates))
    paired, used = {}, set()
    for distance, i, j in candidates:
        if distance > MATCH_RADIUS or i in paired or j in used:
            continue
        paired[i] = estimates[j]
        used.add(j)
    return paired, [e for j, e in enumerate(estimates) if j not in used]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--detector', choices=('depth', 'boxes'), default='depth')
    parser.add_argument('--trials', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0, help='first scene seed')
    parser.add_argument('--frames', type=int, default=5, help='depth frames fused per capture')
    parser.add_argument('--no-noise', action='store_true', help='use the clean simulated depth')
    parser.add_argument('--noise-scale', type=float, default=1., help='multiplies the depth noise sigmas')
    parser.add_argument('--no-split', action='store_true', help='disable the close-pair retry on compact layouts')
    parser.add_argument('--gap', type=float, default=15., help='minimum clearance between objects (mm)')
    parser.add_argument('--jitter', type=int, default=4, help='max box jitter per edge for --detector boxes (px)')
    parser.add_argument('--debug-dir', type=Path, help='save overlays of the first trials here')
    parser.add_argument('--debug-count', type=int, default=3)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    scene.RANDOM_MIN_GAP = args.gap / 1000
    params = Params(split_merged_tops=scene.CELL_LAYOUT in COMPACT_LAYOUTS and not args.no_split)
    x0, x1, y0, y1 = scene.STAGING
    workspace = Workspace(x0-.02, x1+.02, y0-.02, y1+.02)
    rows, failures, extras, timings = [], [], [], []
    if args.debug_dir:
        args.debug_dir.mkdir(parents=True, exist_ok=True)
    for trial in range(args.trials):
        seed = args.seed + trial
        model, data, names = compile_scene(seed)
        (width, height), intrinsics, rotation, translation = camera(model, data)
        renderer = mujoco.Renderer(model, height=height, width=width)
        try:
            renderer.update_scene(data, camera=D435_CAMERA)
            color = renderer.render()
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render()
            renderer.disable_segmentation_rendering()
            renderer.enable_depth_rendering()
            depth = renderer.render().astype(np.float32)
        finally:
            renderer.close()
        if args.no_noise:
            frame = np.round(depth * 1000) / 1000
        else:
            dark = color.mean(axis=2) < 60  # black PLA
            frame = fuse([d435_like(depth, rng, sigma_at_1m=.005 * args.noise_scale,
                                    smooth_sigma=.0008 * args.noise_scale, dark=dark)
                          for _ in range(args.frames)])
        truths = [truth(model, data, name) for name in names]

        started = time.perf_counter()
        if args.detector == 'depth':
            estimates = detect_objects(frame, intrinsics, rotation, translation, params, workspace=workspace)
        else:
            boxes = SegmentationDetector(model).detect(segmentation, rng, args.jitter)
            estimates = estimate_all(frame, intrinsics, rotation, translation,
                                     [(d['class_id'], d['score'], d['box']) for d in boxes], params)
        timings.append(time.perf_counter() - started)

        accepted = [e for e in estimates if e.ok]
        paired, unpaired = pair(accepted, truths)
        extras += [f'seed {seed}: extra {e.code} at ({e.center[0]:.3f}, {e.center[1]:.3f})' for e in unpaired]
        rejected = [e for e in estimates if not e.ok]
        for i, t in enumerate(truths):
            e = paired.get(i)
            row = dict(shape=CATALOG[t['code']].shape, colour=t['colour'], found=e is not None,
                       code_ok=False, label_ok=False, xy=math.nan, z=math.nan, yaw=math.nan,
                       residual=math.nan, size=None)
            if e is not None:
                row.update(code_ok=e.code == t['code'], label_ok=(e.label or 'N') == t['label'],
                           xy=np.linalg.norm(e.center[:2] - t['top'][:2]) * 1000,
                           z=abs(e.center[2] - t['top'][2]) * 1000, residual=e.match_error,
                           size=((e.length - CATALOG[t['code']].length) * 1000,
                                 (e.width - CATALOG[t['code']].width) * 1000))
                symmetry = yaw_symmetry(t['code'])
                if symmetry > 0:
                    row['yaw'] = abs(math.degrees(wrap(e.yaw - t['closing'], symmetry)))
            rows.append(row)
            if e is None or not row['code_ok']:
                near = min(rejected, key=lambda r: np.linalg.norm(r.center[:2] - t['top'][:2]), default=None)
                why = (f'; nearest rejected: {near.code} {near.reason}'
                       if near is not None and np.linalg.norm(near.center[:2] - t['top'][:2]) < .05 else '')
                failures.append(f'seed {seed} {t["name"]} ({t["colour"]}): '
                                f'{"got " + e.code if e else "not found"}{why}')
        if args.debug_dir and trial < args.debug_count:
            draw(color, estimates, intrinsics, rotation, translation, args.debug_dir / f'seed{seed:03d}.png')

    def stats(values):
        values = np.array([v for v in values if not math.isnan(v)])
        if not len(values):
            return '-'
        return f'{values.mean():5.1f} / {np.percentile(values, 95):5.1f} / {values.max():5.1f}'

    noise = f'D435-like noise x{args.noise_scale:g} (more on black), {args.frames}-frame median'
    print(f'\ndetector: {args.detector}. {args.trials} scenes, {len(rows)} objects, '
          f'depth: {"clean" if args.no_noise else noise}, gap >= {args.gap:g} mm'
          + (f', box jitter +-{args.jitter} px' if args.detector == 'boxes' else
             f', split merged tops: {params.split_merged_tops}'))
    print(f'detector time per scene: {1000 * np.mean(timings):.0f} ms mean, {1000 * np.max(timings):.0f} ms max\n')
    label_column = args.detector == 'boxes'
    print(f'{"group":9} {"n":>4} {"found":>7} {"code":>7}' + (f' {"label":>7}' if label_column else '') +
          f'   {"XY err mm":^19}   {"top Z err mm":^19}   {"yaw err deg":^19}')
    print(f'{"":9} {"":>4} {"":>7} {"":>7}' + (f' {"":>7}' if label_column else '') +
          f'   {"mean / p95 / max":^19}   {"mean / p95 / max":^19}   {"mean / p95 / max":^19}')
    for name, test in (('box', lambda r: r['shape'] == 'box'), ('cylinder', lambda r: r['shape'] == 'cylinder'),
                       ('hex', lambda r: r['shape'] == 'hex'), ('white', lambda r: r['colour'] == 'white'),
                       ('black', lambda r: r['colour'] == 'black'), ('all', lambda r: True)):
        group = [r for r in rows if test(r)]
        if not group:
            continue
        n = len(group)
        pct = lambda key: f'{100 * sum(r[key] for r in group) / n:6.1f}%'
        print(f'{name:9} {n:4d} {pct("found"):>7} {pct("code_ok"):>7}' + (f' {pct("label_ok"):>7}' if label_column else '') +
              f'   {stats(r["xy"] for r in group):^19}   {stats(r["z"] for r in group):^19}   '
              f'{stats(r["yaw"] for r in group):^19}')
    print(f'\nfalse detections (accepted, no object there): {len(extras)}')
    sizes = np.array([r['size'] for r in rows if r['size'] is not None])
    if len(sizes):
        print(f'measured minus catalog size (mm): length {sizes[:, 0].mean():+.1f} '
              f'(min {sizes[:, 0].min():+.1f}), width {sizes[:, 1].mean():+.1f} '
              f'(min {sizes[:, 1].min():+.1f}). Grasping uses the catalog width.')
    right = [r['residual'] for r in rows if r['code_ok']]
    if right:
        print(f'catalog residual, correct code: p95 {np.percentile(right, 95):.2f}, max {max(right):.2f}'
              f' (reject above {params.max_match_error:g})')
    problems = failures + extras
    if problems:
        print(f'\n{len(problems)} problems:')
        print('\n'.join('  ' + f for f in problems[:30]))
    if args.debug_dir:
        print(f'\nOverlays: {args.debug_dir}')


if __name__ == '__main__':
    main()
