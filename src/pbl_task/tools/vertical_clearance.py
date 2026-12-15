#!/usr/bin/env python3
"""Nominal rigid-body distances near the AG95 and D435 bracket, offline only.

With no arguments, sample the entire inspection sweep for the catalogue.
An optional N x 7 NumPy array holds simulator time and J1..J6 in radians.
There is no cable geometry in the model. These are distances between specified
collision primitives, not predictions of cable bend radius or tension.
"""
import argparse
import csv
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

import verify_vertical as verify
from vertical_layout import CABLE, FRONT, HOME, down, front_margin, vertical_ik


def sweep(code, square=False):
    """Union of manual and automatic inspection arcs, in whole degrees."""
    yaws = np.concatenate([verify.inspection_views(code, n, square) for n in range(1, 5)])
    return range(round(np.degrees(yaws.min())), round(np.degrees(yaws.max()))+1)


def inspections(square=False):
    centre, tilt = verify.inspection_target(square)
    if square:
        # A conservative reference surface covering the feeding area at the
        # height of the tallest standing part. Only this offline model changes.
        model = verify.model([])
        data = mj.MjData(model)
        tools = tool_geoms(model)
        stage = model.geom('staging')
        height = max(part.height for part in verify.CATALOG.values())
        stage.pos[2] += height
        nearest = (np.inf, '', '')
    for code, item in verify.CATALOG.items():
        gap, up = verify.grasp_parameters(item)
        tcp = centre + tilt[:, 2]*up
        for deg in sweep(code, square):
            r = tilt @ verify.pd.down(np.radians(deg))
            q = vertical_ik(tcp, r[:, 0], r[:, 1])
            label = f'{code} yaw {deg}'
            if square:
                assert verify.pd.PickDemo.vertical_branch(q) and np.all(abs(q-HOME) < CABLE), label
                data.qpos[:6], data.qpos[6:12] = q, gap
                mj.mj_forward(model, data)
                for geom in tools:
                    distance = mj.mj_geomDistance(model, data, geom, stage.id, 1., None)
                    nearest = min(nearest, (distance, label, model.geom(geom).name))
            yield label, q
    if square:
        distance, label, geom = nearest
        print(f'{geom} to staging +{height*1000:.0f} mm: {distance*1000:.2f} mm at {label}')
        assert distance > 0., nearest


def framing(output, square=False):
    """Project prism vertices into the nominal 1280x720 mast camera.

    Test a 6 mm shift along the closing tool's approach axis as well. This
    checks framing only. Occlusions and sticker ownership use verify_vertical.
    """
    centre, tilt = verify.inspection_target(square)
    focal = 360 / np.tan(np.radians(21))

    def pixels(vertices):
        x, y, z = np.moveaxis(FRONT-vertices, -1, 0)
        depth = (x+z) / np.sqrt(2)
        assert np.all(depth > 0)
        return np.minimum(360 - focal*np.abs(x-z)/np.sqrt(2)/depth, 640 - focal*np.abs(y)/depth)

    with output.open('w', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['code', 'nearest_edge_px', 'at_grasp_yaw_deg', 'minimum_plane_gap_mm',
                         'nearest_edge_if_shifted_6mm_px'])
        for code, item in verify.CATALOG.items():
            if item.shape == 'box':
                xy = np.array(list(product((-.5, .5), repeat=2))) * [item.length, item.width]
            else:
                n = 6 if item.shape == 'hex' else 360
                a = np.arange(n)*2*np.pi/n
                xy = item.length/2*np.column_stack([np.cos(a), np.sin(a)])
            vertices = np.array([[x, y, z] for x, y in xy for z in (-item.height/2, item.height/2)])
            angles = sweep(code, square)
            r = np.stack([tilt @ verify.pd.down(np.radians(deg)) for deg in angles])
            axes = np.stack([r[:, :, 2], r[:, :, 1], -r[:, :, 0]], axis=1)
            points = vertices @ axes + centre
            gap = pixels(points).min(axis=1)
            slip = min(pixels(points + delta*r[:, None, :, 0]).min() for delta in (-.006, .006))
            writer.writerow([code, round(gap.min(), 2), angles[gap.argmin()],
                             round(1000*front_margin(points).min(), 3), round(slip, 2)])


def tool_geoms(m):
    return [i for i in range(m.ngeom) if (m.geom_contype[i] or m.geom_conaffinity[i])
            and m.body(m.geom_bodyid[i]).name.startswith(('ag95', 'd435'))]


def buffer_pair(m, d, tool, codes, region):
    """Place two parts, then check each pickup with the other part present."""
    board = verify.buffer_board()
    slots = []
    for idx, code in enumerate(codes):
        item = verify.CATALOG[code]
        gap = min(verify.gripper.MAX_GAP, item.width + 2*verify.pd.OPEN_MARGIN)
        angle = verify.gripper.angle_for_gap(gap)
        _, up = verify.grasp_parameters(item)
        slot = board.find(item.width, item.length, item.height, 'N', angle, up+item.height/2,
                          item.shape, region=region)
        if slot is None:
            return None
        board.add(f'{code}_{idx}', 'N', slot, item.height, item.shape)
        slots.append(slot)
    best = (np.inf,)
    for i, j in ((0, 1), (1, 0)):
        pickup, neighbour = slots[i], slots[j]
        other = codes[j]
        mj.mj_resetData(m, d)
        # Boxes have their long side along X. A hexagon has a flat normal to Y.
        yaw = 0. if neighbour.closing == 'y' else np.pi/2
        d.joint(other+'_free').qpos[:] = [neighbour.x, neighbour.y, verify.CATALOG[other].height/2,
                                           np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
        d.qpos[:6] = down(pickup.x, pickup.y, pickup.tcp_above_bottom,
                          np.pi/2 if pickup.closing == 'y' else np.pi)
        if not np.isfinite(d.qpos[:6]).all() or (np.abs(d.qpos[:6]-HOME) > CABLE).any():
            raise ValueError(f'outside vertical limits at {pickup}')
        shape = m.geom(other+'_shape').id
        grip = verify.gripper.angle_for_gap(verify.CATALOG[codes[i]].width)
        for angle in np.linspace(pickup.open_angle, grip, 5):
            d.qpos[6:12] = angle
            mj.mj_forward(m, d)
            gap, geom = min((mj.mj_geomDistance(m, d, shape, g, 1., None), g) for g in tool)
            best = min(best, (1000*gap, i+1, m.geom(geom).name, angle))
    return (*best, *[v for s in slots for v in (round(1000*s.x, 2), round(1000*s.y, 2), s.closing)])


def buffer_pairs(output):
    """Ordered pairs in an empty buffer. Includes repeated catalogue types."""
    m = verify.model([(code, code, None) for code in verify.CATALOG])
    d = mj.MjData(m)
    tool = tool_geoms(m)
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['buffer', 'first', 'second', 'gap_mm', 'pickup_index', 'nearest_geom', 'angle_rad',
                         'x1_mm', 'y1_mm', 'closing1', 'x2_mm', 'y2_mm', 'closing2'])
        for area, region in verify.scene.BUFFERS.items():
            gaps = []
            for codes in product(verify.CATALOG, repeat=2):
                result = buffer_pair(m, d, tool, codes, region)
                if result is None:
                    writer.writerow([area, *codes, 'no space', *['']*9])
                    continue
                gap, index, geom, angle, *locations = result
                gaps.append(gap)
                writer.writerow([area, *codes, round(gap, 3), index, geom, round(angle, 6), *locations])
            print(f'{area}: {len(gaps)}/{len(verify.CATALOG)**2} pairs fit, '
                  f'{sum(g <= 0 for g in gaps)} contacts, minimum {min(gaps, default=np.nan):.3f} mm',
                  flush=True)


def refill_return(records):
    """Replay the seed 7 C1-to-B4 incident with C3 on layer two."""
    if verify.scene.CELL_LAYOUT != 'vertical_refill':
        raise ValueError('Select PBL_CELL_LAYOUT=vertical_refill for this regression')
    with records.open() as f:
        cases = {r['part']: r for r in csv.DictReader(f) if r['trial'] == 'feed7_refill_order'}
    if set(cases) != {'C3', 'B5'}:
        raise ValueError('Expected the recorded C3 and B5 poses')
    m = verify.model([(code, code, None) for code in cases])
    d = mj.MjData(m)
    tool = tool_geoms(m)
    board = verify.buffer_board()
    slots = {}
    for code in ('B4', 'B5'):
        item = verify.CATALOG[code]
        angle = verify.gripper.angle_for_gap(item.width + 2*verify.pd.OPEN_MARGIN)
        _, up = verify.grasp_parameters(item)
        slot = board.find(item.width, item.length, item.height, 'N', angle, up+item.height/2,
                          item.shape, region=verify.scene.BUFFERS['F'])
        assert slot is not None
        board.add(code, 'N', slot, item.height)
        slots[code] = slot
    assert slots['B4'].closing == 'y' and slots['B5'].closing == 'x'

    def distance(code, joints):
        d.qpos[:6] = joints
        mj.mj_forward(m, d)
        shape = m.geom(code+'_shape').id
        return min((1000*mj.mj_geomDistance(m, d, shape, g, 1., None), m.geom(g).name) for g in tool)

    for code, row in cases.items():
        d.joint(code+'_free').qpos[:] = [*[float(row[k+'_mm'])/1000 for k in 'xyz'],
                                         *[float(row['q'+k]) for k in 'wxyz']]
        d.qpos[6:12] = verify.gripper.angle_for_gap(float(row['jaw_gap_mm'])/1000)
        gap, geom = distance(code, [float(row[f'j{i}_rad']) for i in range(1, 7)])
        print(f'{code} recorded approach: {gap:.3f} mm at {geom}')
        assert gap < 0 and abs(gap - float(row['gap_mm'])) < .02

    # Use the same C1 retreat, stack and C3 pose, relocating only B5.
    b4, b5 = slots['B4'], slots['B5']
    d.joint('B5_free').qpos[:3] = [b5.x, b5.y, verify.CATALOG['B5'].height/2]
    d.qpos[6:12] = b4.open_angle
    start = [.525, .330, .2761835]
    target = verify.pd.tool_pose(b4.x, b4.y, b4.tcp_above_bottom + verify.pd.APPROACH, np.pi/2)
    here = verify.Transform(translation=verify.Vector3(**dict(zip('xyz', start))), rotation=target.orientation)
    arm = SimpleNamespace(pallet=SimpleNamespace(max_height=.195), buffers=board,
                          tf=SimpleNamespace(lookup_transform=lambda *_: SimpleNamespace(transform=here)))
    via = verify.pd.PickDemo.buffer_waypoints(arm, target)
    path = [start] + [[p.position.x, p.position.y, p.position.z] for p in [*via, target]]
    path.append([b4.x, b4.y, b4.tcp_above_bottom])
    points = np.concatenate([np.linspace(a, b, 1+int(np.ceil(1000*np.linalg.norm(np.subtract(a, b)))))
                             for a, b in zip(path, path[1:])])
    q = down(*points.T)
    assert (np.abs(q-HOME) <= CABLE).all() and verify.pd.PickDemo.vertical_branch(q).all()
    for code in cases:
        gap, geom = min(distance(code, joints) for joints in q)
        print(f'{code} raised return ({len(q)} nominal poses): {gap:.3f} mm at {geom}')
        assert gap > 0


def posture_summary(ts, q):
    """Time upright, with and without stops. The tool's local X is its approach axis."""
    # -R[2,0] from the nominal UR5e + AG95 chain. J1 and J6 rotate around
    # world Z and the tool axis respectively, so neither changes this angle.
    cosine = np.sin(q[:, 4]) * np.sin(q[:, 1:4].sum(axis=1))
    tilt = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
    for i in np.linspace(0, len(ts)-1, min(12, len(ts)), dtype=int):
        assert np.isclose(cosine[i], -verify.fk(q[i])[0][2, 0], atol=1e-7, rtol=0.)
    dt = np.diff(ts)
    step = np.degrees(np.abs(np.diff(q, axis=0))).max(axis=1)
    moving = step > dt  # at least one joint above 1 degree/s
    upright = tilt[:-1] <= 5.
    peak = np.abs(q-HOME).max(axis=0)
    return {
        'samples': len(ts), 'duration_s': dt.sum(), 'moving_s': dt[moving].sum(),
        'upright_pct': 100*dt[upright].sum()/dt.sum(),
        'upright_moving_pct': 100*dt[moving & upright].sum()/dt[moving].sum() if moving.any() else None,
        'peak_tilt_deg': tilt.max(), 'max_step_deg': step.max(),
        'off_branch_samples': np.count_nonzero(~verify.pd.PickDemo.vertical_branch(q)),
        'peak_limit_pct': 100*(peak/CABLE).max(),
        **{f'offset_j{i}_deg': v for i, v in enumerate(np.degrees(peak), 1)},
    }


def low_descents(ts, q, output):
    """Last 50 mm of each low approach in the one-layer rehearsal.

    Detect the stops by TCP height. Upper layers can be higher than the
    threshold, so this is not a count of all picks and places in a stack.
    """
    m = verify.model([])
    d = mj.MjData(m)
    tcp = d.body(verify.pd.TCP)
    xyz = np.empty((len(ts), 3))
    down_cos = np.empty(len(ts))
    for i, joints in enumerate(q):
        d.qpos[:6] = joints
        mj.mj_kinematics(m, d)
        xyz[i] = 1000*tcp.xpos
        down_cos[i] = -tcp.xmat[6]  # negative world Z component of local X
    z = xyz[:, 2]
    tilt = np.degrees(np.arccos(np.clip(down_cos, -1., 1.)))
    low = np.flatnonzero(z < 130.)
    rows = []
    previous = 0
    for group in np.split(low, np.flatnonzero(np.diff(ts[low]) > .20)+1):
        if not len(group) or ts[group[-1]]-ts[group[0]] < .14:
            continue
        end = group[np.argmin(z[group])]
        above = np.flatnonzero(z[previous:end] >= z[end]+50.)
        if len(above):
            start = previous + above[-1]
            section = slice(start, end+1)
            drift = np.linalg.norm(xyz[section, :2]-xyz[end, :2], axis=1)
            spans = np.ptp(np.degrees(q[section]), axis=0)
            rows.append([ts[start]-ts[0], ts[end]-ts[0], *xyz[end], z[start]-z[end],
                         drift.max(), tilt[section].max(), *spans])
        previous = end+1
    with output.open('w', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['start_s', 'end_s', 'tcp_x_mm', 'tcp_y_mm', 'tcp_z_mm', 'drop_mm',
                         'lateral_mm', 'tilt_deg', *[f'range_j{i}_deg' for i in range(1, 7)]])
        writer.writerows(np.round(rows, 4))
    print(f'{len(rows)} low descents of at least 50 mm')


def trace(path, posture=None, descents=None):
    samples = np.load(path, allow_pickle=False)
    if samples.ndim != 2 or samples.shape[1] != 7 or len(samples) < 2 or not np.isfinite(samples).all():
        raise ValueError('Expected a finite N x 7 array (timestamp, shoulder_pan through wrist_3)')
    ts, q = samples[:, 0], samples[:, 1:]
    if np.any(np.diff(ts) <= 0):
        raise ValueError('Joint timestamps must increase')
    print(f'{len(q)} samples, {ts[-1]-ts[0]:.1f} s, longest interval {np.diff(ts).max():.3f} s, '
          f'max joint step {np.degrees(np.abs(np.diff(q, axis=0))).max():.2f} deg')
    peak = np.max(np.abs(q-HOME), axis=0)
    print('J1..J6 max offset from vertical (deg):', np.round(np.degrees(peak), 2))
    print('J1..J6 fraction of nominal limits:', np.round(peak/CABLE, 3))
    summary = posture_summary(ts, q)
    print('Samples on a different arm branch:', summary['off_branch_samples'])
    print(f"Gripper within 5 deg of down: {summary['upright_pct']:.1f}% of simulation time, "
          f"maximum tilt {summary['peak_tilt_deg']:.2f} deg")
    if summary['upright_moving_pct'] is not None:
        print(f"Within 5 deg while moving (>1 deg/s): {summary['upright_moving_pct']:.1f}%")
    if posture:
        with posture.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=summary.keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerow({k: round(v, 4) if v is not None else None for k, v in summary.items()})
    if descents:
        low_descents(ts, q, descents)
    for stamp, joints in zip(ts-ts[0], q):
        yield f'{stamp:.3f} s', joints


def check(samples, output=None):
    m = verify.model([])
    d = mj.MjData(m)
    names = {'forearm': 'forearm_link', 'wrist_1': 'wrist_1_link', 'bracket': 'ag95_ag95_base_link',
             'gripper_body': 'ag95_ag95_body', 'housing': 'd435_mount'}
    geom = {key: [i for i in range(m.ngeom) if m.geom_bodyid[i] == m.body(body).id
                  and (m.geom_contype[i] or m.geom_conaffinity[i])] for key, body in names.items()}
    pairs = {(arm, tool): [(a, b) for a in geom[arm] for b in geom[tool]]
             for arm in ('forearm', 'wrist_1') for tool in ('bracket', 'gripper_body', 'housing')}
    closest = {}
    count = 0
    for label, q in samples:
        d.qpos[:6] = q
        mj.mj_forward(m, d)
        for key, ids in pairs.items():
            dist = 1000*min(mj.mj_geomDistance(m, d, a, b, 2., None) for a, b in ids)
            if key not in closest or dist < closest[key][0]:
                closest[key] = (dist, label, q.copy())
        count += 1
    print(f'{count} model poses')
    rows = []
    for (arm, tool), (dist, label, q) in closest.items():
        print(f'{arm} to {tool}: {dist:.2f} mm at {label}')
        rows.append([arm, tool, round(dist, 3), label, *np.round(q, 9)])
    if output:
        with output.open('w', newline='') as file:
            writer = csv.writer(file, lineterminator='\n')
            writer.writerow(['arm', 'tool', 'minimum_mm', 'sample'] + [f'j{i}_rad' for i in range(1, 7)])
            writer.writerows(rows)
    return closest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--square', action='store_true', help='use the compact simulator side-and-bottom views')
    parser.add_argument('--trace', type=Path, help='simulator joint samples in .npy format')
    parser.add_argument('--posture', type=Path, help='CSV of vertical posture metrics for --trace')
    parser.add_argument('--descents', type=Path, help='CSV of low approaches below Z 130 mm in --trace')
    parser.add_argument('--output', type=Path, help='CSV of the closest pose for each pair')
    parser.add_argument('--framing', type=Path, help='also write CSV of nominal fixed-camera image margins')
    parser.add_argument('--pairs', type=Path, help='also check every ordered pair in each empty buffer')
    parser.add_argument('--refill-return', type=Path, help='replay the seed 7 buffer approach using the recorded CSV')
    args = parser.parse_args()
    if (args.posture or args.descents) and not args.trace:
        parser.error('--posture and --descents require --trace')
    if args.framing:
        framing(args.framing, args.square)
    if args.pairs:
        buffer_pairs(args.pairs)
    if args.refill_return:
        refill_return(args.refill_return)
    check(trace(args.trace, args.posture, args.descents) if args.trace else inspections(args.square), args.output)
