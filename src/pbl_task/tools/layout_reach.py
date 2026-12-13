#!/usr/bin/env python3
"""Where should the staging table and the pallet stand so the arm barely changes shape?

For each candidate spot the TCP must reach (above and at the objects, several
finger yaws), solve IK numerically starting from the scan pose turned towards
the spot, so the solution stays in the scan-pose arm configuration (no wrist
or elbow flip). A spot scores the largest joint offset from the scan pose as a
fraction of the cable half-width (real_pick CABLE_RANGE): <= 1 passes the cable
check, lower leaves more slack. An area (table or pallet) scores its worst spot.

    python3 src/pbl_task/tools/layout_reach.py                      # current layout + best layouts
    python3 src/pbl_task/tools/layout_reach.py --scan scan           # keep the original scan pose
    python3 src/pbl_task/tools/layout_reach.py --pallet 0.3 0.2      # pallet turned 90 deg
    python3 src/pbl_task/tools/layout_reach.py --scan vertical --cell --move-staging   # RViz 'vertical' pose

No ROS needed: forward kinematics come from the MoveIt URDF.
"""
import argparse
import math
from pathlib import Path
import warnings
import xml.etree.ElementTree as ET

import numpy as np

WS = Path(__file__).resolve().parents[3]
URDF = WS / 'src/ur5e_ag95_moveit_config/config/robot.urdf'
ARM = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
SCAN = {'scan': [-2.772574489, -1.941409139, -0.471920462, 0.842533276, -1.570796330, 3.510610822],
        'scan_high': [-2.523204959, -1.647358890, -0.631307127, 0.845682340, -1.473365243, 3.753250789],
        # pick_demo SCAN_VERTICAL_JOINTS: elbow up, wrist_1 up, gripper straight down over
        # X 0.55 at Z 0.55; its wrist camera sees the 'vertical' staging area X 0.48..0.83.
        'vertical': [-0.246155, -1.173898, 0.359791, -0.756798, -1.570867, -0.246196]}
CABLE_CENTRE = SCAN['scan']   # real_pick measures cable offsets from 'scan'; --cable-centre home moves it
CABLE = np.radians([150, 115, 140, 125, 105, 150])  # real_pick CABLE_RANGE
LIMITS = np.array([2, 2, 1, 2, 2, 2]) * math.pi
STAGING = (.30, .65, -.25, .25)                   # pbl_cell/scene.py
PALLET = (-.180, .020, .300, .600)
PALLET_TOP = .025
TABLE_Z = 0.
YAWS = np.radians([0, 45, 90, 135])               # finger closing yaw; +180 is the same grasp
# TCP heights above the surface: grasp low/high (short and tall objects) and the approach above.
TABLE_HEIGHTS = (.02, .08, .21)
PALLET_HEIGHTS = (.03, .14, .26)                  # above the deck: layer 1, ~layer 3, approach above


def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rot_axis(axis, angle):
    k = np.asarray(axis) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def load_chain(tip='ag95_grasp_link'):
    joints = {}
    for j in ET.parse(URDF).getroot().findall('joint'):
        o = j.find('origin')
        xyz = [float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]
        rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
        a = j.find('axis')
        joints[j.find('child').get('link')] = (j.get('name'), j.get('type'), j.find('parent').get('link'),
                                                np.array(xyz), rot_rpy(*rpy),
                                                [float(v) for v in a.get('xyz').split()] if a is not None else None)
    chain, link = [], tip
    while link in joints:
        chain.append(joints[link])
        link = joints[link][2]
    return chain[::-1]


CHAIN = load_chain()


def fk(q):
    values = dict(zip(ARM, q))
    R, p = np.eye(3), np.zeros(3)
    for name, kind, _, xyz, rpy, axis in CHAIN:
        p = p + R @ xyz
        R = R @ rpy
        if kind in ('revolute', 'continuous'):
            R = R @ rot_axis(axis, values.get(name, 0.))
    return R, p


def down(yaw):   # pick_demo.down: approach -Z, fingers closing along yaw
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[0., c, s], [0., s, -c], [-1., 0., 0.]])


def log_rot(R):
    angle = math.acos(max(-1., min(1., (np.trace(R) - 1) / 2)))
    if angle < 1e-9:
        return np.zeros(3)
    if angle > math.pi - 1e-6:   # 180 deg: axis from the symmetric part
        axis = np.sqrt(np.maximum(np.diag(R) + 1, 0) / 2)
        i = int(np.argmax(axis))
        axis = (R[:, i] + np.eye(3)[i]) / math.sqrt(2 * (1 + R[i, i]))
        return axis * angle
    return angle / (2 * math.sin(angle)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def ik(target_R, target_p, seed, steps=24):
    """Follow the TCP from the seed pose to the target in small steps: the arm keeps its
    configuration (elbow, wrist) like a continuous move would, instead of jumping branches."""
    q = np.array(seed, float)
    R0, p0 = fk(q)
    w = log_rot(target_R @ R0.T)
    for k in range(1, steps + 1):
        f = k / steps
        q = _ik(rot_axis(w, np.linalg.norm(w) * f) @ R0 if np.linalg.norm(w) > 1e-9 else R0,
                p0 + f * (target_p - p0), q, 40 if k == steps else 8, k == steps)
        if q is None:
            return None
    return q


def _ik(target_R, target_p, seed, iters, strict):
    q = np.array(seed, float)
    for _ in range(iters):
        R, p = fk(q)
        err_p = target_p - p
        dR = target_R @ R.T
        err_r = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        err = np.concatenate([err_p, err_r])
        if np.linalg.norm(err_p) < 1e-4 and np.linalg.norm(err_r) < 1e-3:
            return q
        J = np.zeros((6, 6))
        for i in range(6):
            dq = q.copy(); dq[i] += 1e-6
            R2, p2 = fk(dq)
            dR2 = R2 @ R.T
            J[:3, i] = (p2 - p) / 1e-6
            J[3:, i] = 0.5 * np.array([dR2[2, 1] - dR2[1, 2], dR2[0, 2] - dR2[2, 0], dR2[1, 0] - dR2[0, 1]]) / 1e-6
        q = q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
    return None if strict else q


def seed_towards(scan, x, y):
    seed = list(scan)
    seed[0] += math.atan2(y, x)
    return seed


def spot_score(scan, x, y, z):
    """(shape, pan) for the TCP at (x, y, z), worst over the finger yaws (each yaw takes the
    better of yaw and yaw + 180). shape: largest offset of shoulder_lift..wrist_2 from the
    scan pose as a fraction of the cable half-width, i.e. how much the arm changes shape;
    pan: base angle from the scan pose (deg). (inf, nan) if a yaw cannot stay inside
    the cable limits (all six joints, wrist_3 included) in the scan-pose configuration."""
    home = np.array(scan)
    worst, pans = 0., []
    for yaw in YAWS:
        best = (math.inf, math.nan)
        for flip in (0., math.pi):
            q = ik(down(yaw + flip), np.array([x, y, z]), seed_towards(scan, x, y))
            if q is None:
                continue
            q = q + 2 * math.pi * np.round((np.array(CABLE_CENTRE) - q) / (2 * math.pi))
            if np.any(np.abs(q) > LIMITS) or np.any(np.abs(q - CABLE_CENTRE) > CABLE):
                continue
            shape = float(np.max(np.abs(q - home)[1:5] / CABLE[1:5]))
            if shape < best[0]:
                best = (shape, math.degrees(q[0] - home[0]))
        if not math.isfinite(best[0]):
            return math.inf, math.nan
        worst = max(worst, best[0])
        pans.append(best[1])
    return worst, float(np.mean(pans))


GRID = .05   # spot grid (m); areas are scored on the grid points inside them


def _score(job):
    return spot_score(*job)


def score_grid(scan, xs, ys, surface, heights, pool, label=''):
    """Per grid point: worst shape over the heights, and the base angle."""
    jobs = [(scan, x, y, surface + h) for x in xs for y in ys for h in heights]
    results = []
    for done, result in enumerate(pool.imap(_score, jobs, chunksize=8), 1):
        results.append(result)
        if done % 200 == 0 or done == len(jobs):
            print(f'\r  {label}: {done}/{len(jobs)} spots', end='' if done < len(jobs) else '\n', flush=True)
    out = np.array(results).reshape(len(xs), len(ys), len(heights), 2)
    with warnings.catch_warnings():   # unreachable points: all-NaN mean
        warnings.simplefilter('ignore', RuntimeWarning)
        pan = np.nanmean(np.where(np.isfinite(out[..., 0]), out[..., 1], np.nan), axis=2)
    return out[..., 0].max(axis=2), pan


def area_score(grid, xs, ys, rect, inset=.03):
    """(worst shape, min pan, max pan) over the grid points inside the rectangle (shrunk by inset)."""
    shape, pan = grid
    x0, x1, y0, y1 = rect
    ix = (xs >= x0 + inset - 1e-9) & (xs <= x1 - inset + 1e-9)
    iy = (ys >= y0 + inset - 1e-9) & (ys <= y1 - inset + 1e-9)
    if not ix.any() or not iy.any():
        return math.inf, math.nan, math.nan
    sub = np.ix_(ix, iy)
    worst = float(shape[sub].max())
    if not math.isfinite(worst):
        return math.inf, math.nan, math.nan
    return worst, float(pan[sub].min()), float(pan[sub].max())


def overlaps_base(rect, radius=.15):
    x0, x1, y0, y1 = rect
    return math.hypot(max(x0, min(0., x1)), max(y0, min(0., y1))) < radius


def rect_at(cx, cy, sx, sy):
    return (cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2)


def apart(r1, r2, gap=.05):
    return r1[1] + gap <= r2[0] or r2[1] + gap <= r1[0] or r1[3] + gap <= r2[2] or r2[3] + gap <= r1[2]


def describe(name, rect, sc):
    worst, lo, hi = sc
    if not math.isfinite(worst):
        return f'{name} X {rect[0]:+.2f}..{rect[1]:+.2f} Y {rect[2]:+.2f}..{rect[3]:+.2f}: out of reach'
    return (f'{name} X {rect[0]:+.3f}..{rect[1]:+.3f} Y {rect[2]:+.3f}..{rect[3]:+.3f}: '
            f'shape {worst:.2f}, base {lo:+.0f}..{hi:+.0f} deg from the scan heading')


def travel(a, b):
    return max(abs(a[2] - b[1]), abs(b[2] - a[1]))


# Both profile-table decks (scene.py): Table_Plus Y -0.30..0.30 and the left table
# Y 0.30..0.90, X -0.184..1.014. Areas may stand anywhere on them.
DECK = (-.184, 1.014, -.300, .900)
BUFFERS = {'N': (.050, .330, .300, .550), 'F': (.330, .490, .300, .440)}


def optimize_cell(maps, xs, ys, gap=.05, keep=400, priority='worst', move_staging=False, free_buffers=False,
                  max_shape=math.inf):
    """Pallet, N and F buffers (and with move_staging the staging area too) anywhere on the
    decks, both orientations, clear of the base and each other. Ranked by the largest base
    turn over the moves the task makes (staging->pallet/N/F, N->pallet, F->pallet), then
    their sum, then shape. priority 'pallet': the most frequent move, staging->pallet,
    first (H and N go straight on the pallet), then the largest turn of the rest.
    free_buffers: the buffers keep their area but may take any side ratio up to 3:1."""
    def shapes(size):
        if not free_buffers:
            return {size, size[::-1]}
        area = size[0] * size[1]
        out = set()
        for ratio in (1., 1.5, 2., 2.5, 3.):
            a = round(math.sqrt(area * ratio) / .005) * .005
            b = round(area / a / .005 + .4999) * .005   # round up: keep at least the area
            out |= {(round(a, 3), round(b, 3)), (round(b, 3), round(a, 3))}
        return out

    def options(name, size, grid, buffer=False):
        found = []
        for sx, sy in (shapes(size) if buffer else {size, size[::-1]}):
            for cx in np.round(np.arange(DECK[0] + sx / 2, DECK[1] - sx / 2 + 1e-9, .025), 3):
                for cy in np.round(np.arange(DECK[2] + sy / 2, DECK[3] - sy / 2 + 1e-9, .025), 3):
                    rect = rect_at(cx, cy, sx, sy)
                    if overlaps_base(rect) or (not move_staging and not apart(rect, STAGING, gap)):
                        continue
                    sc = area_score(grid, xs, ys, rect)
                    if sc[0] <= max_shape:
                        found.append((rect, sc))
        print(f'{name}: {len(found)} spots on the decks in reach')
        return found

    def arrays(found):
        return np.array([r for r, _ in found]), np.array([sc for _, sc in found])

    def turn(a, b):   # a, b: (..., 3) score arrays; worst base turn between any two spots
        return np.maximum(np.abs(a[..., 2] - b[..., 1]), np.abs(b[..., 2] - a[..., 1]))

    def clear(r1, r2):
        return ((r1[..., 1] + gap <= r2[..., 0]) | (r2[..., 1] + gap <= r1[..., 0]) |
                (r1[..., 3] + gap <= r2[..., 2]) | (r2[..., 3] + gap <= r1[..., 2]))

    size = lambda r: (round(r[1] - r[0], 3), round(r[3] - r[2], 3))
    P, Ps = arrays(options('pallet', size(PALLET), maps['pallet']))
    N, Ns = arrays(options('N buffer', size(BUFFERS['N']), maps['table'], True))
    F, Fs = arrays(options('F buffer', size(BUFFERS['F']), maps['table'], True))
    if move_staging:
        # The staging area keeps its orientation (the wrist camera's view of it).
        S, Ss = arrays([o for o in options('staging', size(STAGING), maps['table'])
                        if abs((o[0][1] - o[0][0]) - (STAGING[1] - STAGING[0])) < 1e-6])
    else:
        S, Ss = np.array([STAGING]), np.array([area_score(maps['table'], xs, ys, STAGING)])

    best = []
    for si in range(len(S)):
        srect, staging = S[si], Ss[si]
        pok, nok, fok = clear(P, srect), clear(N, srect), clear(F, srect)
        tp, tn, tf = turn(staging, Ps), turn(staging, Ns), turn(staging, Fs)
        pn = turn(Ps[:, None], Ns[None])
        worst = np.maximum(np.maximum(tp[:, None], tn[None]), pn)
        worst[~(clear(P[:, None], N[None]) & pok[:, None] & nok[None])] = np.inf
        total = tp[:, None] + tn[None] + pn
        rank1 = np.round(worst / 5)
        if priority == 'pallet':
            rank1 = np.where(np.isfinite(worst), np.round(tp / 5)[:, None] * 1000 + np.round(worst / 5), np.inf)
        for flat in np.lexsort((total.ravel(), rank1.ravel()))[:keep if not move_staging else 60]:
            i, j = np.unravel_index(flat, worst.shape)
            if not math.isfinite(worst[i, j]):
                break
            pf = turn(Ps[i], Fs)
            w = np.maximum(np.maximum(worst[i, j], tf), pf)
            w[~(clear(P[i], F) & clear(N[j], F) & fok)] = np.inf
            t = total[i, j] + tf + pf
            shape = np.maximum(max(staging[0], Ps[i, 0], Ns[j, 0]), Fs[:, 0])
            k = int(np.lexsort((shape, t, np.round(w / 5)))[0])
            if math.isfinite(w[k]):
                first = round(tp[i] / 5) if priority == 'pallet' else 0
                best.append((first, round(w[k] / 5), t[k], shape[k], w[k], si, i, j, k))
    best.sort()

    def report(label, srect, staging, p, ps, n, ns, f, fs):
        moves = {'staging-pallet': turn(staging, ps), 'staging-N': turn(staging, ns), 'staging-F': turn(staging, fs),
                 'N-pallet': turn(ns, ps), 'F-pallet': turn(fs, ps)}
        print(f'\n{label}: largest base turn {max(moves.values()):.0f} deg, sum {sum(moves.values()):.0f} deg, '
              f'largest shape {max(staging[0], ps[0], ns[0], fs[0]):.2f}')
        for name, rect, sc in (('staging', srect, staging), ('pallet', p, ps), ('N buffer', n, ns), ('F buffer', f, fs)):
            print('  ' + describe(f'{name:8s}', tuple(rect), sc))
        print('  turns: ' + ', '.join(f'{k} {v:.0f}' for k, v in moves.items()))
        print(f'  buffer sizes: N {n[1] - n[0]:.3f} x {n[3] - n[2]:.3f}, F {f[1] - f[0]:.3f} x {f[3] - f[2]:.3f} m')

    cur = [np.array(area_score(maps[g], xs, ys, r)) for g, r in
           (('table', STAGING), ('pallet', PALLET), ('table', BUFFERS['N']), ('table', BUFFERS['F']))]
    if all(math.isfinite(c[0]) for c in cur):
        report('current cell', STAGING, cur[0], PALLET, cur[1], BUFFERS['N'], cur[2], BUFFERS['F'], cur[3])
    else:
        print('\ncurrent cell: ' + ', '.join(name for name, c in zip(('staging', 'pallet', 'N buffer', 'F buffer'), cur)
                                            if not math.isfinite(c[0])) + ' out of reach from this home pose')
    shown = []
    for *_, si, i, j, k in best:
        if any(np.abs(S[si] - z).max() < .1 and np.abs(P[i] - a).max() < .1 and np.abs(N[j] - b).max() < .1
               for z, a, b in shown):
            continue
        shown.append((S[si], P[i], N[j]))
        report(f'option {len(shown)}', S[si], Ss[si], P[i], Ps[i], N[j], Ns[j], F[k], Fs[k])
        if len(shown) == 4:
            break


def main():
    global CABLE_CENTRE, STAGING, DECK
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scan', choices=tuple(SCAN), default='scan_high', help='home pose the arm should keep')
    ap.add_argument('--table', type=float, nargs=2, default=(STAGING[1] - STAGING[0], STAGING[3] - STAGING[2]),
                    metavar=('X', 'Y'), help='staging area size (m)')
    ap.add_argument('--pallet', type=float, nargs=2, default=(PALLET[1] - PALLET[0], PALLET[3] - PALLET[2]),
                    metavar=('X', 'Y'), help='pallet deck size (m); 0.3 0.2 turns it')
    ap.add_argument('--cell', action='store_true',
                    help='place the pallet and both buffers anywhere on the two profile tables (staging fixed)')
    ap.add_argument('--priority', choices=('worst', 'pallet'), default='worst',
                    help='--cell ranking: largest turn of any move, or staging->pallet first')
    ap.add_argument('--cable-centre', choices=('scan', 'home'), default=None,
                    help="centre of the cable ranges (default: 'home' for --scan vertical, else 'scan')")
    ap.add_argument('--staging', type=float, nargs=4, metavar=('X0', 'X1', 'Y0', 'Y1'),
                    help='staging area (m) instead of scene.py STAGING')
    ap.add_argument('--free-buffers', action='store_true', help='--cell: buffers keep their area, any side ratio')
    ap.add_argument('--max-shape', type=float, default=math.inf,
                    help='--cell: leave out areas whose arm shape change is above this (e.g. 0.8)')
    ap.add_argument('--keep-front', type=float, metavar='X', help='--cell: no pallet or buffer beyond this X (m)')
    ap.add_argument('--move-staging', action='store_true', help='--cell: the staging area may move too')
    ap.add_argument('--cache', help='save/load the reach maps here (.npz) to rerun the search quickly')
    args = ap.parse_args()
    scan = SCAN[args.scan]
    if args.staging:
        STAGING = tuple(args.staging)
    if args.keep_front is not None:
        DECK = (DECK[0], args.keep_front, DECK[2], DECK[3])
    if (args.cable_centre or ('home' if args.scan == 'vertical' else 'scan')) == 'home':
        CABLE_CENTRE = scan
    print(f'cable ranges centred on {"the home pose" if CABLE_CENTRE is scan else "scan"}')
    print(f'home {args.scan}: TCP at {np.round(fk(scan)[1], 3).tolist()}')
    print('shape = largest change of shoulder_lift..wrist_2 from the home pose / cable half-width '
          '(0 = arm keeps its shape, 1 = cable limit); base = shoulder_pan turn\n')
    xs = np.round(np.arange(-.50, .85 + 1e-9, GRID), 3)
    ys = np.round(np.arange(-.75, .90 + 1e-9, GRID), 3)
    cache = Path(args.cache) if args.cache else None
    if cache and cache.exists():
        saved = np.load(cache)
        xs, ys = saved['xs'], saved['ys']
        maps = {name: (saved[name][0], saved[name][1]) for name in ('table', 'pallet')}
    else:
        with Pool() as pool:
            print('computing reach maps (about 5 min on 20 cores; --cache saves them for the next run)', flush=True)
            maps = {'table': score_grid(scan, xs, ys, TABLE_Z, TABLE_HEIGHTS, pool, 'table/buffer heights'),
                    'pallet': score_grid(scan, xs, ys, PALLET_TOP, PALLET_HEIGHTS, pool, 'pallet heights')}
        if cache:
            np.savez(cache, xs=xs, ys=ys, table=np.stack(maps['table']), pallet=np.stack(maps['pallet']))
    if args.cell:
        optimize_cell(maps, xs, ys, priority=args.priority, move_staging=args.move_staging,
                      free_buffers=args.free_buffers, max_shape=args.max_shape)
        return
    now_t, now_p = area_score(maps['table'], xs, ys, STAGING), area_score(maps['pallet'], xs, ys, PALLET)
    print('current layout')
    print('  ' + describe('table ', STAGING, now_t))
    print('  ' + describe('pallet', PALLET, now_p))
    if math.isfinite(now_t[0]) and math.isfinite(now_p[0]):
        print(f'  table <-> pallet base turn up to {travel(now_t, now_p):.0f} deg')

    def candidates(name, size):
        found = []
        for cx in xs:
            for cy in ys:
                rect = rect_at(cx, cy, *size)
                if overlaps_base(rect):
                    continue
                sc = area_score(maps[name], xs, ys, rect)
                if math.isfinite(sc[0]):
                    found.append((rect, sc))
        return found

    tables, pallets = candidates('table', args.table), candidates('pallet', args.pallet)
    pairs = []
    for t_rect, t in tables:
        for p_rect, p in pallets:
            if apart(t_rect, p_rect):
                cost = max(t[0], p[0], travel(t, p) / 180.)   # 180 deg: real_pick cable_travel_deg
                pairs.append((cost, t_rect, t, p_rect, p))
    pairs.sort(key=lambda item: item[0])
    print(f'\nbest layouts ({len(pairs)} tried; score = max(table shape, pallet shape, base turn / 180 deg)):')
    shown = []
    for cost, t_rect, t, p_rect, p in pairs:
        if any(abs(t_rect[0] - a[0]) < .1 and abs(t_rect[2] - a[2]) < .1 and abs(p_rect[0] - b[0]) < .1
               and abs(p_rect[2] - b[2]) < .1 for a, b in shown):
            continue
        shown.append((t_rect, p_rect))
        print(f'  {cost:.2f}  ' + describe('table', t_rect, t) + '\n        ' + describe('pallet', p_rect, p)
              + f'\n        table <-> pallet base turn up to {travel(t, p):.0f} deg')
        if len(shown) == 8:
            break
    t_rect = STAGING
    best = [(max(now_t[0], p[0], travel(now_t, p) / 180.), r, p) for r, p in pallets if apart(t_rect, r)]
    best.sort(key=lambda item: item[0])
    print('\nwith the table where it is, best pallet spots:')
    for cost, r, p in best[:6]:
        print(f'  {cost:.2f}  ' + describe('pallet', r, p) + f', turn from table up to {travel(now_t, p):.0f} deg')


if __name__ == '__main__':
    main()
