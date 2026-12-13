#!/usr/bin/env python3
"""Search the fixed-camera inspection and the two-deck cell for the vertical UR5e.

No ROS. Angles in radians, lengths in metres. Scores use actual offsets in joint
space between task waypoints, not a Cartesian distance or an estimate of time.
Recheck the finalists with the collision planner and the physics simulator.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

from layout_reach import CABLE, SCAN, fk

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pbl_cell'))
from cell_layouts import LAYOUTS  # noqa: E402

HOME = np.array(SCAN['vertical'])
FRONT = np.array([1.084, 0., .501])
GAP = .050
WEIGHTS = np.array([1.25, 1., 1., 1.15, 1.15, 1.25])


def vec(*args):
    return np.stack(np.broadcast_arrays(*args), axis=-1)


def dot(x, y):
    return np.sum(x * y, axis=-1)


def vertical_ik(tcp, approach, closing):
    """Batched closed form for the positive-elbow, negative-wrist_2 branch.

    Dimensions and axes are those of config/robot.urdf (including the AG95).
    Unreachable inputs return NaNs. This is an offline model, not a controller.
    """
    w = tcp - .29 * approach   # wrist_3 origin
    with np.errstate(invalid='ignore', divide='ignore'):
        pan = np.arctan2(w[..., 1], w[..., 0]) - np.arcsin(.134 / np.hypot(w[..., 0], w[..., 1]))
        u = vec(np.cos(pan), np.sin(pan), 0)
        v = vec(-np.sin(pan), np.cos(pan), 0)
        k = np.array([0, 0, 1])
        q5 = -np.arccos(dot(approach, v))
        angle = np.arctan2(-approach[..., 2], dot(approach, u))
        x = dot(w, u) - .1 * np.sin(angle)
        z = w[..., 2] - .163 - .1 * np.cos(angle)
        q3 = np.arccos((x*x + z*z - .425**2 - .392**2) / (2 * .425 * .392))
        q2 = np.arctan2(-z, x) - np.arctan2(.392 * np.sin(q3), .425 + .392 * np.cos(q3))
        q4 = angle - np.pi - q2 - q3
        ca, sa = np.cos(angle)[..., None], np.sin(angle)[..., None]
        ez = sa*u + ca*k
        ex = np.cos(q5)[..., None] * (ca*u - sa*k) + np.sin(q5)[..., None]*v
        q6 = np.arctan2(dot(closing, ez), -dot(closing, ex))
    q = vec(pan, q2, q3, q4, q5, q6)
    return q + 2*np.pi * np.rint((HOME-q) / (2*np.pi))


def down(x, y, z, yaw=np.pi/2):
    return vertical_ik(vec(x, y, z), np.array([0., 0., -1.]), vec(np.cos(yaw), np.sin(yaw), 0.))


def inspection(centre, tilt, azimuth, up):
    t, b = np.radians(tilt), np.radians(azimuth)
    axis = vec(np.sin(t)*np.cos(b), np.sin(t)*np.sin(b), -np.cos(t))
    closing = vec(-np.sin(b), np.cos(b), 0)
    return vertical_ik(centre - up*axis, axis, closing), axis


def front_margin(centre):
    # Distance to the four side planes of the 1280 x 720, 42 deg vertical FOV.
    x, y, z = np.moveaxis(FRONT - centre, -1, 0)
    depth = (x + z) / np.sqrt(2)
    vf = np.radians(21)
    hf = np.arctan(np.tan(vf) * 1280/720)
    return np.minimum(depth*np.sin(vf) - np.abs(x-z)/np.sqrt(2)*np.cos(vf),
                      depth*np.sin(hf) - np.abs(y)*np.cos(hf))


def effort(delta):
    d = np.abs(delta)
    return np.degrees(np.sum(d * WEIGHTS, axis=-1) + 2*d.max(axis=-1))


def camera_search(compare=False):
    """Keep an 80 mm bounding sphere in view and see the bottom at <=66 deg
    from the face normal at object centre. Allow at least 5% cable headroom.
    The two wrist views straddle neutral. Score the first five joints here,
    since the last one can roll independently of the approach direction.
    """
    pick, place = down(.64, 0, .18), down(.55, .35, .18)
    grid = np.mgrid[660:901:10, -220:221:10, 210:361:5].reshape(3, -1).T / 1000
    grid = grid[front_margin(grid) >= .080]
    line = FRONT - grid
    line /= np.linalg.norm(line, axis=1, keepdims=True)
    limits = [None, 45., 40.] if compare else [None]
    candidates = {limit: [] for limit in limits}
    for tilt in range(50, 81):
        yaw = np.arange(-55, 56)[None, :]
        t, b = np.radians(tilt), np.radians(yaw)
        axis = vec(np.sin(t)*np.cos(b), np.sin(t)*np.sin(b), -np.cos(t))
        cosine = dot(line[:, None, :], axis)
        i, j = np.where(cosine >= np.cos(np.radians(66)))
        if not i.size:
            continue
        # TCP above the centre ranges from -14 mm (C4) to +25 mm (B6).
        q = np.stack([inspection(grid[i], tilt, yaw[0, j], up)[0] for up in (-.015, .025)])
        cap = (np.abs(q-HOME) / CABLE).max(axis=(0, 2))
        mask = [1, 1, 1, 1, 1, 0]
        score = (effort((q-pick) * mask) + effort((place-q) * mask)).max(axis=0)
        score[~(cap <= .95)] = np.inf
        j5 = np.degrees(np.abs(q[..., 4]+np.pi/2)).max(axis=0)
        j4 = np.degrees(np.abs(q[..., 3]-pick[3])).max(axis=0)
        for limit in limits:
            cost = score if limit is None else np.where(j5 <= limit, score, np.inf)
            k = cost.argmin()
            if np.isfinite(cost[k]):
                candidates[limit].append((cost[k], *grid[i[k]], tilt, yaw[0, j[k]], cap[k],
                                          np.degrees(np.arccos(cosine[i[k], j[k]])), j4[k], j5[k]))
    if compare:
        print('J5 cap from -90 deg: score, centre (m), tilt, azimuth, cable fraction, incidence, pick dJ4, dJ5')
        for limit, options in candidates.items():
            print(limit, np.round(min(options), 4).tolist() if options else 'no feasible candidate')
    best = min(candidates[None])
    centre = np.array(best[1:4])
    print('camera: centre', centre, 'tilt, azimuth', best[4:6], 'cable fraction %.3f, incidence %.1f deg, '
          'FOV plane margin %.1f mm' % (best[6], best[7], 1000*front_margin(centre)))
    return centre, best[4], best[5]


def clear(a, b):
    return ((a[..., 1]+GAP <= b[..., 0]+1e-9) | (b[..., 1]+GAP <= a[..., 0]+1e-9) |
            (a[..., 3]+GAP <= b[..., 2]+1e-9) | (b[..., 3]+GAP <= a[..., 2]+1e-9))


def points(rects, inset=.025):
    """Centre plus perimeter samples, including the extremes a small part reaches."""
    t = np.linspace(0., 1., 3)
    return tuple(rects[:, i, None] + inset + f * (rects[:, i+1, None] - rects[:, i, None] - 2*inset)
                 for i, f in [(0, np.tile(t, 3)), (2, np.repeat(t, 3))])


def options(sizes, heights, region, nearby=None):
    # Table seam at Y=300. No rigid board or pallet spans it. Buffers are marked
    # on the surface. Keep the supply area on the operator's deck and the pallet
    # on the other deck, outside the inspection and refill area.
    areas = []
    for sx, sy in sorted(sizes):
        xs, ys = range(-175, 1015-sx, 25), range(-300, 901-sy, 25)
        if nearby is not None:
            x0, _, y0, _ = np.rint(1000*nearby[region]).astype(int)
            xs, ys = range(x0-25, x0+26, 5), range(y0-25, y0+26, 5)
        for x in xs:
            for y in ys:
                if x < -184 or x+sx > 1014 or y < -300 or y+sy > 900:
                    continue
                if (region == 0 and y+sy > 300) or (region == 1 and y < 300):
                    continue
                if np.hypot(max(x, 0, -x-sx), max(y, 0, -y-sy)) < 150:
                    continue
                areas.append((x, x+sx, y, y+sy))
    r = np.array(areas)/1000
    x, y = points(r)
    q = down(x[..., None], y[..., None], np.array(heights))
    cap = (np.abs(q-HOME) / CABLE).max(axis=(1, 2, 3))
    ok = (cap <= .90) & (q[..., 2].min(axis=(1, 2)) >= np.radians(20))
    return r[ok]


def summary(cost):
    return .65*cost.mean(axis=-1) + .35*cost.max(axis=-1)


def endpoint_cost(rects, home, camera, deck):
    """Inspection -> pre-place -> release -> lift -> scan. Sample both closing axes."""
    x, y = points(rects)
    scores = []
    for yaw in (0., np.pi/2):
        above = down(x, y, .18 + deck, yaw)
        # Prefer the equivalent closing direction closest to camera exit and home.
        roll = above[..., 5]
        alt = roll - np.sign(roll)*np.pi
        mid = (camera[5]+home[5])/2
        low = down(x, y, .04 + deck, yaw)
        descent = effort(low-above)
        above[..., 5] = np.where(abs(roll-mid) < abs(alt-mid), roll, alt)
        scores.append(effort(above-camera) + 2*descent + effort(above-home))
    return summary(np.concatenate(scores, axis=1))


def source_cost(s, home, camera):
    x, y = points(s[None])
    # Representative finger yaw and camera offset, then the two views.
    close = down(x-.1035, y, .21)
    low, above, lift = down(x, y, .04), down(x, y, .14), down(x, y, .18)
    return summary(effort(home-close)+effort(close-above)+effort(above-low)+effort(low-lift)
                   + effort(lift-camera))[0]


def transfer_cost(q1, q2):
    """Cost between area centres and worst travel over all pairs of edge samples.

    The extreme joint differences are conservative (different corners may
    maximise different joints). Same vertical closing direction at both ends.
    """
    extreme = np.maximum(q1.max(axis=-2)-q2.min(axis=-2), q2.max(axis=-2)-q1.min(axis=-2))
    return .65*effort(q1[..., 4, :]-q2[..., 4, :]) + .35*effort(extreme)


def scan(rect):
    # At Z=.475 the wrist D435 sees 717 x 403 mm at the tallest object's top.
    x, y = (rect[0]+rect[1])/2 - .1035, (rect[2]+rect[3])/2
    return down(x, y, .475)


def pan(q1, q2):
    a, b = q1[..., 0], q2[..., 0]
    return np.degrees(np.maximum(a.max(axis=-1)-b.min(axis=-1), b.max(axis=-1)-a.min(axis=-1)))


def best_pair(a, b, ac, bc):
    # Non-overlap is the union of four half-spaces. For each one tabulate
    # the cheapest B at or beyond each mm, then look it up for every A.
    score = np.full(len(a), np.inf)
    for i, j, sign in [(0, 1, 1), (1, 0, -1), (2, 3, 1), (3, 2, -1)]:
        costs = np.full(2301, np.inf)
        np.minimum.at(costs, 1150+np.rint(sign*1000*b[:, j]).astype(int), bc)
        index = 1150+np.rint(1000*(sign*a[:, i]-GAP)).astype(int)
        score = np.minimum(score, np.minimum.accumulate(costs)[index])
    j = np.argmin(score+ac)
    k = np.argmin(np.where(clear(a[j], b), bc, np.inf))
    return ac[j]+score[j], a[j], b[k]


def search(camera, nearby=None, mixed_views=False, left_buffers=False):
    """Minimise a weighted joint travel score over a finite set of rectangles.

    Model 60% direct and 20% via each buffer. Charge a buffer for both its
    deposit and retrieval. For each staging/pallet pair the two buffer scores
    are additive except for overlap, so find their exact best compatible pair
    using prefix minima. Include the largest base swings even if an item
    skips inspection because its label was already visible at scan time.
    """
    def orientations(*sizes):
        return set(sizes) | {(y, x) for x, y in sizes}

    heights = (-.007, .08, .22)  # includes real bare deck and simulated board
    staging = options({(350, 500)}, heights, 0, nearby)
    pallet = options(orientations((300, 200)), (.034, .14, .31), 1, nearby)
    # Allow longer, thinner buffers: preserve at least 360/240 cm² and
    # provide a row for 3 N or 2 F parts (including diameter 80 mm).
    n = options(orientations((300, 150), (350, 130), (400, 115), (300, 120),
                             (315, 115), (330, 110), (280, 130)), heights, 2, nearby)
    f = options(orientations((200, 120), (220, 110), (210, 115), (200, 140)), heights, 3, nearby)
    if left_buffers:
        n, f = n[n[:, 2] >= .3], f[f[:, 2] >= .3]
    print('reachable rectangles (S P N F)', *map(len, (staging, pallet, n, f)), flush=True)

    def view(yaw):
        pose = camera.copy()
        pose[5] += np.radians(90.-yaw)
        return pose

    # The intermediate turns are independent of layout. Only the two
    # endpoints influence the route to and from the inspection point.
    sweeps = [(180, 90)]
    if mixed_views:
        # One bottom view, or either rotation direction for the manual,
        # box and large hexagonal-prism sweeps. Only endpoints affect the
        # layout: the intermediate turns cost the same in every cell.
        sweeps.extend([(90, 180), (135, 135), (210, 70), (70, 210), (250, 80), (80, 250)])
    cases = [(view(start), view(end)) for start, end in sweeps]

    def end_cost(rects, home, deck):
        return np.mean([endpoint_cost(rects, home, last, deck) for _, last in cases], axis=0)

    best = []
    for s in staging:
        home = scan(s)
        first = np.mean([source_cost(s, home, first_view) for first_view, _ in cases])
        if not np.isfinite(first) or np.max(np.abs(home-HOME)/CABLE) > .35:
            continue
        qs = down(*points(s[None]), .18)[0]
        p, a, b = [r[clear(r, s) & (pan(qs, down(*points(r), .18)) <= limit)]
                   for r, limit in [(pallet, 80.), (n, 95.), (f, 95.)]]
        if not min(len(p), len(a), len(b)):
            continue
        ps = end_cost(p, home, .025)
        qa, qb, qp = [down(*points(r), .18) for r in (a, b, p)]
        ac = end_cost(a, home, 0.) + summary(effort(qa-home))
        bc = end_cost(b, home, 0.) + summary(effort(qb-home))
        # The return from the pallet is paid for on direct and buffered routes.
        ps = .6*ps + .4*summary(effort(qp-home))
        ps += 4*pan(qs, qp)
        ac += 8*pan(qs, qa)
        bc += 8*pan(qs, qb)
        for i, pi in enumerate(p):
            ia, ib = np.flatnonzero(clear(pi, a)), np.flatnonzero(clear(pi, b))
            if not len(ia) or not len(ib):
                continue
            ia = ia[pan(qa[ia], qp[i]) <= 90]
            ib = ib[pan(qb[ib], qp[i]) <= 90]
            if not len(ia) or not len(ib):
                continue
            an = ac[ia] + transfer_cost(qa[ia], qp[i])
            bf = bc[ib] + transfer_cost(qb[ib], qp[i])
            pair, na, fb = best_pair(a[ia], b[ib], an, bf)
            if np.isfinite(pair):
                best.append((first+ps[i]+.2*pair, s, pi, na, fb))
    print('feasible staging/pallet pairs', len(best))
    if not best:
        raise ValueError('no compatible layout under the selected reach and motion constraints')
    best.sort(key=lambda row: row[0])
    for score, *rects in best[:3]:
        print('score %.2f' % score, np.rint(np.array(rects)*1000).astype(int).tolist())
    return best[0][1:]


def report(rects, home):
    print('scan joints', home.tolist(), 'deg', np.degrees(home).round(2))
    print('scan TCP', fk(home)[1].round(4))
    qs = down(*points(np.array(rects)), .18)
    lo, hi = np.degrees(qs[..., 0].min(axis=1)), np.degrees(qs[..., 0].max(axis=1))
    print('base travel at 25 mm inset, degrees', {k: round(max(hi[i]-lo[j], hi[j]-lo[i]), 1)
          for k, i, j in [('SP', 0, 1), ('SN', 0, 2), ('SF', 0, 3), ('NP', 2, 1), ('FP', 3, 1)]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mixed-views', action='store_true',
                        help='also include bottom-only and both directions of the manual, box and hex sweeps')
    parser.add_argument('--compare', action='store_true',
                        help='also evaluate smaller J5 turns and keeping both buffers on the left deck')
    args = parser.parse_args()
    centre, tilt, azimuth = camera_search(args.compare)
    pose, _ = inspection(centre, tilt, azimuth, 0.)
    cell = LAYOUTS['vertical']
    report([cell['staging'], cell['pallet'], cell['buffers']['N'], cell['buffers']['F']], HOME)
    for mixed in ([False, True] if args.mixed_views else [False]):
        print('mixed view directions' if mixed else 'two views')
        result = search(pose, mixed_views=mixed)
        result = search(pose, result, mixed_views=mixed)
        report(result, scan(result[0]))
    if args.compare:
        print('two views, both buffers on left deck')
        result = search(pose, left_buffers=True)
        result = search(pose, result, left_buffers=True)
        report(result, scan(result[0]))
