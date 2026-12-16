"""Plan-view maps (5 heights, 25 mm) and the X-Z side section (20 mm) of the top-down grasp workspace.

A cell code is a bit set: 1 every finger yaw reachable, 2 ... inside the cable ranges around 'scan',
4 ... around 'vertical', 8 some yaw reachable. Collisions: elbow/wrist/TCP frames below the deck, and
wrist/TCP frames inside the base column (r < 0.11 m below 0.20 m). Also a Monte Carlo any-orientation
TCP envelope for the side section.

    python3 compute.py out/workspace.json [--workers 4]
"""
import argparse, json, math, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import urik as U

try:   # cell layouts when pbl_cell/cell_layouts.py exists, else the cell as built
    sys.path.insert(0, str(U.WS / 'src/pbl_cell'))
    import cell_layouts
    LAYOUTS = cell_layouts.LAYOUTS
except ImportError:
    LAYOUTS = {'current': {'staging': (.30, .65, -.25, .25), 'pallet': (-.180, .020, .300, .600),
                           'buffers': {'N': (.050, .330, .300, .550), 'F': (.330, .490, .300, .440)}}}

SCAN = np.array([-2.772574489, -1.941409139, -0.471920462, 0.842533276, -1.570796330, 3.510610822])
VERT = np.array([-0.246155, -1.173898, 0.359791, -0.756798, -1.570867, -0.246196])
CABLE = np.radians([150, 115, 140, 125, 105, 150])
LIM = np.array([2, 2, 1, 2, 2, 2]) * math.pi
YAWS = np.radians(np.arange(0, 180, 22.5))   # finger closing yaws; each may also use yaw + 180

def down(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4); T[:3, :3] = [[0., c, s], [0., s, -c], [-1., 0., 0.]]; return T

def points_dh(q):
    """Joint origins (DH frames 1..6) and TCP, world frame."""
    T = U.PRE.copy(); pts = []
    for i in range(6):
        T = T @ U.dh(i, q[i]); pts.append(T[:3, 3].copy())
    pts.append((T @ U.POST)[:3, 3]); return np.array(pts)

def collides(q):
    p = points_dh(q)
    # frames 2.. (elbow, wrists, TCP) above the deck (Z -0.015) with margin; wrist/tool frames clear of the base column
    if np.any(p[1:, 2] < 0.0): return True
    r = np.hypot(p[2:, 0], p[2:, 1])
    return bool(np.any((r < 0.11) & (p[2:, 2] < 0.20)))

def near(q, centre):
    q = q + 2 * math.pi * np.round((centre - q) / (2 * math.pi))
    q = np.where(np.abs(q) <= LIM, q, q - 2 * math.pi * np.round((centre - q) / (2 * math.pi)))
    return q

def classify(xyz):
    x, y, z = xyz
    ok_any = ok_scan = ok_vert = True; some = False
    for yaw in YAWS:
        a = s = v = False
        for flip in (0., math.pi):
            T = down(yaw + flip); T[:3, 3] = (x, y, z)
            for q in U.ik(T):
                if collides(q): continue
                a = True; some = True
                if not s and np.all(np.abs(near(q, SCAN) - SCAN) <= CABLE): s = True
                if not v and np.all(np.abs(near(q, VERT) - VERT) <= CABLE): v = True
            if a and s and v: break
        ok_any &= a; ok_scan &= s; ok_vert &= v
        if not (ok_any or some): break
    return (1 if ok_any else 0) | (2 if ok_scan else 0) | (4 if ok_vert else 0) | (8 if some else 0)

def envelope(n, seed):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        q = rng.uniform(-math.pi, math.pi, 6)
        if collides(q): continue
        p = points_dh(q)[-1]; out.append((math.hypot(p[0], p[1]), p[2]))
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    xs = np.round(np.arange(-1.0, 1.1001, .025), 3); ys = np.round(np.arange(-1.0, 1.1001, .025), 3)
    heights = [.02, .10, .20, .30, .45]
    jobs = [(x, y, z) for z in heights for y in ys for x in xs]
    rs = np.round(np.arange(-1.1, 1.1001, .02), 3); zs = np.round(np.arange(-0.10, 1.2001, .02), 3)
    side_jobs = [(r, 0., z) for z in zs for r in rs]
    with Pool(args.workers) as pool:
        top = pool.map(classify, jobs, chunksize=64)
        print('top done', round(time.time() - t0), flush=True)
        side = pool.map(classify, side_jobs, chunksize=64)
        print('side done', round(time.time() - t0), flush=True)
        env = sum(pool.starmap(envelope, [(75000, s) for s in range(4)]), [])
    env = np.array(env)
    # any-orientation envelope on the side grid (rotationally symmetric about the base axis)
    H, _, _ = np.histogram2d(env[:, 0], env[:, 1], bins=[np.arange(0, 1.11 + 1e-9, .02) - .01, np.append(zs, zs[-1] + .02) - .01])
    any_side = []
    for z_i in range(len(zs)):
        any_side.append([int(H[min(int(round(abs(r) / .02)), H.shape[0] - 1), z_i] > 0) for r in rs])
    layouts = {k: {'staging': v['staging'], 'pallet': v['pallet'], 'N': v['buffers']['N'], 'F': v['buffers']['F']}
               for k, v in LAYOUTS.items()}
    data = dict(xs=xs.tolist(), ys=ys.tolist(), heights=heights,
                top=[''.join('0123456789abcdef'[c] for c in top[i * len(xs) * len(ys):(i + 1) * len(xs) * len(ys)]) for i in range(len(heights))],
                rs=rs.tolist(), zs=zs.tolist(), side=''.join('0123456789abcdef'[c] for c in side),
                any_side=''.join(str(v) for row in any_side for v in row), layouts=layouts,
                fit_err_mm=round(U.FIT_ERR * 1000, 2), tcp_offset=[round(v, 4) for v in U.POST[:3, 3]],
                scan_tcp=U.urdf_fk(SCAN)[:3, 3].round(3).tolist(), vertical_tcp=U.urdf_fk(VERT)[:3, 3].round(3).tolist(),
                env_max_r=round(float(env[:, 0].max()), 3), env_z=[round(float(env[:, 1].min()), 3), round(float(env[:, 1].max()), 3)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(data, open(args.out, 'w'))
    print('saved', args.out, round(time.time() - t0), 's')
