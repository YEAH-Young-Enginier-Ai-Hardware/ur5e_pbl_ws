"""3D grid sampling: X, Y -1.0..1.1 m, Z 0..0.9 m every 50 mm.

Per point: the top-down grasp code of compute.py, and how many of 17 approach directions
(straight down, 8 tilted 45 deg, 8 horizontal) have a collision-free IK solution.

    python3 grid3d.py out/grid.json [--workers 4]
"""
import argparse, json, math, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import compute as C, urik as U

def dirs():
    out = [np.array([0., 0., -1.])]
    for k in range(8):
        f = 2 * math.pi * k / 8
        out.append(np.array([math.sin(math.radians(45)) * math.cos(f), math.sin(math.radians(45)) * math.sin(f), -math.cos(math.radians(45))]))
    for k in range(8):
        f = 2 * math.pi * k / 8
        out.append(np.array([math.cos(f), math.sin(f), 0.]))
    return out
DIRS = dirs()

def frames(a):
    ref = np.array([0., 0., 1.]) if abs(a[2]) < .9 else np.array([1., 0., 0.])
    c1 = np.cross(a, ref); c1 /= np.linalg.norm(c1); c2 = np.cross(a, c1)
    out = []
    for c in (c1, c2):
        T = np.eye(4); T[:3, :3] = np.column_stack([a, c, np.cross(a, c)]); out.append(T)
    return out
FRAMES = [frames(a) for a in DIRS]

def dexterity(p):
    n = 0
    for fr in FRAMES:
        ok = False
        for T0 in fr:
            T = T0.copy(); T[:3, 3] = p
            if any(not C.collides(q) for q in U.ik(T)): ok = True; break
        n += ok
    return n

def job(p):
    if math.hypot(p[0], p[1]) > 1.2: return 0, 0   # beyond any reach (max TCP radius 1.13 m)
    return C.classify(p), dexterity(p)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    xs = np.round(np.arange(-1.0, 1.1001, .05), 3); ys = xs.copy(); zs = np.round(np.arange(0.0, 0.9001, .05), 3)
    pts = [(x, y, z) for z in zs for y in ys for x in xs]
    with Pool(args.workers) as pool:
        res = pool.map(job, pts, chunksize=32)
    codes = ''.join('0123456789abcdef'[c] for c, _ in res)
    dex = ''.join('0123456789abcdefghijklmnopqrstuvwxyz'[d] for _, d in res)
    json.dump(dict(xs=xs.tolist(), ys=ys.tolist(), zs=zs.tolist(), ndirs=len(DIRS), codes=codes, dex=dex), open(args.out, 'w'))
    print('points', len(pts), 'reachable top-down', sum(c & 1 > 0 for c, _ in res), 'any dir', sum(d > 0 for _, d in res), round(time.time() - t0), 's')
