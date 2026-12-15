"""Detect contacts along interpolated MuJoCo states, offline.

Use the model timestep and the recorded 100 Hz states. Free rotations are
interpolated on the unit sphere. The single jump from the waiting floor to
the supply table is a discrete feed event, not a physical movement.
"""
import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from capacity_report import prepare
from contact_review import FINGER
from replay_feed import restored
from scene_gaps import intervals
from scene_trace import load_scene


def feed_events(model, parts, q):
    """Locate only the incoming jumps, including those of older off-floor queues."""
    jumps = {}
    for name in parts:
        joint = model.joint(name+'_free')
        j = int(joint.qposadr[0])
        xyz = q[:, j:j+3]
        discontinuous = np.any(np.abs(np.diff(xyz, axis=0)) > .05, axis=1)
        for k in np.flatnonzero(discontinuous & (xyz[1:, 2] > -.10)):
            if xyz[k, 2] >= -.30:
                raise ValueError(f'unexpected teleportation of {name} at sample {k+1}')
            jumps.setdefault(int(k), []).append(int(joint.dofadr[0]))
    return jumps


def contact_filters(model, names, parts, groups, placements, substeps):
    """Check the same pairs as the live observer with time-dependent exemptions."""
    world = np.array([n == 'world' for n in names])
    part = np.array([n in parts for n in names])
    robot = ~(world | part)
    check = robot[:, None] | robot[None, :] | (part[:, None] & part[None, :])
    fingers = [i for i, n in enumerate(names) if FINGER.fullmatch(n)]
    geoms = {n: np.flatnonzero(np.asarray(names) == n) for n in parts}
    if check.shape != (model.ngeom, model.ngeom) or not fingers:
        raise ValueError('geometry mapping failed')
    changes = {}
    for first, end, name, _ in groups:
        for i in geoms[name]:
            for j in fingers:
                changes.setdefault(first*substeps, []).append((i, j, False))
                changes.setdefault(end*substeps, []).append((i, j, True))
    last_pick = {name: first*substeps for first, _, name, _ in groups}
    for r in placements:
        for support in r['on'].split('+'):
            if support in parts:
                start = max(last_pick[r['name']], last_pick[support])
                for i in geoms[r['name']]:
                    for j in geoms[support]:
                        changes.setdefault(start, []).append((i, j, False))
    return check, changes


def replay(run, output):
    if output.exists():
        raise FileExistsError(output)
    meta, first, _ = prepare(run)
    m, d, _ = restored(run, meta['seed'])
    summary = json.loads((run/'review/summary.json').read_text())
    arm = np.load(run/'arm.npy', mmap_mode='r', allow_pickle=False)
    q = load_scene(run, arm, nq=m.nq)
    substeps = round(.01/m.opt.timestep)
    if substeps < 1 or abs(substeps*m.opt.timestep-.01) > 1.e-8:
        raise ValueError('model timestep incompatible with 100 Hz')
    groups = list(intervals(run, arm))
    if not groups:
        raise ValueError('no complete grasps')
    names = [m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    parts = {m.joint(i).name[:-5] for i in range(m.njnt) if m.joint(i).name.endswith('_free')}
    with (run/'review/results.csv').open() as f:
        check, changes = contact_filters(m, names, parts, groups, csv.DictReader(f), substeps)
    jumps = feed_events(m, parts, q)
    arrived = sum(map(len, jumps.values()))
    if arrived != summary['arrived']-len(first):
        raise ValueError('inconsistent number of supplied objects')
    counts = {}

    def visit(index):
        for a, b, value in changes.get(index, ()):
            check[a, b] = check[b, a] = value
        mj.mj_fwdPosition(m, d)
        if not d.ncon:
            return
        pairs = d.contact.geom
        for i in np.flatnonzero(check[pairs[:, 0], pairs[:, 1]]):
            key = '/'.join(names[j] if names[j] != 'world' else m.geom(j).name for j in sorted(pairs[i]))
            row = counts.setdefault(key, dict(points=0, first_index=index, last_index=index, peak_mm=0.))
            row['points'] += 1
            row['last_index'] = index
            row['peak_mm'] = max(row['peak_mm'], round(-float(d.contact.dist[i])*1000, 5))

    velocity = np.empty(m.nv)
    for tick in range(len(q)-1):
        start, end = q[tick].astype(float), q[tick+1].astype(float)
        mj.mj_normalizeQuat(m, start)
        mj.mj_normalizeQuat(m, end)
        mj.mj_differentiatePos(m, velocity, 1., start, end)
        for index in jumps.get(tick, ()):
            velocity[index:index+6] = 0.
        d.qpos[:] = start
        for offset in range(substeps):
            visit(tick*substeps+offset)
            if offset+1 < substeps:
                mj.mj_integratePos(m, d.qpos, velocity, 1./substeps)
        if tick and tick % 20000 == 0:
            print(tick, '/', len(q), 'unexpected pairs', len(counts), flush=True)
    d.qpos[:] = q[-1]
    mj.mj_normalizeQuat(m, d.qpos)
    visit((len(q)-1)*substeps)
    result = dict(recorded=len(q), period_ms=10/substeps, poses=(len(q)-1)*substeps+1,
                  arrivals=arrived, unexpected=counts,
                  note='Interpolated poses. Excludes object/world, final supports and intended grasps.')
    with output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(result)
    if counts:
        raise ValueError('unexpected contact on interpolated trajectory')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    replay(args.run, args.output or args.run/'review/dense.json')

