"""Replay every recorded pose with all free joints and actual finger openings.
Report distance between collision shapes, not the graphical mesh or hardware.
"""
import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from capacity_report import prepare
from approaches import events
from contact_review import grasp_intervals
from replay_feed import restored
from scene_trace import load_scene


def intervals(run, arm):
    record = json.loads((run/'arm.contacts.json').read_text())
    if record['samples'] != len(arm) or not record.get('jaw_moves'):
        raise ValueError('missing jaw or contact records')
    for a, b, key, release in grasp_intervals(events(run, arm), record['jaw_moves']):
        if not 1 <= a <= release <= b <= len(arm):
            raise ValueError('invalid jaw interval')
        yield a-1, b, key, release-1


def check(run, output):
    meta, *_ = prepare(run)
    model, d, poses = restored(run, meta['seed'])
    arm = np.load(run/'arm.npy', mmap_mode='r', allow_pickle=False)
    q = load_scene(run, arm, nq=model.nq)
    with (run/'review/results.csv').open() as f:
        rows = list(csv.DictReader(f))
    support = {frozenset((r['name'], name)) for r in rows for name in r['on'].split('+') if name in poses}
    groups = list(intervals(run, arm))
    if not groups or any(end > nxt for (_, end, _, _), (nxt, *_) in zip(groups, groups[1:])):
        raise ValueError('missing or overlapping grips')
    last, released = groups[-1][2:]
    for name, pose in poses.items():
        j = int(model.joint(name+'_free').qposadr[0])
        if np.linalg.norm(q[-1, j:j+3]-pose[:3]) > .010:
            raise ValueError('scene order or pose mismatch '+name)
    body = [model.body(model.geom_bodyid[i]).name for i in range(model.ngeom)]
    names = [model.geom(i).name if b == 'world' else b for i, b in enumerate(body)]
    geoms = [i for i in range(model.ngeom) if model.geom_contype[i] or model.geom_conaffinity[i]]
    fixed = [i for i in geoms if body[i] == 'world']
    # The observer lists only delivered objects. All free bodies, including
    # any parts still on the waiting floor, are workpieces in this model.
    part_names = {model.joint(i).name[:-5] for i in range(model.njnt)
                  if model.joint(i).name.endswith('_free')}
    parts = [i for i in geoms if body[i] in part_names]
    robot = [i for i in geoms if i not in fixed and i not in parts]
    if set(body[i] for i in parts) != part_names or not set(poses) <= part_names:
        raise ValueError('missing object geometry')
    fingers = {i for i in robot if 'finger' in body[i]}
    knuckles = {i for i in robot if 'knuckle' in body[i]}
    targets = parts+fixed
    mins = {}
    def compare(key, a, b, j, dist):
        if key not in mins or dist < mins[key][0]:
            mins[key] = dist, a, b, j
    # Use world-space bounding boxes of the collision shapes for pruning.
    # Compute the exact pair distance for every possible candidate within 60 mm.
    c, h = np.split(model.geom_aabb, 2, axis=1)
    ix, iy = np.array([(a, b) for a in robot for b in targets], dtype=int).T
    fixed = set(fixed)
    part_index = {body[i]:i for i in parts}
    if len(part_index) != len(parts):
        raise ValueError('expected a single collision primitive for each part')
    def area(key, tick):
        base = int(model.joint(key+'_free').qposadr[0])
        x, y = q[tick, base:base+2]
        for i in fixed:
            if names[i] not in ('staging', 'buffer_f', 'buffer_n', 'pallet_deck'):
                continue
            if np.all(np.abs(np.array([x, y])-d.geom_xpos[i, :2]) <= model.geom_size[i, :2]):
                return names[i]
        raise ValueError(f'{key} outside work areas at tick {tick+1}')
    allowed = [{area(key, first), area(key, last-1)} for first, last, key, _ in groups]
    final_pick = {key:first for first, _, key, _ in groups}
    def classify(a, b, j, dist, active):
        if b in fixed:
            key = {'pallet_deck': 'arm_pallet', 'staging': 'arm_supply', 'buffer_f': 'arm_buffer_f',
                   'buffer_n': 'arm_buffer_n'}.get(names[b], 'arm_fixed_other')
            compare(key, a, b, j, dist)
            return
        if a not in fingers:
            compare('knuckle_part' if a in knuckles else 'rigid_part', a, b, j, dist)
        if active is None:
            compare('arm_part_outside_grasps', a, b, j, dist)
        elif body[b] != active:
            compare('arm_other_while_gripping', a, b, j, dist)
        if j >= released and body[b] != last:
            compare('arm_other_after_last_release', a, b, j, dist)
    phase = 0
    for j, row in enumerate(q):
        if phase < len(groups) and j >= groups[phase][1]:
            phase += 1
        active = groups[phase][2] if phase < len(groups) and groups[phase][0] <= j else None
        d.qpos[:] = row
        mj.mj_fwdPosition(model, d)
        rot = d.geom_xmat.reshape(-1, 3, 3)
        centre = d.geom_xpos+np.einsum('ijk,ik->ij', rot, c)
        half = np.einsum('ijk,ik->ij', np.abs(rot), h)
        lo, hi = centre-half, centre+half
        mask = np.ones(len(ix), dtype=bool)
        for k in range(3):
            mask &= ((lo[ix,k] <= hi[iy,k]+.0601) & (lo[iy,k] <= hi[ix,k]+.0601))
        for i in np.flatnonzero(mask):
            a, b = ix[i], iy[i]
            dist = mj.mj_geomDistance(model, d, a, b, .061, None)
            if dist < .060:
                classify(a, b, j, dist, active)
        if active is not None:
            a = part_index[active]
            for b in fixed:
                if names[b] in allowed[phase]:
                    continue
                if np.any((lo[a] > hi[b]+.0601) | (lo[b] > hi[a]+.0601)):
                    continue
                dist = mj.mj_geomDistance(model, d, a, b, .061, None)
                if dist < .060:
                    compare('part_unrelated_surface', a, b, j, dist)
            idx = np.flatnonzero(((lo[parts] <= hi[a]+.0601) & (lo[a] <= hi[parts]+.0601)).all(axis=1))
            for b in (parts[i] for i in idx):
                if a == b or (frozenset((body[b], active)) in support
                              and j >= max(final_pick[active], final_pick[body[b]])):
                    continue
                dist = mj.mj_geomDistance(model, d, a, b, .061, None)
                if dist < .060:
                    compare('part_other_non_support', a, b, j, dist)
        if j and j % 25000 == 0:
            print('clearance', j, 'of', len(q), flush=True)
    result = dict(samples=len(q), seconds=round(float(arm[-1, 0]-arm[0, 0]), 3),
                  sample_ms=10, tracking_limit_mm=60, releases=len(groups), last=last,
                  minima={key:dict(gap_mm=round(1000*float(m),4), a=names[a], b=names[b],
                                   sample=j+1, time_s=round(float(arm[j, 0]), 4))
                          for key, (m, a, b, j) in sorted(mins.items())})
    with output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print({k:v['gap_mm'] for k,v in result['minima'].items()}, flush=True)
    if any(v[0] <= 0 for v in mins.values()):
        raise ValueError('non-positive sampled clearance')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    check(args.run, args.output or args.run/'review/scene-gaps.json')

