#!/usr/bin/env python3
"""Audit recorded MuJoCo poses and camera decisions offline, never in the task."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import re
import sys

import cv2
import numpy as np

os.environ['PBL_CELL_LAYOUT'] = 'vertical_compact'
sys.path.insert(0, str(Path(os.getenv('UR5E_PBL_WS', Path(__file__).resolve().parents[3]))/'src/pbl_cell'))
import scene  # noqa: E402


def parts(seed):
    first, later = scene.feed_plan(seed, 'all')
    for name, code, label, *_ in first + later:
        face = '-'
        if label != 'N':
            rng = random.Random(f'{seed}:{name}:sticker')
            rng.choice(scene.sticker_designs(label))
            face = rng.choice(scene.sticker_faces(code))[0]
        yield name, (code, label, face)


def outlines(code, pose):
    """Project each end face using the recorded body orientation, in mm."""
    x, y, z, w, i, j, k = pose
    rot = np.array([[1-2*(j*j+k*k), 2*(i*j-k*w), 2*(i*k+j*w)],
                    [2*(i*j+k*w), 1-2*(i*i+k*k), 2*(j*k-i*w)],
                    [2*(i*k-j*w), 2*(j*k+i*w), 1-2*(i*i+j*j)]])
    if code.startswith('C'):
        a = np.arange(128) * (2*np.pi/128)
        ring = np.column_stack((np.cos(a), np.sin(a))) * scene.object_dimensions(code)[0]/2
    else:
        ring = np.array(scene.footprint(code, 0., 0., 0.))
    height = scene.object_dimensions(code)[-1]
    bottom, top = [
        np.ascontiguousarray(1000*(np.array([x, y]) + ring @ rot[:2, :2].T + sign*height/2*rot[:2, 2]),
                             dtype=np.float32) for sign in (-1, 1)]
    edges = np.concatenate((bottom, top))
    xa, xb, ya, yb = np.array(scene.PALLET)*1000
    margin = min(edges[:, 0].min()-xa, xb-edges[:, 0].max(),
                 edges[:, 1].min()-ya, yb-edges[:, 1].max())
    return bottom, top, height*1000, float(margin), np.degrees(np.arccos(np.clip(rot[2, 2], -1., 1.)))


def decisions(run):
    views, labels, paths, goals, releases = {}, {}, {}, {}, []
    for line in (run/'log.jsonl').read_text().splitlines():
        stamp, event, held, _, _, _ = json.loads(line)
        if ' view ' in event:
            views[held] = views.get(held, 0) + 1
        if ': label ' in event:
            labels[held] = event.split(': label ')[1][0]
        if event.startswith('released '):
            releases.append((stamp, event.split()[1]))
    for line in (run/'run.log').read_text().splitlines():
        match = re.search(r'\[(\d+\.\d+)\].*\]: (placed|loaded) (\w+) \(([HFN?])\) (.*?) at '
                          r'\(([\d.]+), ([\d.]+)', line)
        if not match:
            continue
        stamp, action, code, label, place, x, y = match.groups()
        released = [name for when, name in releases if when <= float(stamp) and name.split('_')[0] == code]
        if not released:
            continue
        name = released[-1]
        if 'pallet' in place:
            goals[name] = (float(x)*1000, float(y)*1000)
            paths[name] = 'direct' if action == 'placed' else label + ' buffer'
        else:
            paths[name] = label + ' buffer'
    return views, labels, paths, goals


def inspect(run, seed):
    known = dict(parts(seed))
    views, labels, paths, goals = decisions(run)
    _, _, _, held, _, poses = json.loads((run/'latest.json').read_text())
    xa, xb, ya, yb = scene.PALLET
    deck = scene.PALLET_TOP * 1000
    names = [n for n, (x, y, z, *_) in poses.items()
             if n in known and n not in held and xa <= x <= xb and ya <= y <= yb and 1000*z > deck]
    shape = {n: outlines(known[n][0], poses[n]) for n in names}
    levels = {}
    plan_top = {}
    rows = []
    for name in sorted(names, key=lambda n: poses[n][2]):
        code, truth, face = known[name]
        x, y, z = 1000*np.array(poses[name][:3])
        bottom, _, height, margin, tilt = shape[name]
        base = z-height/2
        floor = abs(base-deck) <= 4
        supported = 1. if floor else 0.
        mid = floor
        under = []
        if not floor:
            for other in levels:
                _, top, h, _, _ = shape[other]
                if abs(poses[other][2]*1000+h/2-base) > 4:
                    continue
                area = cv2.intersectConvexConvex(bottom, top)[0]
                if area < .1:
                    continue
                supported += area/cv2.contourArea(bottom)
                mid |= cv2.pointPolygonTest(top, (float(x), float(y)), False) >= 0
                under.append(other)
        layer = 1 if floor else 1+max((levels[n] for n in under), default=0)
        levels[name] = layer
        plan_base = max((plan_top[n] for n in under), default=deck)
        plan_top[name] = plan_base+height
        goal = goals.get(name)
        error = np.linalg.norm([x-goal[0], y-goal[1], z-plan_base-height/2]) if goal else float('inf')
        issues = []
        if labels.get(name) != truth or not views.get(name):
            issues.append('label/view')
        if not mid or supported < .8:
            issues.append('support')
        if margin < 0:
            issues.append('edge')
        if tilt > 5.:
            issues.append('tilt')
        if error > 15.:
            issues.append('position')
        if (truth == 'H' and not floor) or any(known[n][1] == 'F' for n in under):
            issues.append('stack')
        rows.append(dict(name=name, expected=truth, read=labels.get(name, '-'), face=face,
                         views=views.get(name, 0), route=paths.get(name, '-'),
                         layer=layer, on='+'.join(under) or ('deck' if floor else '-'),
                         support_pct=round(100*min(supported, 1), 2), edge_mm=round(margin, 2),
                         tilt_deg=round(tilt, 3), error_mm=round(error, 2),
                         x_mm=round(x, 2), y_mm=round(y, 2), z_mm=round(z, 2),
                         issues=','.join(issues)))
    return rows, set(known)-set(names), labels, views


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('run', type=Path)
    args.add_argument('--seed', type=int, default=13)
    args.add_argument('--output', type=Path)
    args.add_argument('--check', action='store_true')
    opt = args.parse_args()
    rows, pending, labels, views = inspect(opt.run, opt.seed)
    for row in rows:
        print('{name:5} {expected}/{read} {route:8} L{layer} {on:6} {support_pct:6.2f}% '
              'edge {edge_mm:6.2f} tilt {tilt_deg:5.2f} error {error_mm:5.2f} {issues}'.format(**row))
    print(f'{len(views)} inspected ({sum(views.values())} views), {len(labels)} labelled, '
          f'{len(rows)} on deck and stacks, {len(pending)} pending', ' '.join(sorted(pending)))
    if opt.output and rows:
        with opt.output.open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    if opt.check and (pending or any(row['issues'] for row in rows)):
        sys.exit(1)


if __name__ == '__main__':
    main()
