#!/usr/bin/env python3
"""Match each grasp and release to the exact recorded UR joint state."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

os.environ['PBL_CELL_LAYOUT'] = 'vertical_compact'
sys.path.insert(0, str(Path(os.getenv('UR5E_PBL_WS', Path(__file__).resolve().parents[3]))/'src/pbl_task/tools'))
import verify_vertical as v  # noqa: E402


def events(run, trace):
    last = -1
    for row in (run/'log.jsonl').read_text().splitlines():
        _, action, part, _, joints, _ = json.loads(row)
        if not (action.startswith(('attached ', 'released ')) or ' view ' in action):
            continue
        q = np.array([joints[name] for name in v.reach.ARM])
        # The bridge stamps and publishes the same sample saved to arm.npy.
        indices = np.flatnonzero(trace[last+1:, 1] == q[0])+last+1
        indices = indices[np.all(trace[indices, 1:] == q, axis=1)]
        if not len(indices):
            raise ValueError(f'no joint sample at {action}')
        last = int(indices[0])
        yield last, action, part


def approaches(run, pallet=(.35, .65, .30, .50), *, stats=None):
    xa, xb, ya, yb = 1000*np.array(pallet)
    trace = np.load(run/'arm.npy', allow_pickle=False)
    ts, q = trace[:, 0], trace[:, 1:]
    if not np.isfinite(trace).all() or not np.allclose(np.diff(ts), .01, atol=1e-6):
        raise ValueError('invalid joint trace')
    model = v.model([])
    d = mj.MjData(model)
    tcp = d.body(v.pd.TCP)
    xyz = np.empty((len(q), 3))
    axis = np.empty_like(xyz)
    for i, joints in enumerate(q):
        d.qpos[:6] = joints
        mj.mj_kinematics(model, d)
        xyz[i] = 1000*tcp.xpos
        axis[i] = tcp.xmat[::3]
    z = xyz[:, 2]
    tilt = np.degrees(np.arccos(np.clip(-axis[:, 2], -1., 1.)))
    prev, rows, views = 0, [], []
    for idx, event, name in events(run, trace):
        if ' view ' in event:
            views.append(np.degrees(np.arccos(np.clip(axis[idx, 0], -1., 1.))))
            continue
        # Find the last low point of this descent, including upper layers.
        a = max(prev, idx-135)
        end = a+np.argmin(z[a:idx+1])
        above = np.flatnonzero(z[prev:end] >= z[end]+50.)
        if not len(above):
            raise ValueError(f'{event}: no 50 mm descent')
        start = prev + above[-1]
        section = slice(start, end+1)
        delta = np.linalg.norm(xyz[section, :2]-xyz[end, :2], axis=1)
        x, y, h = xyz[end]
        location = 'pallet' if xa <= x <= xb and ya <= y <= yb else (
            'supply' if 480 <= x <= 830 and -250 <= y <= 250 else 'buffer')
        rows.append(dict(name=name, action=event.split()[0], location=location, start_s=ts[start],
                         end_s=ts[end], x_mm=x, y_mm=y, z_mm=h, descent_mm=z[start]-h,
                         lateral_mm=max(delta), tilt_deg=max(tilt[section])))
        prev = idx
    if stats is not None:
        stats.update(samples=len(trace), images=len(views), max_forward_deg=round(float(max(views)), 3),
                     min_j4_deg=round(float(np.degrees(q[:, 3].min())), 3),
                     min_j6_deg=round(float(np.degrees(q[:, 5].min())), 3),
                     off_branch=int(np.count_nonzero(~v.pd.PickDemo.vertical_branch(q))))
    print(f'{len(trace)} samples, {len(views)} images, max deviation from forward {max(views):.3f} deg')
    print('min J4/J6 deg', np.round(np.degrees(q[:, [3, 5]].min(axis=0)), 3),
          'off branch', np.count_nonzero(~v.pd.PickDemo.vertical_branch(q)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    opts = parser.parse_args()
    rows = approaches(opts.run)
    with opts.output.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    for location in ('supply', 'buffer', 'pallet'):
        group = [row for row in rows if row['location'] == location]
        if group:
            print(location, len(group), 'max lateral mm, tilt deg',
                  *[round(max(r[k] for r in group), 3) for k in ('lateral_mm', 'tilt_deg')])


if __name__ == '__main__':
    main()
