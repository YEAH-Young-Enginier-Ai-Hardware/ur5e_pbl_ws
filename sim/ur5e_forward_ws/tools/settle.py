#!/usr/bin/env python3
"""Replay a stationary, loaded pallet for ten seconds of MuJoCo physics."""
import csv
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from replay_feed import restored


def settle(run, seed, output, selected=None):
    model, data, start = restored(run, seed)
    if selected is not None:
        start = {name: start[name] for name in selected}
    elif len(start) != 18:
        raise ValueError('Expected 18 supplied objects')
    drift = {name: [] for name in start}
    degrees = {name: [] for name in start}
    for _ in range(100):
        mj.mj_step(model, data, nstep=round(.1/model.opt.timestep))
        for name, pose in start.items():
            q = data.joint(name+'_free').qpos
            drift[name].append(1000*np.linalg.norm(q[:3]-pose[:3]))
            degrees[name].append(np.degrees(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2), -1., 1.))))
    with output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['name', 'max_displacement_mm', 'max_tilt_deg', 'final_displacement_mm'])
        for name in start:
            writer.writerow([name, round(max(drift[name]), 4), round(max(degrees[name]), 4),
                             round(drift[name][-1], 4)])
    print(f'{len(start)} bodies, {data.time:.2f} s, peak centre drift '
          f'{max(map(max, drift.values())):.3f} mm, max tilt {max(map(max, degrees.values())):.3f} deg')
    return dict(seconds=round(float(data.time), 2),
                drift_mm=round(float(max(map(max, drift.values()))), 4),
                tilt_deg=round(float(max(map(max, degrees.values()))), 4))


if __name__ == '__main__':
    settle(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
