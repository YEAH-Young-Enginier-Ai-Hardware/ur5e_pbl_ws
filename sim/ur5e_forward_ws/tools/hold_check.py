#!/usr/bin/env python3
"""Extended static MuJoCo check of a completed capacity recording."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import mujoco as mj
import numpy as np

from capacity_report import fd, prepare
from replay_feed import restored


def check(run, seconds, output=None):
    meta, *_ = prepare(run)
    seed = meta['seed']
    baseline, *_ = fd.inspect(run, seed)
    model, data, original = restored(run, seed)
    names = [r['name'] for r in baseline]
    if not names or any(r['issues'] for r in baseline):
        raise ValueError('Expected a completed pallet passing the release checks')
    current = [data.joint(n+'_free').qpos for n in names]
    start = np.array([original[n] for n in names])
    state = json.loads((run/'latest.json').read_text())
    if not np.allclose(start, [state[-1][n] for n in names], atol=1e-6):
        raise ValueError('The final report and last unheld frame differ')
    rows = []
    with tempfile.TemporaryDirectory() as root:
        # Read the original decision and action logs. Only replace the
        # poses in this temporary snapshot before each geometric check.
        temp = Path(root)
        for file in ('log.jsonl', 'run.log'):
            (temp/file).symlink_to((run/file).resolve())
        for second in range(1, seconds+1):
            peak = np.zeros(len(names))
            tilt = np.zeros(len(names))
            for _ in range(10):
                mj.mj_step(model, data, nstep=round(.1/model.opt.timestep))
                q = np.array(current)
                dist = 1000*np.linalg.norm(q[:, :3]-start[:, :3], axis=1)
                peak = np.maximum(peak, dist)
                angle = np.degrees(np.arccos(np.clip(1-2*(q[:, 4]**2+q[:, 5]**2), -1., 1.)))
                tilt = np.maximum(tilt, angle)
            for name, pos in zip(names, current):
                state[-1][name] = pos.tolist()
            (temp/'latest.json').write_text(json.dumps(state))
            actual, *_ = fd.inspect(temp, seed)
            worst = min(actual, key=lambda r: r['support_pct'])
            issues = [row['name'] for row in actual if row['issues']]
            issues.extend(sorted(set(names)-{row['name'] for row in actual}))
            row = dict(second=second, peak_part=names[int(peak.argmax())], peak_mm=round(float(peak.max()), 4),
                       end_max_mm=round(float(dist.max()), 4), tilt_deg=round(float(tilt.max()), 4),
                       weakest=worst['name'], min_support_pct=worst['support_pct'],
                       min_edge_mm=min(r['edge_mm'] for r in actual), count=len(actual), issues=' '.join(issues))
            rows.append(row)
            if second in (1, 10, 30, 60, seconds):
                print(row, flush=True)
    if output:
        with output.open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    if any(r['issues'] or r['count'] != len(names) or r['peak_mm'] > 5 or r['tilt_deg'] > 5 for r in rows):
        raise SystemExit('Extended hold outside the stationary release checks')
    print(f"{seconds} s, {len(names)} parts, peak {max(r['peak_mm'] for r in rows)} mm, "
          f"minimum support {min(r['min_support_pct'] for r in rows)}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', type=Path, default=Path(__file__).resolve().parents[1]/'docs/maximize/record')
    parser.add_argument('--seconds', type=int, default=120)
    parser.add_argument('--output', type=Path, help='Optional new per-second CSV file')
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error('Expected a positive number of seconds')
    check(args.run, args.seconds, args.output)
