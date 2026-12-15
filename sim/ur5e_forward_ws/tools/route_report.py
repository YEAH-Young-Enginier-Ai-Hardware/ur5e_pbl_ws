"""Summarize planning waits and rejected alternatives separately from physical moves."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean


def routes(log):
    return [json.loads(line.split('ROUTE ', 1)[1]) for line in log.splitlines() if 'ROUTE {' in line]


def chosen(row):
    return row['trials'][row['selected']] if row['selected'] is not None else None


def planning_windows(log):
    """Combine a failed preview set and its immediate fallback, including the gap.

    No part moves between these trials. Other controller messages end
    the group, even when the next part carries the same catalogue code.
    """
    windows, last = [], None
    for line in log.splitlines():
        match = re.search(r'\[([0-9]+\.[0-9]+)\] \[pbl_capacity_sim\]: (.*)', line)
        if not match:
            continue
        stamp, action = float(match[1]), match[2]
        if not action.startswith('ROUTE {'):
            last = None
            continue
        row = json.loads(action[6:])
        key = (row['code'], row['area'])
        if last is None or last[0] != key or stamp-last[1] > 3.:
            windows.append(dict(code=key[0], area=key[1], ms=row['ms'], sets=1))
        else:
            window = windows[-1]
            window['ms'] = round(window['ms']+max(row['ms'], 1000*(stamp-last[1])), 1)
            window['sets'] += 1
        windows[-1]['accepted'] = row['selected'] is not None
        last = None if windows[-1]['accepted'] else (key, stamp)
    return windows


def compare_distance(groups):
    """Compare same-start previews only. Selecting a different support would
    also change later opportunities, so this is not a full alternate replay.
    """
    pairs = []
    for row in groups:
        selected = chosen(row)
        if not selected or row['area'] != 'pallet':
            continue
        good = [t for t in row['trials'] if 'score' in t]
        if len({tuple(t['xy']) for t in good}) < 2:
            continue
        far = max(good, key=lambda t: math.hypot(*t['xy']))
        pairs.append((selected, far))
    return dict(distance_choices=len(pairs),
                farthest_selected=sum(math.dist(t['xy'], f['xy']) < .0001 for t, f in pairs),
                farther_extra_joint_deg=round(sum(f['travel']-t['travel'] for t, f in pairs), 2),
                farther_extra_move_s=round(sum(f['carry']+f['lower']-t['carry']-t['lower']
                                              for t, f in pairs), 2))


def flatten(log):
    for number, route in enumerate(routes(log), 1):
        for idx, trial in enumerate(route['trials']):
            yield dict(decision=number, code=route['code'], area=route['area'], planning_ms=route['ms'],
                       budget_hit=int(route['budget_hit']), option=trial['rank'],
                       x_m=trial['xy'][0], y_m=trial['xy'][1],
                       radius_mm=round(1000*math.hypot(*trial['xy']), 1),
                       layer=trial['layer'], yaw_deg=trial['yaw'],
                       test_ms=trial['ms'], selected=int(idx == route['selected']),
                       carry_s=trial.get('carry', ''), lower_s=trial.get('lower', ''),
                       approach_m=trial.get('height', ''), descent_mm=trial.get('descent_mm', ''),
                       wrist_deg=trial.get('wrist', ''), travel_deg=trial.get('travel', ''),
                       excess_deg=trial.get('excess', ''), reason=trial.get('reject', ''))


def report(log):
    groups = routes(log)
    waits = [g['ms'] for g in groups]
    windows = planning_windows(log)
    duration = [w['ms'] for w in windows] or waits
    selections = [t for g in groups if (t := chosen(g)) is not None]
    refused = [t for g in groups for t in g['trials'] if 'reject' in t]
    slow = [float(m[1]) for t in refused
            if (m := re.search(r'would take ([\d.]+) s', t['reject']))]

    def times(prefix):
        return list(map(float, re.findall(r'\]: '+prefix+r' ([\d.]+) s', log)))
    joint, camera, scans = times('JOINT_PLAN'), times('HELD_CAMERA'), times('SCAN')
    stationary = list(map(float, re.findall(r': SCAN [^\n]+, camera ([\d.]+) s', log)))
    return dict(**compare_distance(groups), searches=len(groups), checked=sum(len(g['trials']) for g in groups),
                rejected=len(refused), no_route=len(groups)-len(selections),
                transfers=len(duration), unable=len(duration)-len(selections),
                with_fallback=len(waits)-len(duration),
                longest_search_ms=max(duration, default=0.),
                average_search_ms=round(mean(duration), 2) if duration else 0.,
                grouped_ms=round(sum(duration), 2),
                rejected_slow=len(slow), slowest_rejected_s=max(slow, default=0.),
                grasp_limits=log.count('GRASP_LIMIT '),
                occlusion_skips=log.count('KEEP_CLEAR '),
                early_buffer_attempts=log.count('LOAD_EARLY '),
                buffer_preflight_stops=log.count('BUFFER_SKIP '),
                buffer_returns=log.count('BUFFER_RETURN '),
                alternatives=sum(t['rank'] > 0 for t in selections),
                budget_hits=sum(g['budget_hit'] for g in groups),
                mean_ms=round(mean(waits), 2) if waits else 0., max_ms=max(waits, default=0.),
                total_ms=round(sum(waits), 2), joint_plans=len(joint),
                joint_max_s=max(joint, default=0.), joint_sum_s=round(sum(joint), 2),
                held_s=round(sum(camera), 2), held_count=len(camera), held_max_s=max(camera, default=0.),
                camera_at_table_s=round(sum(stationary), 2), scans=len(scans),
                table_max_s=max(stationary, default=0.),
                scans_incl_return_s=round(sum(scans), 2), joint_replans=log.count('replanning ('),
                joint_fallbacks=log.count(', planning a joint path'),
                timestamp_fallbacks=log.count('Cartesian timestamps do not increase, planning a joint path'),
                max_carry_s=max((t['carry'] for t in selections), default=0.),
                max_wrist_deg=max((t['wrist'] for t in selections), default=0.),
                max_excess_deg=max((t['excess'] for t in selections), default=0.))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'no data for {path.name}')
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    log = args.log.read_text()
    print(json.dumps(report(log), indent=2))
    if args.output:
        write_csv(args.output, flatten(log))
