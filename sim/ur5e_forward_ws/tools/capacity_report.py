#!/usr/bin/env python3
"""Recompute physical results from one variable-supply MuJoCo recording offline."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

import feed_report as fd
from scene_trace import load_scene
from route_report import chosen, flatten, report, routes, write_csv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/pbl_forward_sim'))
sys.path.insert(0, str(Path(os.getenv('UR5E_PBL_WS', Path(__file__).resolve().parents[3]))/'src'))
from pbl_forward_sim import capacity_layout as cl, supply  # noqa: E402


def prepare(run):
    meta = json.loads((run/'metadata.json').read_text())
    seed = int(meta['seed'])
    limit = cl.check_limit(meta['limit'])
    rect = tuple(meta['pallet'])
    if not cl.fits(rect):
        raise ValueError(f'invalid pallet bounds {rect}')
    if 'pallet_mode' in meta and cl.choose_layout(meta['pallet_mode']).rect != rect:
        raise ValueError('recorded pallet does not match the selected mode')
    first, later = supply.configure(fd.scene, seed, limit, rect)
    return meta, first, later


def reach_comparison(log, rect):
    """Translate the same observed approach heights to other pallet centres.

    Elbow geometry only. This does not predict MoveIt plan success, collisions
    or what another policy might choose to stack at a different location.
    """
    transfers = [chosen(t) for t in routes(log) if t['area'] == 'pallet' and chosen(t)]
    if not transfers or any('height' not in t for t in transfers):
        return [], {}
    xyz = np.array([[*t['xy'], t['height']] for t in transfers])
    rows = []
    summary = {}
    areas = {name: cl.choose_layout(name).rect for name in ('auto', 'original')}
    if tuple(rect) not in areas.values():
        areas['x290' if tuple(rect) == cl.X290 else 'recorded'] = tuple(rect)
    for mode, area in areas.items():
        x = xyz[:, 0]+area[0]-rect[0]
        y = xyz[:, 1]+area[2]-rect[2]
        elbow = np.degrees(cl.upright(x, y, xyz[:, 2])[:, 2])
        reachable = np.isfinite(elbow)
        summary[mode] = dict(reached=int(reachable.sum()), tested=len(transfers),
                             outside_steps=(np.flatnonzero(~reachable)+1).tolist(),
                             min_elbow_deg=round(float(np.nanmin(elbow)), 2) if reachable.any() else None)
        for step, (xpos, ypos, z, q3) in enumerate(zip(x, y, xyz[:, 2], elbow), 1):
            rows.append(dict(placement=step, layout=mode, x_mm=round(1000*xpos, 1),
                             y_mm=round(1000*ypos, 1), approach_mm=round(1000*z, 1),
                             reachable=int(np.isfinite(q3)), elbow_deg=round(q3, 2) if np.isfinite(q3) else ''))
    return rows, summary


def returned_parts(run, log):
    # The action name contains a catalogue code, not an instance number.
    # Match each recovery to the most recent attachment of that type.
    picked = []
    for line in (run/'log.jsonl').read_text().splitlines():
        stamp, event, name = json.loads(line)[:3]
        if event.startswith('attached '):
            picked.append((stamp, name))
    returned = {}
    for line in log.splitlines():
        event = re.search(r'\[([0-9.]+)\].*?\]: (\w+): (.*) \((?:leaving it|will try again after the others)\)', line)
        if not event:
            continue
        stamp, code, reason = event.groups()
        name = next((n for t, n in reversed(picked) if t <= float(stamp) and n.split('_')[0] == code), None)
        if name:
            returned[name] = ('no_short_path' if 'no short checked route' in reason else
                              'no_support' if 'no legal support' in reason else 'recovered')
    return returned


def metrics(run, meta, first, later):
    log = (run/'run.log').read_text()
    seed = meta['seed']
    truth = dict(fd.parts(seed))
    rows, pending, labels, views = fd.inspect(run, seed)
    _, _, _, held, _, poses = json.loads((run/'latest.json').read_text())
    initial = {row[0] for row in first}
    delivered = initial | set(re.findall(r'feed: (\w+) put on the table', log))
    returned = returned_parts(run, log)
    undecided = []
    for name, code, label, *_ in first+later:
        if name not in pending:
            continue
        status = 'queued'
        if name in held:
            status = 'held'
        elif name in delivered:
            status = 'unaccounted'
            if name in poses:
                x, y, z = poses[name][:3]
                for where, (x0, x1, y0, y1) in dict(supply=fd.scene.STAGING, **fd.scene.BUFFERS).items():
                    if x0 <= x <= x1 and y0 <= y <= y1 and z > 0:
                        status = where
        reason = returned.get(name, 'not_picked')
        if status in ('N', 'F'):
            reason = 'still_buffered'
        elif status == 'queued':
            reason = 'not_supplied'
        elif label == 'H' and (reason == 'no_support' or
                               (name not in returned and f'no room for {code} (H)' in log)):
            reason = 'no_deck'
        elif name not in returned and name not in labels and f'no room for {code} (unseen)' in log:
            reason = 'no_compatible_spot'
        undecided.append(dict(name=name, code=code, expected=label, read=labels.get(name, '-'),
                              views=views.get(name, 0), location=status, reason=reason))
    _, _, _, goals = fd.decisions(run)
    result = report(log)
    result['approach_reach'] = reach_comparison(log, meta['pallet'])[1]
    recorded = cl.evaluate(meta['pallet'][0]-cl.ORIGINAL[0], meta['pallet'][2]-cl.ORIGINAL[2])
    reference = cl.choose_layout('original')
    result['layout_comparison'] = dict(samples=recorded.probes, reached=recorded.reachable,
                                       original=reference.reachable, max_height_mm=round(1000*max(cl.HEIGHTS)))
    result['short_approaches'] = sum(t.get('descent_mm', 100.) < 99.9 for row in routes(log)
                                     if (t := chosen(row)) is not None)
    tool_checks = [json.loads(line.split('TOOL_CHECK ', 1)[1]) for line in log.splitlines()
                   if 'TOOL_CHECK {' in line]
    tool = tool_checks[-1] if tool_checks else None
    result['tool_check'] = tool
    slips = re.findall(r'(\w+) moved in the grasp: ([\d.]+) mm, ([\d.]+) deg', log)
    result['grasp_warnings'] = len(slips)
    result['moved_unheld'] = sorted(set(re.findall(r'(\w+) moved without being held:', log)))
    duration = re.search(r'time: sorting (\d+) s, loading the buffers (\d+) s, total (\d+) s', log)
    summary = re.search(r'on the pallet (\d+) \(', log)
    errors = [f"{r['name']} {r['issues']}" for r in rows if r['issues']]
    if re.search(r'\[ERROR\].*\[pbl_capacity_sim\]: return to scan pose:', log):
        errors.append('final return to scan failed')
    if meta.get('check_tool') and (not tool or tool['samples'] <= 0):
        errors.append('missing contact samples')
    if tool and tool['contacts']:
        errors.append('rigid arm or tool touched an object')
    if result['moved_unheld']:
        errors.append('unheld objects moved by more than 10 mm')
    if not rows or not duration or not summary or int(summary[1]) != len(rows):
        errors.append('missing or inconsistent completion summary')
    if f'pallet check: all {len(rows)} objects within 15 mm' not in log:
        errors.append('missing final planning scene check')
    if set(goals) != {r['name'] for r in rows}:
        errors.append('release log and final positions differ')
    if any(u['location'] in ('held', 'unaccounted') for u in undecided):
        errors.append('object outside the designated work areas or still held')
    if not set(labels) <= set(truth):
        errors.append('unrecognised part in the recorded decisions')
    if any(truth.get(n, ('', None))[1] != value for n, value in labels.items()):
        errors.append('incorrect label in recorded decisions')
    if set(views) != set(labels):
        errors.append('one or more inspections missing a decision or an image')
    if delivered != set(poses).intersection(delivered) or not set(goals) <= delivered:
        errors.append('supply events and observed objects differ')
    if len(truth) != meta['limit'] or f"MuJoCo supply limit {len(truth)}, pallet {tuple(meta['pallet'])}" not in log:
        errors.append('recording differs from the prescribed scene')
    if any(t['carry'] > 8. or t['lower'] > 5.5 or t['wrist'] > 125. or t['excess'] > 135.
           for row in routes(log) if (t := chosen(row)) is not None):
        errors.append('selected transfer violates limits')
    if rows:
        deck = fd.scene.PALLET_TOP*1000
        result['peak_height_mm'] = round(max(
            row['z_mm'] + 500*fd.scene.object_dimensions(row['name'].split('_')[0])[-1]-deck
            for row in rows), 2)
        result['min_support_pct'] = min(row['support_pct'] for row in rows)
        result['min_edge_mm'] = min(row['edge_mm'] for row in rows)
        result['max_error_mm'] = max(row['error_mm'] for row in rows)
    result.update(meta, on_pallet=len(rows), valid=sum(not row['issues'] for row in rows),
                  arrived=len(delivered), inspected=len(views), images=sum(views.values()),
                  classified=len(labels), pending=len(pending),
                  correct=sum(truth.get(n, ('', None))[1] == value for n, value in labels.items()),
                  layers=dict(Counter(row['layer'] for row in rows)),
                  labels=dict(Counter(row['expected'] for row in rows)),
                  remainder=dict(Counter(u['location'] for u in undecided)),
                  seconds=int(duration[3]) if duration else None, errors=errors)
    if meta.get('lift_profile') == 'x290':
        lifts = re.findall(r'PALLET_EXIT vertical lift from Z ([\d.]+) to ([\d.]+) m', log)
        if lifts:
            result['exit_z_mm'] = [round(float(z)*1000, 1) for z in lifts[-1]]
    return rows, undecided, result


def render(run, out, meta, rows):
    from replay_feed import replay
    seed, rect = meta['seed'], meta['pallet']
    cx, cy = (rect[0]+rect[1])/2, (rect[2]+rect[3])/2
    height = max(row['z_mm'] + 500*fd.scene.object_dimensions(row['name'].split('_')[0])[-1]
                 for row in rows)/1000
    target = (cx, cy, max(.105, height*.49))
    # A vertical tool at the final scan pose can hide the back row.
    # Frame the whole deck from opposite sides without hiding robot links.
    distance = max(.55, .28+height*1.13)
    replay(run, seed, out, {
        'pallet': (target, distance, 76., -28.),
        'rear': (target, distance, -67., -27.),
        'top': ((cx, cy, .105), .65, 90., -90.),
        'cell': ((.44, .13, .21), 1.68, 148., -37.),
    }, sky=True)


def verify_motion(run, out, result, rows):
    """Independently replay the trace and let the released stack settle."""
    from settle import settle
    from approaches import approaches, events
    from contact_review import classify
    from support_offsets import sensitivity
    errors = result['errors']
    if not rows:
        errors.append('nothing to check on the pallet')
        return
    if not (run/'arm.npy').exists() or not (run/'arm.npy').stat().st_size:
        errors.append('missing joint trace')
        return
    static = settle(run, result['seed'], out/'settle.csv', [row['name'] for row in rows])
    stats = {}
    moves = approaches(run, result['pallet'], stats=stats)
    trace = np.load(run/'arm.npy', mmap_mode='r', allow_pickle=False)
    detail = json.loads((run/'metadata.json').read_text()).get('scene_trace', False)
    if detail:
        try:
            load_scene(run, trace)
        except (FileNotFoundError, ValueError) as exc:
            errors.append(str(exc))
    final_q = trace[-1, 1:]
    scan_error = np.max(np.abs(final_q - cl.VERTICAL_POSES[cl.CELL]))
    stats['return_error_deg'] = round(float(np.degrees(scan_error)), 3)
    if scan_error > .01:
        errors.append('final arm pose differs from the scan pose')
    pairs = run/'arm.contacts.json'
    if pairs.exists():
        parts = set(json.loads((run/'latest.json').read_text())[5])
        checks, spans = classify(json.loads(pairs.read_text()), len(trace), events(run, trace), parts, rows)
        result['pair_check'] = checks
        if spans:
            write_csv(out/'contacts.csv', spans)
        if checks['unexpected']:
            errors.append('unexpected contact intervals, see contacts.csv')
    elif detail or result.get('pallet_mode') == 'x290':
        errors.append('missing contact recording')
    tool = result['tool_check']
    if tool and tool['samples'] != stats['samples']:
        errors.append('contact sample count differs from joint trace')
    if stats['images'] != result['images'] or stats['max_forward_deg'] > 5.:
        errors.append('camera views inconsistent with forward inspection')
    if stats['off_branch'] or stats['min_j4_deg'] < -235. or stats['min_j6_deg'] < -182.:
        errors.append('joint posture outside simulation range')
    if static['drift_mm'] > 5. or static['tilt_deg'] > 5.:
        errors.append('excessive displacement or tilt during 10 s of settling')
    released = [r['name'] for r in moves if r['action'] == 'released' and r['location'] == 'pallet']
    if sorted(released) != sorted(r['name'] for r in rows):
        errors.append('pallet releases differ from final objects')
    result['motion'] = stats
    result['settle'] = static
    poses = json.loads((run/'latest.json').read_text())[-1]
    faces = {row['name']: fd.outlines(row['name'].split('_')[0], poses[row['name']]) for row in rows}
    offsets = sensitivity(rows, faces)
    if offsets:
        write_csv(out/'support_offsets.csv', offsets)
        result['offsets'] = dict(distance_mm=3, worst=min(offsets, key=lambda o: o['lowest_pct']),
                                 below_80=[o['name'] for o in offsets if o['lowest_pct'] < 80.])
    write_csv(out/'approaches.csv', [{key: round(v, 4) if isinstance(v, float) else v
                                     for key, v in m.items()} for m in moves])
    for area in ('supply', 'pallet', 'buffer'):
        group = [row for row in moves if row['location'] == area]
        if group:
            lateral, tilt = [round(float(max(r[k] for r in group)), 3)
                             for k in ('lateral_mm', 'tilt_deg')]
            stats[area] = dict(count=len(group), lateral_mm=lateral, tilt_deg=tilt)
            if tilt > 5. or lateral > 10.:
                errors.append(f'unexpected motion during final 50 mm descent at {area}')
            print(area, len(group), 'max lateral mm, tilt deg', lateral, tilt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    meta, first, later = prepare(args.run)
    rows, remaining, result = metrics(args.run, meta, first, later)
    log = (args.run/'run.log').read_text()
    for row in rows:
        print('{name:5} {expected}/{read} {route:8} L{layer} {on:6} {support_pct:6.2f}% '
              'edge {edge_mm:6.2f} tilt {tilt_deg:5.2f} error {error_mm:5.2f} {issues}'.format(**row))
    print('Other objects', ' '.join(r['name']+'@'+r['location'] for r in remaining) or '-')
    if args.check or args.render:
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            verify_motion(args.run, args.output, result, rows)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                verify_motion(args.run, Path(tmp), result, rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        out = args.output
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out/'results.csv', rows)
        if remaining:
            write_csv(out/'remaining.csv', remaining)
        write_csv(out/'routes.csv', flatten(log))
        reach_rows, _ = reach_comparison(log, meta['pallet'])
        if reach_rows:
            write_csv(out/'approach_reach.csv', reach_rows)
        layouts = cl.layouts()
        if not any(list(c.rect) == meta['pallet'] for c in layouts):
            layouts.append(cl.evaluate(meta['pallet'][0]-cl.ORIGINAL[0], meta['pallet'][2]-cl.ORIGINAL[2]))
        write_csv(out/'layouts.csv', [
            dict(x0=c.rect[0], x1=c.rect[1], y0=c.rect[2], y1=c.rect[3],
                 reachable=c.reachable, probes=c.probes, minimum_elbow=round(c.minimum_elbow, 2),
                 worst_j4=round(c.worst_j4, 2), mean_travel=round(c.mean_travel, 2),
                 cost=round(c.cost, 2), selected=int(list(c.rect) == meta['pallet'])) for c in layouts])
        (out/'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
        if args.render and rows:
            render(args.run, out, meta, rows)
    elif args.render:
        parser.error('--render needs --output')
    if args.check and result['errors']:
        sys.exit(1)


if __name__ == '__main__':
    main()
