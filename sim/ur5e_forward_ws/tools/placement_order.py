"""Compare only mount clearance for alternative orders on the recorded pallet.

The alternatives are static geometry checks. They do not claim that the
parts were already visible in that sequence or that all paths were feasible.
"""
import csv
import json
import math
from types import SimpleNamespace as NS

from route_report import chosen, planning_windows, routes, write_csv


def compare(run, output, *, previews=None):
    from feed_report import decisions, scene
    from pbl_forward_sim.support import mount_blocker
    goals = decisions(run)[3]
    poses = json.loads((run/'latest.json').read_text())[-1]
    with (output/'results.csv').open() as stream:
        rows = {r['name']: r for r in csv.DictReader(stream)}
    with (output/'approaches.csv').open() as stream:
        z = {r['name']: float(r['z_mm'])/1000 for r in csv.DictReader(stream)
             if r['action'] == 'released' and r['location'] == 'pallet'}
    log = (run/'run.log').read_text()
    attempts, groups = iter(routes(log)), []
    for window in planning_windows(log):
        trials = [next(attempts) for i in range(window['sets'])]
        if window['area'] != 'pallet' or not window['accepted']:
            continue
        group = trials[-1]
        group['ms'] = window['ms']
        group['previews'] = [dict(t, selected=(i == r['selected']))
                             for r in trials for i, t in enumerate(r['trials'])]
        groups.append(group)
    planned = {}
    body = {}
    observed = {}
    for name, (tx, ty) in goals.items():
        if name not in rows:
            continue
        code = name.split('_')[0]
        idx = next(i for i, g in enumerate(groups)
                   if g['code'] == code and math.dist(chosen(g)['xy'], (tx/1000, ty/1000)) < .001)
        selected = groups.pop(idx)
        preview = chosen(selected)
        if previews is not None:
            previews[name] = selected['previews']
        px, py, pz, w, i, j, k = poses[name]
        observed[name] = (px, py, math.atan2(2*(i*j+w*k), 1-2*(j*j+k*k)))
        length, *width, height = scene.object_dimensions(code)
        width = width[0] if width else length
        shape = dict(B='box', C='cylinder', H='hex')[code[0]]
        p = NS(x=px, y=py, closing='y', base=pz-height/2,
               box=(px-length/2, py-width/2, px+length/2, py+width/2))
        body[name] = NS(placement=p, shape=shape, name=name, height=height)
        on = rows[name]['on']
        # The verbose release message rounds to millimetres. Use the
        # higher-precision target from the matching route preview.
        x, y = preview['xy']
        planned[name] = NS(x=x, y=y, yaw=math.radians(preview['yaw']),
                           radius=1000*math.hypot(x, y), layer=int(rows[name]['layer']),
                           dependencies=set() if on == 'deck' else set(on.split('+')),
                           search_ms=selected['ms'], carry=preview['carry'], wrist=preview['wrist'])
    if set(planned) != set(rows):
        raise ValueError('recorded pallet does not match the release list')

    rankings = {'recorded': lambda p: 0, 'far_first': lambda p: -p.radius,
                'near_first': lambda p: p.radius, 'layers_far_first': lambda p: (p.layer, -p.radius)}
    table = []
    for policy, ranking in rankings.items():
        loaded = set()
        board = NS(placed=[])
        while len(loaded) < len(planned):
            ready = [n for n, p in planned.items() if n not in loaded and p.dependencies <= loaded]
            name = min(ready, key=lambda n: ranking(planned[n]))
            p = planned[name]
            blocker = mount_blocker(board, observed, p, p.yaw, z[name], margin=0.)
            table.append(dict(policy=policy, step=len(loaded)+1, name=name, layer=p.layer,
                              radius_mm=round(p.radius, 1), obstruction=blocker or '',
                              planning_ms=p.search_ms if policy == 'recorded' else '',
                              carry_s=p.carry if policy == 'recorded' else '',
                              wrist_deg=p.wrist if policy == 'recorded' else ''))
            loaded.add(name)
            board.placed.append(body[name])
    write_csv(output/'orders.csv', table)
    for policy in rankings:
        blocked = [row['name'] for row in table if row['policy'] == policy and row['obstruction']]
        print(policy, len(blocked), 'mount overlaps on static replay', *blocked)
    return table


if __name__ == '__main__':
    from capacity_report import prepare
    from pathlib import Path
    import sys
    run, out = map(Path, sys.argv[1:])
    prepare(run)
    compare(run, out)
