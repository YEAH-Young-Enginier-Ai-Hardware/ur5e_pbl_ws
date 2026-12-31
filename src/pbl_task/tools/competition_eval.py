"""Audit numbered sim_feed competition logs. A clean launch exit alone is not success."""
import argparse
from collections import Counter
import csv
import json
import re
from pathlib import Path


ORDER = re.compile(r'\[SIM\] competition seed=(\d+) (.+)')
RELEASE = re.compile(r'\[pbl_sim_feed\]: (\w+#\d+) ([HNF?]) (layer \d+|buffer [NF]),')
FINAL = re.compile(r'\[SIM\] 결과 · 공급 (\d+)/22 · 팔레트 (\d+) · 버퍼 (\[.*\])')
TARGET = Counter(H=5, N=12, F=5)


def audit(seed, text):
    order = ORDER.findall(text)
    if len(order) != 1 or int(order[0][0]) != seed or 'full · 팔레트 0개 · 버퍼 0개' not in text:
        raise ValueError(f'seed {seed}: missing competition start')
    parts = order[0][1].split()
    inventory = [p.split(':') for p in parts]
    if (len({name for name, _ in inventory}) != 22
            or Counter(label for _, label in inventory) != TARGET):
        raise ValueError(f'seed {seed}: invalid supply')
    counts = Counter()
    seen, waiting = set(), {}
    peak = high = transfers = early_normal = early_high = 0
    for name, label, location in RELEASE.findall(text):
        if name in waiting:
            if waiting.pop(name) != label or location.startswith('buffer'):
                raise ValueError(f'seed {seed}: inconsistent repick {name}')
            transfers += 1
        elif name in seen or label not in TARGET:
            raise ValueError(f'seed {seed}: inconsistent release {name}')
        seen.add(name)
        if Counter(waiting.values()) + counts + Counter([label]) - TARGET:
            raise ValueError(f'seed {seed}: excess {label} release')
        if location.startswith('buffer'):
            waiting[name] = label
            peak = max(peak, len(waiting))
            continue
        layer = int(location.split()[1])
        high = max(high, layer)
        if len(seen) < 22:
            early_high = max(early_high, layer)
        if ((label == 'H' and layer != 1) or
                (label == 'N' and layer == 1 and counts['H'] != TARGET['H']) or
                (label == 'F' and (counts['H'], counts['N']) != (TARGET['H'], TARGET['N']))):
            raise ValueError(f'seed {seed}: placement rule violated at {name}')
        early_normal += int(label == 'N' and counts['H'] < TARGET['H'])
        counts[label] += 1
    result = FINAL.search(text)
    placed = sum(counts.values())
    error = re.findall(r'\[sim_feed-\d+\] (?:[\w.]+\.)?\w+: (.+)', text)
    if result:
        supplied, total, buffered = result.groups()
        if (int(supplied) != len(seen) or int(total) != placed or
                sorted(re.findall(r'\w+#\d+', buffered)) != sorted(waiting) or
                '결과 검증 ·' not in text or counts - TARGET):
            raise ValueError(f'seed {seed}: inconsistent final state')
        outcome = 'complete' if counts == TARGET else ('buffer' if len(seen) == 22 else 'supply')
        skips = re.findall(r'\[SIM\] (.*?파지 생략[^\n]*)', text)
        detail = skips[-1] if outcome == 'supply' and skips else ''
    else:
        detail = error[-1] if error else 'no final result'
        outcome = 'stopped'
    seconds = re.search(r'계획 궤적 합계 ([\d.]+) s', text)
    recovery = re.search(r'\[SIM\] 최종 재배치 검사 · 버퍼 (\d+)개', text)
    before = 22 - int(recovery[1]) if recovery else placed
    moves = re.findall(r'\[SIM\] 재배치 완료 \w+#\d+([^\n]*)', text)
    turns = sum('자세 변경 확인' in suffix for suffix in moves)
    if before > placed or (recovery and len(seen) != 22):
        raise ValueError(f'seed {seed}: inconsistent recovery count')
    caps = [name.split('#')[0] for name in seen - waiting.keys()
            if name.startswith(('C4#', 'H3#'))]
    return dict(seed=seed, result=outcome, supplied=len(seen), pallet=placed,
                heavy_floor=counts['H'], normal=counts['N'], fragile=counts['F'],
                c4_placed=caps.count('C4'), h3_placed=caps.count('H3'),
                buffer=len(waiting), unsupplied=22-len(seen), highest_layer=high,
                early_upper_n=early_normal, peak_buffer=peak, buffer_transfers=transfers,
                highest_before_full=early_high, before_recovery=before, recovery_gain=placed-before,
                relocations=len(moves)-turns, turns=turns,
                turn_rejections=text.count('[SIM] 버퍼 자세 변경 보류'),
                planned_s=seconds[1] if seconds else '', remaining=' '.join(sorted(waiting)),
                stop_reason=detail, scan_guard_contact=bool(re.search(
                    r'Found a contact between [^\n]*scan_guard_', text)),
                node_errors=text.count('process has died'),
                supply_order=' '.join(parts))


def final_state(row, text):
    """Use only finished runs. A stopped arm may still hold a part."""
    state = re.search(r'full · 팔레트 0개 · 버퍼 0개 · (.*)', text)
    snapshot = json.loads(Path(state[1]).read_text())
    entries = snapshot['placed']
    waiting = sorted(e['name'] for e in entries if e.get('area'))
    if (waiting != row['remaining'].split() or len(entries) != row['supplied']
            or len({e['name'] for e in entries}) != len(entries)):
        raise ValueError(f"seed {row['seed']}: snapshot does not match log")
    return snapshot


def cap_positions(row, snapshot):
    """Track both large F parts, including changes made during final recovery."""
    for code in ('C4', 'H3'):
        found = [e for e in snapshot['placed'] if e['name'].split('#')[0] == code]
        if not found:
            if row['supplied'] == 22:
                raise ValueError(f"seed {row['seed']}: missing {code}")
            continue
        entry, = found
        q = entry['placement']
        if entry['label'] != 'F' or bool(entry.get('area')) == bool(row[code.lower() + '_placed']):
            raise ValueError(f"seed {row['seed']}: inconsistent {code} placement")
        yield (row['seed'], entry['name'], entry['stl_pose'], entry.get('area') or 'pallet',
               round(q['x']*1000, 2), round(q['y']*1000, 2), q['layer'], ' '.join(q['on']),
               round(q['support'], 5))


def supports(seed, snapshot):
    """Diagnose final exposed centres only, without assuming a reachable arm path."""
    from pbl_task import ba_tip, packing, restack, series_packing as sp, vertical_packing as vp

    board = packing.Pallet(*snapshot['pallet'], top=snapshot['top'], fingers=ba_tip,
                           carry_support=sp.MIN_CARRY)
    board.MARGIN, board.GAP = .006, .010
    board.centered_60 = True
    sp.start_series(board, 22)
    waiting = []
    for e in snapshot['placed']:
        site = packing.Placement(**e['placement'])
        args = (e['name'], e['label'], site, e['height'])
        if e.get('area'):
            waiting.append(packing.Placed(*args, shape=e['shape']))
        else:
            board.add(*args, shape=e['shape'])
    covered = {name for p in board.placed for name in p.placement.on}
    tops = [p for p in board.placed if p.name not in covered and p.label in ('N', 'H')]
    for part in waiting:
        if part.label != 'F':
            continue
        item = restack.placed_item(part)
        edge, contact, valid = set(), set(), set()
        for p in tops:
            q = p.placement
            x, y = q.x, q.y
            for axis in 'xy':
                dx, dy = item.along_closing/2, item.along_other/2
                if axis == 'y':
                    dx, dy = dy, dx
                if min(x-dx-board.x_min, board.x_max-x-dx,
                       y-dy-board.y_min, board.y_max-y-dy) < sp.MARGIN-1e-8:
                    continue
                edge.add(p.name)
                site = packing.Placement(x, y, axis, q.base+p.height, q.layer+1, 1.,
                                         (x-dx, y-dy, x+dx, y+dy), [p.name])
                minimum = sp.CENTERED_SUPPORT
                if vp.verified_support(board, item, site, nominal_min=minimum, shifted_min=minimum) < minimum:
                    continue
                contact.add(p.name)
                if sp.exact_site(board, item, x, y, axis, p):
                    valid.add(p.name)
        turns = list(restack._turns(part))
        yield (seed, item.name, len(tops), len(edge), len(contact), len(valid), len(turns),
               sum(sp.choose(board, turn.item) is not None for turn in turns))


def buffer_paths(seed, text):
    """One row per normal buffer attempt, separate from virtual restacking."""
    active = None
    for line in re.findall(r'\[SIM\] ([^\n]*)', text):
        start = re.match(r'버퍼 재검증 · (\w+#\d+) ', line)
        if start:
            if active is not None:
                raise ValueError(f'seed {seed}: buffer attempt missing outcome')
            active = start[1]
            events = []
        if active is None:
            continue
        events.append(line)
        end = re.match(r'(\w+#\d+) 버퍼 이송 (완료|보류) · (.*)', line)
        if not end:
            continue
        if active != end[1]:
            raise ValueError(f'seed {seed}: inconsistent buffer id {end[1]}')
        complete = end[2] == '완료'
        if complete:
            # Check ordering, including the preflight for the chosen direction.
            code = active.split('#')[0]
            last_yaw = max((i for i, event in enumerate(events) if '다른 방향 검토' in event), default=0)
            sequence = iter(events[last_yaw:])
            for stage in (active + ' 버퍼 배치 후 스캔 복귀 사전 검증 통과', '파지 전 운반 검증',
                          code + ' 하강 사전 검증 통과', 'above ' + code, 'descend', 'lift',
                          '파지 후 운반 검증', 'carry', 'vertical release approach', 'vertical retreat',
                          'return to scan pose'):
                if not any(event.startswith(stage) for event in sequence):
                    raise ValueError(f'seed {seed}: {active} missing or unordered {stage}')
        elif 'descend' in events:
            raise ValueError(f'seed {seed}: {active} deferred after descent')
        yield (seed, active, 'moved' if complete else 'deferred',
               sum('버퍼 근접 촬영 ·' in event for event in events),
               sum('다른 방향 검토' in event for event in events),
               sum('버퍼 파지 접근 불가' in event for event in events),
               sum('복귀 사전 검증 통과' in event for event in events),
               '' if complete else end[3].split(' · 다른 버퍼 물체')[0])
        active = None
    if active is not None:
        if FINAL.search(text):
            raise ValueError(f'seed {seed}: unfinished buffer attempt')
        yield (seed, active, 'interrupted', '', '', '', '', '')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=Path, help='directory containing <seed>.log for each run')
    parser.add_argument('--first-seed', type=int, default=1, help='first seed in the consecutive range')
    parser.add_argument('--trials', type=int, default=100)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--supports', type=Path, help='requires the original simulation snapshots')
    parser.add_argument('--caps', type=Path, help='final C4 and H3 sites from simulation snapshots')
    parser.add_argument('--buffer-paths', type=Path, help='audit preflight and execution order in buffer transfers')
    args = parser.parse_args()
    if args.first_seed < 0:
        parser.error('--first-seed must be nonnegative')
    if args.trials < 1:
        parser.error('--trials must be positive')
    rows = [audit(seed, (args.logs / f'{seed}.log').read_text(errors='replace'))
            for seed in range(args.first_seed, args.first_seed + args.trials)]
    inventory = sorted(rows[0]['supply_order'].split())
    if any(sorted(r['supply_order'].split()) != inventory for r in rows):
        raise ValueError('inventory changed between seeds')
    with args.output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    if args.buffer_paths:
        with args.buffer_paths.open('w', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['seed', 'item', 'status', 'camera_attempts', 'alternative_yaws',
                             'blocked_approaches', 'return_previews', 'reason'])
            for row in rows:
                seed = row['seed']
                writer.writerows(buffer_paths(seed, (args.logs / f'{seed}.log').read_text(errors='replace')))
    if args.caps or args.supports:
        snapshots = {row['seed']: final_state(row, (args.logs / f"{row['seed']}.log").read_text(errors='replace'))
                     for row in rows if row['result'] != 'stopped'}
    if args.caps:
        with args.caps.open('w', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['seed', 'item', 'pose', 'area', 'x_mm', 'y_mm', 'layer', 'on', 'support'])
            for row in rows:
                if row['seed'] in snapshots:
                    writer.writerows(cap_positions(row, snapshots[row['seed']]))
    if args.supports:
        with args.supports.open('w', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['seed', 'item', 'exposed_hn', 'inside_edges', 'support_ok',
                             'geometry_ok', 'turn_poses', 'turned_sites'])
            for row in rows:
                if row['result'] == 'buffer':
                    seed = row['seed']
                    writer.writerows(supports(seed, snapshots[seed]))
    print(dict(Counter(r['result'] for r in rows)))
    print(f"Mean pallet count {sum(r['pallet'] for r in rows)/len(rows):.2f}")


if __name__ == '__main__':
    main()
