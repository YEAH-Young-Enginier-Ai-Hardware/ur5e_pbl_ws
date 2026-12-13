"""Offline direct-loading evaluation under the 2026-12-11 team rules.

Each draw independently samples a catalog code and an N/H/F label, with
replacement and no quotas. Only the current table is visible to the policy.
Grasps use the upright catalog model. Labels are known and every planned
placement succeeds. This evaluates packing geometry without a buffer.
"""
import argparse
from collections import Counter
import random
from statistics import mean, median

from packing_eval import CATALOG, item
from pbl_task.packing import Pallet, place_item


PRIORITY = {'H': 0, 'N': 1, 'F': 2}
PALLET = (-.18, .02, .30, .60)


def run_trial(seed, table_size, max_placements, max_layers):
    rng = random.Random(seed)
    codes = tuple(CATALOG)
    labels = tuple(PRIORITY)
    pallet = Pallet(*PALLET, top=0., max_layers=max_layers)

    def draw(serial):
        code, label = rng.choice(codes), rng.choice(labels)
        return item(f'{code}_{serial}', code, label, .095)

    table = [draw(serial) for serial in range(table_size)]
    for serial in range(table_size, table_size + max_placements):
        for candidate in sorted(table, key=lambda obj: PRIORITY[obj.label]):
            if place_item(pallet, candidate) is not None:
                table.remove(candidate)
                table.append(draw(serial))
                break
        else:
            return pallet, table, True
    return pallet, table, False


def summarize(name, trials):
    completed = [len(pallet.placed) for pallet, _, stopped in trials if stopped]
    capped = len(trials) - len(completed)
    print(f'{name}: {len(completed)}/{len(trials)} stopped with no feasible placement '
          f'for the current table; {capped} reached the evaluation cap')
    if completed:
        print(f'  loaded at stop: mean {mean(completed):.2f}, median {median(completed):g}, '
              f'range {min(completed)}–{max(completed)}')
    layers = Counter(p.placement.layer for pallet, _, _ in trials for p in pallet.placed)
    print(f'  highest layer: {max(layers, default=0)}; '
          f'max height above deck: {max(pallet.max_height for pallet, _, _ in trials) * 1000:.0f} mm')
    labels = Counter(p.label for pallet, _, _ in trials for p in pallet.placed)
    print('  total loaded by label: ' + ', '.join(f'{label} {labels[label]}' for label in PRIORITY))
    violations = [(index, issue) for index, (pallet, _, _) in enumerate(trials) for issue in pallet.check()]
    print(f'  rule violations: {len(violations)}')
    for index, issue in violations[:10]:
        print(f'    trial {index + 1}: {issue}')
    return len(violations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=30)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--table-size', type=int, choices=(4, 5, 6), default=5)
    parser.add_argument('--max-placements', type=int, default=200,
                        help='per-trial evaluation cap, excluded from stopped-trial stats')
    parser.add_argument('--compare-3-layers', action='store_true',
                        help='also run the same direct-loading policy and draws with a 3-layer limit')
    parser.add_argument('--show', action='store_true', help='list unlimited-mode placements for the first trial')
    args = parser.parse_args()
    if args.trials < 1 or args.max_placements < 1:
        parser.error('--trials and --max-placements must be positive')
    seeds = range(args.seed, args.seed + args.trials)
    unlimited = [run_trial(seed, args.table_size, args.max_placements, 0) for seed in seeds]
    print(f'{args.trials} trials, first seed {args.seed}, table size {args.table_size}, '
          f'evaluation cap {args.max_placements}')
    violations = summarize('Unlimited layers', unlimited)
    if args.compare_3_layers:
        limited = [run_trial(seed, args.table_size, args.max_placements, 3) for seed in seeds]
        violations += summarize('Three layers', limited)
        differences = [len(pallet.placed) - len(baseline.placed)
                       for (pallet, _, stopped), (baseline, _, baseline_stopped) in zip(unlimited, limited)
                       if stopped and baseline_stopped]
        if differences:
            print(f'  paired difference for {len(differences)} completed pairs: {mean(differences):+.2f} objects')
    if args.show:
        pallet, table, _ = unlimited[0]
        for placed in pallet.placed:
            spot = placed.placement
            print(f'  {placed.name} {placed.label}: layer {spot.layer}, ({spot.x:+.3f}, {spot.y:.3f}), '
                  f'support {spot.support:.0%}')
        print('  on the table: ' + ', '.join(f'{obj.name} {obj.label}' for obj in table))
    return bool(violations)


if __name__ == '__main__':
    raise SystemExit(main())
