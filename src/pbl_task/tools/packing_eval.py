"""Offline test of the pallet packing (no robot, no simulator).

    python3 src/pbl_task/tools/packing_eval.py --trials 200

Each trial deals the rehearsal labels (H 4, F 4, N 10) to the 18 objects at
random, shuffles the arrival order, and plays the sort flow of pick_demo: H
goes onto the deck as it arrives, N that fits on top of others and F that fits
in the top layer go straight onto the pallet, the rest waits in the buffers and
is loaded after sorting ('?' first (none here), N largest first, then F).
Reports how many fit, layer use and rule violations.
Grasp heights follow pick_demo.plan_grasp for the AG95 model.
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC / 'pbl_task'), str(SRC / 'pbl_perception')]
from pbl_perception.catalog import CATALOG as ITEMS  # noqa: E402
from pbl_task import gripper  # noqa: E402
from pbl_task.packing import ALL_ORDERS, N_ORDERS, Item, Pallet, place_item, plan  # noqa: E402

# code -> (length, width = grasp width, height) in m, from the perception catalog
CATALOG = {code: (item.length, item.grip, item.height) for code, item in ITEMS.items()}
LABELS = {'B1': 'FN', 'B2': 'NN', 'B3': 'N', 'B4': 'H', 'B5': 'H', 'B6': 'N', 'C1': 'FN', 'C2': 'N',
          'C3': 'F', 'C4': 'HN', 'H1': 'FN', 'H2': 'N', 'H3': 'H'}
POOL = [code for code, labels in LABELS.items() for _ in labels]
MIX = ''.join(LABELS.values())


def grasp(code, max_gap):
    """(open angle, TCP above the object's bottom) as pick_demo.plan_grasp computes them."""
    length, width, height = CATALOG[code]
    gap = min(width + .016, max_gap)
    open_angle = gripper.angle_for_gap(gap)
    tip = max(.004, height - .003 - gripper.PAD_LENGTH)
    return open_angle, tip + gripper.tip_for_angle(gripper.angle_for_gap(width))


SHAPES = {'B': 'box', 'C': 'cylinder', 'H': 'hex'}


def item(name, code, label, max_gap):
    length, width, height = CATALOG[code]
    open_angle, tcp = grasp(code, max_gap)
    return Item(name, label, width, length, height, open_angle, tcp, SHAPES[code[0]])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--trials', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--pallet', type=float, nargs=4, default=(-.15, .15, .385, .585),
                        metavar=('X_MIN', 'X_MAX', 'Y_MIN', 'Y_MAX'))
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--max-gap', type=float, default=.115, help='gripper opening (m); AG95 0.095')
    parser.add_argument('--show', action='store_true', help='print every placement of the first trial')
    parser.add_argument('--n-order', choices=('fixed', 'search'), default='fixed',
                        help='fixed: N largest first (pick_demo); search: also try tallest / smallest first')
    parser.add_argument('--no-direct', dest='direct', action='store_false',
                        help='every N and F waits in a buffer (pick_demo direct_n:=false)')
    parser.add_argument('--no-plan', dest='plan', action='store_false',
                        help='load N then F largest first, lowest spot first (no order search)')
    args = parser.parse_args()
    rng = random.Random(args.seed)
    left, upper, tallest, problems, started, hows = [], [], [], 0, time.time(), {}
    left_by_label = {'H': 0, 'N': 0, 'F': 0}
    direct = {'N': 0, 'F': 0}
    for trial in range(args.trials):
        labels = list(MIX)
        rng.shuffle(labels)
        objects, counts = [], {}
        for code, label in zip(POOL, labels):
            counts[code] = counts.get(code, 0) + 1
            objects.append((f'{code}_{counts[code]}', code, label))
        rng.shuffle(objects)
        pallet = Pallet(*args.pallet, top=0., max_layers=args.layers)
        missed = []
        # Sorting, in arrival order as pick_demo does it: H straight onto the deck; with
        # --direct (default) N that fits on top of others and F that fits in the top
        # layer go straight onto the pallet too; everything else waits in the buffers.
        waiting = []
        for n, c, l in objects:
            it = item(n, c, l, args.max_gap)
            spot = None
            if l == 'H':
                spot = place_item(pallet, it, 'low')
                if spot is None:
                    missed.append((it.name, it.label))
                continue
            if args.direct and l == 'N':
                spot = pallet.find(it.along_closing, it.along_other, it.height, l, it.open_angle,
                                   it.tcp_above_bottom, it.shape, upper=True)
            elif args.direct and l == 'F':
                spot = pallet.find(it.along_closing, it.along_other, it.height, l, it.open_angle,
                                   it.tcp_above_bottom, it.shape, min_layer=args.layers)
            if spot is not None:
                pallet.add(it.name, l, spot, it.height, it.shape)
                direct[l] += 1
            else:
                waiting.append(it)
        if args.plan:
            sequence, _, how = plan(pallet, waiting, N_ORDERS if args.n_order == 'fixed' else ALL_ORDERS)
            hows[how] = hows.get(how, 0) + 1
        else:
            sequence = [(i, 'low') for label in '?NF' for i in sorted(
                (w for w in waiting if w.label == label), key=lambda i: -i.area)]
        for it, prefer in sequence:
            spot = place_item(pallet, it, prefer)
            if spot is None:
                missed.append((it.name, it.label))
            elif args.show and trial == 0:
                print(f'{it.name:5} {it.label}  ({spot.x:+.3f}, {spot.y:.3f}) layer {spot.layer} '
                      f'support {spot.support:.0%} on {spot.on}')
        for _, label in missed:
            left_by_label[label] += 1
        left.append(len(missed))
        tallest.append(pallet.max_height)  # deck top is 0 here
        upper.append([sum(p.placement.layer == k for p in pallet.placed) for k in range(2, args.layers + 1)])
        found = pallet.check()
        problems += len(found)
        if found and problems <= 20:
            print(f'trial {trial} violations:', found)
    left = np.array(left)
    print(f'{args.trials} trials, pallet {args.pallet}, {args.layers} layers, gripper {args.max_gap * 1000:.0f} mm, '
          f'{(time.time() - started) / args.trials:.2f} s per trial')
    print(f'  all 18 placed in {np.mean(left == 0) * 100:.0f}% of trials; left over: mean {left.mean():.2f}, '
          f'max {left.max()} (by label {left_by_label})')
    for k, mean in enumerate(np.mean(upper, axis=0) if args.layers > 1 else [], start=2):
        print(f'  objects in layer {k}: mean {mean:.1f}')
    print(f'  highest top above the deck: mean {np.mean(tallest) * 1000:.0f} mm, max {np.max(tallest) * 1000:.0f} mm')
    print(f'  straight onto the pallet while sorting: N {direct["N"] / args.trials:.1f}, F {direct["F"] / args.trials:.1f} '
          f'per trial (the rest goes through the buffers)')
    print(f'  rule violations: {problems}')
    if hows:
        print('  chosen plans: ' + ', '.join(f'{k} x{v}' for k, v in sorted(hows.items(), key=lambda kv: -kv[1])))


if __name__ == '__main__':
    main()
