"""Offline single-pallet geometry trials. No ROS node, motion, IK or camera simulation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import random
from statistics import mean
from types import SimpleNamespace

from pbl_perception import side_box
from pbl_perception.catalog import CATALOG
from pbl_task import ba_tip, pick_demo as pd, series_packing as sp, vertical_packing as vp
from pbl_task.packing import Pallet
from pbl_task.real_feed import RealFeed, LABEL_TARGETS, BATCH_COUNT, SERIES_COUNT


def trial(seed, *, codes=None, verbose=False, deck_records=None, mixed_poses=False, competition=False):
    rng = random.Random(seed)
    if competition:
        from pbl_task.sim_feed import competition_order
        source = Path(__file__).resolve().parents[1] / 'scenarios' / 'dec28.json'
        records = competition_order(json.loads(source.read_text())['placed'], seed)
        order = [(e['name'].split('#')[0], e['stl_pose'], e['label']) for e in records]
    else:
        labels = [k for k, count in LABEL_TARGETS.items() for _ in range(count)]
        rng.shuffle(labels)
        order = [(rng.choice(codes or tuple(CATALOG)), None, label) for label in labels]
    node = RealFeed.__new__(RealFeed)
    node.series_active = True
    layout = pd.CELL_LAYOUTS['vertical_x340']
    node.saved, node.areas = [], layout['buffers']
    deck = node.pallet = Pallet(*layout['pallet'], top=.025, max_layers=sp.UNLIMITED,
                                fingers=ba_tip, carry_support=sp.MIN_CARRY)
    deck.centered_60 = competition
    deck.MARGIN, deck.GAP = .006, .010
    buf = node.buffers = Pallet(*pd.buffer_bounds('vertical_x340', node.areas),
                                top=pd.TABLE_Z, max_layers=1, keep_grip=True, fill='rows',
                                check_repick=True, fingers=ba_tip)
    grasps = {(g.obj.code, g.obj.shape): g for g in node.nominal_grasps()}
    waiting = {}
    heavy = LABEL_TARGETS['H']

    def update_cap():
        if competition:
            sp.start_series(deck, len(node.saved))
            sp.update_cap(deck, [dict(name=p.name, area='F', label=p.label, height=p.height,
                                      shape=p.shape, placement=vars(p.placement))
                                 for p in buf.placed if p.label == 'F'])

    def place(board, item, spot):
        if board is deck:
            if item.label == 'F':
                assert sp.fragile_ready(deck, heavy)
            if item.label == 'N' and spot.layer == 1:
                assert sum(p.label == 'H' and p.placement.layer == 1 for p in deck.placed) >= heavy
            x0, y0, x1, y1 = spot.box
            assert min(x0-deck.x_min, deck.x_max-x1, y0-deck.y_min, deck.y_max-y1) >= sp.MARGIN-1e-8
            assert vp.descent_gap(deck, item, spot) >= sp.GAP-1e-8
            assert sp.centred(deck, spot)
            if deck.centered_60:
                assert vp.verified_support(deck, item, spot, nominal_min=sp.CENTERED_SUPPORT,
                                           shifted_min=sp.CENTERED_SUPPORT) >= sp.CENTERED_SUPPORT
            else:
                assert sp.placement_support(deck, item, spot) >= deck.min_support
            assert deck.fingers_clear(spot.x, spot.y, (x1-x0)/2, (y1-y0)/2, spot.closing,
                                      spot.base, item.open_angle, item.tcp_above_bottom)
        board.add(item.name, item.label, spot, item.height, item.shape)
        assert not board.check()
        if verbose:
            print(item.name, item.label, 'deck' if board is deck else 'buffer',
                  spot.layer, round(spot.x*1000), round(spot.y*1000), spot.closing, spot.on)

    def face(code):
        shape = CATALOG[code].shape
        if mixed_poses and shape == 'box':
            # Both opposite faces give the same resting pose.
            return rng.choice((shape, side_box.WIDTH, side_box.poses(code)[-1]))
        if mixed_poses and shape == 'hex':
            return rng.choice((shape, side_box.HEX_SIDE))
        return shape

    def drain(final):
        while waiting:
            update_cap()
            move = sp.next_buffer(deck, waiting.values(), heavy, final=final)
            if not move:
                break
            item, spot = move
            assert sp.choose(deck, item, preferred=spot) == spot
            buf.remove(item.name)
            del waiting[item.name]
            place(deck, item, spot)

    for i in range(0, len(order), BATCH_COUNT):
        remaining = [(code, shape or face(code), label) for code, shape, label in order[i:i+BATCH_COUNT]]
        while remaining:
            update_cap()
            previous = len(remaining)
            seek_base = sp.normal_base_pending(deck, heavy)
            for code, shape, label in sorted(remaining, key=lambda p: sp.priority(
                    SimpleNamespace(code=p[0], shape=p[1]), seek_base=seek_base)):
                g = grasps.get((code, shape))
                if g is None:
                    if verbose:
                        print('opening too small', code, shape)
                    continue
                item = node.item(g, label)
                area, spot = sp.route(deck, item, lambda area: node.spot(g, area, label), heavy)
                if spot is None:
                    continue
                remaining.remove((code, shape, label))
                node.saved.append(item.name)
                if area != 'pallet':
                    waiting[item.name] = item
                place(deck if area == 'pallet' else buf, item, spot)
                break  # Rerank the remaining supply after each placement as in real_feed.
            if remaining and len(remaining) < previous:
                continue
            before = len(waiting)
            drain(len(node.saved) == len(order) or bool(remaining))
            if len(remaining) == previous and before == len(waiting):
                break
        if remaining:
            break
    assert len(deck.placed) + len(waiting) == len(node.saved)
    assert {p.name for p in buf.placed} == set(waiting)
    if deck_records is not None:
        deck_records.extend(deck.placed)
    highest = max((p.placement.layer for p in deck.placed), default=0)
    layers = [sum(p.placement.layer == i for p in deck.placed) for i in range(1, highest+1)]
    return len(deck.placed), len(waiting), len(order)-len(node.saved), layers


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--trials', type=int, default=8)
    parser.add_argument('--jobs', type=int, default=1, help='parallel offline trials')
    parser.add_argument('--codes', nargs='+', choices=tuple(CATALOG), help='restrict the random draw')
    parser.add_argument('--mixed-poses', action='store_true', help='random resting faces for boxes and hexagons')
    parser.add_argument('--competition', action='store_true',
                        help='same shuffled inventory and 60%% centred support as sim_feed competition')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    if min(args.trials, args.jobs) < 1:
        parser.error('--trials and --jobs must be positive')
    if args.competition and (args.codes or args.mixed_poses):
        parser.error('competition uses a fixed inventory and resting poses')
    totals = []
    seeds = range(args.seed, args.seed+args.trials)
    simulate = partial(trial, codes=args.codes, verbose=args.verbose, mixed_poses=args.mixed_poses,
                       competition=args.competition)
    with ProcessPoolExecutor(max_workers=min(args.jobs, args.trials)) as pool:
        results = pool.map(simulate, seeds) if args.jobs > 1 else map(simulate, seeds)
        for seed, (count, buffer, left, layers) in zip(seeds, results):
            totals.append(count)
            print(f'{seed}  pallet={count}   buffer={buffer}   unprocessed={left}   layers={layers}', flush=True)
    print(f'Pallet mean {mean(totals):.2f}, range {min(totals)}–{max(totals)}, '
          f'all {SERIES_COUNT} on deck in {totals.count(SERIES_COUNT)}/{args.trials} trials '
          f'({totals.count(SERIES_COUNT)/args.trials:.2%})')
