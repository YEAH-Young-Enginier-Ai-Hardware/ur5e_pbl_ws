"""Reproducible geometry sweep of dec28. No ROS node or physical commands."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
from pathlib import Path
from unittest.mock import patch

from pbl_task import ba_tip, packing, pick_demo, restack, series_packing, sim_feed, vertical_packing


SOURCE = Path(__file__).resolve().parents[1] / 'scenarios' / 'dec28.json'


def _diagnose(board, item, x, y, closing, parent):
    """Report concurrent constraints at the first rejected candidate, without changing its verdict."""
    hx, hy = item.along_closing/2, item.along_other/2
    if closing == 'y':
        hx, hy = hy, hx
    base, layer, on = board.top, 1, []
    if parent:
        part = next(p for p in board.placed if p.name == parent)
        q = part.placement
        x, y = q.x, q.y
        base, layer, on = q.base+part.height, q.layer+1, [parent]
    spot = packing.Placement(x, y, closing, base, layer, 1., (x-hx, y-hy, x+hx, y+hy),
                             on, item.open_angle, item.tcp_above_bottom)
    margin = min(x-hx-board.x_min, board.x_max-x-hx, y-hy-board.y_min, board.y_max-y-hy)
    gap = vertical_packing.descent_gap(board, item, spot)
    support = vertical_packing.verified_support(board, item, spot, nominal_min=0., shifted_min=0.)
    flags = []
    if margin < series_packing.MARGIN-1e-8:
        flags.append('edge')
    if gap < series_packing.GAP-1e-8:
        flags.append('gap')
    if not series_packing._finger_space(board, item, spot):
        flags.append('jaw')
    if not board.fingers_clear(x, y, hx, hy, closing, base, item.open_angle, item.tcp_above_bottom):
        flags.append('grid_jaw')
    if vertical_packing.verified_support(board, item, spot, nominal_min=.60, shifted_min=.60) < .60:
        flags.append('support')
    return ('+'.join(flags) or 'other', round(margin*1000, 5), round(gap*1000, 5), round(support, 10))


def trial(snapshot, details=None, *, turns=None, reorient=True):
    """Return the verified final geometry, or the first failed proposal."""
    board = packing.Pallet(*snapshot['pallet'], top=snapshot['top'], fingers=ba_tip,
                           carry_support=series_packing.MIN_CARRY)
    board.centered_60 = True
    stage = packing.Pallet(*pick_demo.CELL_LAYOUTS['vertical_x340']['staging'],
                           top=pick_demo.TABLE_Z, max_layers=1, fingers=ba_tip)
    entries = {e['name']: dict(e) for e in snapshot['placed']}
    items, waiting = {}, []
    for name, e in entries.items():
        part = packing.Placed(name, e['label'], packing.Placement(**e['placement']),
                              e['height'], shape=e['shape'])
        items[name] = restack.placed_item(part)
        if e.get('area'):
            waiting.append(items[name])
        else:
            board.add(name, part.label, part.placement, part.height, part.shape)
    if board.check():
        if details is not None:
            details.append(' / '.join(board.check()))
        return None, 'invalid input'
    rejected = []
    original = restack.site

    def observe(deck, item, x, y, closing, **kwargs):
        spot = original(deck, item, x, y, closing, **kwargs)
        if spot is None and not rejected:
            rejected.append(item.name)
            if details is not None:
                details.append(item.name)
                details.extend(_diagnose(deck, item, x, y, closing, kwargs.get('parent')))
        return spot

    with patch.object(restack, 'site', observe):
        moves = restack.repair(board, waiting, stage, reorient=reorient)
    if not moves:
        return None, 'no exchange'
    for step in moves:
        item, q = items[step.name], step.site
        if item in waiting:
            waiting.remove(item)
        else:
            source = stage if any(p.name == step.name for p in stage.placed) else board
            source.remove(step.name)
        if step.turn:
            item = items[step.name] = step.turn.item
            entries[step.name].update(height=item.height, shape=item.shape, stl_pose=step.turn.target_pose)
            if turns is not None:
                turns.append(dict(entries[step.name], placement=asdict(q)))
        target = stage if step.temporary else board
        target.add(step.name, item.label, q, item.height, item.shape)
        if board.check() or stage.check() or len(stage.placed) > 4:
            raise ValueError(f'invalid move {step.name}')
    if waiting or stage.placed or {p.name: p.label for p in board.placed} != {
            n: i.label for n, i in items.items()}:
        raise ValueError('missing or unexpected part')
    final = []
    for part in board.placed:
        q = part.placement
        if q.layer > 1 and (len(q.on) != 1 or vertical_packing.verified_support(
                board, items[part.name], q, nominal_min=.60, shifted_min=.60) < .60):
            return None, 'support: ' + part.name
        final.append(dict(entries[part.name], placement=asdict(q), area=None))
    if details is not None:
        details.clear()
        details.extend(['']*5 + [len(moves), sum(m.temporary for m in moves),
                                  sum(p.placement.layer >= 4 for p in board.placed),
                                  round(1000*max(p.placement.base+p.height for p in board.placed), 2),
                                  ' '.join(m.name for m in moves if m.turn)])
    return final, 'ok'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=100)
    parser.add_argument('--no-turns', action='store_true', help='disable quarter-turns in the current search')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(SOURCE.read_text())
    with args.output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['column_mm', 'buffer_mm', 'seed', 'result', 'first_proposal_rejected', 'reason',
                         'edge_mm', 'gap_mm', 'support', 'moves', 'temporary', 'layer4_plus', 'max_z_mm', 'turned'])
        for mm in (0, 1, 2, 3):
            counts = Counter()
            for seed in range(1, args.trials + 1):
                details = []
                _, result = trial(sim_feed.offset_snapshot(data, seed, mm, 3), details, reorient=not args.no_turns)
                writer.writerow([mm, 3, seed, result, *details, *['']*(10-len(details))])
                counts[result] += 1
            print(mm, counts, flush=True)


if __name__ == '__main__':
    main()
