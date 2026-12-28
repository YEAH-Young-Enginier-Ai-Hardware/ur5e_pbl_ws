"""Plan two-row repairs for the isolated simulation.

Work on copies and return moves only for complete, checked exchanges.
The late-heavy variant can relocate exposed fragile caps, keeping them
uppermost. No live controller performs these elevated repicks.
"""
from copy import deepcopy
from dataclasses import dataclass
from itertools import permutations

from . import series_packing as sp
from .packing import Item, Placement


@dataclass
class Move:
    name: str
    site: Placement
    temporary: bool


def placed_item(part):
    p = part.placement
    x0, y0, x1, y1 = p.box
    a, b = x1 - x0, y1 - y0
    if p.closing == 'y':
        a, b = b, a
    return Item(part.name, part.label, a, b, part.height, p.open_angle, p.tcp_above_bottom, part.shape)


def site(board, item, x, y, closing, *, parent=None):
    """Apply the live support, footprint and finger checks to a proposed move."""
    support = None
    if parent:
        support = next((p for p in board.placed if p.name == parent), None)
        if support is None or any(parent in p.placement.on for p in board.placed):
            return None
    return sp.exact_site(board, item, x, y, closing, support)


def _column(board, base):
    parts = [base]
    while True:
        above = [p for p in board.placed if parts[-1].name in p.placement.on]
        if not above:
            return parts
        if len(above) != 1 or len(above[0].placement.on) != 1 or above[0] in parts:
            return []
        parts.extend(above)


def _pair(board, arrivals, left, right):
    """Distribute spare width over three gaps, then try nearby mm positions."""
    for a, b in permutations(sorted(arrivals, key=lambda it: -it.area)):
        width = right-left-a.along_other-b.along_other
        if width < 3*sp.GAP-1e-8:
            continue
        # Round the first centre to the pallet grid, then centre the second
        # in the remaining space. Recheck distances against the actual shapes.
        x = round((left+width/3+a.along_other/2)/board.CELL)*board.CELL
        offsets = [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5]
        for dx in offsets:
            xa = x + dx*.001
            pa = site(board, a, xa, board.y_max-sp.MARGIN-a.along_closing/2, 'y')
            if not pa:
                continue
            trial = sp._after(board, a, pa)
            for delta in offsets:
                xb = round((pa.box[2]+right)*500 + 1e-8)*.001 + delta*.001
                pb = site(trial, b, xb, board.y_max-sp.MARGIN-b.along_closing/2, 'y')
                if pb:
                    yield (a, pa), (b, pb)


def repair(board, waiting, staging):
    """Return a fully checked move list or no change. Never modify input maps."""
    arrivals = [item for item in waiting if item.label in ('H', 'N')]
    if (board.check() or staging.placed or not board.centered_60
            or any(item.label not in ('H', 'N', 'F') for item in waiting)):
        return []
    if len(arrivals) == 1 and arrivals[0].label == 'H' and len(waiting) == 3:
        return _late_heavy(board, staging, arrivals[0], [i for i in waiting if i.label == 'F'])
    if len(arrivals) != 2:
        return []
    # Keep the original blocked-H repair. With normals, propose a plan
    # only for a pending fragile transfer. The simulator compares routes
    # before accepting it. A normal never takes a pending heavy's place.
    if any(i.label == 'N' for i in arrivals):
        if not any(i.label == 'F' for i in waiting):
            return []
    elif any(sp.choose(board, item) for item in arrivals):
        return []
    bases = sorted((p for p in board.placed if p.placement.layer == 1), key=lambda p: p.placement.x)
    middle = (board.y_min + board.y_max)/2
    back = [p for p in bases if p.placement.y > middle]
    front = [p for p in bases if p.placement.y <= middle]
    if len(front) < 2 or len(back) < 3:
        return []
    corner, neighbour = front[:2]
    if any(p.label != 'H' or len(_column(board, p)) != 1 for p in (corner, neighbour)):
        return []
    for left, base, right in zip(back, back[1:], back[2:]):
        column = _column(board, base)
        adjacent = _column(board, right)
        if (not _column(board, left) or len(column) != 2
                or any(p.label != 'N' for p in column) or not adjacent
                or any(p.label != 'N' for p in adjacent[2:])):
            continue
        temporary = [*reversed(adjacent[2:]), column[1], neighbour]
        if len(temporary) > 4:
            continue
        result = _trial(board, staging, arrivals, left, right, corner, neighbour, column, temporary)
        if result:
            return result
    return []


def _trial(board, staging, arrivals, left, right, corner, neighbour, column, temporary):
    deck, stage = deepcopy(board), deepcopy(staging)
    steps = []
    slots = [(x, y) for y in (stage.y_min+.12, stage.y_max-.12)
             for x in (stage.x_min+.09, stage.x_max-.11)]

    def record(item, spot, *, temp=False):
        dst = stage if temp else deck
        dst.add(item.name, item.label, spot, item.height, item.shape)
        steps.append(Move(item.name, spot, temp))

    # Lower the tall neighbouring stack before reaching under the camera mount.
    for part, (x, y) in zip(temporary, slots):
        item = placed_item(part)
        spot = site(stage, item, x, y, part.placement.closing)
        if not spot:
            return []
        deck.remove(part.name)
        record(item, spot, temp=True)

    base, cap = map(placed_item, column)
    anchor, other = placed_item(corner), placed_item(neighbour)
    deck.remove(anchor.name)
    span = max(base.along_closing, base.along_other, anchor.along_closing, anchor.along_other)/2
    x, y = board.x_min+sp.MARGIN+span, board.y_min+sp.MARGIN+span
    spot = site(deck, anchor, x, y, 'x')
    if not spot:
        return []
    record(anchor, spot)
    x = max(neighbour.placement.x, spot.box[2]+sp.GAP+other.along_other/2)
    spot = site(deck, other, x, neighbour.placement.y, neighbour.placement.closing)
    if not spot:
        return []
    stage.remove(other.name)
    record(other, spot)
    deck.remove(base.name)
    spot = site(deck, base, 0., 0., 'x', parent=anchor.name)
    if not spot:
        return []
    record(base, spot)
    # A hexagonal part is represented by its enclosing cylinder in MoveIt.
    edge = max(p.placement.x + max(p.placement.box[2]-p.placement.box[0],
                                   p.placement.box[3]-p.placement.box[1])/2
               for p in _column(board, left))
    pair = next(_pair(deck, arrivals, edge, right.placement.box[0]), None)
    if not pair:
        return []
    for item, spot in pair:
        record(item, spot)
    restore = [(cap, base.name, 'x')]
    restore.extend((placed_item(p), p.placement.on[0], p.placement.closing) for p in reversed(temporary[:-2]))
    for item, parent, closing in restore:
        spot = site(deck, item, 0., 0., closing, parent=parent)
        if not spot:
            return []
        stage.remove(item.name)
        record(item, spot)
    return steps if not deck.check() and not stage.placed else []


def _late_heavy(board, staging, heavy, caps):
    """Try a three-column exchange before giving up on a blocked heavy.

    Reserve the two widest columns for large caps. A narrower base in
    the corner leaves room for a ninth column between the two rows.
    No serial numbers or measured world positions are assumed.
    """
    if sp.choose(board, heavy):
        return []
    middle = (board.y_min + board.y_max)/2
    bases = sorted((p for p in board.placed if p.placement.layer == 1), key=lambda p: p.placement.x)
    front = [p for p in bases if p.placement.y <= middle]
    rear = [p for p in bases if p.placement.y > middle]
    if len(front) < 3 or not rear:
        return []
    columns = [_column(board, p) for p in front[:3]]
    if [[p.label for p in col] for col in columns] != [['H', 'F'], ['N', 'N'], ['H', 'N']]:
        return []
    tops = [col[-1] for p in rear if (col := _column(board, p))]
    large, small = sorted(caps, key=lambda i: -i.area)
    right = front[3].placement.box[0] - sp.GAP if len(front) > 3 else board.x_max - sp.MARGIN
    pairs = [(cap, receiver) for cap, receiver in permutations(tops, 2)
             if cap.label == 'F' and receiver.label == 'N' and len(cap.placement.on) == 1]
    # Prefer a short central tower to adding a fourth level in the rear.
    # For each height, try both front supports before moving a rear column.
    for balanced in (True, False):
        for recenter in (False, True):
            for cap, receiver in pairs:
                if recenter:
                    if (receiver.placement.layer != 2 or len(receiver.placement.on) != 1
                            or not any(p.name == receiver.placement.on[0] and p.label == 'N' for p in rear)):
                        continue
                elif not any(site(board, placed_item(cap), 0., 0., axis, parent=receiver.name)
                             for axis in 'yx'):
                    continue
                result = _exchange(board, staging, columns, rear[0], right, heavy, large, small,
                                   cap, receiver, balanced, recenter)
                if result:
                    return result
    return []


def _receiver_site(deck, foundation, receiver, cap, original):
    """Try shifting the normal column inward, checking both of its contacts."""
    y = min(original.y, deck.y_max-sp.MARGIN-max(
        foundation.along_closing, receiver.along_closing, cap.along_closing)/2)
    for delta in (0, -1, 1, -2, 2, -3, 3, -4, 4):
        x = original.x + delta*.001
        for shift in (0, -.001, -.002, -.003):
            floor = site(deck, foundation, x, y+shift, original.closing)
            if not floor:
                continue
            one = sp._after(deck, foundation, floor)
            middle = site(one, receiver, 0., 0., 'y', parent=foundation.name)
            if not middle:
                continue
            two = sp._after(one, receiver, middle)
            if any(site(two, cap, 0., 0., axis, parent=receiver.name) for axis in 'yx'):
                return floor


def _exchange(board, staging, columns, rear_corner, right, heavy, large, small,
              cap, receiver, balanced, recenter):
    deck, stage = deepcopy(board), deepcopy(staging)
    (wide, lid), (base, top), (narrow, spacer) = [list(map(placed_item, col)) for col in columns]
    steps = []

    def move(item, x=0., y=0., closing='y', *, parent=None, temp=False):
        for source in (deck, stage):
            if any(item.name in p.placement.on for p in source.placed):
                return False
            if any(p.name == item.name for p in source.placed):
                source.remove(item.name)
        dst = stage if temp else deck
        for axis in closing:
            spot = site(dst, item, x, y, axis, parent=parent)
            if spot is not None:
                dst.add(item.name, item.label, spot, item.height, item.shape)
                steps.append(Move(item.name, spot, temp))
                return True
        return False

    left, far = stage.x_min+.09, stage.x_max-.11
    low, high = stage.y_min+.12, stage.y_max-.12
    if not (move(top, left, low, temp=True) and move(base, far, high, temp=True)
            and move(lid, far, low, temp=True) and move(wide, left, high, temp=True)):
        return []

    edge = deck.x_min + sp.MARGIN
    front = deck.y_min + sp.MARGIN
    mid = (front + narrow.along_other + rear_corner.placement.box[1])/2
    middle = spacer if balanced else top
    # Keep both fingers clear of the rear row and the next corner descent.
    x = edge + middle.along_closing/2
    mid = max(mid, front + narrow.along_other/2 + middle.along_other/2 + deck.side_half_width + .0035)
    if not any(move(middle, x, mid+delta*.0005, 'x')
               for delta in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6)):
        return []
    if not balanced and not move(spacer, left, low, 'x', temp=True):
        return []
    if not move(narrow, edge+narrow.along_closing/2, front+narrow.along_other/2, 'xy'):
        return []
    if balanced and not move(top, closing='xy', parent=spacer.name):
        return []

    # The lower lid can be placed first when the wide base supports
    # the taller stack. In that order the upper envelopes are at different
    # heights. Always check actual contacts and descent at each step.
    outer = min(right-wide.along_other/2, deck.x_max-sp.MARGIN-lid.along_other/2)
    prefix = deck, stage, steps
    for swap, axis in ((False, 'x'), (False, 'y'), (True, 'x'), (True, 'y')):
        dx, dy = large.along_closing, large.along_other
        if axis == 'y':
            dx, dy = dy, dx
        if swap:
            wide_y = front + max(dy, wide.along_closing, base.along_closing)/2
            heavy_y = front + max(lid.along_closing, heavy.along_closing)/2
            span = max(wide.along_other, base.along_other) + max(heavy.along_other, lid.along_other)
        else:
            wide_y = front + max(wide.along_closing, lid.along_closing)/2
            heavy_y = front + max(dy, heavy.along_closing, base.along_closing)/2
            span = max(wide.along_other, lid.along_other) + max(dx, heavy.along_other, base.along_other)
        inner = outer - span/2 - sp.GAP
        deck, stage, steps = deepcopy(prefix)
        if not move(wide, outer, wide_y, 'yx'):
            continue
        if recenter:
            foundation = next(p for p in deck.placed if p.name == receiver.placement.on[0])
            bottom, upper = placed_item(foundation), placed_item(receiver)
            if not move(upper, left, high, temp=True):
                continue
            deck.remove(bottom.name)
            floor = _receiver_site(deck, bottom, upper, placed_item(cap), foundation.placement)
            if not floor or not (move(bottom, floor.x, floor.y, floor.closing)
                                 and move(upper, parent=bottom.name)):
                continue
        if not (move(heavy, inner, heavy_y, 'yx')
                and move(base, closing='yx', parent=wide.name if swap else heavy.name)):
            continue
        if swap and not move(lid, closing='yx', parent=heavy.name):
            continue
        if not move(placed_item(cap), closing='yx', parent=receiver.name):
            continue
        support = cap.placement.on[0]
        if not balanced:
            if not move(spacer, closing='xy', parent=support):
                continue
            support = spacer.name
        if not move(large, closing=axis, parent=base.name):
            continue
        if not swap and not move(lid, closing='yx', parent=wide.name):
            continue
        if move(small, closing='yx', parent=support) and not deck.check() and not stage.placed:
            return steps
    return []
