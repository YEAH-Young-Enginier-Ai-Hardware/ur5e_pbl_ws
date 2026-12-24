"""Plan a two-row pallet repair to free floor space or clear transfer paths.

The search moves a broad normal base onto a heavy corner and uses its
vacated row for the two late arrivals. Only single-support columns and
uncovered heavy corner neighbours are eligible. Never disturb a fragile cap.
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
    hx, hy = item.along_closing/2, item.along_other/2
    if closing == 'y':
        hx, hy = hy, hx
    base, layer, on = board.top, 1, []
    if parent:
        support = next((p for p in board.placed if p.name == parent), None)
        if support is None or any(parent in p.placement.on for p in board.placed):
            return None
        q = support.placement
        x, y = q.x, q.y
        base, layer, on = q.base + support.height, q.layer + 1, [parent]
    spot = Placement(x, y, closing, base, layer, 1., (x-hx, y-hy, x+hx, y+hy),
                     on, item.open_angle, item.tcp_above_bottom)
    margin = sp.MARGIN - 1e-8
    if (board.x_min+margin <= x-hx and x+hx <= board.x_max-margin
            and board.y_min+margin <= y-hy and y+hy <= board.y_max-margin
            and sp._fits(board, item, spot)
            and board.fingers_clear(x, y, hx, hy, closing, base, item.open_angle, item.tcp_above_bottom)):
        return spot
    return None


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
    if (len(arrivals) != 2 or board.check() or staging.placed or not board.centered_60
            or any(item.label not in ('H', 'N', 'F') for item in waiting)):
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
