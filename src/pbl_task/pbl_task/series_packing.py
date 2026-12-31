"""Single-pallet competition placements. Lengths and world coordinates are in metres."""
from copy import copy
import math

from pbl_perception import side_box
from pbl_perception.catalog import CATALOG

from . import vertical_packing as vp
from .packing import Item, Placement

UNLIMITED = 0  # Pallet uses zero to omit the layer-count filter.
HEAVY_COUNT = 5
NORMAL_COUNT = 12
LABEL_TARGETS = {'H': HEAVY_COUNT, 'F': 5, 'N': NORMAL_COUNT}
SERIES_COUNT = sum(LABEL_TARGETS.values())
MARGIN = .005
GAP = .007
SCAN_LAYER = 5
SCAN_TOP = .320
MIN_CARRY = .82
TALL_CARRY = .85
LOW_SUPPORT = .80
LOW_SHIFTED_SUPPORT = .78
CENTERED_SUPPORT = .60
MIN_AREA_USE = .75  # prefer to save a broad support if a buffer is free
BASE_MIN_SPAN = .055
BASE_MAX_HEIGHT = .060
MIN_HEIGHT = min(min(p.length, p.width, p.height) for p in CATALOG.values())


def _broad_base(name, shape, span, height):
    # A lying hexagon's rectangular transport envelope overstates its flat top.
    if vp.lying_prism(name, shape):
        return False
    return span >= BASE_MIN_SPAN - 1e-8 and height <= min(BASE_MAX_HEIGHT, span) + 1e-8


def normal_base_pending(board, heavy=HEAVY_COUNT):
    """Derive the one-time preference from actual releases, including restored ones."""
    if heavy_on_deck(board) < heavy:
        return False
    for p in board.placed:
        if p.label == 'N' and p.placement.layer == 1:
            x0, y0, x1, y1 = p.placement.box
            if _broad_base(p.name, p.shape, min(x1-x0, y1-y0), p.height):
                return False
    return True


def _base_candidate(item):
    return item.label == 'N' and _broad_base(
        item.name, item.shape, min(item.along_closing, item.along_other), item.height)


def priority(obj, *, seek_base=False):
    """Order only this scan's parts, using their observed resting faces."""
    part = side_box.part_of(obj)
    span = min(part.length, part.width)
    return (seek_base and not _broad_base(obj.code, part.shape, span, part.height),
            getattr(obj, 'shape', '') == side_box.HEX_SIDE, part.height > 1.5*span, -span, part.height)


def centred(board, spot):
    """Keep the load axis over every joint in a tall stack, even after a small placement error."""
    if spot.layer < 3:
        return True
    by_name = {p.name: p for p in board.placed}
    current = spot
    while current.layer > 1:
        if len(current.on) != 1:
            return False
        parent = by_name[current.on[0]]
        q = parent.placement
        if (q.layer != current.layer-1 or parent.label not in ('N', 'H')
                or q.support < max(MIN_CARRY, board.carry_support)):
            return False
        if math.hypot(spot.x-q.x, spot.y-q.y) > .006:
            return False
        current = q
    return True


def _finger_space(board, item, spot):
    """Check exact neighbour bounds as well as the normal height grid.

    A position between grid lines can shift the edge of a recorded part by
    half a cell. Keep the full finger clearance on both axes at that edge.
    """
    tcp = spot.base + item.tcp_above_bottom + .003
    for part in board.placed:
        q = part.placement
        height = q.base + part.height + board.finger_clearance - tcp
        if height <= -board.tip_sweep:
            continue
        x0, y0, x1, y1 = q.box
        dx = max(x0 - spot.x, spot.x - x1)
        dy = max(y0 - spot.y, spot.y - y1)
        along, across = (dy, dx) if spot.closing == 'y' else (dx, dy)
        if across <= board.side_half_width + .003 and along <= board.reach(item.open_angle, max(height, 0.)) + .003:
            return False
    return True


def low_top(item):
    """Only low parts with a flat footprint can use the last-resort placement."""
    return (item.label in ('N', 'F') and not vp.lying_prism(item.name, item.shape)
            and item.height <= min(item.along_closing, item.along_other))


def placement_support(board, item, spot):
    if low_top(item) and len(spot.on) == 1:
        return vp.verified_support(board, item, spot, nominal_min=LOW_SUPPORT,
                                   shifted_min=LOW_SHIFTED_SUPPORT)
    return vp.verified_support(board, item, spot)


def _fits(board, item, spot, *, fallback=False):
    """Same tests for edge-aligned, centred and fallback grid positions."""
    if getattr(board, 'scan_pending', False) and needs_scan_guard(spot.layer, spot.base + item.height):
        return False
    if board.max_layers and spot.layer > board.max_layers:
        return False
    if spot.layer > 1 and (item.label not in ('N', 'F') or not centred(board, spot)):
        return False
    centered = board.centered_60 and spot.layer > 1
    if centered and len(spot.on) != 1:
        return False
    width = min(item.along_closing, item.along_other)
    tall = item.height > width
    if board.slender_top and spot.layer >= 3 and tall:
        return False
    required = max(board.carry_support, TALL_CARRY if tall else MIN_CARRY)
    for part in board.placed:
        q = part.placement
        top = q.base + part.height
        if part.name in spot.on:
            if centered and math.hypot(spot.x-q.x, spot.y-q.y) > 1e-6:
                return False
            if (part.label not in ('N', 'H') or q.support < required
                    or (board.narrow_tower and item.height > board.narrow_tower * width and board.is_narrow(part.name))
                    or (board.slender_base and part.height > board.slender_base * min(
                        q.box[2] - q.box[0], q.box[3] - q.box[1]))):
                return False
            # Older records may only contain the coarse height-map fraction.
            if q.layer > 1 and vp.verified_support(board, part, q) < required:
                return False
        elif top >= spot.base - board.flat or part.label not in ('H', 'N'):
            # Never bridge a neighbouring cap. Include objects that are
            # level with the intended support, even at sub-cell offsets.
            x0, y0, x1, y1 = spot.box
            if q.box[0] < x1 and q.box[1] < y1 and q.box[2] > x0 and q.box[3] > y0:
                return False
    # A small overhang can project onto a lower F or unknown part. Apply
    # the same cell mask to this candidate that add() will persist.
    rows, cols, mask = board.footprint(spot, item.shape)
    if board.no_stack[rows, cols][mask].any():
        return False
    if centered:
        # Only this new contact can use 60%. The supporting column still
        # needs the normal carry margin, including on a later command.
        minimum = CENTERED_SUPPORT
        spot.support = vp.verified_support(board, item, spot, nominal_min=minimum, shifted_min=minimum)
    else:
        minimum = board.min_support
        spot.support = (placement_support(board, item, spot) if fallback
                        else vp.verified_support(board, item, spot))
    return (spot.support >= minimum and vp.descent_gap(board, item, spot) >= GAP-1e-8
            and _finger_space(board, item, spot))


def exact_site(board, item, x, y, closing, support=None):
    """Check a deck point or the exact centre of an exposed support."""
    hx, hy = item.along_closing/2, item.along_other/2
    if closing == 'y':
        hx, hy = hy, hx
    base, layer, on = board.top, 1, []
    if support:
        q = support.placement
        x, y = q.x, q.y
        base, layer, on = q.base + support.height, q.layer + 1, [support.name]
    spot = Placement(x, y, closing, base, layer, 1., (x-hx, y-hy, x+hx, y+hy),
                     on, item.open_angle, item.tcp_above_bottom)
    margin = MARGIN - 1e-8
    if (board.x_min+margin <= x-hx and x+hx <= board.x_max-margin
            and board.y_min+margin <= y-hy and y+hy <= board.y_max-margin
            and _fits(board, item, spot)
            and board.fingers_clear(x, y, hx, hy, closing, base, item.open_angle, item.tcp_above_bottom)):
        return spot
    return None


def _reserve_top(board, item, support):
    """Avoid using a broad flat top for a much smaller normal part."""
    if item.label != 'N' or vp.lying_prism(support.name, support.shape):
        return False
    if board.centered_60 and not (getattr(board, 'buffered_cap', None) and low_top(item)
                                  and normal_base_pending(board)):
        # Normally the centred policy fills the next available stack. While
        # waiting for a broad base, preserve the last wide top for a better fit.
        return False
    x0, y0, x1, y1 = support.placement.box
    return item.area < MIN_AREA_USE * (x1-x0) * (y1-y0)


def needs_scan_guard(layer, top):
    return layer >= SCAN_LAYER or top >= SCAN_TOP - 1e-9


def start_series(board, supplied):
    """Only the centred series on the competition deck uses the two-row layout."""
    board.scan_pending = None
    if (board.centered_60 and math.isclose(board.x_max - board.x_min, .300)
            and math.isclose(board.y_max - board.y_min, .200)):
        board.scan_pending = supplied < SERIES_COUNT


# Centre offsets for the 300 x 200 mm series pallet. A C4 needs 45 mm
# to either edge. A lying H3 needs 50 mm along its longitudinal axis.
C4_X = .045
H3_X = .198
REAR_MIDDLE_X = .1215
REAR_INSET = .045
LARGE_CAP_SPAN = .070


def _cap_column(board, site):
    """Identify the two intended columns by position, independent of part IDs."""
    if abs(site.y - (board.y_max - REAR_INSET)) < 1e-6:
        for offset in (C4_X, H3_X):
            if abs(site.x - board.x_min - offset) < 1e-6:
                return offset
    return None


def _inset_sites(board, item):
    """Separate large caps by 153 mm and keep the smaller sites accessible."""
    mid = (board.x_min + board.x_max)/2
    rear = board.y_max - REAR_INSET
    front = board.y_min + max(.036, item.along_closing/2 + MARGIN)
    caps = [(board.x_min + offset, rear) for offset in (C4_X, H3_X)]
    middle = [(board.x_min + REAR_MIDDLE_X, board.y_max - .0405)]
    ends = [(board.x_min + .041, front), (board.x_max - .041, front)]
    if item.label == 'H':
        if item.height > .095:
            targets = caps + middle + ends
        elif item.along_closing < .066:
            targets = middle + ends + caps
        else:
            targets = ends + middle + caps
    else:
        # A 70 mm cap needs at least 40 mm from the front edge.
        inner = [(mid + dx, board.y_min + .0405) for dx in (-.036, .036)]
        corner = [(board.x_max - .030, board.y_max - .035)]
        targets = (inner + corner if item.along_closing < .048 else corner + inner) + ends + caps + middle
    for i, (x, y) in enumerate(targets):
        for axis in 'yx':
            hx, hy = item.along_closing/2, item.along_other/2
            if axis == 'y':
                hx, hy = hy, hx
            if (min(x-board.x_min, board.x_max-x) >= hx+MARGIN-1e-9 and
                    min(y-board.y_min, board.y_max-y) >= hy+MARGIN-1e-9):
                yield (0, i, axis != 'y'), axis, hx, hy, x, y, board.top, 1, []


def update_cap(board, entries):
    """Use the recorded envelope for ranking only, never as a grasp observation."""
    board.buffered_cap = None
    if not board.centered_60:
        return
    caps = []
    for entry in entries:
        if not entry.get('area') or entry['label'] != 'F':
            continue
        site = entry['placement']
        x0, y0, x1, y1 = site['box']
        a, b = (x1-x0, y1-y0) if site['closing'] == 'x' else (y1-y0, x1-x0)
        if min(a, b) >= BASE_MIN_SPAN:
            caps.append(Item(entry['name'], 'F', a, b, entry['height'],
                             site['open_angle'], site['tcp_above_bottom'], entry['shape']))
    board.buffered_cap = max(caps, key=lambda it: it.area, default=None)


def _cap_base_sites(board, item, cap):
    """Inset a broad normal base to leave room for a larger buffered cap."""
    span = max(cap.along_closing, cap.along_other)
    inset = MARGIN + span/2
    mid = (board.x_min + board.x_max)/2
    for closing in ('x', 'y'):
        hx, hy = item.along_closing/2, item.along_other/2
        if closing == 'y':
            hx, hy = hy, hx
        for i in range(1 + int((board.x_max-mid)/board.CELL)):
            for x in ((mid,) if not i else (mid-i*board.CELL, mid+i*board.CELL)):
                if min(x-board.x_min, board.x_max-x) < max(inset, hx+MARGIN):
                    continue
                margin = max(inset, hy+MARGIN)
                for y in (board.y_max-margin, board.y_min+margin):
                    if not board.y_min+margin-1e-9 <= y <= board.y_max-margin+1e-9:
                        continue
                    yield (0, i, -y), closing, hx, hy, x, y, board.top, 1, []


def _sites(board, item, upper):
    # Try the two outside rows. Anchor the next part to the exact edge of
    # its neighbour, without rounding each part up to the next 5 mm cell.
    cap = getattr(board, 'buffered_cap', None)
    planning = getattr(board, 'scan_pending', None) is not None
    if planning and not upper and (item.label == 'H' or (item.label == 'N' and board.max_layers == 1)):
        yield from _inset_sites(board, item)
    elif cap and not upper and board.max_layers == 1 and _base_candidate(item):
        yield from _cap_base_sites(board, item, cap)
    covered = {name for p in board.placed for name in p.placement.on}
    reserved = set()
    if (not planning and cap and cap.name != item.name and item.label in ('N', 'F')
            and board.centered_60 and board.max_layers != 1):
        # Protect usable supports at any layer. A broad top near the edge
        # may still be unusable for the waiting cap in both orientations.
        for part in board.placed:
            if part.name not in covered and part.label in ('H', 'N') and any(
                    exact_site(board, cap, 0., 0., axis, part) for axis in ('x', 'y')):
                reserved.add(part.name)
    for closing in ('y', 'x'):
        hx, hy = item.along_other/2, item.along_closing/2
        if closing == 'x':
            hx, hy = hy, hx
        x0, x1 = board.x_min + MARGIN + hx, board.x_max - MARGIN - hx
        y0, y1 = board.y_min + MARGIN + hy, board.y_max - MARGIN - hy
        if x0 > x1 or y0 > y1:
            continue
        if not upper:
            if not planning and cap and board.max_layers == 1 and item.label == 'N' and not _base_candidate(item):
                # Search the near row between bases before using the wider far row.
                mid = (board.x_min + board.x_max)/2
                for i in range(1 + int((x1-x0)/board.CELL)):
                    x = x0 + i*board.CELL
                    yield (0, abs(x-mid)), closing, hx, hy, x, y0, board.top, 1, []
            xs = {x0, x1}
            for p in board.placed:
                a, _, b, _ = p.placement.box
                xs.update((a - GAP - hx, b + GAP + hx))
            for x in sorted(xs):
                if x < x0-1e-9 or x > x1+1e-9:
                    continue
                for y in (y0, y1):
                    key = (1, round(min(x-x0, x1-x), 5), hx, closing != 'y', -y, -x)
                    if cap and item.label == 'N' and not _base_candidate(item):
                        key = (1, y, *key[1:])
                    yield key, closing, hx, hy, x, y, board.top, 1, []
        if item.label not in ('N', 'F'):
            continue
        for part in board.placed:
            q = part.placement
            if part.name in covered or part.label not in ('N', 'H'):
                continue
            base = q.base + part.height
            dx, dy = q.box[2]-q.box[0], q.box[3]-q.box[1]
            mismatch = abs(dx-2*hx) + abs(dy-2*hy) + max(0., dx*dy - 4*hx*hy)/MIN_HEIGHT
            x, y = min(x1, max(x0, q.x)), min(y1, max(y0, q.y))
            # Balance the physical heights of exposed columns. Layer count alone
            # is misleading when the same part can stand or lie on its side.
            # Give a closer fit at most one incoming part's height of preference
            # before a much taller stack loses to the lower, broader support.
            reserve = item.height if _reserve_top(board, item, part) else 0.
            key = (0, round(base + item.height + reserve, 6), q.layer,
                   mismatch + 2*math.hypot(q.x-x, q.y-y), -y, -x)
            # Also keep the existing broad normal base preference for
            # intermediate supports that can raise a future cap.
            if planning and item.label == 'N':
                # A cylinder needs a broad face. The lying prism rests on
                # a narrower flat, so a 55 mm wide rectangular top can work.
                column = _cap_column(board, q)
                broad = 2*min(hx, hy) >= BASE_MIN_SPAN - 1e-9
                wide = min(hx, hy) >= .030 - 1e-9
                mismatch_row = min(dx, dy) >= BASE_MIN_SPAN - 1e-9 and bool(column) != broad
                # Keep the front ends accessible for small, tall F parts.
                slender = board.narrow_tower and item.height > board.narrow_tower * min(2*hx, 2*hy)
                middle = abs(q.x - board.x_min - REAR_MIDDLE_X) < board.CELL
                key = (int(bool(column) and not broad), bool(slender and not middle), (column == C4_X) != wide,
                       mismatch_row, round(base + item.height, 6), mismatch, y, x)
            elif planning and item.label == 'F':
                column = _cap_column(board, q)
                large = 2*min(hx, hy) >= LARGE_CAP_SPAN
                target = C4_X if item.shape == 'cylinder' else H3_X
                key = (int(not large and bool(column)),
                       abs(q.x-board.x_min-target) if large else not board.is_narrow(part.name), *key[1:])
            elif part.name in reserved or (
                    cap and cap.name != item.name and part.label == 'N' and q.layer == 1
                    and _broad_base(part.name, part.shape, min(dx, dy), part.height)):
                # Keep it eligible when no alternative fits.
                key = (1, *key[1:])
            yield key, closing, hx, hy, x, y, base, q.layer+1, [part.name]


def _grid_site(board, item, skip, upper, preferred=None, *, fallback=False):
    # Keep manual placements and both buffers on their original margins.
    grid = copy(board)
    grid.MARGIN, grid.GAP = MARGIN, GAP
    region = None
    if preferred:
        x0, y0, x1, y1 = preferred.box
        region = (x0-MARGIN, x1+MARGIN, y0-MARGIN, y1+MARGIN)

    def accept(spot):
        if preferred and (spot.closing != preferred.closing or spot.layer != preferred.layer
                          or abs(spot.x-preferred.x) > 1e-6 or abs(spot.y-preferred.y) > 1e-6
                          or abs(spot.base-preferred.base) > 1e-6):
            return False
        return _fits(board, item, spot, fallback=fallback)

    return vp.find(grid, item, prefer='low', accept=accept, region=region,
                   upper=upper, skip=skip, skip_distance=.015)


def heavy_on_deck(board):
    """Only confirmed H placements on the pallet floor count, including restored ones."""
    return sum(p.label == 'H' and p.placement.layer == 1 for p in board.placed)


def normal_on_pallet(board):
    return sum(p.label == 'N' for p in board.placed)


def fragile_ready(board, heavy=HEAVY_COUNT, normal=NORMAL_COUNT):
    """Only actual pallet placements unlock F, including after a restart."""
    return heavy_on_deck(board) >= heavy and normal_on_pallet(board) >= normal


def choose(board, item, skip=(), *, upper=False, preferred=None, heavy=HEAVY_COUNT, normal=NORMAL_COUNT):
    """Apply label order even on final transfers and alternate descent plans."""
    if item.label == 'F' and not fragile_ready(board, heavy, normal):
        return None
    spot = _regular_site(board, item, skip, upper, preferred, heavy)
    if spot or board.centered_60 or heavy_on_deck(board) < heavy or not low_top(item):
        return spot
    # Only after exhausting the regular sites, including any permitted floor
    # sites. Do not lower the thresholds for carrying another layer.
    return _choose(board, item, skip, True, preferred, fallback=True)


def prefer_normal_floor(board, heavy):
    return (getattr(board, 'scan_pending', None) is not None and heavy_on_deck(board) >= heavy
            and sum(p.placement.layer == 1 for p in board.placed) < 8)


def _regular_site(board, item, skip, upper, preferred, heavy):
    if item.label == 'N':
        if not board.placed and heavy:
            return None
        # A slender top cannot carry another slender part. Keep it off a
        # broad support when a large F is waiting and H has filled the deck.
        slender = (board.narrow_tower and item.height > board.narrow_tower * min(
            item.along_closing, item.along_other))
        expand = prefer_normal_floor(board, heavy)
        if expand and preferred and preferred.layer > 1:
            return _choose(board, item, skip, True, preferred)
        prefer_floor = (slender and (expand or (
            getattr(board, 'buffered_cap', None) and heavy_on_deck(board) >= heavy)))
        if not upper and (prefer_floor or (not expand and _base_candidate(item) and normal_base_pending(board, heavy))):
            # Limit both edge and grid searches without changing the live pallet.
            deck = copy(board)
            deck.max_layers = 1
            spot = _choose(deck, item, skip, False, preferred)
            if spot:
                return spot
            return _choose(board, item, skip, True, preferred)
        if not upper and preferred and preferred.layer == 1 and heavy_on_deck(board) >= heavy:
            # Replay a floor alternative that frees an upper support for another
            # buffered part. Recheck it with the actual grasp and descent exclusions.
            return _choose(board, item, skip, False, preferred)
        spot = _choose(board, item, skip, True, preferred)
        if spot or upper or heavy_on_deck(board) < heavy:
            return spot
    return _choose(board, item, skip, upper, preferred)


def _choose(board, item, skip, upper, preferred, *, fallback=False):
    """Use exact edges and stack centres before searching the full grid."""
    def order(site):
        key, closing, _, _, x, y, base, layer, _ = site
        if (preferred and closing == preferred.closing and layer == preferred.layer
                and abs(x-preferred.x) < 1e-6 and abs(y-preferred.y) < 1e-6
                and abs(base-preferred.base) < 1e-6):
            # Opposite row edges can generate two nearly identical floats.
            return (-1, abs(x-preferred.x) + abs(y-preferred.y) + abs(base-preferred.base))
        return key

    sites = sorted(_sites(board, item, upper), key=order)
    # The transfer search may have picked an interior location after skipping
    # a competing stack. Regenerate and verify it with the live grasp.
    if preferred and (not sites or order(sites[0])[0] != -1):
        spot = _grid_site(board, item, skip, upper, preferred, fallback=fallback)
        if spot:
            return spot
    relaxed = None
    for site in sites:
        _, closing, hx, hy, x, y, base, layer, on = site
        if (layer == 1 or order(site)[0] == 1) and relaxed is not None:
            return relaxed
        if any(sc == closing and abs(x-sx) < .015 and abs(y-sy) < .015 for sx, sy, sc in skip):
            continue
        spot = Placement(x, y, closing, base, layer, 1., (x-hx, y-hy, x+hx, y+hy),
                         on, item.open_angle, item.tcp_above_bottom)
        if (_fits(board, item, spot, fallback=fallback)
                and board.fingers_clear(x, y, hx, hy, closing, base, item.open_angle, item.tcp_above_bottom)):
            # Preserve an explicitly planned buffer target. Otherwise prefer
            # full contact checks before settling for a weaker centred site.
            if (board.centered_60 and layer > 1 and order(site)[0] != -1
                    and not vp.verified_support(board, item, spot)):
                if relaxed is None or (round(spot.base, 6), layer, -spot.support) < (
                        round(relaxed.base, 6), relaxed.layer, -relaxed.support):
                    relaxed = spot
                continue
            return spot

    # All exact single-support centres have already been tested in both
    # directions. An offset grid candidate cannot create a new centre.
    if relaxed is not None or (board.centered_60 and upper):
        return relaxed
    return _grid_site(board, item, skip, upper, fallback=fallback)


def should_wait(board, item, spot):
    if spot.layer == 1:
        return False
    if getattr(board, 'scan_pending', False) and item.label == 'N':
        span = min(item.along_closing, item.along_other)
        if spot.support < MIN_CARRY:
            return True
        # Keep the approach to both rear bases open until the fifth H lands.
        if heavy_on_deck(board) < HEAVY_COUNT and (
                (board.narrow_tower and item.height > board.narrow_tower * span)
                or abs(spot.x - board.x_min - REAR_MIDDLE_X) < board.CELL):
            return True
        if spot.y > board.y_max - .050 and span < BASE_MIN_SPAN:
            return True
    support = next((p for p in board.placed if p.name in spot.on), None)
    return support is not None and _reserve_top(board, item, support)


def route(board, item, find_buffer, heavy):
    """Use temporary space for early caps and bases competing with future heavy parts."""
    spot = choose(board, item, heavy=heavy)
    if spot is None or should_wait(board, item, spot):
        areas = ('F', 'N') if item.label == 'F' else ('N',)
        if item.label == 'N' and spot is None and heavy_on_deck(board) < heavy:
            # An early all-N batch can exceed the N buffer before the first
            # H arrives. Use an idle F slot only when no other site exists.
            areas = ('N', 'F')
        for area in areas:
            tmp = find_buffer(area)
            if tmp:
                return area, tmp
    return ('pallet', spot) if spot else (None, None)


def _options(board, items, heavy, normal, reserve):
    """Choose the next legal repick from known poses. Replan after every actual release."""
    options = []
    seek_base = normal_base_pending(board, heavy)
    for item in items:
        spot = choose(board, item, heavy=heavy, normal=normal)
        if not spot or (reserve and should_wait(board, item, spot)):
            continue
        new_base = seek_base and spot.layer == 1 and _base_candidate(item)
        rank = (item.label not in ('H', '?'), item.label == 'F', not new_base, -item.area, item.height)
        options.append((rank, item, spot))
    if getattr(board, 'scan_pending', None) is not None and fragile_ready(board, heavy, normal):
        # Try both orders on copies. A footprint that fits in isolation
        # can still obstruct the second cap's descent or open jaws.
        caps = [it for it in items if it.label == 'F'
                and min(it.along_closing, it.along_other) >= LARGE_CAP_SPAN]
        if len(caps) == 2:
            blocked = set()
            for _, first, spot in options:
                if first not in caps:
                    continue
                second = caps[1] if first is caps[0] else caps[0]
                if not choose(_after(board, first, spot), second, heavy=heavy, normal=normal):
                    blocked.add(first.name)
            # Keep blocked orders as fallbacks for the bounded search.
            options.sort(key=lambda row: (row[1].name in blocked, row[0]))
            return [(it, spot) for _, it, spot in options]
    return [(it, spot) for _, it, spot in sorted(options, key=lambda row: row[0])]


def _after(board, item, spot):
    # Existing placements are immutable during the simulation. Only add()
    # changes the grids and appends one record to the new list.
    trial = copy(board)
    trial.placed = board.placed.copy()
    for field in ('height', 'layer', 'owner', 'no_stack'):
        setattr(trial, field, getattr(board, field).copy())
    trial.add(item.name, item.label, spot, item.height, item.shape)
    return trial


def next_buffer(board, items, heavy, *, final=False, normal=NORMAL_COUNT):
    """Compare transfer orders on copies. Only execute one move before replanning."""
    items = tuple(items)
    # Locked F parts cannot contribute to the best attainable count this round.
    known_n = normal_on_pallet(board) + sum(i.label == 'N' for i in items)
    reserve = not final and known_n < normal
    if heavy_on_deck(board) + sum(i.label == 'H' for i in items) < heavy or known_n < normal:
        items = tuple(i for i in items if i.label != 'F')
    best = []
    # While waiting for H keep the broadest support first. More floor sites
    # will open up at the fifth H and change the best order for buffered N.
    budget = 24 if final else (8 if heavy_on_deck(board) >= heavy else 1)
    seen = set()

    def search(state, remaining, moves):
        nonlocal budget, best
        if len(moves) > len(best):
            best = moves
        if not remaining or budget <= 0 or len(best) == len(items):
            return
        # Independent transfers in the opposite order reach the same layout.
        key = tuple(sorted((it.name, s.x, s.y, s.base, s.closing) for it, s in moves))
        if key in seen:
            return
        seen.add(key)
        budget -= 1
        options = _options(state, remaining, heavy, normal, reserve)
        for item, spot in options:
            rest = tuple(it for it in remaining if it is not item)
            search(_after(state, item, spot), rest, moves + [(item, spot)])
            if budget <= 0 or len(best) == len(items):
                return
        # A locally best footprint can consume another part's only support.
        # Try a different column (both closing directions excluded at the
        # first site) after testing the normal orders.
        if len(remaining) > 1:
            for item, spot in options:
                skip = [(spot.x, spot.y, axis) for axis in ('x', 'y')]
                alternate = choose(state, item, skip, heavy=heavy, normal=normal)
                if alternate is not None and not (reserve and should_wait(state, item, alternate)):
                    rest = tuple(it for it in remaining if it is not item)
                    search(_after(state, item, alternate), rest, moves + [(item, alternate)])
                    if budget <= 0 or len(best) == len(items):
                        return

    search(board, items, [])
    return best[0] if best else None
