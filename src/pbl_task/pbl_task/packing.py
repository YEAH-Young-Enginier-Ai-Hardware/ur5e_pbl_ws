"""Where to put the next object on the pallet: a height map with the packing rules.

ROS-free (numpy only), so it can be tested offline (tools/packing_eval.py).

The pallet is a flat deck without walls (team: 300 x 200 mm, stl/pallet, 2026-11-30).
Objects stand upright and turn about Z only, with the fingers closing along
world X or Y. Spacing uses the rectangle around each object; support uses the
true top-view shape (a cylinder's top is a circle, a hexagon's a hexagon with
the fingers on two flats), so a box on a cylinder counts the circle only.

Rules (PDF + team):
  H        on the deck (touches the pallet), anything may go on top
  F        nothing on top
  '?'      H or F, unread: on the deck and nothing on top
  N        anywhere
  stacking no layer or height limit by default (team rules, 2026-12-11).
           An object only goes on top of others if at least `support` (80 %)
           of its footprint rests on a flat top (within `flat`), its centre is
           supported, and nothing under it is F or '?'.
  fingers  the gripper, opened to release, must not hit anything beside the
           object (gripper.reach: how far it spreads at each height).

Choice: prefer='low' takes the lowest possible spot first (fill the deck,
then the upper layers), prefer='high' stacks whenever it can (keeps the deck
free for later objects); then the row nearest the robot, then low X.

plan() tries a few loading orders and both preferences on copies of the
pallet and returns the one that places the most objects.

The buffers use the same class with max_layers=1: one grid over both, each
buffer a `region` of it, so the fingers also keep clear of the neighbour's
objects. remove() takes an object out again (unloading a buffer).
"""
import copy
from dataclasses import dataclass, field
import itertools
import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import gripper

NO_STACK = ('F', '?')     # labels nothing may be put on
DECK_ONLY = ('H', '?')    # labels that must touch the pallet


def footprint_mask(shape, closing, half_x, half_y, cell):
    """Cells (rows = Y, cols = X) of the rectangle covered by the object's top-view shape."""
    # - 1e-9: a half size taken back from a stored box (x1 - x0) / 2 is a hair
    # larger (10.000000000000004 cells), and the footprint grew by a whole cell.
    rows, cols = int(np.ceil(2 * half_y / cell - 1e-9)), int(np.ceil(2 * half_x / cell - 1e-9))
    dy = (np.arange(rows) + .5) * cell - rows * cell / 2
    dx = (np.arange(cols) + .5) * cell - cols * cell / 2
    dy, dx = np.meshgrid(dy, dx, indexing='ij')
    if shape == 'cylinder':
        radius = min(half_x, half_y)
        return dx ** 2 + dy ** 2 <= radius ** 2
    if shape == 'hex':
        # The longer footprint axis joins opposite corners, including when
        # restoring an older flat-first placement on a V-tip machine.
        across, along = (np.abs(dy), np.abs(dx)) if half_x > half_y else (np.abs(dx), np.abs(dy))
        flats = 2 * min(half_x, half_y)
        return (across <= flats / 2) & (along * math.sqrt(3) / 2 + across / 2 <= flats / 2)
    return np.ones((rows, cols), bool)


@dataclass
class Placement:
    x: float
    y: float
    closing: str        # fingers close along world 'x' or 'y'
    base: float         # Z of the surface the object stands on
    layer: int          # 1 on the deck, 2 or more on top of others
    support: float      # fraction of the footprint resting on the surface
    box: tuple          # (x0, y0, x1, y1) of the footprint (no gap)
    on: list = field(default_factory=list)  # names of the objects it stands on
    open_angle: float = 0.          # how it is held: gripper opening and
    tcp_above_bottom: float = 0.    # TCP height above its bottom (for keep_grip)


@dataclass
class Placed:
    name: str
    label: str
    placement: Placement
    height: float
    cells: set = field(default_factory=set)   # padded-grid cells under its top-view shape
    shape: str = 'box'


class Pallet:
    centered_60 = False  # Opt-in for one series command, including its simulated placements.
    CELL = .005      # grid (m)
    REPICK_MARGIN = .003  # extra room around the open gripper on a buffer
    GAP = .006       # between neighbouring footprints
    MARGIN = .003    # footprint inside the deck edge
    PAD = 20         # cells around the deck (the gripper may reach past the edge)

    def __init__(self, x_min, x_max, y_min, y_max, top, max_layers=0, support=.8, flat=.004,
                 finger_clearance=.004, keep_grip=False, fill='edges', carry_support=0.,
                 slender_top=False, slender_base=None, narrow_tower=1.5, check_repick=False,
                 fingers=gripper):
        if max_layers < 0:
            raise ValueError('max_layers must be nonnegative (0 means unlimited)')
        self.x_min, self.x_max, self.y_min, self.y_max, self.top = x_min, x_max, y_min, y_max, top
        self.max_layers, self.min_support, self.flat = max_layers, support, flat
        # Pallet plans deep-copy the map. Retain the functions, not a module.
        self.reach, self.repick_reach = fingers.reach, fingers.repick_reach
        self.side_half_width, self.tip_sweep = fingers.SIDE_HALF_WIDTH, fingers.TIP_SWEEP
        self.finger_clearance = finger_clearance
        # Buffers: objects are picked up again, so a later object must stay out
        # of the fingers' way around every earlier one too (seed 13, 2026-12-02:
        # C1 and B6 put next to C2 in the F buffer, C2 could not be grasped again).
        self.keep_grip = keep_grip
        # At a buffer pickup the fingers descend 3 mm lower than at release.
        # Use the pad thickness even near the bottom of the reach lookup table.
        self.check_repick = check_repick
        # Among equally low spots: 'edges' takes the one closest to the deck edge
        # (then the robot's row, then low X); 'rows' fills rows from the robot out, high X first.
        # Edges first left 1.15 of 18 objects instead of 1.92 (offline, 60 trials,
        # 2026-12-03) and passed the 10 cm push test the same; buffers use 'rows'.
        self.fill = fill
        # Optional stability rules (off: they cost about one object per run).
        # push_test.py, 2026-12-03, 60 layouts x 4 directions: a gentle push (10 cm in
        # 1 s) tips nothing; a firm one (10 cm in 0.5 s) tipped something in 12 of 240,
        # always a stack of three whose top object is taller than wide (H3, H1, B4, C1)
        # on an 80-82 % supported middle. slender_top=True (nothing taller than wide in
        # layer 3) or carry_support=0.85 (only objects at least that well supported carry
        # another) makes it 0 of 240, but leaves 2.1 / 2.3 of 18 objects over instead of 1.3.
        self.carry_support = carry_support
        self.slender_top = slender_top
        # Nothing goes on an object taller than slender_base x its narrowest side
        # (None: no limit). In the robot runs (2026-12-03) towers of two narrow objects
        # (C1 on C1, 16 cm on a 5 cm base) fell when the top one was set down.
        self.slender_base = slender_base
        # A narrow object (taller than narrow_tower x its narrowest side: C1, C3, B6) never
        # goes on another narrow one. Both objects that fell when set down in the robot runs
        # (2026-12-03) were C1 on C1. Costs little: 1.28 -> 1.38 objects left (offline). None: off.
        self.narrow_tower = narrow_tower
        self.nx = int(round((x_max - x_min) / self.CELL))
        self.ny = int(round((y_max - y_min) / self.CELL))
        shape = (self.ny + 2 * self.PAD, self.nx + 2 * self.PAD)
        # Beside the deck there is nothing to hit; its height is taken as the deck's (conservative).
        self.height = np.full(shape, top, dtype=float)
        self.layer = np.zeros(shape, int)
        self.no_stack = np.zeros(shape, bool)
        self.owner = np.full(shape, -1)
        self.placed = []

    def clear(self):
        self.height.fill(self.top)
        self.layer.fill(0)
        self.no_stack.fill(False)
        self.owner.fill(-1)
        self.placed.clear()

    # ---- grid ----------------------------------------------------------
    def window(self, x, y, half_x, half_y):
        """Padded-grid slices of a world rectangle (clipped to the grid)."""
        c0 = int(np.floor((x - half_x - self.x_min) / self.CELL + 1e-9)) + self.PAD
        c1 = int(np.ceil((x + half_x - self.x_min) / self.CELL - 1e-9)) + self.PAD
        r0 = int(np.floor((y - half_y - self.y_min) / self.CELL + 1e-9)) + self.PAD
        r1 = int(np.ceil((y + half_y - self.y_min) / self.CELL - 1e-9)) + self.PAD
        rows, cols = self.height.shape
        return slice(max(r0, 0), min(r1, rows)), slice(max(c0, 0), min(c1, cols))

    @property
    def max_height(self):
        return float(self.height.max())

    # ---- search --------------------------------------------------------
    def find(self, along_closing, along_other, height, label, open_angle, tcp_above_bottom, shape='box',
             prefer='low', region=None, upper=False, min_layer=1, skip=(), skip_distance=.01,
             *, accept=None, preferred_closing=None):
        """Best Placement for an object, or None.

        along_closing / along_other: footprint (m) across / along the fingers.
        tcp_above_bottom: TCP height above the object's bottom while it is held.
        shape: 'box', 'cylinder' or 'hex' (top-view shape, for support).
        region: (x_min, x_max, y_min, y_max) the footprint must stay in (default: the whole deck).
        upper: only on top of other objects (keeps the deck free for objects that must touch it).
        min_layer: lowest layer allowed.
        skip: (x, y, closing) of unreachable spots. Exclude the same closing
        direction within skip_distance (metres) on both axes.
        accept can reject a finished placement and continue the search,
        including the other jaw direction.
        preferred_closing searches one jaw direction first and uses the
        other only if there is no feasible placement in that direction.
        """
        best = None
        directions = ('y', 'x')
        if preferred_closing is not None:
            directions = (preferred_closing, {'x': 'y', 'y': 'x'}[preferred_closing])
        elif self.check_repick and shape == 'cylinder' and region is not None:
            # Grasp a large cylinder across a narrow buffer. Closing along
            # the row can occupy the space needed to retrieve a second one.
            if region[3] - region[2] > region[1] - region[0]:
                directions = ('x', 'y')
        for closing in directions:
            half_x, half_y = ((along_other / 2, along_closing / 2) if closing == 'y'
                              else (along_closing / 2, along_other / 2))
            mask = footprint_mask(shape, closing, half_x, half_y, self.CELL)
            for key, x, y, base, layer, support in self.candidates(half_x, half_y, label, mask, prefer, region, upper):
                if best is not None and key >= best[0]:
                    break   # candidates come best first
                if layer < min_layer or any(closing == sc and abs(x - sx) < skip_distance
                                            and abs(y - sy) < skip_distance for sx, sy, sc in skip):
                    continue
                if self.slender_top and layer >= 3 and height > min(along_closing, along_other):
                    continue
                if (self.narrow_tower is not None and layer > 1 and
                        height > self.narrow_tower * min(along_closing, along_other)):
                    names = self.under(x, y, half_x, half_y, base)
                    if any(self.is_narrow(name) for name in names):
                        continue
                if not self.fingers_clear(x, y, half_x, half_y, closing, base, open_angle, tcp_above_bottom):
                    continue
                if self.keep_grip and not self.grips_kept(x, y, half_x, half_y, base + height, mask):
                    continue
                candidate = Placement(x, y, closing, base, layer, support,
                                      (x - half_x, y - half_y, x + half_x, y + half_y),
                                      self.under(x, y, half_x, half_y, base), open_angle, tcp_above_bottom)
                if accept is not None and not accept(candidate):
                    continue
                if preferred_closing is not None:
                    return candidate
                best = (key, candidate)
                break
        return None if best is None else best[1]

    def is_narrow(self, name):
        p = next(p for p in self.placed if p.name == name)
        x0, y0, x1, y1 = p.placement.box
        return p.height > self.narrow_tower * min(x1 - x0, y1 - y0)

    def under(self, x, y, half_x, half_y, base):
        """Names of the objects whose top the footprint rests on."""
        rows, cols = self.window(x, y, half_x, half_y)
        owners, tops = self.owner[rows, cols], self.height[rows, cols]
        return sorted({self.placed[i].name for i in np.unique(owners[(owners >= 0) & (tops >= base - self.flat)])})

    def candidates(self, half_x, half_y, label, mask=None, prefer='low', region=None, upper=False):
        """(key, x, y, base, layer, support) of footprints that satisfy the stacking rules, best first.

        A window is the footprint plus a GAP-wide ring: nothing in the ring may
        stand higher than the surface the object stands on.
        """
        ring = max(1, int(round(self.GAP / self.CELL)))
        fh, fw = int(np.ceil(2 * half_y / self.CELL - 1e-9)), int(np.ceil(2 * half_x / self.CELL - 1e-9))
        if mask is None:
            mask = np.ones((fh, fw), bool)
        h, w = fh + 2 * ring, fw + 2 * ring
        m = int(np.ceil(self.MARGIN / self.CELL))
        # The footprint must be on the deck (minus the margin); the ring may hang over the edge.
        r0, r1 = self.PAD + m - ring, self.PAD + self.ny - m - fh - ring
        c0, c1 = self.PAD + m - ring, self.PAD + self.nx - m - fw - ring
        if region is not None:
            # The N and F buffers can be on opposite sides of the cell. Avoid
            # scoring windows in the unused area between them. Round outwards
            # here and keep the exact footprint/margin check below.
            x0, x1, y0, y1 = region
            origin = self.PAD - ring
            r0 = max(r0, origin + math.floor((y0 - self.y_min) / self.CELL))
            c0 = max(c0, origin + math.floor((x0 - self.x_min) / self.CELL))
            r1 = min(r1, origin + math.ceil((y1 - self.y_min - 2 * half_y) / self.CELL))
            c1 = min(c1, origin + math.ceil((x1 - self.x_min - 2 * half_x) / self.CELL))
        if r1 < r0 or c1 < c0:
            return []
        area = (slice(r0, r1 + h), slice(c0, c1 + w))
        windows = sliding_window_view(self.height[area], (h, w))
        base = windows.max(axis=(2, 3))
        core = windows[:, :, ring:ring + fh, ring:ring + fw]
        support = ((core >= base[:, :, None, None] - self.flat) & mask).sum(axis=(2, 3)) / mask.sum()
        centre_ok = core[:, :, fh // 2, fw // 2] >= base - self.flat
        below = (slice(r0 + ring, r1 + ring + fh), slice(c0 + ring, c1 + ring + fw))
        layer = sliding_window_view(self.layer[below], (fh, fw)).max(axis=(2, 3)) + 1
        blocked = sliding_window_view(self.no_stack[below], (fh, fw)).any(axis=(2, 3))
        on_deck = base <= self.top + 1e-6
        ok = ~blocked
        if self.max_layers:
            ok &= layer <= self.max_layers
        ok &= on_deck | ((support >= self.min_support) & centre_ok)
        if label in DECK_ONLY or label is None:
            ok &= on_deck
        if upper:
            ok &= ~on_deck
        rows, cols = np.nonzero(ok)
        xs = self.x_min + (cols + c0 + ring - self.PAD) * self.CELL + half_x
        ys = self.y_min + (rows + r0 + ring - self.PAD) * self.CELL + half_y
        if region is not None:
            x0, x1, y0, y1 = region
            inside = ((xs - half_x >= x0 + self.MARGIN - 1e-9) & (xs + half_x <= x1 - self.MARGIN + 1e-9) &
                      (ys - half_y >= y0 + self.MARGIN - 1e-9) & (ys + half_y <= y1 - self.MARGIN + 1e-9))
            rows, cols, xs, ys = rows[inside], cols[inside], xs[inside], ys[inside]
        if not len(rows):
            return []
        b = base[rows, cols]
        # Lowest (or highest) first, then (fill 'edges') nearest the deck edge, then the row
        # nearest the robot (|y|), then low X.
        level = np.round(b, 3) if prefer == 'low' else -np.round(b, 3)
        if self.fill == 'edges':
            edge = np.minimum.reduce([xs - half_x - self.x_min, self.x_max - xs - half_x,
                                      ys - half_y - self.y_min, self.y_max - ys - half_y])
            order = np.lexsort((xs, np.round(np.abs(ys), 2), np.round(edge, 2), level))
        else:
            # Buffers: rows from the robot out, the side towards the table (high X) first:
            # the far corner (X -0.34 in the N buffer, a 160 deg swing from the table)
            # was where carries failed to plan (2026-12-03).
            order = np.lexsort((-xs, np.round(np.abs(ys), 2), level))
        return [((float(level[k]), round(abs(float(ys[k])), 2), float(xs[k])), float(xs[k]), float(ys[k]),
                 float(b[k]), int(layer[rows[k], cols[k]]), float(support[rows[k], cols[k]])) for k in order]

    def fingers_clear(self, x, y, half_x, half_y, closing, base, open_angle, tcp_above_bottom, ignore=None):
        """Check the open fingers at release, or at the lower buffer pickup height.

        ignore: index of a placed object whose own cells do not count (checking it in place).
        """
        tcp = base + tcp_above_bottom + (0. if self.check_repick else .003)
        extent = self.repick_reach if self.check_repick else self.reach
        reach = extent(open_angle)   # widest, highest parts
        # Heights are sampled at cell centres. Reserve the near half of
        # a cell when checking the second pickup in a compact buffer.
        margin = self.REPICK_MARGIN + self.CELL/2 if self.check_repick else .003
        side = self.side_half_width + margin
        zone_x, zone_y = (side, reach + margin) if closing == 'y' else (reach + margin, side)
        rows, cols = self.window(x, y, zone_x, zone_y)
        heights = self.height[rows, cols]
        ys = self.y_min + (np.arange(rows.start, rows.stop) - self.PAD + .5) * self.CELL - y
        xs = self.x_min + (np.arange(cols.start, cols.stop) - self.PAD + .5) * self.CELL - x
        dy, dx = np.meshgrid(ys, xs, indexing='ij')
        along, across = (np.abs(dy), np.abs(dx)) if closing == 'y' else (np.abs(dx), np.abs(dy))
        outside = (along > (half_y if closing == 'y' else half_x)) | (across > (half_x if closing == 'y' else half_y))
        above_tcp = heights + self.finger_clearance - tcp
        if self.check_repick:
            # The tip moves down by up to 11 mm relative to the TCP while closing.
            relevant = outside & (heights > self.top) & (above_tcp > -.011)
        else:
            relevant = outside & (above_tcp > -self.tip_sweep)
        if ignore is not None:
            relevant &= self.owner[rows, cols] != ignore
        if not relevant.any():
            return True
        spread = extent(open_angle, np.maximum(above_tcp[relevant], 0.))
        return bool(np.all(along[relevant] > spread + margin))

    def grips_kept(self, x, y, half_x, half_y, top, mask):
        """With a new footprint (top at `top`) in place, every placed object can still be grasped."""
        r0 = int(round((y - half_y - self.y_min) / self.CELL)) + self.PAD
        c0 = int(round((x - half_x - self.x_min) / self.CELL)) + self.PAD
        rows, cols = slice(r0, r0 + mask.shape[0]), slice(c0, c0 + mask.shape[1])
        saved = self.height[rows, cols].copy()
        self.height[rows, cols][mask] = np.maximum(saved[mask], top)
        try:
            far = .2   # beyond any gripper reach plus half an object
            for index, p in enumerate(self.placed):
                q = p.placement
                px, py = (q.box[0] + q.box[2]) / 2, (q.box[1] + q.box[3]) / 2
                if abs(px - x) > far or abs(py - y) > far:
                    continue
                # Use the same height criterion for the new part and existing parts.
                if not self.fingers_clear(px, py, (q.box[2] - q.box[0]) / 2, (q.box[3] - q.box[1]) / 2, q.closing,
                                          q.base, q.open_angle, q.tcp_above_bottom, ignore=index):
                    return False
            return True
        finally:
            self.height[rows, cols] = saved

    # ---- bookkeeping ---------------------------------------------------
    def footprint(self, placement, shape):
        """Grid slices and occupied cells, including placements between cell edges."""
        x0, y0, x1, y1 = placement.box
        half_x, half_y = (x1 - x0) / 2, (y1 - y0) / 2
        mask = footprint_mask(shape, placement.closing, half_x, half_y, self.CELL)
        r0 = int(round((y0 - self.y_min) / self.CELL)) + self.PAD
        c0 = int(round((x0 - self.x_min) / self.CELL)) + self.PAD
        return slice(r0, r0 + mask.shape[0]), slice(c0, c0 + mask.shape[1]), mask

    def add(self, name, label, placement, height, shape='box'):
        x0, y0, x1, y1 = placement.box
        rows, cols, mask = self.footprint(placement, shape)
        index = len(self.placed)
        rr, cc = np.nonzero(mask)
        cells = set(zip((rr + rows.start).tolist(), (cc + cols.start).tolist()))
        self.placed.append(Placed(name, label, placement, height, cells, shape))
        self.height[rows, cols][mask] = placement.base + height
        self.layer[rows, cols][mask] = placement.layer
        narrow = min(x1 - x0, y1 - y0)
        self.no_stack[rows, cols][mask] = (label in NO_STACK or label is None or
                                           (placement.layer > 1 and placement.support < self.carry_support) or
                                           (self.slender_base is not None and height > self.slender_base * narrow))
        self.owner[rows, cols][mask] = index

    def remove(self, name):
        """Take an object off again (nothing may stand on it): rebuild the grid from the others."""
        if any(name in p.placement.on for p in self.placed):
            raise ValueError(f'{name} carries other objects')
        keep = [p for p in self.placed if p.name != name]
        self.height[:] = self.top
        self.layer[:] = 0
        self.no_stack[:] = False
        self.owner[:] = -1
        self.placed = []
        for p in keep:
            self.add(p.name, p.label, p.placement, p.height, p.shape)

    def check(self):
        """Rule violations of everything placed so far (for tests): list of strings."""
        problems = []
        for i, p in enumerate(self.placed):
            if p.label in DECK_ONLY and p.placement.layer != 1:
                problems.append(f'{p.name} ({p.label}) is not on the deck')
            for other in self.placed[i + 1:]:
                overlap = bool(p.cells & other.cells)
                if overlap and other.placement.base >= p.placement.base + p.height - self.flat:
                    if p.label in NO_STACK:
                        problems.append(f'{other.name} is on top of {p.name} ({p.label})')
                elif overlap and abs(other.placement.base - p.placement.base) < self.flat:
                    problems.append(f'{other.name} overlaps {p.name}')
            if self.max_layers and p.placement.layer > self.max_layers:
                problems.append(f'{p.name} is in layer {p.placement.layer}')
        return problems


@dataclass
class Item:
    """An object to load: footprint, height and how it is held."""
    name: str
    label: str
    along_closing: float
    along_other: float
    height: float
    open_angle: float
    tcp_above_bottom: float
    shape: str = 'box'

    @property
    def area(self):
        return self.along_closing * self.along_other


def place_item(pallet, item, prefer='low'):
    spot = pallet.find(item.along_closing, item.along_other, item.height, item.label, item.open_angle,
                       item.tcp_above_bottom, item.shape, 'low' if item.label in DECK_ONLY else prefer)
    if spot is not None:
        pallet.add(item.name, item.label, spot, item.height, item.shape)
    return spot


N_ORDERS = ('largest first',)   # team, 2026-12-03: N goes in largest footprint first
ALL_ORDERS = ('largest first', 'tallest first', 'smallest first')


def plan(pallet, items, n_orders=N_ORDERS):
    """Loading order for items waiting in the buffers: '?' first, then N, then F.

    N follows n_orders (default: largest footprint first, fixed; ALL_ORDERS
    tries all three), F tries largest and tallest first; both try the two
    stacking preferences, on copies of the pallet. Returns (order [(Item,
    prefer)], placed count, description); the pallet itself is not changed.
    """
    unknown = [i for i in items if i.label == '?']
    normal = [i for i in items if i.label == 'N']
    fragile = [i for i in items if i.label == 'F']
    orders = {
        'largest first': lambda group: sorted(group, key=lambda i: -i.area),
        'tallest first': lambda group: sorted(group, key=lambda i: (-i.height, -i.area)),
        'smallest first': lambda group: sorted(group, key=lambda i: i.area),
    }
    best = None
    for (n_order, n_sort), (f_order, f_sort), n_prefer, f_prefer in itertools.product(
            [(name, orders[name]) for name in n_orders], list(orders.items())[:2], ('low', 'high'), ('low', 'high')):
        trial = copy.deepcopy(pallet)
        sequence = ([(i, 'low') for i in orders['largest first'](unknown)]
                    + [(i, n_prefer) for i in n_sort(normal)] + [(i, f_prefer) for i in f_sort(fragile)])
        placed = sum(place_item(trial, item, prefer) is not None for item, prefer in sequence)
        if best is None or placed > best[1]:
            best = (sequence, placed, f'N {n_order} {n_prefer}, F {f_order} {f_prefer}')
        if placed == len(items):
            break
    return best
