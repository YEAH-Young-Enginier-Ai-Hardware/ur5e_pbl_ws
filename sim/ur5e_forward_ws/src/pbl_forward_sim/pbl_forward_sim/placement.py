"""Geometry candidates for the variable supply. All dimensions in metres."""
from dataclasses import dataclass
import math

from pbl_task.packing import Pallet

from .capacity_layout import X290, approach_z, centres
from .support import descent_gap, supported


# Group footprints with similar top surfaces. Other supports may still be
# used when the preferred columns are occupied, unreachable or too high.
USUAL = {
    'C1': (0, 3), 'H1': (0, 3), 'C2': (1,), 'C3': (1,), 'H2': (1,),
    'B4': (2,), 'B6': (2,), 'B1': (5,), 'B2': (5,),
    'C4': (4, 6), 'H3': (4, 6), 'B3': (4, 6), 'B5': (4, 6),
}


@dataclass
class Candidate:
    spot: object
    cost: float
    station: int


class _FinerPallet(Pallet):
    """Retry a marginal upper footprint at 2.5 mm with the same packing rules."""

    CELL = Pallet.CELL / 2
    PAD = Pallet.PAD * 2

    @classmethod
    def from_board(cls, board):
        refined = cls(board.x_min, board.x_max, board.y_min, board.y_max, board.top,
                      max_layers=board.max_layers, support=board.min_support, flat=board.flat,
                      finger_clearance=board.finger_clearance, keep_grip=board.keep_grip,
                      fill=board.fill, carry_support=board.carry_support, slender_top=board.slender_top,
                      slender_base=board.slender_base, narrow_tower=board.narrow_tower,
                      check_repick=board.check_repick)
        for part in board.placed:
            refined.add(part.name, part.label, part.placement, part.height, part.shape)
        return refined


def find(board, it, **kw):
    return board.find(it.along_closing, it.along_other, it.height, it.label, it.open_angle,
                      it.tcp_above_bottom, it.shape, **kw)


def near(board, item, x, y, **kw):
    dx = item.along_other/2 + board.MARGIN + board.CELL/2
    dy = item.along_closing/2 + board.MARGIN + board.CELL/2
    return find(board, item, region=(x-dx, x+dx, y-dy, y+dy), **kw)


def reachable(item, spot):
    z = spot.base+.003+item.tcp_above_bottom
    return approach_z(spot.x, spot.y, z) is not None


def deck_cylinder_gap(board, item, spot, observed):
    """Distance to observed deck cylinders in the same horizontal slice."""
    if spot.layer != 1 or item.shape != 'cylinder':
        return math.inf
    radius = item.along_closing / 2
    gap = math.inf
    for part in board.placed:
        other = part.placement
        if other.layer != 1 or part.shape != 'cylinder':
            continue
        x, y = observed.get(part.name, (other.x, other.y))[:2]
        gap = min(gap, math.hypot(spot.x-x, spot.y-y) - radius - (other.box[2]-other.box[0])/2)
    return gap


def separate_cylinders(board, item, spot, observed, **cfg):
    """Recheck nearby grid cells when a settled part encroaches on the planned gap."""
    gap = deck_cylinder_gap(board, item, spot, observed)
    preferred = board.GAP+.003
    if gap >= preferred:
        return spot
    candidates = []
    for i in (0, -1, 1):
        for j in (0, -1, 1):
            test = spot if i == j == 0 else near(
                board, item, spot.x+i*board.CELL, spot.y+j*board.CELL, **cfg)
            if not test or test.layer != 1 or test.closing != spot.closing:
                continue
            clearance = deck_cylinder_gap(board, item, test, observed)
            if clearance+1.e-9 < board.GAP:
                continue
            distance = math.hypot(test.x-spot.x, test.y-spot.y)
            candidates.append(((max(0., preferred-clearance), distance), test))
    return min(candidates, key=lambda pair: pair[0])[1] if candidates else None


def options(board, rect, item, code, observed=None, *, upper=False, min_layer=1, skip=()):
    """Keep the deck for H when a stable stack is possible. Do not assume later labels."""
    possible, considered = [], set()
    finer = None
    cfg = dict(upper=upper, min_layer=min_layer, skip=skip, skip_distance=.022)

    def clear_descent(spot):
        """Refine the same site or leave it for another part if the neighbours shifted."""
        nonlocal finer
        if not spot or not observed or rect != X290:
            return spot
        if descent_gap(board, item, spot, observed)+1.e-9 >= board.GAP:
            return spot
        alternatives = []
        for level in range(2):
            if level and (alternatives or spot.layer == 1):
                break
            if level and finer is None:
                finer = _FinerPallet.from_board(board)
            grid = finer if level else board
            for i, j in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1),
                         (1, -1), (1, 1), (-3, 0), (3, 0), (0, -3), (0, 3)):
                if not level and max(abs(i), abs(j)) == 3:
                    continue
                trial = near(grid, item, spot.x+i*grid.CELL, spot.y+j*grid.CELL, **cfg)
                if (not trial or trial.on != spot.on or trial.layer != spot.layer
                        or trial.closing != spot.closing or abs(trial.base-spot.base) > .0001
                        or not reachable(item, trial) or not supported(board, item, trial, observed)):
                    continue
                gap = descent_gap(board, item, trial, observed)
                if gap+1.e-9 < board.GAP:
                    continue
                shift = math.hypot(trial.x-spot.x, trial.y-spot.y)
                alternatives.append(((max(0., board.GAP+.003-gap), shift), trial))
        return min(alternatives, key=lambda pair: pair[0])[1] if alternatives else None

    for k, (x, y) in enumerate(centres(rect)):
        spot = near(board, item, x, y, **cfg)
        if spot and observed and rect == X290:
            spot = separate_cylinders(board, item, spot, observed, **cfg)
        if spot is None:
            continue
        if observed and len(spot.on) == 1 and spot.on[0] in observed:
            # Test the measured centre and an intermediate grid point. The
            # nearest one may itself be outside the usable edge of the deck.
            ox, oy = observed[spot.on[0]][:2]
            miss = math.hypot(ox-spot.x, oy-spot.y)
            if .0025 < miss < .020:
                alternatives = [spot]
                for f in (1., .5):
                    adjusted = near(board, item, spot.x+f*(ox-spot.x), spot.y+f*(oy-spot.y), **cfg)
                    if adjusted and adjusted.on == spot.on:
                        alternatives.append(adjusted)
                def alignment(q):
                    xa, ya, xb, yb = q.box
                    edge = min(xa-rect[0], rect[1]-xb, ya-rect[2], rect[3]-yb)
                    return (not supported(board, item, q, observed),
                            math.hypot(q.x-ox, q.y-oy)+2*max(0., .007-edge))
                spot = min(alternatives, key=alignment)
            # A narrow support can fall between two grid centres. Retest
            # just that support, including the fingers and the entire 3 mm
            # uncertainty check below. Never promote a rejected deck spot.
            if miss < .020 and not supported(board, item, spot, observed):
                if finer is None:
                    finer = _FinerPallet.from_board(board)
                adjusted = near(finer, item, ox, oy, **cfg)
                if (adjusted and adjusted.on == spot.on and adjusted.layer == spot.layer
                        and adjusted.closing == spot.closing and abs(adjusted.base-spot.base) < .0001):
                    spot = adjusted
        spot = clear_descent(spot)
        if spot is None:
            continue
        key = (spot.x, spot.y, spot.closing)
        if key in considered or not reachable(item, spot) or not supported(board, item, spot, observed):
            continue
        considered.add(key)
        # One second of equivalent cost per 100 mm of stack height.
        score = 10*(spot.base-board.top) + 5*(1-spot.support)
        if k not in USUAL[code]:
            score += 3.4
        if spot.layer == 1 and item.label != 'H':
            if code not in ('H1', 'B4', 'B1') or any(
                    p.name.split('#')[0] == code for p in board.placed):
                score += 3.6
        elif item.label == 'F' and spot.layer > 1:
            # F closes a column, so favour small or already tall supports.
            score -= min(2., 12*(spot.base-board.top))
        if spot.base + item.height > .305001:
            score += 2. if item.label == 'F' else 4.
        candidate = Candidate(spot, score, k)
        if blocks_open_column(board, rect, candidate, item.height):
            candidate.cost += 3.
        possible.append(candidate)
    # A legal empty strip, a rotated box or a surface bridging two stacks
    # may also work even when no column centre works.
    if not possible or skip:
        for pref in ('low', 'high'):
            spot = find(board, item, prefer=pref, **cfg)
            if spot and observed and rect == X290:
                spot = separate_cylinders(board, item, spot, observed, **cfg)
            spot = clear_descent(spot)
            if spot is None or (spot.x, spot.y, spot.closing) in considered:
                continue
            if (not reachable(item, spot) or not supported(board, item, spot, observed)
                    or (spot.layer > 1 and spot.support < .85)):
                continue
            considered.add((spot.x, spot.y, spot.closing))
            possible.append(Candidate(spot, 6.+10*spot.base+5*(1-spot.support), -1))
    # An equally supported, equally costly station farther from the robot
    # is previewed first. The actual transfer is still checked and scored.
    return sorted(possible, key=lambda c: (c.cost, -math.hypot(c.spot.x, c.spot.y)))


def blocks_open_column(board, rect, candidate, height):
    """Heuristic for deciding what to pick next, never a motion clearance test.

    A 295 mm stack in the compact row blocked the neighbouring low approach
    of the wrist camera. In the same scene a 185 mm stack left 11 mm. Defer
    growing the high stack while a different part can still use the deck.
    """
    spot = candidate.spot
    top = spot.base+height
    for x, y in centres(rect):
        if abs(y-spot.y) > .06 or not .045 < spot.x-x < .150:
            continue
        beside = [p for p in board.placed if math.hypot(p.placement.x-x, p.placement.y-y) < .045]
        if any(p.label in ('F', '?') for p in beside):
            continue
        neighbour_top = max((p.placement.base+p.height for p in beside), default=board.top)
        # The +Y closing direction puts the D435 housing 103.5 mm toward
        # +X. A stack over 170 mm taller can block the next low release.
        if top > neighbour_top+.170:
            return True
    return False


def buffer_options(board, region, item):
    tried, possible = [], []
    for i in range(3):
        spot = board.find(item.along_closing, item.along_other, item.height, 'N', item.open_angle,
                          item.tcp_above_bottom, item.shape, region=region, skip=tried, skip_distance=.035)
        if spot is None:
            break
        possible.append(Candidate(spot, i*.75, -1))
        tried.append((spot.x, spot.y, spot.closing))
    return possible
