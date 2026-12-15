"""Choose one stationary 300 x 200 mm pallet before starting MuJoCo."""
from dataclasses import dataclass
import math
import os

import numpy as np
from pbl_cell.cell_layouts import LAYOUTS, VERTICAL_POSES


CELL = 'vertical_compact'
DOMAIN = '95'
MAX_PARTS = 30
ORIGINAL = LAYOUTS[CELL]['pallet']
PALLET_MODES = ('auto', 'original', 'x290')
# A fixed, simulation-only option from the recorded transfer comparison.
# Keep it out of layouts() to preserve the original auto selection.
X290 = (.140, .440, .300, .500)
# Include a seventh-layer approach at a 410 mm contact height. The
# stationary layout should have room above the preferred 440 mm entry.
PREFERRED_ENTRY_Z = .440
HEIGHTS = (.035, .150, .250, .310, .360, .390, .465)
STATIONS = ((-.115, -.066), (-.039, -.059), (.038, -.062), (.110, -.066),
            (-.100, .055), (0., .067), (.100, .055))
DECK = (-.184, 1.014, -.300, .900)


def check_session():
    selected = os.getenv('PBL_CAPACITY_DOMAIN', DOMAIN)
    if (selected not in (DOMAIN, '96') or os.getenv('ROS_LOCALHOST_ONLY') != '1'
            or os.getenv('ROS_DOMAIN_ID') != selected):
        raise RuntimeError('Use ./ur5e-forward maximize on its local simulation domain')


def check_limit(value):
    value = int(value)
    if not 1 <= value <= MAX_PARTS:
        raise ValueError(f'limit must be between 1 and {MAX_PARTS}')
    return value


def separated(a, b, gap=.05):
    return any(a[i+1]+gap <= b[i]+1e-9 or b[i+1]+gap <= a[i]+1e-9 for i in (0, 2))


def fits(rect):
    cell = LAYOUTS[CELL]
    x0, x1, y0, y1 = rect
    return (DECK[0] <= x0 < x1 <= DECK[1] and DECK[2] <= y0 < y1 <= DECK[3]
            and math.hypot(max(x0, min(x1, 0)), max(y0, min(y1, 0))) >= .15
            and all(separated(rect, r) for r in (cell['staging'], *cell['buffers'].values())))


def upright(x, y, z):
    """Analytic upright branch from the project's vertical_layout.py, for scoring only.

    This never generates controller commands. MoveIt plans every executed path.
    """
    x, y, z = np.broadcast_arrays(x, y, z)
    with np.errstate(invalid='ignore'):
        r = np.hypot(x, y)
        pan = np.arctan2(y, x) - np.arcsin(.134 / r)
        u, v = np.sqrt(r*r-.134**2)-.100, z+.290-.163
        elbow = np.arccos((u*u+v*v-.425**2-.392**2)/(2*.425*.392))
        lift = np.arctan2(-v, u) - np.arctan2(.392*np.sin(elbow), .425+.392*np.cos(elbow))
        return np.stack((pan, lift, elbow, -np.pi/2-lift-elbow, np.full_like(r, -np.pi/2), pan), axis=-1)


def approach_z(x, y, contact, minimum=0., normal=.100):
    """Choose the descent height, keeping 55 mm of vertical entry at a minimum.

    The normal 100 mm approach can be beyond the arm's reach even when the
    support is reachable. The separate swept-corridor minimum always wins.
    Keep the elbow at least 20 degrees away from the straight singularity.
    """
    high = max(contact+normal, minimum)
    # Keep the lower entry for the usual tall stacks. Only travel higher
    # when required by the vertical descent or an obstacle on this route.
    if high > PREFERRED_ENTRY_Z:
        high = max(contact+.055, minimum, PREFERRED_ENTRY_Z)
    for z in (high, max(contact+.055, minimum)):
        elbow = upright(x, y, z)[2]
        if np.isfinite(elbow) and elbow >= math.radians(20.):
            return float(z)
    return None


@dataclass(frozen=True)
class Layout:
    rect: tuple
    reachable: int
    probes: int
    minimum_elbow: float
    worst_j4: float
    mean_travel: float
    cost: float


def evaluate(dx, dy=0.):
    rect = tuple(round(c+(dx if i < 2 else dy), 6) for i, c in enumerate(ORIGINAL))
    if not fits(rect):
        return None
    x, y, z = np.meshgrid(np.array([.385, .461, .538, .610])+dx,
                          np.array([.335, .400, .465])+dy, HEIGHTS)
    q = np.degrees(upright(x, y, z))
    home = np.degrees(VERTICAL_POSES['vertical'])
    ok = (np.abs(q-home) <= [150, 115, 140, 125, 105, 150]).all(axis=-1) & (q[..., 2] > 0)
    if not ok.any():
        return None
    motion = np.abs(q[ok] - [-14., -51., 99., -228., -76., 0.])
    elbow, j4, travel = q[ok, 2].min(), motion[:, 3].max(), motion.sum(axis=1).mean()
    # Reward reachable poses first. Penalise a nearly straight elbow and
    # using most of the available 180 degrees in a single wrist motion.
    cost = travel + 1.2*max(0., 25.-elbow) + .6*max(0., j4-165.)
    return Layout(rect, int(ok.sum()), int(ok.size), float(elbow), float(j4), float(travel), float(cost))


def layouts():
    return [option for mm in range(-200, 101, 10) if (option := evaluate(mm/1000))]


def choose_layout(mode):
    if mode == 'x290':
        option = evaluate(X290[0]-ORIGINAL[0])
        if (not option or option.rect != X290 or option.reachable != option.probes
                or option.minimum_elbow < 20. or option.worst_j4 > 180.):
            raise ValueError('X290 is not valid in this cell')
        return option
    if mode == 'original':
        return evaluate(0.)
    if mode != 'auto':
        raise ValueError('Unknown pallet placement')
    return min(layouts(), key=lambda row: (-row.reachable, row.cost))


def centres(rect):
    cx, cy = (rect[0]+rect[1])/2, (rect[2]+rect[3])/2
    return tuple((cx+x, cy+y) for x, y in STATIONS)
