"""Object catalog, in metres: the team STL models (stl/objects, 2026-11-30).

They replace the sizes on page 6 of the IC-PBL brief; the codes are the same.

``length`` and ``width`` describe the top view: for boxes the long and short
sides, for cylinders the diameter, for hexagonal prisms the across-corners and
across-flats distances. ``grip`` is the finger opening the object needs.
"""
import math
from typing import NamedTuple

import numpy as np


class Item(NamedTuple):
    shape: str
    length: float
    width: float
    height: float
    grip: float


def _box(l, w, h):
    return Item('box', l / 1000, w / 1000, h / 1000, w / 1000)


def _cylinder(d, h):
    return Item('cylinder', d / 1000, d / 1000, h / 1000, d / 1000)


def _hex(flats, h):
    return Item('hex', 2 * flats / math.sqrt(3) / 1000, flats / 1000, h / 1000, flats / 1000)


CATALOG = {
    'B1': _box(70, 45, 40), 'B2': _box(80, 42, 45), 'B3': _box(72, 58, 55),
    'B4': _box(66, 66, 70), 'B5': _box(76, 56, 45), 'B6': _box(60, 60, 110),
    'C1': _cylinder(50, 80), 'C2': _cylinder(64, 60), 'C3': _cylinder(72, 110),
    'C4': _cylinder(80, 45),
    'H1': _hex(52, 70), 'H2': _hex(62, 50), 'H3': _hex(69, 90),
}
SHAPES = ('box', 'cylinder', 'hex')
# Non-pickable world-aligned collision cells. Length follows world X, width Y.
RESIDUAL_BOX = 'residual_box'
LABELS = ('N', 'H', 'F')


def yaw_symmetry(code):
    """Rotation about +Z that maps the object onto itself (0 means any angle)."""
    item = CATALOG[code]
    if item.shape == 'cylinder':
        return 0.0
    if item.shape == 'hex':
        return math.pi / 3
    return math.pi / 2 if math.isclose(item.length, item.width) else math.pi


# Measurement tolerances used to normalise the catalog match (m).
SIDE_TOLERANCE = .008
HEIGHT_TOLERANCE = .006


PROFILE_ANGLES = np.radians(np.arange(180.))
# The measured top face loses its corners (depth edges, trimmed extreme
# points): a B5's 94 mm diagonal measures 88-91 mm. Templates are therefore
# rounded with this radius (the shape shrunk by it, then grown back by a
# circle). Without it B5 read as B2 (90 mm diagonal) in 7 of 25 cases.
# 10 mm since 2026-12-11: the real D435i rounds the corners more than the
# simulation; with 5 mm a real B6 (60 x 60 x 110) matched C3 (72 x 110). Sim,
# 100 scenes: 100 % at default noise for 5 and 10 mm; noise x3, 1 frame:
# codes 89.5 % (5 mm) -> 90.5 % (10 mm).
CORNER_RADIUS = .010


def width_profile(code, angles=PROFILE_ANGLES, corner=None):
    """Top-view width of an object at yaw 0, measured along each direction.

    Boxes have the long side on X, hexagons a corner on X. The profile repeats
    every 180 deg (box), 60 deg (hexagon) or is constant (cylinder). Corners
    are rounded with `corner` (default CORNER_RADIUS).
    """
    item = CATALOG[code]
    r = CORNER_RADIUS if corner is None else corner
    if item.shape == 'box':
        return (item.length - 2 * r) * np.abs(np.cos(angles)) + (item.width - 2 * r) * np.abs(np.sin(angles)) + 2 * r
    if item.shape == 'cylinder':
        return np.full(len(angles), item.length)
    offset = (np.degrees(angles) + 30) % 60 - 30
    flats = item.width - 2 * r
    return flats * 2 / math.sqrt(3) * np.cos(np.radians(offset)) + 2 * r


def _rotated_profiles(code):
    template = width_profile(code)
    period = {'box': 180, 'hex': 60, 'cylinder': 1}[CATALOG[code].shape]
    return np.stack([np.roll(template, shift) for shift in range(period)])


_PROFILES = {code: _rotated_profiles(code) for code in CATALOG}


def match_profile(widths, height):
    """Closest catalog code for a measured width profile (one value per degree).

    Every template is rotated through its symmetry period, so the object's yaw
    does not matter. The residual uses the same scale as ``match``.
    """
    widths = np.asarray(widths)
    best, best_error = '', math.inf
    for code, shifted in _PROFILES.items():
        item = CATALOG[code]
        side = float(np.sqrt(np.mean((shifted - widths) ** 2, axis=1)).min())
        error = math.sqrt((2 * (side / SIDE_TOLERANCE) ** 2 +
                           ((height - item.height) / HEIGHT_TOLERANCE) ** 2) / 3)
        if error < best_error:
            best, best_error = code, error
    return best, best_error


def match(shape, length, width, height):
    """Closest catalog code of the given shape and its normalised residual."""
    best, best_error = '', math.inf
    for code, item in CATALOG.items():
        if item.shape != shape:
            continue
        error = math.sqrt((((length - item.length) / SIDE_TOLERANCE) ** 2 +
                           ((width - item.width) / SIDE_TOLERANCE) ** 2 +
                           ((height - item.height) / HEIGHT_TOLERANCE) ** 2) / 3)
        if error < best_error:
            best, best_error = code, error
    return best, best_error
