"""Hexagonal prisms resting on a rectangular face. All distances in mm.

In the horizontal frame +X follows the prism axis and +Z points up. Yaw is
the azimuth of that axis modulo pi, never the upright jaw closing direction.
"""
import math

import cv2
import numpy as np

from .catalog import CATALOG

SHAPE = 'hex_side'
CONFIRMED = 'side-lying hexagon, grasp disabled'
UNCERTAIN = 'possible side-lying hexagon, check oblique views'


def from_stl(code, xyz):
    """Rotate the original STL +90 degrees about Y, rebase on the support plane."""
    part = CATALOG[code]
    x, y, z = xyz.T
    return np.column_stack((z - 500*part.height, y, 500*part.width - x))


def to_stl(code, xyz):
    part = CATALOG[code]
    x, y, z = xyz.T
    return np.column_stack((500*part.width - z, y, x + 500*part.height))


def proposals(xy, height):
    """Seed from the rectangular *flat* on top, not the whole silhouette.

    The flat is one hexagon edge wide, half the corner-to-corner diameter.
    Allow the depth band to include a narrow strip of the adjacent slopes.
    """
    (x, y), (a, b), degrees = cv2.minAreaRect(np.float32(xy))
    for code, part in CATALOG.items():
        if part.shape != 'hex' or abs(height - 1000*part.width) > 10.:
            continue
        length, flat = 1000*part.height, 500*part.length
        for along, across, yaw in ((a, b, degrees), (b, a, degrees+90)):
            if abs(along-length) <= 9. and -8. <= across-flat <= 10.:
                yield code, np.array([x, y]), math.radians(yaw % 180), length, flat


def slope_views(local, views, code):
    """Which views resolve each upper slope, away from the end caps?

    At drop d below the top, |y| grows by d/sqrt(3). Require this growth
    over two height bands and across the prism. A vertical box wall can
    intersect the hexagonal template along a line but cannot slope outwards.
    """
    part = CATALOG[code]
    length, height = part.height*1000, part.width*1000
    x, y, z = local.T
    drop = height-z
    predicted = part.length*250 + drop/math.sqrt(3.)
    interior = (np.abs(x) < .44*length) & (np.abs(np.abs(y)-predicted) <= 3.5)
    upper = (drop > .08*height) & (drop < .23*height)
    lower = (drop > .29*height) & (drop < .46*height)
    support = []
    for sign in (-1, 1):
        observed = []
        face = interior & (y*sign > 0.)
        for view in np.unique(views[face]):
            mask = face & (views == view)
            a, b = mask & upper, mask & lower
            if any(m.sum() < 10 or np.ptp(x[m]) < .4*length for m in (a, b)):
                continue
            growth = sign*(np.median(y[b])-np.median(y[a]))
            ratio = growth/(np.median(drop[b])-np.median(drop[a]))
            if .3 <= ratio <= .9:
                observed.append(int(view))
        support.append(tuple(observed))
    return tuple(support)
