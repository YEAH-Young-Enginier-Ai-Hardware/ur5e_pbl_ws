"""Nominal upright placements, adapted from sim/vertical-forward-stacking.

Source: sim/ur5e_forward_ws/src/pbl_forward_sim/pbl_forward_sim/{capacity_layout,placement,support}.py
Only geometry is shared. Real placements are estimates from recorded release
poses, without MuJoCo ground truth. Recheck support at +/-3 mm offsets.
"""
import math

import cv2
import numpy as np


def outline(spot, shape):
    x0, y0, x1, y1 = spot.box
    length, width = x1-x0, y1-y0
    if spot.closing == 'x':
        length, width = width, length
    x, y, yaw = spot.x, spot.y, 0. if spot.closing == 'y' else math.pi/2
    if shape == 'hex' and width > length:
        # V-tip grasp: the longer, corner-to-corner axis is the closing axis.
        length, width = width, length
        yaw += math.pi/2
    if shape == 'box':
        a, b = length/2, width/2
        face = np.array([(a, b), (-a, b), (-a, -b), (a, -b)])
    else:
        n = 6 if shape == 'hex' else 128
        radius = width/math.sqrt(3.) if shape == 'hex' else width/2
        angles = np.arange(n)*(2*math.pi/n)
        face = radius*np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.ascontiguousarray(1000*(face @ [[c, s], [-s, c]] + [x, y]), dtype=np.float32)


def footprint_gap(a, b):
    """Minimum planar separation of two convex outlines in mm. Contact is zero."""
    if cv2.intersectConvexConvex(a, b)[0] > 0.:
        return 0.
    return max(0., min(-cv2.pointPolygonTest(poly, (float(x), float(y)), True)
                       for poly, vertices in ((a, b), (b, a)) for x, y in vertices))


def descent_gap(board, item, spot):
    """Separation in metres during the final vertical descent.

    Only surfaces higher than the landing plane can block an upright descent. The
    support check accounts for the intended footprint at that plane.
    """
    closest = math.inf
    incoming = None
    radius = .5*math.hypot(item.along_other, item.along_closing)
    for part in board.placed:
        site = part.placement
        if site.base+part.height <= spot.base+1.e-6 or part.name in spot.on:
            continue
        x, y = site.x, site.y
        width, depth = site.box[2]-site.box[0], site.box[3]-site.box[1]
        centre_distance = math.hypot(spot.x-x, spot.y-y)
        if centre_distance > radius+.5*math.hypot(width, depth)+.025:
            continue
        if item.shape == 'cylinder' and part.shape == 'cylinder':
            gap = centre_distance-(item.along_closing+width)/2
        elif item.shape == 'cylinder':
            poly = outline(site, part.shape)
            gap = -cv2.pointPolygonTest(poly, (1000*spot.x, 1000*spot.y), True)/1000-item.along_closing/2
        else:
            if incoming is None:
                incoming = outline(spot, item.shape)
            if part.shape == 'cylinder':
                gap = -cv2.pointPolygonTest(incoming, (1000*x, 1000*y), True)/1000-width/2
            else:
                gap = footprint_gap(incoming, outline(site, part.shape))/1000
        closest = min(closest, gap)
    return max(0., closest)


def supported(board, item, spot):
    """Check centred overlap and 3 mm placement uncertainty on each axis.

    The base grid still enforces label, height, spacing, layer and finger
    rules. Its 5 mm cells can overestimate a circular overhang on a box.
    """
    if spot.layer == 1:
        return True
    supports = [outline(p.placement, p.shape)
                for p in board.placed if p.name in spot.on]
    if not supports:
        return False
    footprint = outline(spot, item.shape)
    full = cv2.contourArea(footprint)
    for dx, dy in ((0., 0.), (3., 0.), (-3., 0.), (0., 3.), (0., -3.)):
        test = footprint + np.array([dx, dy], np.float32)
        centre = (1000*spot.x + dx, 1000*spot.y + dy)
        if not any(cv2.pointPolygonTest(p, centre, False) >= 0 for p in supports):
            return False
        area = sum(cv2.intersectConvexConvex(test, p)[0] for p in supports)
        if area < full * (.82 if dx == dy == 0. else .80):
            return False
    return True


STATIONS = ((-.115, -.066), (-.039, -.059), (.038, -.062), (.110, -.066),
            (-.100, .055), (0., .067), (.100, .055))

# Group footprints with similar top surfaces. Other supports may still be
# used when the preferred columns are occupied, unreachable or too high.
USUAL = {
    'C1': (0, 3), 'H1': (0, 3), 'C2': (1,), 'C3': (1,), 'H2': (1,),
    'B4': (2,), 'B6': (2,), 'B1': (5,), 'B2': (5,),
    'C4': (4, 6), 'H3': (4, 6), 'B3': (4, 6), 'B5': (4, 6),
}


def find(board, it, **kw):
    return board.find(it.along_closing, it.along_other, it.height, it.label, it.open_angle,
                      it.tcp_above_bottom, it.shape, **kw)


def near(board, item, x, y, **kw):
    dx = item.along_other/2 + board.MARGIN + board.CELL/2
    dy = item.along_closing/2 + board.MARGIN + board.CELL/2
    return find(board, item, region=(x-dx, x+dx, y-dy, y+dy), **kw)


def choose(board, item, skip=(), *, deck_first=False):
    """Prefer supported upper positions, similar footprints, and then far stations.

    deck_first (real feed): fill the first layer before stacking on it.
    """
    code = item.name.split('#')[0]
    cx, cy = (board.x_min + board.x_max)/2, (board.y_min + board.y_max)/2
    options = []

    def consider(spot, preferred):
        if spot is None or not supported(board, item, spot) or descent_gap(board, item, spot) < board.GAP-1e-9:
            return
        upper = spot.layer != 1 if deck_first else spot.layer == 1
        cost = (upper, not preferred, -spot.support, -math.hypot(spot.x, spot.y))
        options.append((cost, spot))

    for prefer in (('low', 'high') if deck_first else ('high',)):
        params = dict(prefer=prefer, skip=skip, skip_distance=.015)
        for i, (dx, dy) in enumerate(STATIONS):
            consider(near(board, item, cx+dx, cy+dy, **params), i in USUAL[code])
        # A grid location between stations may be the only usable support.
        consider(find(board, item, **params), False)
    if not options:
        consider(find(board, item, prefer='low', skip=skip, skip_distance=.015), False)
    return min(options, key=lambda row: row[0])[1] if options else None
