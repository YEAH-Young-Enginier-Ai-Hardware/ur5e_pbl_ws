"""Cross-check grid placements against measured support outlines in millimetres."""
import math

import cv2
import numpy as np


def outline(spot, shape, measured=None):
    x0, y0, x1, y1 = spot.box
    length, width = x1-x0, y1-y0
    if spot.closing == 'x':
        length, width = width, length
    x, y, yaw = spot.x, spot.y, 0. if spot.closing == 'y' else math.pi/2
    if measured is not None:
        x, y = measured[:2]
        if len(measured) > 2:
            yaw = measured[2]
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


def descent_gap(board, item, spot, observed):
    """Separation in metres during the final vertical descent.

    Use measured top centres and orientations where available. Only surfaces
    higher than the landing plane can block a normal upright descent. The
    support check accounts for the intended footprint at that plane.
    """
    closest = math.inf
    incoming = None
    radius = .5*math.hypot(item.along_other, item.along_closing)
    for part in board.placed:
        site = part.placement
        if site.base+part.height <= spot.base+1.e-6 or part.name in spot.on:
            continue
        measured = observed.get(part.name)
        x, y = measured[:2] if measured is not None else (site.x, site.y)
        width, depth = site.box[2]-site.box[0], site.box[3]-site.box[1]
        centre_distance = math.hypot(spot.x-x, spot.y-y)
        if centre_distance > radius+.5*math.hypot(width, depth)+.025:
            continue
        if item.shape == 'cylinder' and part.shape == 'cylinder':
            gap = centre_distance-(item.along_closing+width)/2
        elif item.shape == 'cylinder':
            poly = outline(site, part.shape, measured)
            gap = -cv2.pointPolygonTest(poly, (1000*spot.x, 1000*spot.y), True)/1000-item.along_closing/2
        else:
            if incoming is None:
                incoming = outline(spot, item.shape)
            if part.shape == 'cylinder':
                gap = -cv2.pointPolygonTest(incoming, (1000*x, 1000*y), True)/1000-width/2
            else:
                gap = footprint_gap(incoming, outline(site, part.shape, measured))/1000
        closest = min(closest, gap)
    return max(0., closest)


def supported(board, item, spot, observed):
    """Check centred overlap and 3 mm placement uncertainty on each axis.

    The base grid still enforces label, height, spacing, layer and finger
    rules. Its 5 mm cells can overestimate a circular overhang on a box.
    """
    if spot.layer == 1:
        return True
    supports = [outline(p.placement, p.shape, (observed or {}).get(p.name))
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


# Measured envelopes from pbl_cell/ur5e_ag95.xml in the upright TCP frame.
# Each row is (part, outward lower/upper X, half width, lower Z), metres.
MOUNT = (
    ('d435_housing', .091, .116, .045, .15995),
    ('ag95_camera_plate', .0845, .1185, .050, .185),
    ('ag95_bracket_neck', .021, .090, .0195, .185),
    ('ag95_base_ears', -.0155, .0155, .050, .1753),
)


def mount_blocker(board, observed, spot, yaw, tcp_z, margin=.004):
    """Check the full vertical sweep down to contact, including the final 20 mm."""
    along = np.array([math.cos(yaw), math.sin(yaw)])
    outward = np.array([along[1], -along[0]])
    start = np.array([spot.x, spot.y])
    for p in board.placed:
        site = p.placement
        height = site.base+p.height
        if height < tcp_z+.15995-margin or math.hypot(spot.x-site.x, spot.y-site.y) > .22:
            continue
        other = outline(site, p.shape, observed.get(p.name))
        for name, low, high, half, z in MOUNT:
            if height < tcp_z+z-margin:
                continue
            edge = np.array([start + x*outward + y*along for x,y in (
                (low-margin, half+margin), (low-margin, -half-margin),
                (high+margin, -half-margin), (high+margin, half+margin))])
            area = cv2.intersectConvexConvex(np.float32(1000*edge), other)[0]
            if area > .01:
                return f'{name} above {p.name}'
    return None
