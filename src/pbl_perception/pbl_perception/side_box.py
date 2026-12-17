"""Box poses on a side face. Local +X is the former vertical axis.

The upright STL has width along X, length along Y and its base at Z=0.
Dimensions below are in metres. Vertex arrays and shifts are in mm.
"""
import numpy as np

from .catalog import CATALOG, HEIGHT_TOLERANCE, SIDE_TOLERANCE

WIDTH = 'box_side_width'
LENGTH = 'box_side_length'
SHAPES = (WIDTH, LENGTH)
CONFIRMED = 'side-lying box, grasp disabled'
UNCERTAIN = 'possible side-lying box, check oblique views'
AMBIGUOUS = 'ambiguous box orientation, grasp disabled'

# B4 is 66 x 66 x 70 mm. All faces share the same grasp family. B6 also
# has a square base but its 110 mm axis is not interchangeable.
ANY_FACE = frozenset({'B4'})


def envelope(code):
    """Conservative transport and placement volume across all allowed faces."""
    part = CATALOG[code]
    if code in ANY_FACE:
        span = max(part.length, part.width, part.height)
        return part._replace(length=span, width=span, height=span)
    return part


def size_matches(code, length, width, height):
    """Require one physical face to explain all three measured extents."""
    part = CATALOG[code]
    if code not in ANY_FACE:
        return abs(length-part.length) <= SIDE_TOLERANCE and abs(width-part.width) <= SIDE_TOLERANCE

    def matches(l, w, h):
        return (abs(length-l) <= SIDE_TOLERANCE and abs(width-w) <= SIDE_TOLERANCE
                and abs(height-h) <= HEIGHT_TOLERANCE)

    return (matches(part.length, part.width, part.height)
            or matches(part.height, part.length, part.width))


def fitted_pose(obj):
    """Use the measured face for mesh distances even when it does not veto a grasp."""
    if obj.shape in SHAPES:
        return obj.shape
    if obj.code in ANY_FACE and getattr(obj, 'cad', None):
        return getattr(obj.cad[0], 'pose', '')
    return ''


def poses(code):
    part = CATALOG[code]
    if part.shape != 'box':
        return ()
    # Equal faces are the same hypothesis up to yaw (B4 and B6).
    return (WIDTH,) if part.width == part.length else SHAPES


def dimensions(code, pose):
    """Extent along the old vertical axis, transverse extent and new height."""
    part = CATALOG[code]
    if pose == WIDTH:
        return part.height, part.length, part.width
    if pose == LENGTH:
        return part.height, part.width, part.length
    raise ValueError('invalid side face')


def from_stl(code, pose, xyz):
    along, _, height = dimensions(code, pose)
    x, y, z = xyz.T
    across, down = (y, x) if pose == WIDTH else (-x, y)
    return np.column_stack((z-500*along, across, 500*height-down))


def footprint(code, pose):
    x, y, _ = dimensions(code, pose)
    return np.array([[x, y], [-x, y], [-x, -y], [x, -y]])/2.
