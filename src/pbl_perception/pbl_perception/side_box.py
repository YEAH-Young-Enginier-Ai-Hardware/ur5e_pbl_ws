"""Box poses on a side face. Local +X is the former vertical axis.

The upright STL has width along X, length along Y and its base at Z=0.
Dimensions below are in metres. Vertex arrays and shifts are in mm.
"""
import math

import numpy as np

from .catalog import CATALOG, HEIGHT_TOLERANCE, SIDE_TOLERANCE, yaw_symmetry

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


# ---- a box lying on a side face, grasped as it now stands ----------------
# The real task may grasp a box resting on a side face from above, exactly
# like an upright box of its posed size: the top face it now shows and its
# posed height. As for upright boxes, width is the shorter top side and the
# closing direction (yaw) runs along it. Side-box estimates point their yaw
# along the former vertical axis instead (local +X of footprint()).

# A hexagonal prism lying on a flat face (side_hex.SHAPE). Its top view is
# axis length x corner-to-corner, its height the across-flats size.
HEX_SIDE = 'hex_side'
POSES = (*SHAPES, HEX_SIDE)


def transverse_hex(code, pose):
    """H3 spans 90 mm along its axis. Close across its longitudinal ridges."""
    return code == 'H3' and pose == HEX_SIDE


def posed(code, pose):
    """Catalog item of a part lying on a side face, as it stands now."""
    part = CATALOG[code]
    if pose == HEX_SIDE:
        if transverse_hex(code, pose):
            return part._replace(shape='box', length=part.height, width=part.length,
                                 height=part.width, grip=part.length)
        return part._replace(shape='box', length=part.length, width=part.height,
                             height=part.width, grip=part.height)
    along, across, height = dimensions(code, pose)
    return part._replace(length=max(along, across), width=min(along, across),
                         height=height, grip=min(along, across))


def closing_yaw(code, pose, yaw):
    """Side-estimate yaw (former vertical axis) to the closing direction."""
    if pose == HEX_SIDE:
        return yaw + math.pi/2 if transverse_hex(code, pose) else yaw
    along, across, _ = dimensions(code, pose)
    return yaw if along <= across else yaw + math.pi/2


def axis_yaw(code, pose, closing):
    """Inverse of closing_yaw(): back to the frame of footprint() and from_stl()."""
    if pose == HEX_SIDE:
        return closing - math.pi/2 if transverse_hex(code, pose) else closing
    along, across, _ = dimensions(code, pose)
    return closing if along <= across else closing - math.pi/2


# Marker (in DetectedObject.label) of a part the real task re-gripped turned
# 90 deg about the vertical, to show the sides its jaws covered before.
TURNED = 'turned90'
# Re-gripped with the jaws turned 180 deg from the first grip: same sides, the
# gripper rotated, so front90 shows the side that faced down before. The grasp
# planner must keep exactly this closing direction (pick_demo.finger_directions).
TURNED180 = 'turned180'


def _turned(obj, part):
    if getattr(obj, 'label', '') == TURNED and part.shape == 'box':
        return part._replace(length=part.width, width=part.length, grip=part.length)
    return part


def part_of(obj):
    """Catalog item of a detection, posed when it lies on a side face."""
    shape = getattr(obj, 'shape', '')
    return _turned(obj, posed(obj.code, shape) if shape in POSES else CATALOG[obj.code])


def envelope_of(obj):
    """Transport and placement volume, posed when it lies on a side face."""
    shape = getattr(obj, 'shape', '')
    return _turned(obj, posed(obj.code, shape) if shape in POSES else envelope(obj.code))


def symmetry_of(obj):
    """Yaw period of the grasp: a posed top is square only if its two sides match."""
    if getattr(obj, 'label', '') in (TURNED, TURNED180):
        return math.pi   # keep the turned jaws on the newly exposed sides
    shape = getattr(obj, 'shape', '')
    if shape in POSES:
        part = posed(obj.code, shape)
        return math.pi/2 if math.isclose(part.length, part.width) else math.pi
    return yaw_symmetry(obj.code)
