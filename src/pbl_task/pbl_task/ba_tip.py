"""B_A V tips mounted directly on the real AG95. Distances in metres.

The DH register and gripper.gap_for_angle describe the original flat pads.
The new lips are 3 mm further in on each side. Never use the register as
the physical diameter of an attached object.
"""
import math
import xml.etree.ElementTree as ET

import numpy as np

from pbl_perception import side_box

from . import gripper

TCP_Z = .190 + (.0545 - .0294)  # bolt centre to end, new minus stock
SIDE_HALF_WIDTH = .030
LIP_INSET = .003
MAX_OPENING = .095 - 2 * LIP_INSET
CLOSED_ANGLE = .82  # leave clearance between the opposing lips even on a miss
TIP_SWEEP = .011  # peak at 90 degrees of the linkage, 10.76 mm below the new TCP
FLOOR_CLEARANCE = .010
ENGAGEMENT = .033  # from object top, within the 40 mm full-width face
RIDGE_OVERLAP = .010  # H3 on its side: lip ends below the two horizontal ridges
V_HALF = .022
V_DEPTH = V_HALF / math.sqrt(3)  # 120 degree groove, 44 mm between lips
HEX_YAW_OFFSET = math.pi / 6  # from the detected flat normal to the next vertex


def approach_span(obj):
    """Required free space between the lips before descending, in metres."""
    from pbl_perception.catalog import CATALOG

    part = side_box.part_of(obj)
    if part.shape == 'hex':
        # The widest dimension of a corner-first hexagon lies along the jaws.
        return max(obj.length, part.length)
    return obj.grasp_width


def hex_grasp_summary(grasp):
    obj = grasp.obj
    if side_box.transverse_hex(obj.code, getattr(obj, 'shape', '')):
        part = side_box.part_of(obj)
        return (f'{obj.code} 누움 · 축 직각 파지 {1000*part.grip:.1f} mm · '
                f'닫힘 방향 {math.degrees(grasp.yaw):+.1f}° · '
                f'예상 AG95 표시 {1000*contact_gap(obj.code, part):.1f} mm')
    return (f'{grasp.obj.code} · 120° V홈 꼭짓점 파지 · 닫힘 방향 {math.degrees(grasp.yaw):+.1f}° '
            f'· 예상 AG95 표시 {1000*contact_gap(grasp.obj.code):.1f} mm')


def contact_gap(code, part=None):
    """Nominal DH stroke at first contact of the centred catalog cross-section.

    part: the posed catalog item of a box on a side face, else the catalog entry.
    """
    from pbl_perception.catalog import CATALOG

    part = part or CATALOG[code]
    if part.shape == 'hex':
        # Both opposing corners seat in the V roots. The four adjacent faces
        # have the same slope as the walls out to the 22 mm lips for H1..H3.
        return part.length + 2 * (LIP_INSET - V_DEPTH)
    # For transverse distance u from centre the lip recedes (22 - u)/sqrt(3)
    # mm until the flats at u >= 22 mm. Maximise object half-width minus recess.
    if part.shape == 'cylinder':
        radius = part.grip / 2
        u = min(V_HALF, radius / 2)  # tangent to the V wall
        half = math.sqrt(radius**2 - u**2)
    else:
        half = part.grip / 2
        u = min(V_HALF, part.length / 2)
    return 2 * (half + LIP_INSET - (V_HALF - u) / math.sqrt(3))


def min_tcp_z(support_z):
    return support_z + FLOOR_CLEARANCE + TIP_SWEEP


def grasp_z(code, top, support_z, part=None):
    # The extra length is already in ag95_grasp_link. Only linkage travel
    # relative to that frame remains. Protect against the entire closing sweep.
    angle = gripper.angle_for_gap(contact_gap(code, part))
    engagement = ENGAGEMENT
    if code == 'H3' and part is not None and part.shape == 'box':
        # The lips contact the longitudinal ridges halfway down the prism.
        # The usual 33 mm would stop above them (H3 across flats = 69 mm).
        engagement = part.height/2 + RIDGE_OVERLAP
    return max(min_tcp_z(support_z), top - engagement + gripper.tip_for_angle(angle))


def reach(angle, height=.120):
    # Back of the new pad at +13 mm, original flat at -7 mm from its mount.
    # Retain the stock linkage envelope (now higher relative to the TCP).
    return np.maximum(gripper.reach(angle, height), gripper.gap_for_angle(angle)/2 + .020)


def repick_reach(angle, height=.120):
    return np.maximum(reach(angle, height), gripper.repick_reach(angle, height))


def model_matches(description):
    """Identify an old or partially updated MoveIt model before planning."""
    try:
        root = ET.fromstring(description)
        tcp = root.find("./joint[@name='ag95_grasp_link_mount']/origin")
        if [float(x) for x in tcp.attrib['xyz'].split()] != [0., 0., TCP_Z]:
            return False
        limit = root.find(f"./joint[@name='{gripper.JOINT}']/limit")
        if float(limit.attrib['upper']) != CLOSED_ANGLE:
            return False
        for side in ('left', 'right'):
            pad = root.find(f"./link[@name='ag95_{side}_finger_pad']")
            mesh = pad.find('visual/geometry/mesh')
            if not mesh.attrib['filename'].endswith('/B_A_Gripper_Tip.stl'):
                return False
            boxes = pad.findall('collision/geometry/box')
            sizes = [[float(x) for x in box.attrib['size'].split()] for box in boxes]
            if sizes != [[.023, .060, .040], [.020, .0358, .012], [.010, .025, .009]]:
                return False
    except (ET.ParseError, AttributeError, KeyError, TypeError, ValueError):
        return False
    return True
