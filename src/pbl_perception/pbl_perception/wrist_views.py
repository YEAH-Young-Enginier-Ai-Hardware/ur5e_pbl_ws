"""Calibrated optical centres and common field of view in world metres."""

import math
from typing import NamedTuple

WIDE = (.655, 0., .585)
SIDE_POSITIONS = {'wrist_left35': (.4877, .375, .5643),
                  'wrist_right35': (.4877, -.375, .5643)}
WIDE_CAPTURES = {'start': WIDE, 'finish': WIDE,
                 'left': SIDE_POSITIONS['wrist_left35'],
                 'right': SIDE_POSITIONS['wrist_right35']}

# Standalone detail observation and archived 425 mm sequences only.
DETAIL = (.610, .024, .425)
CAPTURE_POSITIONS = {'start': DETAIL, 'finish': DETAIL,
                     'left': (.490, .324, .425), 'right': (.490, -.276, .425)}
POSITION_TOLERANCE = .005
DETAIL_MIN = (.500, -.170)
DETAIL_MAX = (.720, .215)
NEAR_MIN = (.525, -.220)
NEAR_MAX = (.785, .220)


class ExtraView(NamedTuple):
    pose: str
    xyz: tuple
    tilt: int
    label: str
    cloud_id: int


# Both front views look toward (655, 0, 40) mm with image right along -Y.
EXTRA = {
    'tilt30': ExtraView('scan_30', (.355, 0., .559615), 30, '정면 30°', 4),
    'tilt45': ExtraView('scan_45', (.301447, 0., .393553), 45, '정면 45°', 5),
    'overhead480': ExtraView('scan_near', (.655, 0., .480), 0, '480 mm', 6),
}
FOLLOWUPS = ((), ('tilt45',), ('overhead480',), ('tilt45', 'overhead480'))
VIEW_RGB = (0x48D8FF, 0xFFB341, 0xB19CFF, 0x45E698, 0xFF80BA, 0xFFDF5D, 0x80A7FF)


def aligned(preset, rotation):
    """Check both the viewing direction and the image horizon."""
    angle = math.radians(preset.tilt)
    limit = math.cos(math.radians(3.))
    return (-rotation[1, 0] >= limit and
            rotation[0, 2]*math.sin(angle)-rotation[2, 2]*math.cos(angle) >= limit)
