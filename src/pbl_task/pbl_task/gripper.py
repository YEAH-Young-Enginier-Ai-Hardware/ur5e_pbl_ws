"""Gripper geometry used for grasp planning.

These numbers come from the MuJoCo AG95 model (ur5e_ag95.xml), measured by
setting the drive joint and reading the finger-pad positions. Replace this
module's table when the team's own gripper is ready.

Frame: ag95_grasp_link. +X is the approach direction (down when grasping from
above) and +Y the closing direction.
"""
import numpy as np

JOINT = 'ag95_left_outer_knuckle_joint'
# Nominal opening (std_msgs/Float64, m). The simulator uses the stock pads.
# The real DH bridge reports register stroke, converted in ba_tip. The
# drive joint alone is not enough: under load the AG95 linkage joints drift
# apart, and the drive angle then over-reports the opening by up to 8 mm.
OPENING_TOPIC = '/gripper/opening'
OPEN_ANGLE, CLOSED_ANGLE = 0.0, 0.93

# drive angle (rad), gap between the pad faces (m), pad tip on the approach axis (m)
_ANGLE = np.array([0.000, 0.093, 0.186, 0.279, 0.372, 0.465, 0.558, 0.651, 0.744, 0.837, 0.930])
_GAP = np.array([.0952, .0877, .0795, .0709, .0617, .0522, .0424, .0323, .0221, .0119, .0017])
_TIP = np.array([-.0056, -.0021, .0010, .0037, .0060, .0079, .0093, .0102, .0107, .0107, .0102])

# How far the gripper reaches from its centre along the closing axis, counting
# only parts lower than a given height above the TCP. Rows follow _ANGLE,
# columns _REACH_HEIGHTS. The AG95 finger linkage swings outward: fully open it
# reaches 81 mm from the centre 40 mm above the TCP, 34 mm beyond the pad face.
_REACH_HEIGHTS = np.array([0., .02, .04, .06, .08, .10, .12])
_REACH = np.array([
    [.0000, .0597, .0597, .0813, .0813, .0813, .0813],
    [.0000, .0559, .0559, .0775, .0775, .0775, .0775],
    [.0518, .0518, .0553, .0734, .0734, .0734, .0734],
    [.0475, .0475, .0677, .0691, .0691, .0691, .0691],
    [.0429, .0429, .0642, .0645, .0645, .0645, .0645],
    [.0382, .0382, .0598, .0598, .0635, .0635, .0635],
    [.0333, .0333, .0549, .0549, .0635, .0635, .0635],
    [.0282, .0282, .0498, .0498, .0635, .0635, .0635],
    [.0231, .0231, .0447, .0450, .0635, .0635, .0635],
    [.0180, .0180, .0396, .0411, .0635, .0635, .0635],
    [.0129, .0129, .0345, .0375, .0635, .0635, .0635],
])
TIP_SWEEP = .002  # neighbour threshold at release with stock open pads
SIDE_HALF_WIDTH = .0254  # the same parts, across the closing axis

MAX_GAP = float(_GAP[0])
PAD_LENGTH = .034     # along the approach axis
PAD_THICKNESS = .012  # along the closing axis
PAD_WIDTH = .021      # across


def reach(angle, height=_REACH_HEIGHTS[-1]):
    """Half-width along the closing axis of the parts at most `height` above the TCP.

    height may be an array (one value per height, as an array).
    """
    per_height = np.array([np.interp(angle, _ANGLE, column) for column in _REACH.T])
    spread = np.interp(height, _REACH_HEIGHTS, per_height)
    return spread if np.ndim(spread) else float(spread)


def angle_for_gap(gap):
    return float(np.interp(gap, _GAP[::-1], _ANGLE[::-1]))


def gap_for_angle(angle):
    return float(np.interp(angle, _ANGLE, _GAP))


def tip_for_angle(angle):
    """Lowest pad point along +X of the TCP frame. Positive is below the TCP."""
    return float(np.interp(angle, _ANGLE, _TIP))


def repick_reach(angle, height=.120):
    """Outer edge of an open AG95 finger when descending into a buffer (m).

    Upper envelope of the pad and convex finger mesh in the MuJoCo model.
    The sloped edge reaches 0.58 mm farther per mm above the pad tip, up to
    the knuckle. A coarse lookup at 20 mm intervals misses this slope.
    """
    above_tip = height + tip_for_angle(angle)
    outside = np.clip(.0072 + .581 * above_tip, .0122, .0339)
    return gap_for_angle(angle) / 2 + outside
