"""Check the release space before touching a previously classified part."""
import math

from pbl_task import pick_demo as pd

from .capacity_layout import STATIONS
from .placement import USUAL
from .routes import windings
from .support import mount_blocker


def access(board, observed, grasp, candidate):
    """Return available approach directions and how soon each can close.

    85 mm is one ordinary layer plus clearance. Test the actual envelope
    again at release height when executing the live, collision-checked plan.
    """
    site = candidate.spot
    z = site.base + .003 + grasp.tcp_z - pd.TABLE_Z
    allowed = {}
    for yaw in windings(site, 0.):
        if mount_blocker(board, observed, site, yaw, z) is None:
            allowed[yaw] = bool(mount_blocker(board, observed, site, yaw, z-.085))
    return allowed


def threatened(board, observed, stored, choices):
    """Protect an established lower support before raising its neighbours."""
    if sum(p.placement.layer == 1 for p in board.placed) < len(STATIONS):
        return False
    if not choices:
        return False
    option = choices[0]
    if option.spot.layer < 3 or option.station not in USUAL[stored.obj.code]:
        return False
    available = access(board, observed, stored.grasp, option)
    if not available:
        return False
    # A half turn of the camera may not be available within the wrist
    # budget. Preserve the preferred side for the existing regrasp.
    preferred = min(available, key=lambda angle: abs(math.remainder(angle-stored.grasp.yaw, 2*math.pi)))
    return available[preferred]
