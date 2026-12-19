"""Cell layouts: where the staging area, the pallet and the buffers stand (no MuJoCo needed).

Chosen with the environment variable PBL_CELL_LAYOUT (sim.launch.py cell_layout:=...).
Rectangles are world (X min, X max, Y min, Y max) in metres; the pallet yaw turns the
STL, whose long side is its X axis. Shared by the task, perception launch and simulator.
"""
import math
import os

# As built 2026-12-09: staging from PDF p. 5; pallet in the robot-side corner of the
# left table, turned 90 deg; buffers beside it.
CURRENT = {
    'staging': (.30, .65, -.25, .25),
    'pallet': (-.180, .020, .300, .600), 'pallet_yaw': math.pi / 2,
    'buffers': {'N': (.050, .330, .300, .550), 'F': (.330, .490, .300, .440)},
}

# All the upright scans use the original vertical cable reference.
VERTICAL_POSES = {
    'vertical': [-0.246155, -1.173898, 0.359791, -0.756798, -1.570867, -0.246196],
    'vertical_compact': [-.245430254, -1.356717949, .860299116, -1.074377494, -1.570796327, -.245430254],
    'vertical_refill': [-.250058621, -1.384513702, .894897152, -1.081179776, -1.570796327, -.250058621],
}
FORWARD_PALLETS = {
    # sim/vertical-forward-stacking, capacity_layout.py: auto and x290.
    'vertical_x340': (.190, .490, .300, .500),
    'vertical_x290': (.140, .440, .300, .500),
}
COMPACT_LAYOUTS = ('vertical_compact', 'vertical_refill', *FORWARD_PALLETS)

LAYOUTS = {
    # tools/vertical_layout.py. 350 x 500 mm supply and 300 x 200 mm pallet.
    'vertical_compact': {
        'staging': (.480, .830, -.250, .250),
        'pallet': (.350, .650, .300, .500), 'pallet_yaw': 0.,
        'buffers': {'N': (.250, .550, .550, .670), 'F': (.310, .430, .025, .225)},
    },
    # The alternative with both buffers on the left deck, so a trip to F
    # can follow the same refill sequence as a trip to N or the pallet.
    'vertical_refill': {
        'staging': (.470, .820, -.250, .250),
        'pallet': (.350, .650, .300, .500), 'pallet_yaw': 0.,
        'buffers': {'N': (.250, .550, .550, .670), 'F': (.180, .300, .300, .500)},
    },
    'current': CURRENT,
    # 2026-12-11, pbl_task/tools/layout_reach.py --cell --priority pallet (scan_high):
    # pallet beside the staging area, long side along X; N behind it, F beside the base.
    'reach': dict(CURRENT, pallet=(.165, .465, .325, .525), pallet_yaw=0.,
                  buffers={'N': (-.160, .090, .425, .705), 'F': (.065, .225, -.275, -.135)}),
    # 2026-12-12, for pick_demo scan_pose 'vertical' (gripper straight down over X 0.55,
    # wrist camera looking down at X 0.65): staging moved under the camera, 0.18 m
    # further from the base; pallet left of it, long side along X; N buffer a 0.42 x
    # 0.17 strip behind the pallet, F buffer 0.125 x 0.185 between pallet and base.
    # layout_reach.py --scan vertical --staging 0.48 0.83 -0.25 0.25 --cell
    # --free-buffers --priority pallet --max-shape 0.8: staging -> pallet turns the
    # base at most 66 deg, any move at most 91 deg.
    'vertical': {'staging': (.48, .83, -.25, .25),
                 'pallet': (.415, .715, .300, .500), 'pallet_yaw': 0.,
                 'buffers': {'N': (.190, .610, .550, .720), 'F': (.240, .365, .225, .410)}},
    # 2026-12-12, layout_reach.py --scan vertical with wrist_3 turned 180 deg (superseded).
    'vertical_b': dict(CURRENT, pallet=(.390, .690, .300, .500), pallet_yaw=0.,
                       buffers={'N': (.190, .470, .550, .800), 'F': (.090, .230, .125, .285)}),
}


for name, pallet in FORWARD_PALLETS.items():
    # Only the pallet moves. The wrist camera, supply and cable reference stay put.
    VERTICAL_POSES[name] = list(VERTICAL_POSES['vertical_compact'])
    LAYOUTS[name] = dict(LAYOUTS['vertical_compact'], pallet=pallet)

# Keep the old strip in the occupancy map for previously recorded pickups.
PREVIOUS_N_X340 = (.025, .550, .550, .670)
LAYOUTS['vertical_x340']['buffers'] = {
    'N': (-.140, .140, .305, .655),  # left deck, 50 mm from the pallet on its -X side
    'F': (.285, .430, -.225, .250),
}


def buffer_bounds(name, areas):
    """Grid extents including saved objects. Only active areas accept new placements."""
    regions = list(areas.values())
    if name == 'vertical_x340':
        regions.append(PREVIOUS_N_X340)
    x0, x1, y0, y1 = zip(*regions)
    return min(x0), max(x1), min(y0), max(y1)


def selected(name=None):
    """The layout named, or the one PBL_CELL_LAYOUT names ('current' when unset)."""
    name = name or os.environ.get('PBL_CELL_LAYOUT') or 'current'
    if name not in LAYOUTS:
        raise ValueError(f'cell layout must be one of {tuple(LAYOUTS)}, got {name!r}')
    return name, LAYOUTS[name]
