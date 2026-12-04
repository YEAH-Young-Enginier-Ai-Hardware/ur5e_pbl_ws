"""Build the project cell from the local Menagerie UR5e and catalog dimensions."""
import argparse
import math
import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parent
# Team STL models (stl/objects, 2026-11-30), mm: box (length, width, height),
# cylinder (diameter, height), hexagonal prism (across flats, height).
BOX = [(70,45,40),(80,42,45),(72,58,55),(66,66,70),(76,56,45),(60,60,110)]
ROUND = [(50,80),(64,60),(72,110),(80,45)]
HEX = [(52,70),(62,50),(69,90)]
BATCHES = [('B1','B2','C1','H1','C2'), ('B3','B4','C3','H2'), ('B5','B6','C4','H3')]
SPOTS = [(.39,-.12),(.55,.12),(.56,-.10),(.40,.11),(.48,0)]
add = ET.SubElement


def vec(values):
    return ' '.join(f'{v:.9g}' for v in values)


CATALOG_ROWS = [('B1','B2','B3'), ('B4','B5','B6'), ('C1','C2','C3','C4'), ('H1','H2','H3')]
CATALOG = tuple(code for row in CATALOG_ROWS for code in row)


def catalog_spots():
    for row_index, row in enumerate(CATALOG_ROWS):
        for col in range(len(row)):
            yield 1.25 + (col-(len(row)-1)/2)*.25, .32-row_index*.20


# Rows fit inside the original 350 mm X by 500 mm Y work surface.
TABLE_ROWS = [
    (-.192, [('B5',.410),('B2',.580)]),
    (-.087, [('B4',.39),('B3',.55)]),
    (.017, [('B6',.37),('C3',.475),('C4',.585)]),
    (.124, [('H1',.35),('H2',.45)]),
    (.120, [('H3',.57)]),
    (.211, [('B1',.37),('C1',.46),('C2',.565)]),
]
TABLE_SPOTS = {code: (x, y) for y,row in TABLE_ROWS for code,x in row}


# PDF p. 9 rehearsal assignments. The second copy of a type gets its own body.
BASIC_LABELS = {
    'B1': 'FN', 'B2': 'NN', 'B3': 'N', 'B4': 'H', 'B5': 'H',
    'B6': 'N', 'C1': 'FN', 'C2': 'N', 'C3': 'F', 'C4': 'HN',
    'H1': 'FN', 'H2': 'N', 'H3': 'H',
}
STACK_SUPPORTS = {
    'B1_2': 'B4', 'B2_2': 'B3', 'C1_2': 'C4',
    'C4_2': 'B5', 'H1_2': 'B6',
}
D435_CAMERA = 'd435_color'
# Fixed D435i on the front mast of Table_Plus (colour stream).
FRONT_CAMERA = 'front_d435i_color'
FRONT_RESOLUTION = (1280, 720)

# Staging surface from PDF p. 5 (world X 300-650 mm, Y -250-250 mm).
STAGING = (.30, .65, -.25, .25)
# Pool of the 18-object rehearsal set and its label mix (N 10, H 4, F 4).
BASIC_POOL = tuple(code for code, labels in BASIC_LABELS.items() for _ in labels)
BASIC_LABEL_POOL = ''.join(BASIC_LABELS.values())
# Minimum clearance between objects in the random layout (m); tests may lower it.
RANDOM_MIN_GAP = .015
# Buffers beside the robot (world X min, X max, Y min, Y max; surface at Z 0).
# PDF p. 5 has one 250 x 250 buffer at X -125..125, Y -300..-550 mm. The team
# uses two (2026-11-28): N waits in a larger one (it holds every N until the
# end), F (and unreadable '?') in a second 250 x 250 beside it. All of it is in
# reach for straight-down grasps (MoveIt IK, X -0.40..0.40, Y -0.30..-0.55).
BUFFERS = {'N': (-.375, .125, -.55, -.30), 'F': (.125, .375, -.55, -.30)}
# Feed layout: objects waiting for their turn lie on the floor out of every
# camera's view; the simulator brings one onto the table each time one leaves.
# 14 waiting objects at most: X -1.0..0.95, inside the 4 x 4 m floor (at 0.25 m
# spacing the last two were beyond its edge and fell until fed).
FEED_PARK = (-1.0, -1.2, .15)  # first X, Y, spacing along X (m)
# Loading target (team, 2026-11-30, stl/pallet/pallet_full_300x200.stl): a
# printed pallet, 300 x 200 x 40 mm, no walls, no height limit. 6 mm deck
# (1.5 mm grooves mark seven boards) on three 22 mm stringers with fork
# notches. It stands on the side table where the bin was, centred at
# (0, 0.485), long side along X: deck X -0.15..0.15, Y 0.385..0.585 (world X
# min, X max, Y min, Y max), top at Z 0.025. pick_demo's `pallet` /
# `pallet_top` parameters must match.
PALLET = (-.150, .150, .385, .585)
# Cell variant (environment PBL_CELL, set by sim.launch.py's cell:=...).
# 'opt3' (2026-12-04 layout study): pallet and N buffer side by side on the +Y side
# (N buffer between the table and the pallet), F buffer at -Y. Axis-aligned version of the
# study's layout 3. The label camera and the inspection pose stay where they are: the
# study's inspection pose above the table (0.44, -0.04) needed a folded, flipped arm.
CELL = os.environ.get('PBL_CELL', 'current')
# 'cam': the current layout with only the camera change (fixed camera above the table, no scan pose).
# TABLE_CAMERA (environment PBL_TABLE_CAMERA, sim.launch.py's table_camera:=true; always on in
# 'cam'): a fixed D435 above the table replaces the wrist camera's scan pose. Off by default:
# every cell detects with the UR5e's wrist D435 at the scan pose, as on main.
TABLE_CAMERA = CELL == 'cam' or os.environ.get('PBL_TABLE_CAMERA', 'false').lower() == 'true'
# 'opt3n': opt3 plus an AgileX NERO (7 DOF, AG95 gripper) beside the table's +Y half that reads labels
# with its own camera and stores N objects in the N buffer (branch sim-nero).
if CELL not in ('current', 'opt3', 'cam', 'opt3n'):
    raise ValueError(f'PBL_CELL must be current, opt3, cam or opt3n, not {CELL!r}')
if CELL in ('opt3', 'opt3n'):
    BUFFERS = {'N': (.000, .250, .232, .607), 'F': (.145, .395, -.555, -.305)}
    PALLET = (-.360, -.060, .320, .520)
TOP_CAMERA = 'top_d435_color'          # opt3: fixed D435 above the table, looking down
NERO = CELL == 'opt3n'
# NERO base (x, y, z of the mounting face) on a 5 cm pedestal: from it the AG95 points straight
# down only up to about 0.25 m above the base (joint 6 is limited to -42..+54 deg), so the pedestal
# lifts that band over the 11 cm objects. Its 0.25-0.48 m ring covers about 46 % of the table
# (its +Y half) and 93 % of the N buffer, and it stands 0.70 m from the UR5e (tools/build_nero.py).
NERO_BASE = (.50, .49, .05)
NERO_YAW = math.radians(-130)          # joint 1 at 0 faces the middle of its work area
NERO_CAMERA = 'nero_d435_color'
_station_dir = NERO_YAW + math.radians(120)
# Where NERO shows a held object to its camera (object centre), and the camera looking back at it.
NERO_STATION = (NERO_BASE[0] + .50 * math.cos(_station_dir), NERO_BASE[1] + .50 * math.sin(_station_dir),
                NERO_BASE[2] + .30)
NERO_CAMERA_POS = (NERO_BASE[0] + .86 * math.cos(_station_dir), NERO_BASE[1] + .86 * math.sin(_station_dir),
                   NERO_STATION[2])
NERO_HOME = [0., 0., 0., 0., 0., 0., 0.]   # straight up, out of the UR5e's way
PALLET_HEIGHT = .040
PALLET_TOP = -.015 + PALLET_HEIGHT
FLOOR_TOP = -.800
# The real objects are white or black PLA prints.
PLA_COLOURS = {'white': '.90 .90 .88 1', 'black': '.06 .06 .065 1'}


def pla_colour(seed, name):
    """White or black for one object. Uses its own generator so layouts stay unchanged."""
    return random.Random(f'{seed}:{name}:pla').choice(sorted(PLA_COLOURS))


def object_dimensions(code):
    kind, index = code[0], int(code[1:]) - 1
    return tuple(d / 1000 for d in {'B': BOX, 'C': ROUND, 'H': HEX}[kind][index])


STICKER = .035  # label sticker side (m)
LABEL_DIR = ROOT / 'labels'  # crops of the real stickers, tools/extract_labels.py


def sticker_designs(label):
    """Texture names of the real sticker designs for label H or F (none for N)."""
    return sorted(p.stem for p in LABEL_DIR.glob(f'{label}[1-5]_*.png'))


def sticker_faces(code):
    """Faces a flat 35 mm sticker fits on without folding over an edge.

    ('top',), ('bottom',), ('side', normal angle, distance) in the body frame,
    or ('curved', None, radius) for a cylinder wall (the angle is drawn later).
    The H1 hexagon's sides are 30 mm wide, too narrow.
    """
    dims = object_dimensions(code)
    height = dims[-1]
    faces = [('top',), ('bottom',)]
    if height < STICKER:
        return faces
    if code[0] == 'B':
        for angle, distance, width in ((0., dims[0] / 2, dims[1]), (math.pi / 2, dims[1] / 2, dims[0]),
                                       (math.pi, dims[0] / 2, dims[1]), (-math.pi / 2, dims[1] / 2, dims[0])):
            if width >= STICKER:
                faces.append(('side', angle, distance))
    elif code[0] == 'H':
        if dims[0] / math.sqrt(3) >= STICKER:
            faces += [('side', math.pi / 6 + k * math.pi / 3, dims[0] / 2) for k in range(6)]
    else:
        faces.append(('curved', None, dims[0] / 2))
    return faces


def sticker_vertices(face, height, turn, n=12, eps=.0001):
    """Corner strips of a 35 mm square decal on a face; turn: in-plane quarter turns."""
    vertices, uv, faces = [], [], []
    c, s = round(math.cos(turn * math.pi / 2)), round(math.sin(turn * math.pi / 2))
    for k in range(n + 1):
        u = k / n
        for j in (0, 1):
            a0, b0 = (u - .5) * STICKER, (j - .5) * STICKER
            a, b = c * a0 - s * b0, s * a0 + c * b0
            if face[0] == 'top':
                p = (a, b, height / 2 + eps)
            elif face[0] == 'bottom':
                p = (-a, b, -height / 2 - eps)
            elif face[0] == 'curved':
                r = face[2] + eps
                phi = face[1] + a / face[2]
                p = (r * math.cos(phi), r * math.sin(phi), b)
            else:
                _, angle, distance = face
                nx, ny = math.cos(angle), math.sin(angle)
                p = ((distance + eps) * nx - a * ny, (distance + eps) * ny + a * nx, b)
            vertices.extend(p)
            uv.extend((u, 1 - j))
        if k < n:
            t = 2 * k
            faces.extend((t, t + 2, t + 1, t + 1, t + 2, t + 3))
    return vertices, uv, faces


def footprint(code, x, y, yaw):
    """Top-view outline of an upright object as a list of (x, y) in metres."""
    dims = object_dimensions(code)
    if code[0] == 'B':
        a, b = dims[0] / 2, dims[1] / 2
        local = [(a, b), (-a, b), (-a, -b), (a, -b)]
    elif code[0] == 'C':
        r = dims[0] / 2
        local = [(r * math.cos(k * math.pi / 8), r * math.sin(k * math.pi / 8)) for k in range(16)]
    else:
        r = dims[0] / math.sqrt(3)
        local = [(r * math.cos(k * math.pi / 3), r * math.sin(k * math.pi / 3)) for k in range(6)]
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * u - s * v, y + s * u + c * v) for u, v in local]


def _separated(p, q, gap):
    """True if convex outlines p and q are at least `gap` apart along an edge normal."""
    for poly in (p, q):
        for i in range(len(poly)):
            (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % len(poly)]
            nx, ny = y1 - y0, x0 - x1
            norm = math.hypot(nx, ny)
            nx, ny = nx / norm, ny / norm
            a = [nx * u + ny * v for u, v in p]
            b = [nx * u + ny * v for u, v in q]
            if min(b) - max(a) >= gap or min(a) - max(b) >= gap:
                return True
    return False


def random_placements(rng, min_gap=None, margin=.010):
    """One staging batch: 4-6 objects of the 18-object set, single layer, random yaw."""
    min_gap = RANDOM_MIN_GAP if min_gap is None else min_gap
    x_min, x_max, y_min, y_max = STAGING
    for _ in range(500):
        codes = rng.sample(BASIC_POOL, rng.randint(4, 6))
        codes.sort(key=lambda code: -object_dimensions(code)[0])
        placed = []
        for code in codes:
            for _ in range(300):
                yaw = rng.uniform(0, math.pi)
                pose = (rng.uniform(x_min, x_max), rng.uniform(y_min, y_max))
                outline = footprint(code, *pose, yaw)
                inside = all(x_min + margin <= u <= x_max - margin and
                             y_min + margin <= v <= y_max - margin for u, v in outline)
                if inside and all(_separated(outline, other, min_gap) for *_, other in placed):
                    placed.append((code, pose, yaw, outline))
                    break
            else:
                break
        else:
            break
    else:
        raise RuntimeError('Could not place a random staging batch')
    counts = {}
    for code, (x, y), yaw, _ in placed:
        counts[code] = counts.get(code, 0) + 1
        name = code if counts[code] == 1 else f'{code}_{counts[code]}'
        yield name, code, (x, y, 0), rng.choice(BASIC_LABEL_POOL), yaw


def staging_spot(rng, code, others, min_gap=None, margin=.010, tries=600):
    """Random free (x, y, yaw) on the staging table, clear of the outlines in others, or None."""
    min_gap = RANDOM_MIN_GAP if min_gap is None else min_gap
    x_min, x_max, y_min, y_max = STAGING
    for _ in range(tries):
        yaw = rng.uniform(0, math.pi)
        x, y = rng.uniform(x_min, x_max), rng.uniform(y_min, y_max)
        outline = footprint(code, x, y, yaw)
        inside = all(x_min + margin <= u <= x_max - margin and
                     y_min + margin <= v <= y_max - margin for u, v in outline)
        if inside and all(_separated(outline, other, min_gap) for other in others):
            return x, y, yaw
    return None


# Objects the AG95 stand-in can grasp (grasp width + 2 x 2.5 mm <= 95 mm). With
# the STL sizes (widest grasp: C4, 80 mm) that is all of them, so feed_set
# 'ag95' now gives the same 18 objects as 'all'. It stays for a smaller gripper.
AG95_MAX_GRIP = .090


def grasp_width(code):
    dims = object_dimensions(code)
    return dims[1] if code[0] == 'B' else dims[0]


def feed_plan(seed, feed_set='all'):
    """Arrival order of the 18-object rehearsal set for one seed.

    feed_set 'ag95': only the 13 objects the AG95 can grasp, labels dealt
    from the same shuffled H 4 / F 4 / N 10 mix (so the counts vary).

    Returns (initial, queue): initial = [(name, code, label, x, y, yaw)] on the
    table at the start (4-6 objects), queue = [(name, code, label)] in the
    order the simulator brings them in. Labels are the rehearsal mix (H 4,
    F 4, N 10) dealt at random, as on mission day.
    """
    rng = random.Random(f'{seed}:feed')
    labels = list(BASIC_LABEL_POOL)
    rng.shuffle(labels)
    pool = [code for code in BASIC_POOL if feed_set == 'all' or grasp_width(code) <= AG95_MAX_GRIP + 1e-9]
    objects, counts = [], {}
    for code, label in zip(pool, labels):
        counts[code] = counts.get(code, 0) + 1
        objects.append((code if counts[code] == 1 else f'{code}_{counts[code]}', code, label))
    rng.shuffle(objects)
    first = rng.randint(4, 6)
    for _ in range(200):
        initial, outlines = [], []
        for name, code, label in objects[:first]:
            spot = staging_spot(rng, code, outlines)
            if spot is None:
                break
            initial.append((name, code, label) + spot)
            outlines.append(footprint(code, *spot))
        else:
            return initial, objects[first:]
    raise RuntimeError('Could not place the first feed batch')


def object_placements(layout, rng):
    """Yield (name, code, (x, y, base_z), label, yaw) for every object body."""
    if layout == 'random':
        yield from random_placements(rng)
        return
    if isinstance(layout, str) and layout.startswith('feed:'):
        _, seed, feed_set = layout.split(':')
        initial, queue = feed_plan(int(seed), feed_set)
        for name, code, label, x, y, yaw in initial:
            yield name, code, (x, y, 0), label, yaw
        x0, y0, step = FEED_PARK
        for index, (name, code, label) in enumerate(queue):
            yield name, code, (x0 + step * index, y0, FLOOR_TOP), label, 0.
        return
    if layout == 'basic':
        for code, labels in BASIC_LABELS.items():
            for index, label in enumerate(labels, start=1):
                name = code if index == 1 else f'{code}_{index}'
                support = STACK_SUPPORTS.get(name)
                x, y = TABLE_SPOTS[support or code]
                base_z = object_dimensions(support)[-1] if support else 0
                yield name, code, (x, y, base_z), label, 0.
        return
    codes = CATALOG if layout in (None, 'table') else BATCHES[layout]
    if layout is None:
        spots = catalog_spots()
    elif layout == 'table':
        spots = (TABLE_SPOTS[code] for code in codes)
    else:
        spots = SPOTS
    labels = ['H', 'F'] + ['N'] * (len(codes) - 2)
    rng.shuffle(labels)
    for code, (x, y), label in zip(codes, spots, labels):
        yield code, code, (x, y, 0), label, 0.


def compile_spec(tree):
    """MjSpec of a built cell; in the NERO cell with the NERO+AG95 arm attached (names prefixed nero_)."""
    spec = mujoco.MjSpec.from_string(ET.tostring(tree.getroot(), encoding='unicode'))
    spec.meshdir, spec.texturedir = str(ROOT / 'assets'), str(ROOT)
    if NERO:
        child = mujoco.MjSpec.from_file(str(ROOT / 'nero_ag95.xml'))
        child.meshdir = str(ROOT / 'assets')
        frame = spec.worldbody.add_frame(pos=list(NERO_BASE),
                                         quat=[math.cos(NERO_YAW / 2), 0., 0., math.sin(NERO_YAW / 2)])
        # attach() empties the keyframes; keep them and add NERO's joints (they come last).
        keys = {k.name: (list(k.qpos), list(k.ctrl)) for k in spec.keys}
        spec.attach(child, prefix='nero_', frame=frame)
        for key in spec.keys:   # home pose, gripper open
            qpos, ctrl = keys[key.name]
            key.qpos = qpos + NERO_HOME + [0.] * 6
            key.ctrl = ctrl + NERO_HOME + [0.]
    return spec


def build(batch, seed, feed_set='all'):
    tree = ET.parse(ROOT/'ur5e_ag95.xml')
    world = tree.find('worldbody')
    # The real UR5e controller cancels gravity and tracks within 0.1 mm. Without
    # this the simulated arm sags 8-12 mm under its own weight.
    for robot_body in world.iter('body'):
        robot_body.set('gravcomp', '1')
    assets = tree.find('asset')
    keys = tree.findall('keyframe/key')
    rng = random.Random(seed)
    def slab(name, pos, size, color):
        add(world,'geom',name=name,type='box',pos=vec(pos),size=vec(size),rgba=color)
    # Table_Plus_Front_D435i.stl (CAD, mm, Z = 0 at the floor) maps to world
    # (Y+415, -X, Z-800.00016) in metres; tools/table_meshes.py makes these meshes.
    # The UR5e's fixed base origin is the center of the four mounting holes.
    for name, color in (
        ('Table_Plus_Front_D435i_frame', '.52 .55 .58 1'),
        ('Table_Plus_Front_D435i_camera', '.18 .20 .22 1'),
        ('Table_Plus_ur5e_plate', '.29 .33 .36 1'),
    ):
        add(assets, 'mesh', name=name, file=name + '.stl', inertia='shell')
        add(world, 'geom', name=name, type='mesh', mesh=name, rgba=color,
            contype='0', conaffinity='0')
    slab('floor',(0,0,-.840),(2,2,.04),'.22 .25 .27 1')
    # The CAD assembly is non-convex. Use flat approximations for rigid contacts.
    deck_left_y, deck_top_z, deck_thickness = .300, -.015, .030
    slab('table_plus_deck', (.415, 0, deck_top_z - deck_thickness / 2),
         (.599, deck_left_y, deck_thickness / 2), '0 0 0 0')
    slab('table_plus_mount_plate',(0,0,-.0075),(.090,.090,.0075),'0 0 0 0')
    # Front mast with the fixed D435i (world X 1.015-1.170, up to Z 0.555). One
    # conservative box, so MoveIt keeps the arm away from it.
    slab('front_d435i_mast', (1.0925, 0, .240), (.0775, .045, .315), '0 0 0 0')
    # Its lens: front face of the CAD housing, facing -X and tilted 45 deg down
    # (optical axis meets the table at X 0.58 m). The colour imager's sideways
    # offset in the housing is not modelled; calibrate the real camera.
    # MuJoCo cameras look along -Z: x axis = image right (+Y), y axis = image up.
    add(world, 'camera', name=FRONT_CAMERA, pos='1.084 0 .501',
        xyaxes='0 1 0 -.7071067812 0 .7071067812', fovy='42',
        resolution=f'{FRONT_RESOLUTION[0]} {FRONT_RESOLUTION[1]}')
    if NERO:
        # A stand from the floor (beside both tables) up to NERO's mounting face.
        slab('nero_pedestal', (NERO_BASE[0], NERO_BASE[1], (NERO_BASE[2] - .80) / 2),
             (.075, .075, (NERO_BASE[2] + .80) / 2), '.30 .32 .35 1')
        # MoveIt (UR5e) sees NERO's base and lower arm as a box; no contacts in MuJoCo.
        add(world, 'geom', name='nero_keepout', type='box', pos=vec((NERO_BASE[0], NERO_BASE[1], NERO_BASE[2] + .22)),
            size='.09 .09 .22', contype='0', conaffinity='0', rgba='0 0 0 0')
        c = math.cos(_station_dir); s_ = math.sin(_station_dir)
        # Level camera looking back (towards the station) along the station direction.
        add(world, 'camera', name=NERO_CAMERA, pos=vec(NERO_CAMERA_POS),
            xyaxes=vec((-s_, c, 0, 0, 0, 1)), fovy='42', resolution='640 360')
    if TABLE_CAMERA:
        # D435 0.95 m above the table centre, looking down, image width along Y.
        add(world, 'camera', name=TOP_CAMERA, pos='.475 0 .95', xyaxes='0 -1 0 1 0 0', fovy='42', resolution='640 360')
    visual = tree.find('visual')
    if visual is None:
        visual = ET.SubElement(tree.getroot(), 'visual')
    offscreen = visual.find('global')
    if offscreen is None:
        offscreen = ET.SubElement(visual, 'global')
    offscreen.set('offwidth', str(FRONT_RESOLUTION[0]))
    offscreen.set('offheight', str(FRONT_RESOLUTION[1]))
    # The CAD deck is 15 mm lower than the plate. Keep the working surface at Z=0.
    slab('staging',(.475,0,-.0075),(.175,.25,.0075),'.65 .62 .53 1')
    for label, (x0, x1, y0, y1) in BUFFERS.items():
        slab(f'buffer_{label.lower()}', ((x0 + x1) / 2, (y0 + y1) / 2, -.025), ((x1 - x0) / 2, (y1 - y0) / 2, .025),
             '.44 .53 .51 1' if label == 'N' else '.58 .45 .42 1')
    # Viewed from the marked short end, +Y is the left side of Table_Plus.
    # Keep the 740 mm table and use foot spacers to align its top with the CAD deck.
    width, depth, height = .530, .720, .740
    # opt3: shifted towards -X so the pallet (X -0.36..-0.06) stands on it.
    table_x, table_y = (-.05 if CELL in ('opt3', 'opt3n') else .135), deck_left_y + width / 2
    floor_z, top_thickness, leg_size = -.800, .030, .040
    tabletop_z = deck_top_z
    leg_base_z = tabletop_z - height
    spacer_height = leg_base_z - floor_z
    leg_height = height - top_thickness
    slab('side_table_top', (table_x, table_y, tabletop_z - top_thickness / 2),
         (depth / 2, width / 2, top_thickness / 2), '.67 .69 .71 1')
    for i in (-1, 1):
        for j in (-1, 1):
            x = table_x + i * (depth / 2 - .045)
            y = table_y + j * (width / 2 - .045)
            slab(f'side_table_leg_{i}_{j}', (x, y, leg_base_z + leg_height / 2),
                 (leg_size / 2, leg_size / 2, leg_height / 2), '.34 .37 .40 1')
            slab(f'side_table_spacer_{i}_{j}', (x, y, floor_z + spacer_height / 2),
                 (leg_size / 2, leg_size / 2, spacer_height / 2), '.24 .26 .29 1')

    # Pallet: the team STL is drawn as it is (inside a body, so MoveIt does not
    # get it); contacts and MoveIt use one solid box of its outline. Nothing
    # can reach the fork notches under the 6 mm deck, and the 1.5 mm grooves
    # are narrower than any object's edge.
    px0, px1, py0, py1 = PALLET
    slab('pallet_deck', ((px0 + px1) / 2, (py0 + py1) / 2, PALLET_TOP - PALLET_HEIGHT / 2),
         ((px1 - px0) / 2, (py1 - py0) / 2, PALLET_HEIGHT / 2), '0 0 0 0')
    add(assets, 'mesh', name='pallet', file='pallet_300x200.stl', scale='.001 .001 .001', inertia='shell')
    boards = add(world, 'body', name='pallet_boards', pos=vec(((px0 + px1) / 2, (py0 + py1) / 2, PALLET_TOP - PALLET_HEIGHT)))
    add(boards, 'geom', name='pallet_mesh', type='mesh', mesh='pallet', contype='0', conaffinity='0', mass='0',
        rgba='.76 .60 .40 1')
    add(world,'camera',name='overhead',pos='.475 0 .75',quat='1 0 0 0',fovy='58')
    # N/H/F have the same appearance apart from the printed character.
    for s in 'NHF':
        add(assets,'texture',type='2d',name=s,file=s+'.png')
        add(assets,'material',name=s,texture=s)
    # Objects are 3D-printed PLA, either white or black, with a soft satin sheen.
    for colour, rgba in PLA_COLOURS.items():
        add(assets,'material',name='pla_'+colour,rgba=rgba,specular='.3',shininess='.35',reflectance='0')
    catalog = batch is None
    if catalog:
        add(world,'light',pos='1.25 0 1.2',dir='0 0 -1',castshadow='false')
        slab('catalog_table',(1.25,0,-.0275),(.52,.415,.0275),'.30 .35 .37 1')
        add(assets,'texture',type='2d',name='dimension_cards',file='catalog.png')
        add(assets,'material',name='cards',texture='dimension_cards')
        # Explicit UVs align the printed dimensions with their real-scale objects.
        add(assets,'mesh',name='sheet',vertex='-.52 -.415 0 .52 -.415 0 .52 .415 0 -.52 .415 0',
            face='0 1 2 0 2 3',texcoord='0 1 1 1 1 0 0 0',inertia='shell')
        add(world,'geom',type='mesh',mesh='sheet',material='cards',pos='1.25 0 .00015',
            contype='0',conaffinity='0')
    placements = object_placements(f'feed:{seed}:{feed_set}' if batch == 'feed' else batch, rng)
    for name, code, (x, y, base_z), label, yaw in placements:
        kind = code[0]
        dims = object_dimensions(code)
        h = dims[-1]
        z = base_z + h / 2
        quat = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        body = add(world, 'body', name=name, pos=vec((x,y,z)), quat=vec(quat))
        add(body, 'freejoint', name=name+'_free')
        shape = dict(name=name+'_shape', mass='.6' if label=='H' else '.25',
                     material='pla_'+pla_colour(seed, name))
        if kind=='B':
            add(body,'geom',**shape,type='box',size=vec(v/2 for v in dims))
        elif kind=='C':
            add(body,'geom',**shape,type='cylinder',size=vec((dims[0]/2,h/2)))
        else:
            radius=dims[0]/math.sqrt(3)
            verts=[v for z in (-h/2,h/2) for j in range(6) for v in
                   (radius*math.cos(j*math.pi/3),radius*math.sin(j*math.pi/3),z)]
            add(assets,'mesh',name=name,vertex=vec(verts))
            add(body,'geom',**shape,type='mesh',mesh=name)
        for key in keys:
            key.set('qpos',key.get('qpos')+' '+vec((x,y,z)+quat))
        # A thin, one-sided visual mesh; cylinder side decals follow the curvature.
        if batch in ('random', 'feed'):
            # Mission rules (team, 2026-11-28): N carries no sticker; H and F carry
            # one of the five real designs each, on any face it fits flat, the
            # bottom included, turned by a random multiple of 90 degrees.
            if label=='N':
                continue
            pick=random.Random(f'{seed}:{name}:sticker')
            design=pick.choice(sticker_designs(label))
            face=pick.choice(sticker_faces(code))
            if face[0]=='curved':
                face=('curved',pick.uniform(-math.pi,math.pi),face[2])
            vertices,uv,faces=sticker_vertices(face,h,pick.randrange(4))
            if assets.find(f"material[@name='{design}']") is None:
                add(assets,'texture',type='2d',name=design,file=f'labels/{design}.png')
                add(assets,'material',name=design,texture=design)
            sticker=name+'_sticker'
            add(assets,'mesh',name=sticker,vertex=vec(vertices),texcoord=vec(uv),face=vec(faces),inertia='shell')
            add(body,'geom',name=sticker,type='mesh',mesh=sticker,material=design,contype='0',conaffinity='0',mass='0')
            continue
        # The older layouts keep their sticker on a random face (top, bottom or one side).
        face=rng.choice(['top','bottom','side'])
        vertices,uv,faces=[],[],[]
        n=12
        for k in range(n+1):
            u=k/n
            a=(u-.5)*.035
            for j in (0,1):
                b=(j-.5)*.035
                if face=='top': p=(a,b,h/2+.0001)
                elif face=='bottom': p=(-a,b,-h/2-.0001)
                elif kind=='C':
                    r=dims[0]/2
                    p=((r+.0001)*math.cos(a/r),(r+.0001)*math.sin(a/r),b)
                else:
                    p=(-a,(dims[1] if kind=='B' else dims[0])/2+.0001,b)
                vertices.extend(p)
                uv.extend((u,1-j))
            if k<n:
                t=2*k
                faces.extend((t,t+2,t+1,t+1,t+2,t+3))
        sticker=name+'_sticker'
        add(assets,'mesh',name=sticker,vertex=vec(vertices),texcoord=vec(uv),face=vec(faces),inertia='shell')
        add(body,'geom',name=sticker,type='mesh',mesh=sticker,material=label,contype='0',conaffinity='0',mass='0')
    return tree


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    layout=parser.add_mutually_exclusive_group()
    layout.add_argument('--basic',action='store_true')
    layout.add_argument('--table',action='store_true')
    layout.add_argument('--random',action='store_true')
    layout.add_argument('--feed',action='store_true')
    layout.add_argument('--batch',type=int,choices=(1,2,3))
    parser.add_argument('--camera-view', action='store_true')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    batch = ("basic" if args.basic else "table" if args.table else "random" if args.random else "feed" if args.feed
             else (None if args.batch is None else args.batch-1))
    tree=build(batch,args.seed)
    model=compile_spec(tree).compile()
    data=mujoco.MjData(model)
    start_pose = 'scan' if args.camera_view or batch in ('basic', 'random', 'feed') else 'home'
    mujoco.mj_resetDataKeyframe(model, data, model.key(start_pose).id)
    mujoco.mj_forward(model,data)
    if args.check:
        import numpy as np
        start=data.qpos[12:].copy()
        for _ in range(1000):
            mujoco.mj_step(model,data)
        assert np.max(np.abs(data.qpos[12:]-start))<.005
        print('Stable:', *(body.get('name') for body in tree.findall('worldbody/body[freejoint]')))
    else:
        import time
        import mujoco.viewer
        with mujoco.viewer.launch_passive(model,data) as viewer:
            viewer.cam.lookat[:]=(.33,0,-.20)
            viewer.cam.distance=2.35
            viewer.cam.elevation=-38
            if batch is None:
                viewer.cam.lookat[:]=(1.25,0,.02)
                viewer.cam.azimuth=90
                viewer.cam.elevation=-62
                viewer.cam.distance=1.4
            if args.camera_view:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = model.camera(D435_CAMERA).id
            while viewer.is_running():
                tick=time.monotonic()
                mujoco.mj_step(model,data)
                viewer.sync()
                time.sleep(max(0,model.opt.timestep-(time.monotonic()-tick)))
