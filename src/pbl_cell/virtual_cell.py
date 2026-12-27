"""MuJoCo model of the REAL cell, for running the real launch and panel without hardware.

scene.py keeps the original simulation cell (stock fingers, staging boards, nominal
arm). This model instead follows what is mounted now: the robot's own calibration
from the real URDF, B_A tips, both D435i with their measured intrinsics, the green
cloth, layout vertical_x340 and the 22 parts of the full load.
"""
import json
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from ament_index_python.packages import get_package_share_directory

import scene
from cell_layouts import LAYOUTS

ROOT = scene.ROOT
add, vec = scene.add, scene.vec
LAYOUT = LAYOUTS['vertical_x340']
SUPPLY = LAYOUT['staging']
ARM_JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
              'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
ARM_LINKS = ('shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link')
GRIPPER_BASE, TCP = 'ag95_ag95_base_link', 'ag95_grasp_link'

DECK_TOP = -.015
# The cloth covers the whole right deck. Its measured surface is between -8.6 and
# -12.3 mm in the saved scans (cad_17975..npz), above the -15 mm table_z of the task.
CLOTH = (.100, 1.014, -.300, .300)
# PLA on PLA. Above tan(30 deg) a cylinder jams on one wall of the V groove and the grip width
# drifts later. MuJoCo takes the larger value of a pair, so the cloth and deck still hold parts.
PRINTED = '.35 .005 .0005'
CLOTH_TOP = -.012
PARK_Z = scene.FLOOR_TOP

# Streams of config/real/cameras.yaml. Colour intrinsics are those of the real devices
# (saved scans and front_multi_preview.json), depth intrinsics the nominal D435i ones.
# near: minimum range of the depth profile in metres.
CAMERAS = {
    'wrist': dict(color=(1920, 1080, 1365.7046, 1365.3732, 989.2670, 545.0474),
                  depth=(848, 480, 425., 425., 424., 240.), near=.17),
    'front': dict(color=(1280, 720, 911.3840, 911.5756, 649.4223, 374.1218),
                  depth=(1280, 720, 640., 640., 640., 360.), near=.28),
}
# In the colour optical frame (+X right): left imager (depth origin) and right imager.
DEPTH_X, BASELINE = .015, .050

# The parts of the recorded full load in supply order (scenarios/dec19.json), with
# labels adjusted to the current targets H 5, F 5, N 12.
PARTS = (('H3', 'F'), ('C2', 'N'), ('B3', 'N'), ('C3', 'H'), ('B4', 'H'), ('B4', 'H'), ('C2', 'H'), ('B3', 'N'),
         ('C2', 'H'), ('B2', 'F'), ('C4', 'N'), ('C1', 'F'), ('H2', 'N'), ('H2', 'F'), ('B2', 'F'), ('H1', 'N'),
         ('H1', 'N'), ('C1', 'N'), ('B1', 'N'), ('B2', 'N'), ('B4', 'N'), ('C2', 'N'))
NAMES = tuple(f'{code}_{i:02d}' for i, (code, _) in enumerate(PARTS, 1))
STICKER = .040


def code_of(name):
    return name.split('_', 1)[0]


# ---- poses ----------------------------------------------------------------
def pose(rotation=None, xyz=(0, 0, 0)):
    out = np.eye(4)
    if rotation is not None:
        out[:3, :3] = rotation
    out[:3, 3] = xyz
    return out


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
                     [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                     [-sp, cp*sr, cp*cr]])


def quat(rotation):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(rotation, float).reshape(9))
    return q


def rotation_xyzw(q):
    out = np.empty(9)
    mujoco.mju_quat2Mat(out, np.array([q[3], q[0], q[1], q[2]], float))
    return out.reshape(3, 3)


def urdf_poses(urdf):
    """World pose of every URDF link with all joints at zero."""
    root = ET.fromstring(urdf)
    joints = {}
    for joint in root.findall('joint'):
        origin = joint.find('origin')
        text = (lambda key: [float(v) for v in origin.get(key, '0 0 0').split()] if origin is not None else [0.]*3)
        joints[joint.find('child').get('link')] = (joint.find('parent').get('link'),
                                                   pose(rpy(*text('rpy')), text('xyz')))
    poses = {'world': np.eye(4)}

    def resolve(link):
        if link not in poses:
            parent, transform = joints[link]
            poses[link] = resolve(parent) @ transform
        return poses[link]

    for link in joints:
        resolve(link)
    return poses


def compile_tree(tree):
    spec = mujoco.MjSpec.from_string(ET.tostring(tree.getroot(), encoding='unicode'))
    spec.meshdir, spec.texturedir = str(ROOT/'assets'), str(ROOT)
    return spec.compile()


def calibrate_arm(tree, urdf):
    """Move the arm bodies onto the joint axes of the calibrated URDF.

    The Menagerie frames differ from the URDF ones by right angles and by an offset
    along the joint axis only, so the visual meshes stay where they belong.
    """
    model = compile_tree(tree)
    data = mujoco.MjData(model)
    data.qpos[:] = 0
    mujoco.mj_kinematics(model, data)
    target = urdf_poses(urdf)
    bodies = {b.get('name'): b for b in tree.iter('body')}
    parent = pose(data.body('base').xmat.reshape(3, 3), data.body('base').xpos)
    for link, joint in zip(ARM_LINKS, ARM_JOINTS):
        old = pose(data.body(link).xmat.reshape(3, 3), data.body(link).xpos)
        offset = np.linalg.inv(old) @ target[link]
        axis = model.joint(joint).axis
        turn = np.rint(offset[:3, :3])
        if not np.allclose(turn[:, 2], axis) or not np.allclose(turn @ turn.T, np.eye(3)):
            raise ValueError(f'{joint}: URDF and MuJoCo joint axes differ')
        new = target[link] @ np.linalg.inv(pose(turn, axis*(axis @ offset[:3, 3])))
        place(bodies[link], np.linalg.inv(parent) @ new)
        parent = new
    base = target[GRIPPER_BASE]
    place(bodies[GRIPPER_BASE], np.linalg.inv(parent) @ base)
    place(bodies[TCP], np.linalg.inv(base) @ target[TCP])


def place(body, transform):
    body.set('pos', vec(transform[:3, 3]))
    body.set('quat', vec(quat(transform[:3, :3])))


# ---- robot parts that differ from the original simulation ------------------
def b_a_tips(tree, urdf):
    """Replace the stock pads. Two convex prisms per finger keep the 120 degree V groove."""
    assets = tree.find('asset')
    visual = ET.fromstring(urdf).find("link[@name='ag95_left_finger_pad']/visual")
    origin = visual.find('origin')
    package, path = visual.find('geometry/mesh').get('filename').removeprefix('package://').split('/', 1)
    stl = Path(get_package_share_directory(package))/path
    numbers = [[float(v) for v in origin.get(k).split()] for k in ('xyz', 'rpy')]
    add(assets, 'mesh', name='ba_tip', file=str(stl), scale='.001 .001 .001')
    lip, root, back, v_half, side = -.010, .0027, .013, .022, .030
    for name, sign in (('p', 1), ('n', -1)):
        section = [(root, 0.), (lip, sign*v_half), (lip, sign*side), (back, sign*side), (back, 0.)]
        add(assets, 'mesh', name='ba_lip_'+name, vertex=vec(
            [c for z in (.0103, .0503) for x, y in section for c in (x, y, z)]))
    for side_name in ('left', 'right'):
        pad = next(b for b in tree.iter('body') if b.get('name') == f'ag95_{side_name}_finger_pad')
        for geom in pad.findall('geom'):
            pad.remove(geom)
        add(pad, 'geom', name=f'ag95_{side_name}_tip', type='mesh', mesh='ba_tip', pos=vec(numbers[0]),
            quat=vec(quat(rpy(*numbers[1]))), contype='0', conaffinity='0', group='2', mass='0', rgba='.05 .05 .055 1')
        for part in 'pn':
            add(pad, 'geom', name=f'ag95_{side_name}_lip_{part}', type='mesh', mesh='ba_lip_'+part, group='3',
                mass='0', rgba='0 0 0 0', friction=PRINTED, condim='4', priority='1',
                solref='.004 1', solimp='.97 .995 .0005')    # hard plastic, the default sinks in 2.6 mm


def add_cameras(tree, cameras, front_xyz, error=(0.,)*6):
    """Colour and both infrared imagers per device. error: mm and degrees of the real wrist
    mount against the TF of cameras.yaml, in the optical frame."""
    bodies = {b.get('name'): b for b in tree.iter('body')}
    # The lens stands 1.9 mm behind the housing front. Never render the housings themselves.
    for geom in tree.iter('geom'):
        if geom.get('name') in ('d435i_wrist', 'Table_Plus_Front_D435i_camera'):
            geom.set('group', '5')
    mount = bodies['d435_mount']
    mount.remove(mount.find('camera'))
    for key, spec in CAMERAS.items():
        optical = cameras[key]['optical_pose']
        centre = pose(rotation_xyzw(optical['quat_xyzw']), optical['xyz'])
        if key == 'front':
            # The TF keeps the CAD pose. The device really stands about 31 mm to the side.
            centre[:3, 3] = front_xyz
        else:
            centre = centre @ pose(rpy(*np.radians(error[3:] or (0., 0., 0.))), np.array(error[:3] or (0.,)*3)/1000)
        parent = mount if key == 'wrist' else tree.find('worldbody')
        for name, x, stream in (('color', 0., 'color'), ('ir_left', DEPTH_X, 'depth'),
                                ('ir_right', DEPTH_X+BASELINE, 'depth')):
            width, height, fx, fy, cx, cy = spec[stream]
            at = centre @ pose(np.diag([1., -1., -1.]), (x, 0, 0))
            add(parent, 'camera', name=f'{key}_{name}', pos=vec(at[:3, 3]), quat=vec(quat(at[:3, :3])),
                resolution=f'{width} {height}', sensorsize=vec((width*1e-6, height*1e-6)),
                focalpixel=vec((fx, fy)), principalpixel=vec(principal(width, height, cx, cy)))


def principal(width, height, cx, cy):
    """MuJoCo measures the principal point from the image centre. ROS uses pixel centres."""
    return (width/2 - (cx+.5), height/2 - (cy+.5))


# ---- parts -----------------------------------------------------------------
def dimensions(code):
    return scene.object_dimensions(code)


def lying_axes(code):
    """Turns that lay a part on a side face, with the resulting (along, across, height)."""
    dims = dimensions(code)
    if code[0] == 'B':
        l, w, h = dims
        return {'side_width': ((math.pi/2, 1), (h, w, l)), 'side_length': ((math.pi/2, 0), (h, l, w))}
    if code[0] == 'H':
        # Rotating about X puts a flat face down: the vertices lie on +-X.
        flats, h = dims
        return {'hex_side': ((math.pi/2, 0), (h, 2*flats/math.sqrt(3), flats))}
    return {}


def resting(code, stand, yaw):
    """(quaternion, footprint rectangle or None, height) of a part on the supply."""
    turn = pose(rpy(0, 0, yaw))[:3, :3]
    if stand == 'upright':
        return quat(turn), None, dimensions(code)[-1]
    (angle, axis), (along, across, height) = lying_axes(code)[stand]
    tip = rpy(0, angle, 0) if axis else rpy(angle, 0, 0)
    # Local direction of the former vertical axis after tipping: +X or -Y.
    size = (along, across) if axis else (across, along)
    return quat(turn @ tip), size, height


def outline(code, stand, x, y, yaw):
    if stand == 'upright':
        return scene.footprint(code, x, y, yaw)
    _, (a, b), _ = resting(code, stand, yaw)
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c*u - s*v, y + s*u + c*v) for u, v in ((a/2, b/2), (-a/2, b/2), (-a/2, -b/2), (a/2, -b/2))]


def free_spot(rng, code, stand, others, gap=.045, margin=.020, tries=3000):
    """Clear position in the supply area. The gap leaves room for the open B_A fingers."""
    x0, x1, y0, y1 = SUPPLY
    for shrink in (1., .6, .3):
        for _ in range(tries):
            x, y, yaw = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(-math.pi, math.pi)
            shape = outline(code, stand, x, y, yaw)
            if (all(x0+margin <= u <= x1-margin and y0+margin <= v <= y1-margin for u, v in shape)
                    and all(scene._separated(shape, other, gap*shrink) for other in others)):
                return x, y, yaw
    return None


def park_pose(index):
    """Under the right deck, hidden from both cameras."""
    return .25 + .13*(index % 6), -.21 + .14*(index // 6)


def sticker_mesh(size, z, up, n=6):
    """Square decal with rounded corners on an end face, facing up or down."""
    radius, half = .18*size, size/2
    ring = [(sx*(half-radius) + radius*math.cos(a), sy*(half-radius) + radius*math.sin(a))
            for sx, sy, start in ((1, 1, 0), (-1, 1, 1), (-1, -1, 2), (1, -1, 3))
            for a in (math.pi/2*(start + k/n) for k in range(n+1))]
    points = [(0., 0.)] + ring
    flip = 1 if up else -1
    vertices = [c for x, y in points for c in (flip*x, y, z)]
    uv = [c for x, y in points for c in (x/size + .5, .5 - y/size)]
    count = len(ring)
    faces = [i for k in range(count) for i in (0, 1+k, 1+(k+1) % count)]
    return vertices, uv, faces      # mirroring x already turns the winding for the bottom face


def sticker_design(label, rng):
    if label == 'N':
        return rng.choice(sorted(p.stem for p in scene.LABEL_DIR.glob('N*_photo.png')))
    return rng.choice(scene.sticker_designs(label))


def add_parts(tree, seed):
    world, assets = tree.find('worldbody'), tree.find('asset')
    for colour, rgba in scene.PLA_COLOURS.items():
        add(assets, 'material', name='pla_'+colour, rgba=rgba, specular='.2', shininess='.3', reflectance='0')
    stickers = {}
    for index, (name, (code, label)) in enumerate(zip(NAMES, PARTS)):
        rng = random.Random(f'{seed}:{name}:virtual')
        dims = dimensions(code)
        height = dims[-1]
        x, y = park_pose(index)
        body = add(world, 'body', name=name, pos=vec((x, y, PARK_Z + height/2)))
        add(body, 'freejoint', name=name+'_free')
        shape = dict(name=name+'_shape', mass='.25', material='pla_'+scene.pla_colour(seed, name), condim='4',
                     friction=PRINTED)
        if code[0] == 'B':
            add(body, 'geom', **shape, type='box', size=vec(v/2 for v in dims))
        elif code[0] == 'C':
            add(body, 'geom', **shape, type='cylinder', size=vec((dims[0]/2, height/2)))
        else:
            radius = dims[0]/math.sqrt(3)
            add(assets, 'mesh', name=name, vertex=vec(
                v for z in (-height/2, height/2) for j in range(6)
                for v in (radius*math.cos(j*math.pi/3), radius*math.sin(j*math.pi/3), z)))
            add(body, 'geom', **shape, type='mesh', mesh=name)
        for key in tree.findall('keyframe/key'):
            key.set('qpos', key.get('qpos') + ' ' + vec((x, y, PARK_Z + height/2, 1, 0, 0, 0)))
        # Every real part carries one H, F or N sticker on an end face.
        design, top = sticker_design(label, rng), rng.random() < .5
        size = min(STICKER, (dims[1] if code[0] == 'B' else dims[0]) - .006)
        if assets.find(f"material[@name='{design}']") is None:
            add(assets, 'texture', type='2d', name=design, file=f'labels/{design}.png')
            add(assets, 'material', name=design, texture=design, specular='0', shininess='0')
        vertices, uv, faces = sticker_mesh(size, (height/2 + .0002)*(1 if top else -1), top)
        add(assets, 'mesh', name=name+'_sticker', vertex=vec(vertices), texcoord=vec(uv), face=vec(faces),
            inertia='shell')
        add(body, 'geom', name=name+'_sticker', type='mesh', mesh=name+'_sticker', material=design,
            contype='0', conaffinity='0', mass='0', quat=vec(quat(rpy(0, 0, rng.randrange(4)*math.pi/2))))
        stickers[name] = 'top' if top else 'bottom'
    return stickers


# ---- cell ------------------------------------------------------------------
def table_top(assets, name, above=-.020):
    """Only the triangles the cameras can see. The full 90000-face frame doubles the render time."""
    data = (ROOT/'assets'/(name+'.stl')).read_bytes()
    count = int.from_bytes(data[80:84], 'little')
    faces = np.frombuffer(data, np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]), count, 84)['v'].reshape(-1, 3, 3)
    faces = faces[faces[:, :, 2].max(1) > above]
    vertices, index = np.unique(faces.reshape(-1, 3), axis=0, return_inverse=True)
    add(assets, 'mesh', name=name, vertex=vec(vertices.ravel()), face=' '.join(map(str, index.ravel())),
        inertia='shell')


def build(urdf, cameras, front_preview, seed=1, error=(0.,)*6):
    """Return (compiled model, sticker side per part)."""
    tree = ET.parse(ROOT/'ur5e_ag95.xml')
    world, assets = tree.find('worldbody'), tree.find('asset')
    calibrate_arm(tree, urdf)
    b_a_tips(tree, urdf)
    for body in world.iter('body'):
        body.set('gravcomp', '1')

    def box(name, area, z0, z1, rgba='0 0 0 0', solid=True):
        x0, x1, y0, y1 = area
        flags = {} if solid else dict(contype='0', conaffinity='0')
        add(world, 'geom', name=name, type='box', pos=vec(((x0+x1)/2, (y0+y1)/2, (z0+z1)/2)),
            size=vec(((x1-x0)/2, (y1-y0)/2, (z1-z0)/2)), rgba=rgba, **flags)

    for mesh, colour, shift in (('Table_Plus_Front_D435i_frame', '.52 .55 .58 1', 0.),
                                ('Table_Plus_Front_D435i_camera', '.18 .20 .22 1', 0.),
                                ('Table_Plus_ur5e_plate', '.29 .33 .36 1', 0.),
                                ('Table_Plus_frame', '.62 .65 .68 1', .6)):
        if mesh.endswith('_frame'):
            table_top(assets, mesh)
        else:
            add(assets, 'mesh', name=mesh, file=mesh+'.stl', inertia='shell')
        add(world, 'geom', name=mesh, type='mesh', mesh=mesh, pos=vec((0, shift, 0)), rgba=colour,
            contype='0', conaffinity='0')
    box('floor', (-4, 5, -4, 4), PARK_Z-.08, PARK_Z, '.42 .43 .44 1')
    box('table_plus_deck', (-.184, 1.014, -.3, .3), DECK_TOP-.03, DECK_TOP)
    box('left_table_deck', (-.184, 1.014, .3, .9), DECK_TOP-.03, DECK_TOP)
    # The profile slots are shallow. Without the lower faces one would see the floor through them.
    box('slot_floor', (-.184, 1.014, -.3, .9), DECK_TOP-.014, DECK_TOP-.012, '.20 .21 .23 1', solid=False)
    box('mount_plate', (-.09, .09, -.09, .09), DECK_TOP, 0.)
    box('front_d435i_mast', (1.015, 1.17, -.045, .045), -.075, .555)
    box('cloth', CLOTH, DECK_TOP, CLOTH_TOP, '.13 .46 .22 1')
    # Printed frame around the supply area, as on the real cloth.
    x0, x1, y0, y1 = SUPPLY
    for i, area in enumerate(((x0-.01, x1+.01, y0-.01, y0), (x0-.01, x1+.01, y1, y1+.01),
                              (x0-.01, x0, y0, y1), (x1, x1+.01, y0, y1))):
        box(f'supply_frame_{i}', area, CLOTH_TOP, CLOTH_TOP+.002, '.9 .9 .88 1', solid=False)
    pallet = LAYOUT['pallet']
    box('pallet_deck', pallet, DECK_TOP, DECK_TOP + scene.PALLET_HEIGHT)
    add(assets, 'mesh', name='pallet', file='pallet_300x200.stl', scale='.001 .001 .001', inertia='shell')
    boards = add(world, 'body', name='pallet_boards',
                 pos=vec(((pallet[0]+pallet[1])/2, (pallet[2]+pallet[3])/2, DECK_TOP)),
                 quat=vec((math.cos(LAYOUT['pallet_yaw']/2), 0, 0, math.sin(LAYOUT['pallet_yaw']/2))))
    add(boards, 'geom', name='pallet_mesh', type='mesh', mesh='pallet', contype='0', conaffinity='0', mass='0',
        rgba='.88 .87 .84 1')
    for light in world.findall('light'):
        world.remove(light)
    add(world, 'light', name='ceiling_a', pos='.3 -1.2 2.2', dir='.15 .45 -1', directional='true',
        diffuse='.07 .07 .07', specular='.05 .05 .05', castshadow='true')   # faint, as under the real panels
    add(world, 'light', name='ceiling_b', pos='.3 1.2 2.2', dir='-.1 -.4 -1', directional='true',
        diffuse='.30 .30 .30', specular='.05 .05 .05', castshadow='false')
    visual = tree.find('visual')
    if visual is None:
        visual = ET.SubElement(tree.getroot(), 'visual')
    add(visual, 'headlight', ambient='.52 .52 .52', diffuse='.10 .10 .10', specular='0 0 0')
    add(visual, 'global', offwidth='1920', offheight='1080')
    add(visual, 'quality', shadowsize='4096', offsamples='0')
    add(visual, 'map', znear='.01', zfar='20')
    preview = json.loads(Path(front_preview).read_text())
    add_cameras(tree, cameras, preview['preview_xyz'], error)
    stickers = add_parts(tree, seed)
    tree.find('option').set('timestep', '.002')
    model = compile_tree(tree)
    model.vis.map.shadowclip = 1.3/model.stat.extent    # spend the shadow map on the table only
    return model, stickers
