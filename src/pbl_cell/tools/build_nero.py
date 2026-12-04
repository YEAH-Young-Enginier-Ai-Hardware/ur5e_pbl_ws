"""Write pbl_cell/nero_ag95.xml: the AgileX NERO 7-DOF arm with the AG95 gripper, for the two-arm cell.

    python3 src/pbl_cell/tools/build_nero.py

Source: AgileX's public nero_description (MIT, assets/nero/LICENSE): the URDF's joint chain,
inertials and STL meshes (assets/nero/). The gripper is the cell's AG95 (same subtree as on the
UR5e, from ur5e_ag95.xml) on NERO's end_effector frame, its approach axis along that frame's +X.
Joint speed and servo gains are assumptions (the URDF gives none): position servos like the
UR5e's, joint limits from the URDF.
"""
import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / 'assets/nero/nero_description.urdf'
UR = ROOT / 'ur5e_ag95.xml'
OUT = ROOT / 'nero_ag95.xml'
MESH = {'base_link': 'base_link', 'link1': 'Link1', 'link2': 'Link2', 'link3': 'Link3', 'link4': 'Link4',
        'link5': 'Link5', 'link6': 'Link6', 'link7': 'Link7'}
# Position servos (kp, force limit N m): shoulder joints carry the most.
SERVO = {1: (600, 40), 2: (600, 40), 3: (400, 25), 4: (400, 25), 5: (200, 10), 6: (200, 10), 7: (150, 8)}


def rpy_quat(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2),
                              math.cos(y / 2), math.sin(y / 2))
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy)


def fmt(v):
    return ' '.join(f'{x:.9g}' for x in v)


urdf = ET.parse(URDF).getroot()
links = {l.get('name'): l for l in urdf.findall('link')}
joints = urdf.findall('joint')
ur = ET.parse(UR).getroot()

mj = ET.Element('mujoco', model='nero_ag95')
ET.SubElement(mj, 'compiler', angle='radian', meshdir='assets', autolimits='true', balanceinertia='true')
default = copy.deepcopy(ur.find('default'))
mj.append(default)
asset = ET.SubElement(mj, 'asset')
for name, file in MESH.items():
    ET.SubElement(asset, 'mesh', name=f'nero_{name}', file=f'nero/{file}.STL')
for material in ur.find('asset').findall('material'):
    asset.append(copy.deepcopy(material))
ET.SubElement(asset, 'material', name='nero_white', rgba='.86 .87 .88 1')
ET.SubElement(asset, 'material', name='nero_dark', rgba='.20 .21 .23 1')
world = ET.SubElement(mj, 'worldbody')


def add_link(parent, name, pos=(0, 0, 0), quat=(1, 0, 0, 0)):
    link = links[name]
    body = ET.SubElement(parent, 'body', name=name, pos=fmt(pos), quat=fmt(quat), gravcomp='1')
    inertial = link.find('inertial')
    if inertial is not None:
        o = inertial.find('origin')
        i = inertial.find('inertia')
        mass = float(inertial.find('mass').get('value'))
        ET.SubElement(body, 'inertial', pos=o.get('xyz'), mass=f'{max(mass, 1e-3):.6g}',
                      fullinertia=fmt([max(float(i.get(k)), 1e-6) if k in ('ixx', 'iyy', 'izz') else float(i.get(k))
                                       for k in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz')]))
    if name in MESH:
        dark = name in ('link2', 'link4', 'link6')
        ET.SubElement(body, 'geom', type='mesh', mesh=f'nero_{name}', contype='0', conaffinity='0', group='2',
                      material='nero_dark' if dark else 'nero_white')
        ET.SubElement(body, 'geom', name=f'{name}_collision', type='mesh', mesh=f'nero_{name}', group='3',
                      rgba='0 0 0 0')
    return body


bodies = {'base_link': add_link(world, 'base_link')}
for j in joints:
    parent, child = j.find('parent').get('link'), j.find('child').get('link')
    if parent == 'world' or child not in links:
        continue
    o = j.find('origin')
    xyz = [float(v) for v in o.get('xyz').split()]
    rpy = [float(v) for v in o.get('rpy').split()]
    body = add_link(bodies[parent], child, xyz, rpy_quat(*rpy))
    bodies[child] = body
    if j.get('type') == 'revolute':
        lim = j.find('limit')
        ET.SubElement(body, 'joint', name=j.get('name'), type='hinge', axis=j.find('axis').get('xyz'),
                      range=f"{lim.get('lower')} {lim.get('upper')}", armature='.05', damping='.5')

# AG95 on the end_effector frame: its +Z (approach) along end_effector +X (+90 deg about Y).
ee = bodies['end_effector']
flange = ET.SubElement(ee, 'body', name='flange', quat=fmt((math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0)),
                       gravcomp='1')
ag95 = copy.deepcopy(ur.find(".//body[@name='ag95_ag95_base_link']"))
ag95.set('pos', '0 0 0')
ag95.set('quat', '1 0 0 0')
for b in ag95.iter('body'):
    b.set('gravcomp', '1')
for b in list(ag95.findall("body[@name='d435_mount']")):   # no wrist camera on NERO
    ag95.remove(b)
flange.append(ag95)
used = {g.get('mesh') for g in ag95.iter('geom') if g.get('mesh')}
for m in ur.find('asset').findall('mesh'):
    if m.get('name') in used:
        asset.append(copy.deepcopy(m))

actuator = ET.SubElement(mj, 'actuator')
for k, (kp, force) in SERVO.items():
    j = urdf.find(f".//joint[@name='joint{k}']/limit")
    ET.SubElement(actuator, 'general', name=f'joint{k}', joint=f'joint{k}', gaintype='fixed', biastype='affine',
                  gainprm=str(kp), biasprm=f'0 -{kp} -{kp / 10:g}', forcerange=f'-{force} {force}',
                  ctrlrange=f"{j.get('lower')} {j.get('upper')}")
actuator.append(copy.deepcopy(ur.find(".//actuator/position[@name='gripper']")))
contact = ET.SubElement(mj, 'contact')
for e in ur.find('contact').findall('exclude'):
    if 'd435' not in e.get('body1') + e.get('body2') and 'wrist' not in e.get('body1') + e.get('body2'):
        contact.append(copy.deepcopy(e))
# The arm's own links: the STL meshes of neighbours (and of link5/link7 around the wrist) overlap,
# and base_link is welded to the world, so MuJoCo does not filter base_link/link1 by itself. Self
# collision is avoided by the motion checks (nero_node), not by contacts.
arm = ['base_link'] + [f'link{i}' for i in range(1, 8)] + ['end_effector', 'flange']
for i, a in enumerate(arm):
    for b in arm[i + 1:]:
        ET.SubElement(contact, 'exclude', body1=a, body2=b)
for a in ('link5', 'link6', 'link7', 'end_effector', 'flange'):
    for b in ('ag95_ag95_base_link', 'ag95_ag95_body'):
        ET.SubElement(contact, 'exclude', body1=a, body2=b)
mj.append(copy.deepcopy(ur.find('equality')))
ET.indent(mj)
OUT.write_text('<!-- Generated by tools/build_nero.py; edit that script, not this file. -->\n' +
               ET.tostring(mj, encoding='unicode'))
print('wrote', OUT)
