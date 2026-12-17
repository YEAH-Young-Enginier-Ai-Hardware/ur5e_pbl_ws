"""Isolated, static review of a hypothetical transverse pickup. No ROS graph or motion output."""
import argparse
import math
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import PyKDL as kdl
from scipy.spatial.transform import Rotation

from pbl_perception.catalog import CATALOG
from pbl_task import ba_tip, gripper, pick_demo as pd
from pbl_task.real_pick import CABLE_RANGE
from pbl_task.real_vertical import FRONT_CENTRE

CONFIG = Path(__file__).resolve().parents[3]/'ur5e_ag95_moveit_config'
TABLE = -.015
SCAN = np.array(pd.SCAN_POSES['vertical_compact'])
REFERENCE = np.array(pd.SCAN_POSES['vertical'])
LIMITS = np.radians([float(v) for v in CABLE_RANGE.split(',')])


def solver(description):
    """KDL inverse from the calibrated real URDF. MoveIt independently checks FK."""
    root = ET.fromstring(description)
    links = {j.find('child').get('link'): j for j in root.findall('joint')}
    name, segments, joints = pd.TCP, [], []
    while name != 'world':
        j = links[name]
        o = j.find('origin')
        origin = kdl.Frame()
        if o is not None:
            origin = kdl.Frame(kdl.Rotation.RPY(*np.fromstring(o.get('rpy', '0 0 0'), sep=' ')),
                               kdl.Vector(*np.fromstring(o.get('xyz', '0 0 0'), sep=' ')))
        joint = kdl.Joint(kdl.Joint.Fixed)
        if j.get('type') != 'fixed':
            axis = kdl.Vector(*np.fromstring(j.find('axis').get('xyz'), sep=' '))
            joint = kdl.Joint(j.get('name'), origin.p, origin.M*axis, kdl.Joint.RotAxis)
            joints.append(j.get('name'))
        segments.append(kdl.Segment(name, joint, origin))
        name = j.find('parent').get('link')
    if joints[::-1] != pd.ARM_JOINTS:
        raise ValueError('unexpected arm chain')
    chain = kdl.Chain()
    for seg in reversed(segments):
        chain.addSegment(seg)
    fk, vel = kdl.ChainFkSolverPos_recursive(chain), kdl.ChainIkSolverVel_pinv(chain)
    ik = kdl.ChainIkSolverPos_NR(chain, fk, vel, 100, 1.e-7)

    def solve(seed, goal):
        start, result = kdl.JntArray(6), kdl.JntArray(6)
        for i, v in enumerate(seed):
            start[i] = v
        frame = kdl.Frame(kdl.Rotation(*goal[:, :3].ravel()), kdl.Vector(*goal[:, 3]))
        # Keep the chain and both sub-solvers alive for KDL's non-owning references.
        if not (chain and fk and vel) or ik.CartToJnt(start, frame, result) < 0:
            raise ValueError('IK')
        delta = np.array([result[i] for i in range(6)])-seed
        return seed + (delta+math.pi) % (2*math.pi)-math.pi
    return solve


def contact(code):
    """Vertical approach: the four lips meet the ridge lines, not the V roots."""
    part = CATALOG[code]
    if part.shape != 'hex' or part.height/2 <= ba_tip.V_HALF:
        raise ValueError('cannot span both lips')
    if part.length+2*pd.MIN_MARGIN > ba_tip.MAX_OPENING:
        raise ValueError('insufficient open span')
    stroke = part.length+2*ba_tip.LIP_INSET
    angle = gripper.angle_for_gap(stroke)
    # Target 10 mm of reach below the ridge, retaining the full sweep guard.
    offset = max(ba_tip.min_tcp_z(0.)-part.width/2, gripper.tip_for_angle(angle)-.010)
    return angle, offset


def poses(code, x, y, axis, sign, stationary=False):
    """Compare turning in place with moving the centre towards the front90 point."""
    part = CATALOG[code]
    angle, offset = contact(code)
    low = TABLE + part.width/2
    high = .220
    closing = sign*math.pi/2

    def tcp(z, rot):
        return np.column_stack([rot, np.array([x, y, z])-offset*rot[:, 0]])

    r = pd.down(axis+closing)
    for z in np.linspace(low+.10, low, 41):
        yield 'approach', 0., tcp(z, r)
    for a in np.linspace(0., angle, 31)[1:-1]:
        yield 'close', a, tcp(low, r)
    yield 'contact', angle, tcp(low, r)
    for z in np.linspace(low, high, 91)[1:]:
        yield 'lift', angle, tcp(z, r)
    for yaw in np.linspace(axis, 0., 1+math.ceil(abs(math.degrees(axis))))[1:]:
        yield 'align', angle, tcp(high, pd.down(yaw+closing))
    for deg in np.linspace(.5, 90., 180):
        r = Rotation.from_euler('y', -deg, degrees=True).as_matrix() @ pd.down(closing)
        goal = tcp(high, r)
        if not stationary:
            goal[:, 3] += (deg/90.)*(np.array(FRONT_CENTRE)-[x, y, high])
        yield 'stand', angle, goal


def evaluate(binary, urdf, solve, code, x, y, axis, sign, stationary):
    part = CATALOG[code]
    _, offset = contact(code)
    q, travel, samples = SCAN, {}, []
    for phase, angle, goal in poses(code, x, y, axis, sign, stationary):
        try:
            target = solve(q, goal)
        except ValueError:
            return False, phase+' IK'
        change = np.abs(target-q)
        if not samples:
            steps = max(1, math.ceil(np.degrees(change.max())))
            samples.extend(('entry', 0., j, []) for j in np.linspace(q, target, steps+1)[:-1])
        elif change.max() > math.radians(5.):
            return False, phase+' joint step'
        travel[phase] = travel.get(phase, 0.)+change
        if travel[phase].max() > math.pi:
            return False, phase+' joint travel'
        samples.append((phase, angle, target, goal.ravel()))
        q = target
    joints = np.array([row[2] for row in samples])
    if not (np.isfinite(joints).all() and pd.PickDemo.vertical_branch(joints).all()):
        return False, 'arm posture'
    excess = np.abs(joints-REFERENCE)-LIMITS
    if excess.max() > 0:
        i, j = np.unravel_index(excess.argmax(), excess.shape)
        return False, (f'{samples[i][0]} J{j+1} {np.degrees(joints[i,j]):+.1f} deg '
                       f'outside range by {np.degrees(excess[i,j]):.1f} deg')
    header = [x, y, axis, part.height, part.length, part.width, offset, ba_tip.FLOOR_CLEARANCE, len(samples)]
    rows = [header, *([phase, angle, *j, *pose] for phase, angle, j, pose in samples)]
    args = [binary, urdf, CONFIG/'config/real/robot.srdf']
    check = subprocess.run(args, input=''.join(' '.join(map(str, row))+'\n' for row in rows),
                           text=True, capture_output=True, timeout=20)
    if check.returncode not in (0, 1):
        raise RuntimeError(check.stderr or 'invalid model or samples')
    detail = check.stdout.splitlines()[-1] if check.stdout else 'collision'
    if check.returncode == 0:
        detail += f', min_J4_deg={np.degrees(joints[:, 3]).min():.1f}'
    return check.returncode == 0, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checker', type=Path)
    parser.add_argument('--x-mm', type=float, default=610.)
    parser.add_argument('--y-mm', type=float, default=0.)
    parser.add_argument('--axis-deg', type=float, nargs='+', default=[0., 30., 60., 90.])
    parser.add_argument('--stationary', action='store_true', help='rotate over the pickup point')
    args = parser.parse_args()
    if not np.isfinite([args.x_mm, args.y_mm, *args.axis_deg]).all():
        parser.error('non-finite scenario')
    xml = subprocess.check_output(['xacro', CONFIG/'urdf/ur5e_ag95_real.urdf.xacro', 'name:=ur5e',
                                   f'kinematics_params:={CONFIG}/config/real/ur5e_kinematics.yaml'], text=True)
    if not ba_tip.model_matches(xml):
        raise ValueError('wrong tip geometry')
    solve = solver(xml)
    print('OFFLINE ONLY. Isolated part, assumed rigid hold. No slip, dynamics or release check.')
    with tempfile.TemporaryDirectory() as work:
        urdf = Path(work)/'robot.urdf'
        urdf.write_text(xml)
        for code in ('H1', 'H2', 'H3'):
            angle, offset = contact(code)
            part = CATALOG[code]
            print(f'{code} nominal stroke {1000*gripper.gap_for_angle(angle):.2f} mm, '
                  f'TCP above support {1000*(part.width/2+offset):.2f} mm')
            for degrees in args.axis_deg:
                axis = math.radians((degrees+90) % 180-90)
                for sign in (1, -1):
                    ok, detail = evaluate(args.checker.resolve(), urdf, solve, code,
                                          args.x_mm/1000, args.y_mm/1000, axis, sign, args.stationary)
                    verdict = 'sampled' if ok else 'blocked'
                    print(f'  axis {degrees:g} jaw {math.degrees(axis)+sign*90:+g} {verdict} | {detail}')


if __name__ == '__main__':
    main()
