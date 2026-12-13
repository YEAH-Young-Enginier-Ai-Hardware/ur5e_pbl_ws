"""UR5e + AG95 kinematics for the workspace maps: URDF forward kinematics and closed-form IK.

The URDF chain (world -> ag95_grasp_link) comes from ur5e_ag95_moveit_config/config/robot.urdf.
IK is the standard UR5e DH closed form (up to 8 solutions); URDF(q) = PRE @ DH(q) @ POST, fitted
at import. The project URDF differs from the textbook DH by at most about 1.2 mm.

    python3 urik.py      # self-check: DH fit error and an IK round trip
"""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

WS = Path(__file__).resolve().parents[4]
URDF = WS / 'src/ur5e_ag95_moveit_config/config/robot.urdf'
ARM = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']


def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rot_axis(axis, angle):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def load_chain(tip='ag95_grasp_link'):
    joints = {}
    for j in ET.parse(URDF).getroot().findall('joint'):
        o = j.find('origin')
        xyz = [float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]
        rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
        a = j.find('axis')
        joints[j.find('child').get('link')] = (j.get('name'), j.get('type'), j.find('parent').get('link'),
                                                np.array(xyz), rot_rpy(*rpy),
                                                [float(v) for v in a.get('xyz').split()] if a is not None else None)
    chain, link = [], tip
    while link in joints:
        chain.append(joints[link])
        link = joints[link][2]
    return chain[::-1]


CHAIN = load_chain()


def urdf_fk(q):
    """4x4 world pose of ag95_grasp_link (the TCP) for the six arm joints."""
    values = dict(zip(ARM, q))
    R, p = np.eye(3), np.zeros(3)
    for name, kind, _, xyz, rpy, axis in CHAIN:
        p = p + R @ xyz
        R = R @ rpy
        if kind in ('revolute', 'continuous'):
            R = R @ rot_axis(axis, values.get(name, 0.))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


# Standard UR5e DH
D = np.array([.1625, 0, 0, .1333, .0997, .0996])
A = np.array([0, -.425, -.3922, 0, 0, 0])
AL = np.array([math.pi / 2, 0, 0, math.pi / 2, -math.pi / 2, 0])


def dh(i, q):
    c, s, ca, sa = math.cos(q), math.sin(q), math.cos(AL[i]), math.sin(AL[i])
    return np.array([[c, -s * ca, s * sa, A[i] * c], [s, c * ca, -c * sa, A[i] * s], [0, sa, ca, D[i]], [0, 0, 0, 1.]])


def dh_fk(q):
    T = np.eye(4)
    for i in range(6):
        T = T @ dh(i, q[i])
    return T


def _fit():
    """PRE (Rz(0) or Rz(pi)) and POST with URDF(q) = PRE @ DH(q) @ POST, and the worst mismatch."""
    best = None
    for yaw in (0., math.pi):
        PRE = np.eye(4)
        PRE[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
        POST = np.linalg.inv(PRE @ dh_fk(np.zeros(6))) @ urdf_fk(np.zeros(6))
        rng = np.random.default_rng(1)
        err = max(np.abs(PRE @ dh_fk(q) @ POST - urdf_fk(q)).max() for q in rng.uniform(-math.pi, math.pi, (20, 6)))
        if best is None or err < best[0]:
            best = (err, PRE, POST)
    return best


FIT_ERR, PRE, POST = _fit()
PRE_INV, POST_INV = np.linalg.inv(PRE), np.linalg.inv(POST)


def ik(T_tcp):
    """All (<= 8) joint solutions in (-pi, pi] for a world TCP pose, closed form."""
    T = PRE_INV @ T_tcp @ POST_INV   # DH flange pose
    d4, d6, a2, a3 = D[3], D[5], A[1], A[2]
    sols = []
    Aq = d6 * T[1, 2] - T[1, 3]
    Bq = d6 * T[0, 2] - T[0, 3]
    R = Aq * Aq + Bq * Bq
    if R < d4 * d4:
        return sols
    acos1, atan1 = math.acos(d4 / math.sqrt(R)), math.atan2(-Bq, Aq)
    for q1 in (atan1 + acos1, atan1 - acos1):
        s1, c1 = math.sin(q1), math.cos(q1)
        num = T[0, 3] * s1 - T[1, 3] * c1 - d4
        if abs(num) > d6:
            continue
        a5 = math.acos(max(-1., min(1., num / d6)))
        for q5 in (a5, -a5):
            s5 = math.sin(q5)
            if abs(s5) < 1e-8:
                continue   # wrist singular
            q6 = math.atan2(math.copysign(1, s5) * -(T[0, 1] * s1 - T[1, 1] * c1),
                            math.copysign(1, s5) * (T[0, 0] * s1 - T[1, 0] * c1))
            T14 = np.linalg.inv(dh(0, q1)) @ T @ np.linalg.inv(dh(4, q5) @ dh(5, q6))
            q234 = math.atan2(T14[1, 0], T14[0, 0])
            px, py = T14[0, 3], T14[1, 3]
            c3 = (px * px + py * py - a2 * a2 - a3 * a3) / (2 * a2 * a3)
            if abs(c3) > 1:
                continue
            for q3 in (math.acos(c3), -math.acos(c3)):
                q2 = math.atan2(py, px) - math.atan2(a3 * math.sin(q3), a2 + a3 * math.cos(q3))
                q = np.array([q1, q2, q3, q234 - q2 - q3, q5, q6])
                sols.append((q + math.pi) % (2 * math.pi) - math.pi)
    return sols


if __name__ == '__main__':
    print(f'URDF vs PRE*DH*POST: max error {FIT_ERR * 1000:.2f} mm; TCP {np.round(POST[:3, 3], 4).tolist()} m from the DH flange')
    rng = np.random.default_rng(5)
    worst = 0.
    for q in rng.uniform(-math.pi, math.pi, (300, 6)):
        T = urdf_fk(q)
        worst = max([worst] + [np.abs(PRE @ dh_fk(s) @ POST - T).max() for s in ik(T)])
    print(f'IK round trip (DH model) worst pose error {worst:.1e}')
