"""MuJoCo stability of one completed dec28 exchange, independent of path planning.

Run from the simulation venv after sourcing ROS. Use the push_test.py motion,
mass and failure limits. Perturb the finished parts, not the pickup scene.
"""
import argparse
import csv
import json
import math
import random
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from pbl_perception.catalog import CATALOG
from restack_eval import SOURCE, trial
from pbl_task.restack import TURN_RELEASE
from pbl_task.sim_feed import offset_snapshot


def vec(values):
    return ' '.join(map(str, values))


def model(snapshot, entries):
    # Identical solver settings and mass per object to the pbl_cell scene.
    root = ET.Element('mujoco')
    ET.SubElement(root, 'option', integrator='implicitfast', cone='elliptic',
                  impratio='10', noslip_iterations='5')
    assets = ET.SubElement(root, 'asset')
    world = ET.SubElement(root, 'worldbody')
    x0, x1, y0, y1 = snapshot['pallet']
    deck = ET.SubElement(world, 'body', pos=vec([(x0+x1)/2, (y0+y1)/2, snapshot['top']-.02]))
    for axis in ['1 0 0', '0 1 0']:
        ET.SubElement(deck, 'joint', type='slide', axis=axis)
    ET.SubElement(deck, 'geom', type='box', size=vec([(x1-x0)/2, (y1-y0)/2, .02]))
    for e in entries:
        p, name, h = e['placement'], e['name'], e['height']
        part = CATALOG[name.split('#')[0]]
        x0, y0, x1, y1 = p['box']
        dx, dy = x1-x0, y1-y0
        body = ET.SubElement(world, 'body', name=name, pos=vec([p['x'], p['y'], p['base']+h/2]))
        ET.SubElement(body, 'freejoint')
        if part.shape == 'hex':
            # Build vertices in world alignment. For a reclining prism the
            # axial length follows the recorded pose and Z spans two flats.
            vertices = []
            for sign in (-1, 1):
                a = sign*part.height/2
                for j in range(6):
                    t = j*math.pi/3
                    u, v = part.length/2*math.cos(t), part.length/2*math.sin(t)
                    if e['stl_pose'] == 'hex_side':
                        xyz = (a, u, v) if math.isclose(dx, part.height) else (u, a, v)
                    else:
                        xyz = (u, v, a) if dx > dy else (v, u, a)
                    vertices.append(xyz)
            if not np.allclose(np.ptp(vertices, axis=0), (dx, dy, h)):
                raise ValueError(name)
            ET.SubElement(assets, 'mesh', name=name, vertex=vec(np.ravel(vertices)))
            ET.SubElement(body, 'geom', type='mesh', mesh=name, mass='.25')
        elif part.shape == 'cylinder':
            ET.SubElement(body, 'geom', type='cylinder', size=vec([dx/2, h/2]), mass='.25')
        else:
            if name.split('#')[0] == 'B4':
                # The planner's 70 mm all-face envelope overstates the upright contact.
                dx, dy = part.length, part.width
            ET.SubElement(body, 'geom', type='box', size=vec([dx/2, dy/2, h/2]), mass='.25')
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def run(m, entries, seed, mm, axis, duration):
    d = mj.MjData(m)
    dt = m.opt.timestep
    rng = random.Random(seed)
    xyz = d.qpos[2:].reshape(-1, 7)[:, :3]
    xyz[:, :2] += np.array([[rng.uniform(-mm, mm), rng.uniform(-mm, mm)] for e in entries])/1000
    start = xyz.copy()
    # Release from a half millimetre above the nominal contact plane.
    xyz[:, 2] += .0005
    mj.mj_step(m, d, nstep=round(1/dt))
    settled = xyz.copy()
    rest = np.linalg.norm(settled-start, axis=1)
    steps = round(duration/dt)
    for k in range(steps+round(1.5/dt)):
        t = min(k/steps, 1.)*math.pi
        d.qpos[:2] = axis * (.05*(1.-math.cos(t)))
        d.qvel[:2] = axis * (.05*math.pi/duration*math.sin(t))
        mj.mj_step(m, d)
    mj.mj_forward(m, d)
    residual = xyz - settled
    residual[:, :2] -= .10*axis
    moved = np.linalg.norm(residual, axis=1)
    tilt = np.degrees(np.arccos(np.clip(d.xmat[2:, 8], -1., 1.)))
    if np.any(d.warning.number) or not np.all(np.isfinite(moved+tilt)):
        raise ValueError(f'numerical failure: {seed}')
    bad = [e['name'] for i, e in enumerate(entries)
           if rest[i] > .010 or moved[i] > .020 or tilt[i] > 10.]
    return rest.max()*1000, moved.max()*1000, tilt.max(), ' '.join(bad)


def check_release(snapshot, turned, seed):
    """Settle the first turn on its original support before the next repick."""
    entries = [turned if e['name'] == turned['name'] else e
               for e in snapshot['placed'] if not e.get('area')]
    m = model(snapshot, entries)
    d = mj.MjData(m)
    i = entries.index(turned)
    xyz = d.qpos[2:].reshape(-1, 7)[:, :3]
    target = xyz[i].copy()
    xyz[i, 2] += TURN_RELEASE
    mj.mj_step(m, d, nstep=round(1/m.opt.timestep))
    mj.mj_forward(m, d)
    shift = xyz[i]-target
    shift[:2] -= d.qpos[:2]
    tilt = np.degrees(np.arccos(np.clip(d.xmat[2+i, 8], -1., 1.)))
    if np.any(d.warning.number) or not np.all(np.isfinite(shift+tilt)):
        raise ValueError(f'numerical failure: {seed}')
    return np.linalg.norm(shift[:2])*1000, shift[2]*1000, tilt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--output', required=True)
    parser.add_argument('--duration', type=float, default=1.)
    parser.add_argument('--turn-release', action='store_true',
                        help='measure settling after the initial quarter-turn on the stationary deck')
    parser.add_argument('--column-mm', type=float, default=0.,
                        help='also perturb the initial pallet columns before computing each exchange')
    args = parser.parse_args()
    data = json.loads(SOURCE.read_text())
    # Reuse the original test's object order for both the random offset
    # assignment and the solver. Reordering moves must not change the noise.
    names = json.loads(SOURCE.with_name('dec28_push_order.json').read_text())
    m = None
    with open(args.output, 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        if args.turn_release:
            writer.writerow(['seed', 'column_mm', 'name', 'xy_mm', 'dz_mm', 'tilt_deg'])
            for seed in range(1, args.trials+1):
                snapshot = offset_snapshot(data, seed, args.column_mm, 3)
                turns = []
                _, result = trial(snapshot, turns=turns)
                if result == 'ok' and turns:
                    turned, = turns
                    writer.writerow([seed, args.column_mm, turned['name'], *check_release(snapshot, turned, seed)])
            return
        writer.writerow(['seed', 'offset_mm', 'duration_s', 'axis', 'settle_mm', 'drift_mm', 'tilt_deg', 'failed'])
        for seed in range(args.trials+1):
            mm = 3 if seed else 0
            if m is None or args.column_mm:
                entries, result = trial(offset_snapshot(data, seed, args.column_mm if seed else 0., mm))
                if result != 'ok':
                    if not args.column_mm or not seed:
                        raise ValueError(result)
                    writer.writerow([seed, mm, args.duration, '', '', '', '', result])
                    continue
                if sorted(names) != sorted(e['name'] for e in entries):
                    raise ValueError('push test requires the same set of parts')
                entries.sort(key=lambda e: names.index(e['name']))
                m = model(data, entries)
            for direction, xy in [('+X', (1, 0)), ('-X', (-1, 0)), ('+Y', (0, 1)), ('-Y', (0, -1))]:
                metrics = run(m, entries, seed, mm, np.array(xy), args.duration)
                writer.writerow([seed, mm, args.duration, direction, *metrics])
            f.flush()


if __name__ == '__main__':
    main()
