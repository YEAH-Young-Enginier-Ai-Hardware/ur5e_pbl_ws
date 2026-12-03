"""Push test: pallet layouts from the packing planner in MuJoCo, pallet pushed 10 cm.

    MUJOCO_GL=egl /home/taehyun/venvs/fr5_mujoco/bin/python src/pbl_task/tools/push_test.py \
        [--trials 60] [--push-time 1.0] [--support 0.8]

The mission rule (PDF): after loading, the pallet is pushed 10 cm; an object
that falls or rolls off does not count. Each layout comes from the same sort
flow as tools/packing_eval.py (random labels and arrival order, seed 0...).
Objects are put at their planned poses and left to settle for 1 s; then the
pallet, driven along X or Y with a smooth 10 cm move, is pushed in all four
directions. An object counts as failed if it tilts more than 10 deg or ends
more than 2 cm from where it should be. Results (2026-12-03, 60 layouts x 4):
support 80 % 0/240 (push in 1.0 s and 0.5 s), 70 % 14/240 and 73/240,
60 % already unstable at rest in 37 of 60 layouts.
"""
import argparse, math, random, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, mujoco
SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC / 'pbl_cell'), str(SRC / 'pbl_task'), str(SRC / 'pbl_perception'), str(SRC / 'pbl_task/tools')]
import scene  # noqa: E402
from scene import build, ROOT  # noqa: E402
import packing_eval as PE  # noqa: E402
from pbl_task.packing import Pallet, place_item, plan  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--trials', type=int, default=60)
parser.add_argument('--push-time', type=float, default=1.0, help='seconds for the 10 cm push')
parser.add_argument('--support', type=float, default=.8, help='packing support fraction')
args = parser.parse_args()
T = args.push_time


def make_layouts(trials, support):
    rng, out = random.Random(0), []
    for _ in range(trials):
        labels = list(PE.MIX); rng.shuffle(labels)
        objects, counts = [], {}
        for code, label in zip(PE.POOL, labels):
            counts[code] = counts.get(code, 0) + 1
            objects.append((f'{code}_{counts[code]}', code, label))
        rng.shuffle(objects)
        pallet = Pallet(*scene.PALLET, top=0., max_layers=3, support=support)
        waiting = []
        for n, c, l in objects:
            it = PE.item(n, c, l, .095)
            spot = None
            if l == 'H':
                place_item(pallet, it, 'low'); continue
            if l == 'N':
                spot = pallet.find(it.along_closing, it.along_other, it.height, l, it.open_angle, it.tcp_above_bottom, it.shape, upper=True)
            if l == 'F':
                spot = pallet.find(it.along_closing, it.along_other, it.height, l, it.open_angle, it.tcp_above_bottom, it.shape, min_layer=3)
            if spot is not None:
                pallet.add(it.name, l, spot, it.height, it.shape)
            else:
                waiting.append(it)
        sequence, _, _ = plan(pallet, waiting)
        for it, prefer in sequence:
            place_item(pallet, it, prefer)
        out.append([dict(name=p.name, x=p.placement.x, y=p.placement.y, base=p.placement.base, closing=p.placement.closing,
                         layer=p.placement.layer, support=p.placement.support) for p in pallet.placed])
    return out


layouts = make_layouts(args.trials, args.support)
trials = len(layouts)

tree = build('basic', 1)
world = tree.find('worldbody')
deck = [g for g in world.findall('geom') if g.get('name') == 'pallet_deck'][0]
world.remove(deck)
boards = [b for b in world.findall('body') if b.get('name') == 'pallet_boards'][0]
deck.set('pos', '0 0 %.6f' % (scene.PALLET_HEIGHT / 2))
boards.append(deck)
# Driven along X and Y with a prescribed position and velocity each step, so
# friction carries the objects the way a real push would.
for axis in ('1 0 0', '0 1 0'):
    j = ET.SubElement(boards, 'joint'); j.set('name', 'push_' + axis[0] + axis[2]); j.set('type', 'slide'); j.set('axis', axis)
sp = mujoco.MjSpec.from_string(ET.tostring(tree.getroot(), encoding='unicode'))
sp.meshdir, sp.texturedir = str(ROOT / 'assets'), str(ROOT)
m = sp.compile(); d = mujoco.MjData(m)
names = [b.get('name') for b in tree.findall('worldbody/body[freejoint]')]
jx, jy = (m.jnt_qposadr[m.joint(n).id] for n in ('push_10', 'push_01'))
vx, vy = (m.jnt_dofadr[m.joint(n).id] for n in ('push_10', 'push_01'))

def scene_name(n):
    code, k = n.rsplit('_', 1)
    return code if k == '1' else f'{code}_{k}'

def run(layout, axis):
    mujoco.mj_resetData(m, d)
    d.qpos[:6] = (-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0)
    for i, n in enumerate(names):   # park everything far away
        adr = m.jnt_qposadr[m.joint(n + '_free').id]
        d.qpos[adr:adr + 7] = (-1.5 + .15 * (i % 10), -1.6 - .15 * (i // 10), -.76, 1, 0, 0, 0)
    for p in layout:
        n = scene_name(p['name']); code = n.split('_')[0]
        h = scene.object_dimensions(code)[-1]
        yaw = 0. if p['closing'] == 'y' else math.pi / 2
        adr = m.jnt_qposadr[m.joint(n + '_free').id]
        d.qpos[adr:adr + 7] = (p['x'], p['y'], scene.PALLET_TOP + p['base'] + h / 2 + .0005,
                               math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    for _ in range(int(1. / dt)):          # settle 1 s
        mujoco.mj_step(m, d)
    start = {p['name']: d.body(scene_name(p['name'])).xpos.copy() for p in layout}
    resting = []
    for p in layout:
        b = d.body(scene_name(p['name'])); code = scene_name(p['name']).split('_')[0]
        want = np.array([p['x'], p['y'], scene.PALLET_TOP + p['base'] + scene.object_dimensions(code)[-1] / 2])
        if np.linalg.norm(b.xpos - want) > .01:
            resting.append(p['name'])
    steps = int(T / dt)
    for k in range(steps + int(1.5 / dt)):  # push with a smooth profile, then 1.5 s to settle
        s = min(k / steps, 1.)
        offset = .10 * (1 - math.cos(math.pi * s)) / 2
        speed = .10 * math.pi / (2 * T) * math.sin(math.pi * s) if s < 1 else 0.
        d.qpos[jx], d.qpos[jy] = offset * axis[0], offset * axis[1]
        d.qvel[vx], d.qvel[vy] = speed * axis[0], speed * axis[1]
        mujoco.mj_step(m, d)
    bad = []
    for p in layout:
        b = d.body(scene_name(p['name']))
        moved = b.xpos - start[p['name']] - .10 * np.array(axis)
        tilt = math.degrees(math.acos(max(-1., min(1., b.xmat.reshape(3, 3)[2, 2]))))
        if tilt > 10 or np.linalg.norm(moved) > .02:
            bad.append((p['name'], p['layer'], round(p['support'], 2), round(tilt), round(float(np.linalg.norm(moved)) * 1000)))
    return bad, resting

total = fails = rest_fail = 0; worst = []
for i, layout in enumerate(layouts[:trials]):
    for axis in ((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)):
        bad, resting = run(layout, axis); total += 1
        rest_fail += bool(resting)
        if bad:
            fails += 1; worst.append((i, axis, bad))
print(f'support {args.support:.0%}: push {T:.1f} s, layouts {trials} x 4 directions: {fails}/{total} pushes with an object down or moved >2 cm; unstable before the push in {rest_fail // 4}/{trials} layouts')
for w in worst[:8]: print('  ', w)
