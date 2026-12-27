"""Real multi-view reconstruction on virtual scans, without ROS, against the true poses.

    ~/venvs/fr5_mujoco/bin/python tools/virtual_scan.py --seeds 1-10 --lying 0.25 --save /tmp/scans

Renders the seven wrist stops and the fixed camera of the virtual cell at the real SRDF
presets and passes them through pbl_perception's own sequence (the code the panel's
multi-view button runs). --save keeps each scan in the format of ~/.ros/pbl_cad, so
`ros2 run pbl_perception cad_viewer --snapshot FILE` shows it like a real one.
"""
import argparse
import math
import os
import random
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from ament_index_python.packages import get_package_share_directory  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import virtual_cell as vc  # noqa: E402
from virtual_d435i import D435i, Renderer  # noqa: E402

from pbl_perception import grasp_obstacles, lower_preview  # noqa: E402
from pbl_perception.cad import View  # noqa: E402
from pbl_perception.geometry import Params, fuse  # noqa: E402
from pbl_perception.green_screen import cloth_mask, fuse_cloth  # noqa: E402
from pbl_perception.multiview import MIN_SIDE_Z, RegistrationError, Sequence, fuse_front  # noqa: E402
from pbl_perception.segmentation import Workspace  # noqa: E402

CONFIG = Path(get_package_share_directory('ur5e_ag95_moveit_config'))
PRESET = {'start': 'vertical_compact', 'left': 'wrist_left35', 'right': 'wrist_right35', 'tilt30': 'scan_30',
          'tilt45': 'scan_45', 'overhead480': 'scan_near', 'finish': 'vertical_compact'}
TABLE_Z, FRAMES = -.015, 5


def real_urdf():
    return subprocess.run(
        ['xacro', str(CONFIG/'urdf/ur5e_ag95_real.urdf.xacro'), 'ur_type:=ur5e', 'name:=ur5e',
         f'kinematics_params:={CONFIG}/config/real/ur5e_kinematics.yaml', 'robot_ip:=127.0.0.1'],
        check=True, capture_output=True, text=True).stdout


def presets():
    root = ET.parse(CONFIG/'config/real/robot.srdf')
    out = {}
    for name in set(PRESET.values()):
        state = root.find(f"group_state[@group='ur_manipulator'][@name='{name}']")
        values = {j.get('name'): float(j.get('value')) for j in state}
        out[name] = [values[j] for j in vc.ARM_JOINTS]
    return out


def set_part(model, data, name, x, y, yaw, stand):
    q, _, height = vc.resting(vc.code_of(name), stand, yaw)
    address = model.jnt_qposadr[model.joint(name+'_free').id]
    data.qpos[address:address+7] = (x, y, vc.CLOTH_TOP + height/2, *q)
    return dict(name=name, code=vc.code_of(name), stand=stand, x=x, y=y, yaw=yaw, top=vc.CLOTH_TOP+height)


def scene(model, data, seed, count, lying):
    rng = random.Random(f'scan:{seed}')
    mujoco.mj_resetData(model, data)
    truth, outlines = [], []
    for name in rng.sample(vc.NAMES, count):
        code = vc.code_of(name)
        stands = list(vc.lying_axes(code))
        stand = rng.choice(stands) if stands and rng.random() < lying else 'upright'
        spot = vc.free_spot(rng, code, stand, outlines)
        if spot:
            outlines.append(vc.outline(code, stand, *spot))
            truth.append(set_part(model, data, name, *spot, stand))
    return truth


class Rig:
    def __init__(self, seed=1, noise=True, error=(0.,)*6):
        self.cameras = yaml.safe_load((CONFIG/'config/real/cameras.yaml').read_text())['cameras']
        self.model, _ = vc.build(real_urdf(), self.cameras, CONFIG/'config/real/front_multi_preview.json', seed, error)
        self.data = mujoco.MjData(self.model)
        renderer = Renderer(self.model)
        self.sensors = {k: D435i(renderer, k, seed, noise) for k in vc.CAMERAS}
        self.poses = presets()

    def view(self, key):
        """Median depth of a burst at the pose the TF reports."""
        sensor = self.sensors[key]
        sensor.settle()
        depth = fuse([sensor.depth(self.data).astype(np.float32)/1000 for _ in range(FRAMES)])
        colour = np.ascontiguousarray(sensor.color(self.data)[..., ::-1])
        optical = self.cameras[key]['optical_pose']
        pose = vc.pose(vc.rotation_xyzw(optical['quat_xyzw']), optical['xyz'])
        if key == 'wrist':
            mount = self.data.body('d435_mount')
            pose = vc.pose(mount.xmat.reshape(3, 3), mount.xpos) @ pose
        else:
            pose[:3, 3] = self.data.cam_xpos[self.model.camera('front_color').id]   # preview correction
        k = vc.CAMERAS[key]['color'][2:]
        return View(depth, k, pose[:3, :3], pose[:3, 3].copy(), fuse_cloth([cloth_mask(colour)]), key == 'wrist')

    def scan(self, debug):
        params, workspace = Params(table_z=TABLE_Z, min_top_area=.0011), Workspace(.46, .85, -.27, .27)
        sequence, saved, stamp, history = Sequence(), {}, 1.e9, []
        route = ['start', 'left', 'right', 'tilt30']
        while route:
            stage = route.pop(0)
            for joint, value in zip(vc.ARM_JOINTS, self.poses[PRESET[stage]]):
                self.data.qpos[self.model.jnt_qposadr[self.model.joint(joint).id]] = value
            mujoco.mj_forward(self.model, self.data)
            view = self.view('wrist')
            stamp += 5.
            stamps = [stamp+.1*i for i in range(FRAMES)]
            history.append((stage, int(max(stamps)*1e9)))
            result, batch = sequence.capture(stage, view, stamps, history[-1][1], params, workspace, debug,
                                             diagnostic=True)
            prefix = '' if stage == 'finish' else stage+'_'
            saved.update({prefix+k: v for k, v in vars(view).items()} | {prefix+'stamps': stamps})
            if stage == 'tilt30':
                route = [*debug['followups'], 'finish']
        front = self.view('front')
        saved.update({'front_'+k: v for k, v in vars(front).items()})
        fixed = fuse_front(front, params, workspace, debug, result)
        result = grasp_obstacles.separate(result, batch, debug, TABLE_Z)
        lower_preview.collect(result, batch, fixed, debug, TABLE_Z, MIN_SIDE_Z)
        saved.update(stage='finish', stages=[s for s, _ in history], history_ns=[t for _, t in history],
                     table_z=TABLE_Z, close=False, top_only=False, workspace=list(vars(workspace).values()))
        return result, saved


def symmetry(code):
    return {'B': 90. if vc.dimensions(code)[0] == vc.dimensions(code)[1] else 180., 'H': 60., 'C': 0.}[code[0]]


def compare(truth, result):
    """Nearest detection of each true part. Upright yaw: width axis, or a flat normal."""
    rows, used = [], set()
    for part in truth:
        named = [(math.hypot(e.center[0]-part['x'], e.center[1]-part['y']), i) for i, e in enumerate(result) if e.code]
        row = dict(part, found='', ok=False)
        if named and min(named)[0] < .025:
            distance, i = min(named)
            e = result[i]
            used.add(i)
            row.update(found=e.code, ok=e.ok, reason=e.reason, shape=e.shape, xy=1000*distance,
                       z=1000*(e.center[2]-part['top']))
            period = symmetry(part['code'])
            if part['stand'] == 'upright' and period and e.code == part['code']:
                axis = math.degrees(part['yaw']) + (90. if part['code'][0] == 'B' else 30.)
                row['turn'] = (math.degrees(e.yaw) - axis + period/2) % period - period/2
        rows.append(row)
    extra = [e for i, e in enumerate(result) if e.ok and i not in used]
    return rows, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', default='1-5')
    parser.add_argument('--count', type=int, default=4)
    parser.add_argument('--lying', type=float, default=0., help='probability that a box or hexagon lies on its side')
    parser.add_argument('--error', type=float, nargs=6, default=(0.,)*6, metavar='V',
                        help='wrist camera mount error, mm and degrees in the optical frame')
    parser.add_argument('--clean', action='store_true', help='depth without noise, shadows or holes')
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    first, _, last = args.seeds.partition('-')
    rig = Rig(noise=not args.clean, error=args.error)
    rows, extras, held = [], 0, 0
    for seed in range(int(first), int(last or first)+1):
        truth = scene(rig.model, rig.data, seed, args.count, args.lying)
        debug = {}
        try:
            result, saved = rig.scan(debug)
        except RegistrationError as error:
            print(f'seed {seed}: registration held, {error}')
            held += 1
            continue
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.save/f'virtual_{seed:03d}.npz', **saved)
        if 'registration_error' in debug:
            print(f"seed {seed}: registration held, {debug['registration_error']}")
            held += 1
            continue
        found, extra = compare(truth, result)
        extras += len(extra)
        rows += found
        shifts = np.round(debug['shifts'], 1).tolist() if 'shifts' in debug else ''
        print(f"seed {seed}: stages {len(saved['stages'])}, shifts {shifts}, {debug.get('front_status', '')}")
        for r in found:
            detail = (f"XY {r['xy']:.1f} mm, top {r['z']:+.1f} mm" + (f", yaw {r['turn']:+.1f} deg" if 'turn' in r else '')
                      + ('' if r['ok'] else f" [{r['reason']}]")) if r['found'] else 'nothing nearby'
            print(f"   {r['name']:6s} {r['stand']:12s} -> {r['found'] or '-':3s} {'ok ' if r['ok'] else 'NO '} {detail}")
        for e in extra:
            print(f'   false detection {e.code} at {np.round(e.center, 3)}')
    right = [r for r in rows if r['found'] == r['code']]
    accepted = [r for r in right if r['ok']]
    print(f'\n{len(rows)} parts: {len(right)} identified, {len(accepted)} accepted, '
          f'{sum(r["ok"] and r["found"] != r["code"] for r in rows)} accepted as another part, '
          f'{extras} false, {held} scans held')
    if right:
        for key, unit in (('xy', 'mm'), ('z', 'mm'), ('turn', 'deg')):
            values = np.abs([r[key] for r in right if key in r])
            if len(values):
                print(f'  {key:4s} median {np.median(values):.2f}, P95 {np.percentile(values, 95):.2f}, max {values.max():.2f} {unit}')


if __name__ == '__main__':
    main()
