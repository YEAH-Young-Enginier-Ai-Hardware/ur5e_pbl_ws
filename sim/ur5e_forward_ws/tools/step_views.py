"""Render the logged release and the next free-arm pose, never an interpolated frame."""
import json

import cv2
import mujoco as mj

from replay_feed import restored


def snapshots(run, moves, rect):
    """Take only pallet releases, excluding supply recovery and buffer deposits."""
    x0, x1, y0, y1 = rect
    history = [json.loads(line) for line in (run/'log.jsonl').read_text().splitlines()]
    result, cursor = [], 0
    for m in moves:
        name = m['name']
        for i in range(cursor, len(history)):
            t, event, _, held, _, poses = history[i]
            if event != 'released '+name or held or name not in poses:
                continue
            x, y = poses[name][:2]
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            break
        else:
            raise ValueError(f'Missing pallet release for {name}')
        cursor = i+1
        # A stable scan posture is preferred to an arm still in retreat.
        later = []
        for row in history[cursor:]:
            if row[3] or row[1].startswith('attached '):
                break
            if row[0]-t >= .35 and name in row[5]:
                later.append(row)
        if not later:
            raise ValueError(f'Missing post-release observation for {name}')
        after = min(later, key=lambda r: (not r[1].startswith(('before picking', 'loading ', 'end')),
                                           abs(r[0]-t-6.)))
        result.append((history[i], after))
    return result


def render_steps(run, out, meta, moves, angle=None):
    pairs = snapshots(run, moves, meta['pallet'])
    model, data, _ = restored(run, meta['seed'], sky=True)
    x0, x1, y0, y1 = meta['pallet']
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [(x0+x1)/2, (y0+y1)/2, .192]
    cam.distance = .785
    cam.elevation = -22.
    (out/'steps').mkdir(parents=True, exist_ok=True)
    with mj.Renderer(model, height=540, width=960) as renderer:
        for move, (release, after) in zip(moves, pairs):
            # Show the depositing fingers from the side of the row in
            # question so that a nearer stack does not hide the new part.
            farther_row = release[5][move['name']][1] > (y0+y1)/2
            cam.azimuth = angle if angle is not None else (-68. if farther_row else 113.)
            move['side'] = '+Y' if cam.azimuth < 0. else '−Y'
            move['after_s'] = round(after[0]-release[0], 2)
            for key, row in (('release', release), ('after', after)):
                _, _, _, _, joints, poses = row
                mj.mj_resetData(model, data)
                for name, position in joints.items():
                    data.joint(name).qpos[0] = position
                for name, coords in poses.items():
                    data.joint(name+'_free').qpos[:] = coords
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
                target = f"steps/{move['step']:02}-{key}.png"
                if not cv2.imwrite(str(out/target), renderer.render()[:, :, ::-1]):
                    raise OSError(target)
                move[key] = target
    print(f'{len(moves)} released states and {len(moves)} later observations')
