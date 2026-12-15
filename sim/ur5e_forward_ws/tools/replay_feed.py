#!/usr/bin/env python3
"""Render the last released state of a recorded feed directly with MuJoCo."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import mujoco as mj
from feed_report import scene


def restored(run, seed, *, sky=False):
    records = [json.loads(line) for line in (run/'log.jsonl').read_text().splitlines()]
    _, _, _, _, joints, poses = next(rec for rec in reversed(records) if not rec[3] and rec[4] and rec[5])
    tree = scene.build('feed', seed, 'all')
    if sky:
        # Background for the offline view, to separate the black parts
        # from the sky. It changes neither the physics nor the camera log.
        ET.SubElement(tree.getroot().find('asset'), 'texture', type='skybox', builtin='gradient',
                      rgb1='.17 .24 .28', rgb2='.62 .69 .71', width='256', height='256')
    spec = mj.MjSpec.from_string(ET.tostring(tree.getroot(), encoding='unicode'))
    spec.meshdir, spec.texturedir = str(scene.ROOT/'assets'), str(scene.ROOT)
    model = spec.compile()
    data = mj.MjData(model)
    for name, q in joints.items():
        data.joint(name).qpos[0] = q
    for name, pose in poses.items():
        data.joint(name+'_free').qpos[:] = pose
    data.ctrl[:] = data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]]
    mj.mj_forward(model, data)
    return model, data, poses


def replay(run, seed, out, views, *, sky=False):
    model, data, _ = restored(run, seed, sky=sky)
    out.mkdir(exist_ok=True, parents=True)
    with mj.Renderer(model, height=720, width=1280) as renderer:
        for key, (target, distance, azimuth, elevation) in views.items():
            cam = mj.MjvCamera()
            mj.mjv_defaultCamera(cam)
            cam.lookat[:] = target
            cam.distance = distance
            cam.azimuth = azimuth
            cam.elevation = elevation
            renderer.update_scene(data, camera=cam)
            if key == 'top':
                # Preserve distances to the deck edge without perspective.
                for eye in renderer.scene.camera:
                    eye.orthographic = 1
                    eye.frustum_top = .124
                    eye.frustum_bottom = -.124
                    eye.frustum_center = 0.
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            frame = renderer.render()
            if not cv2.imwrite(str(out/(key+'.png')), frame[:, :, ::-1]):
                raise OSError(key)


VIEWS = {
    'pallet': ((.50, .40, .107), .50, 104., -35.),
    'rear': ((.50, .40, .107), .48, -68., -28.),
    'top': ((.50, .40, .105), .52, 90., -90.),
    'cell': ((.44, .13, .21), 1.68, 148., -37.),
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=13)
    opts = parser.parse_args()
    replay(opts.run, opts.seed, opts.output, VIEWS)
