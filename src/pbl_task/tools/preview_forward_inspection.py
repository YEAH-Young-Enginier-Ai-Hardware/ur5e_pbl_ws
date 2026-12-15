#!/usr/bin/env python3
"""Offline MuJoCo preview of the original scan inspection from a vertical grasp.

The requested pose crosses the configured cable envelope. The preview sends no
ROS traffic, produces no controller trajectory and leaves launch files alone.
"""
import argparse
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

import verify_vertical as verify
from vertical_layout import CABLE, HOME, vertical_ik


def ramp(t):
    u = np.clip(t, 0., 1.)
    return u**3 * (10. - 15.*u + 6.*u**2)


def simulate(model):
    """Control the arm and finger drives. The free part moves through contact."""
    data = mj.MjData(model)
    item = verify.CATALOG['B4']
    _, up = verify.grasp_parameters(item)
    opening = verify.gripper.angle_for_gap(item.width + .016)
    h = item.height / 2
    t = np.arange(0., 7.5, .01)
    z = h + .10 * (1 - ramp((t-.15)/.95)) + .14 * ramp((t-1.95)/1.15)
    fraction = ramp((t-3.35)/3.4)
    tilt = np.pi/2 * fraction
    axis = np.column_stack([np.sin(tilt), np.zeros_like(t), -np.cos(tilt)])
    centre = np.column_stack([.68 + .16*fraction, np.zeros_like(t), z + (.30-h-.14)*fraction])
    q = vertical_ik(centre - up*axis, axis, np.array([0., 1., 0.]))
    # Follow the continuous negative winding of wrist_1 across -180 degrees.
    q = np.unwrap(q, axis=0)
    assert np.isfinite(q).all() and verify.pd.PickDemo.vertical_branch(q).all()
    grip = opening + (verify.gripper.CLOSED_ANGLE-opening) * ramp((t-1.15)/.42)
    data.qpos[:6] = data.ctrl[:6] = q[0]
    data.qpos[6:12] = data.ctrl[6] = opening
    data.joint('B4_free').qpos[:] = [.68, 0., h+.00005, 1., 0., 0., 0.]
    mj.mj_forward(model, data)
    states = []
    for stamp, arm, fingers in zip(t, q, grip):
        data.ctrl[:6], data.ctrl[6] = arm, fingers
        mj.mj_step(model, data, nstep=round(.01 / model.opt.timestep))
        pads = set()
        for pair in data.contact.geom:
            names = {model.geom(i).name for i in pair}
            if 'B4_shape' in names:
                if 'staging' in names and stamp < 2.4:
                    continue
                pad = next((name for name in names if 'finger_pad' in name), None)
                if pad:
                    pads.add(pad)
                    continue
            raise RuntimeError(f'Unexpected contact at {stamp:.2f} s: {names}')
        if stamp >= 2.4 and len(pads) != 2:
            raise RuntimeError(f'Lost finger contact at {stamp:.2f} s')
        states.append(data.qpos.copy())
    states = np.asarray(states)
    angles = np.degrees(states[:, :6])
    lower = np.degrees(HOME[3] - CABLE[3])
    print('After lift / at inspection (deg)', angles[[335, -1]].round(2))
    print(f'Wrist 1 lower cable bound {lower:.2f} deg, deviation beyond it '
          f'{max(0., lower-angles[:, 3].min()):.2f} deg')
    print('Simulation only. No robot or ROS commands were sent.')
    return states


def render(model, states, output, video):
    output.mkdir(exist_ok=True, parents=True)
    data = mj.MjData(model)
    arm = mj.MjvCamera()
    mj.mjv_defaultCamera(arm)
    arm.lookat[:] = [.522, 0., .34]
    arm.distance, arm.azimuth, arm.elevation = 1.32, 104, -12
    mast = model.camera(verify.scene.FRONT_CAMERA).id

    def frames(renderer, state):
        data.qpos[:] = state
        mj.mj_forward(model, data)
        for camera in (arm, mast):
            renderer.update_scene(data, camera=camera)
            yield renderer.render()[..., ::-1]

    with mj.Renderer(model, 720, 1280) as renderer:
        for label, index in [('up', 335), ('half', 523), ('out', -1)]:
            for name, image in zip(('robot', 'front'), frames(renderer, states[index])):
                if not cv2.imwrite(str(output / f'{label}-{name}.png'), image):
                    raise OSError(f'Cannot save {label}-{name}.png')
        depth, _, found = verify.image_detections(
            renderer, verify.SegmentationDetector(model), model, data, mast)
        tcp = data.body(verify.pd.TCP)
        item = verify.CATALOG['B4']
        held = verify.held_box(tcp.xmat.reshape(3, 3), tcp.xpos, item, verify.grasp_parameters(item)[1])
        print('Fixed-camera reading', verify.read_stickers(model, data, mast, found, depth, held))
    if not video:
        return
    model.vis.quality.offsamples = 0
    target = str(output / 'vertical-forward.mp4')
    for codec in ('avc1', 'mp4v'):
        writer = cv2.VideoWriter(target, cv2.VideoWriter_fourcc(*codec), 20, (1536, 432))
        if writer.isOpened():
            break
    else:
        raise RuntimeError('No MP4 encoder available')
    try:
        with mj.Renderer(model, 432, 768) as renderer:
            for state in states[::5]:
                image = np.hstack(list(frames(renderer, state)))
                writer.write(image)
            for _ in range(24):
                writer.write(image)
    finally:
        writer.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--video', action='store_true', help='also render a side-by-side MP4')
    args = parser.parse_args()
    scene = verify.model([('B4', 'B4', ('bottom',))])
    render(scene, simulate(scene), args.output, args.video)
