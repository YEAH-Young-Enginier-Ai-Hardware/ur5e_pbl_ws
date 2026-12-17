"""Capture the real wrist camera at the scan pose and check perception offline.

    # capture (robot still at the scan pose, real.launch.py running) and analyse
    python3 src/pbl_perception/tools/real_snapshot.py capture --note "13 objects, white"
    python3 src/pbl_perception/tools/real_snapshot.py capture --frames 5 --cell-layout vertical_x340 --green-screen --table-z -0.015
    # analyse a saved snapshot again (no robot needed), e.g. with another table height
    python3 src/pbl_perception/tools/real_snapshot.py analyse data/real/<file>.npz --table-z -0.015

capture: N aligned depth frames + one colour frame + CameraInfo + the camera pose in
world (TF at the frame time) + joint states -> data/real/<time>.npz, then analyse.

analyse:
  1. table plane: points inside the staging workspace that lie near the dominant height
     are fitted with a plane (RANSAC). Reports its height, tilt and noise. With a correct
     camera calibration the empty table comes out flat at the known height; an offset or
     tilt is a calibration error (or the real surface height differs from table_z).
  2. the same depth detector the node runs (detect_objects), with table_z either given
     or taken from the fitted plane; prints every estimate and saves the debug view
     (camera panel + CV panel) next to the snapshot as .png.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
from pbl_cell.cell_layouts import COMPACT_LAYOUTS, LAYOUTS  # noqa: E402
from pbl_perception import debug_view  # noqa: E402
from pbl_perception.geometry import Params, fuse  # noqa: E402
from pbl_perception.green_screen import detect_green  # noqa: E402
from pbl_perception.segmentation import Workspace, detect_objects, world_points  # noqa: E402

DATA = Path(__file__).resolve().parents[3] / 'data' / 'real'
NS = '/camera/camera'
OPTICAL = 'camera_color_optical_frame'
ARM = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']


def capture(frames, note):
    import message_filters
    import rclpy
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from tf2_ros import Buffer, TransformListener

    rclpy.init()
    node = Node('pbl_real_snapshot')
    tf = Buffer()
    listener = TransformListener(tf, node)
    # A short burst can finish before the first dynamic transforms arrive.
    deadline = time.monotonic() + 5.
    while not tf.can_transform('world', OPTICAL, Time()) and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.05)
    got = dict(depth=[], colour=None, info=None, joints={})

    def on_frame(msg, colour, info):
        if len(got['depth']) >= frames or msg.encoding != '16UC1':
            return
        if (colour.encoding not in ('rgb8', 'bgr8') or colour.header.frame_id != msg.header.frame_id or
                (colour.width, colour.height) != (msg.width, msg.height)):
            return
        d = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
        got['depth'].append((msg.header.stamp, d.astype(np.float32) / 1000.))
        got['info'] = info
        img = np.frombuffer(colour.data, np.uint8).reshape(colour.height, colour.step)[:, :colour.width * 3]
        img = img.reshape(colour.height, colour.width, 3)
        got['colour'] = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if colour.encoding == 'rgb8' else img.copy()

    inputs = [message_filters.Subscriber(node, kind, f'{NS}/{topic}', qos_profile=qos_profile_sensor_data)
              for kind, topic in [(Image, 'aligned_depth_to_color/image_raw'), (Image, 'color/image_raw'),
                                  (CameraInfo, 'aligned_depth_to_color/camera_info')]]
    sync = message_filters.ApproximateTimeSynchronizer(inputs, 10, .034)
    sync.registerCallback(on_frame)
    node.create_subscription(JointState, '/joint_states',
                             lambda m: got['joints'].update(dict(zip(m.name, m.position))), 20)
    end = time.monotonic() + 15
    while time.monotonic() < end and (len(got['depth']) < frames or got['colour'] is None or got['info'] is None):
        rclpy.spin_once(node, timeout_sec=0.05)
    if len(got['depth']) < frames or got['info'] is None:
        raise SystemExit(f'only {len(got["depth"])} aligned colour/depth pairs in 15 s: check wrist streams')
    stamp = got['depth'][-1][0]
    t = None
    for _ in range(40):
        try:
            t = tf.lookup_transform('world', OPTICAL, Time.from_msg(stamp), Duration(seconds=0.1)).transform
            break
        except Exception:
            rclpy.spin_once(node, timeout_sec=0.05)
    if t is None:
        raise SystemExit(f'no TF world -> {OPTICAL}')
    rotation = Rotation.from_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]).as_matrix()
    translation = np.array([t.translation.x, t.translation.y, t.translation.z])
    k = got['info'].k
    joints = [got['joints'].get(j, np.nan) for j in ARM]
    node.destroy_node()
    rclpy.shutdown()

    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / time.strftime('%Y%m%d_%H%M%S.npz')
    np.savez_compressed(path, depth=np.stack([d for _, d in got['depth'][-frames:]]), colour=got['colour'],
                        intrinsics=np.array([k[0], k[4], k[2], k[5]]), rotation=rotation,
                        translation=translation, joints=np.array(joints),
                        meta=json.dumps(dict(note=note, frames=frames, time=time.strftime('%F %T'))))
    print(f'saved {path} ({frames} frames, camera at {np.round(translation, 3).tolist()} m)')
    return path


def table_plane(world, valid, workspace, iterations=300, band=.004, rng=np.random.default_rng(0)):
    """RANSAC plane z = a x + b y + c over the workspace points near the dominant height."""
    inside = valid & (world[..., 0] > workspace.x_min) & (world[..., 0] < workspace.x_max) & \
        (world[..., 1] > workspace.y_min) & (world[..., 1] < workspace.y_max)
    p = world[inside]
    if len(p) < 500:
        return None
    # the table is the lowest large surface: take the dominant height among the lower half
    z = p[:, 2]
    low = p[z < np.percentile(z, 60)]
    hist, edges = np.histogram(low[:, 2], bins=np.arange(low[:, 2].min(), low[:, 2].max() + .002, .002))
    mode = edges[np.argmax(hist)] + .001
    cand = low[np.abs(low[:, 2] - mode) < .015]
    best, best_count = None, 0
    for _ in range(iterations):
        s = cand[rng.choice(len(cand), 3, replace=False)]
        a = np.c_[s[:, :2], np.ones(3)]
        try:
            coef = np.linalg.solve(a, s[:, 2])
        except np.linalg.LinAlgError:
            continue
        count = (np.abs(cand[:, :2] @ coef[:2] + coef[2] - cand[:, 2]) < band).sum()
        if count > best_count:
            best, best_count = coef, count
    fit = cand[np.abs(cand[:, :2] @ best[:2] + best[2] - cand[:, 2]) < band]
    coef = np.linalg.lstsq(np.c_[fit[:, :2], np.ones(len(fit))], fit[:, 2], rcond=None)[0]
    residual = fit[:, 2] - (fit[:, :2] @ coef[:2] + coef[2])
    centre = np.array([(workspace.x_min + workspace.x_max) / 2, (workspace.y_min + workspace.y_max) / 2])
    return dict(z_centre=float(centre @ coef[:2] + coef[2]), slope_x_deg=float(np.degrees(np.arctan(coef[0]))),
                slope_y_deg=float(np.degrees(np.arctan(coef[1]))), noise_mm=float(residual.std() * 1000),
                points=int(len(fit)), share=float(len(fit) / len(p)))


def analyse(path, table_z=None, cell_layout='current', green_screen=False):
    s = np.load(path, allow_pickle=False)
    meta = json.loads(str(s['meta']))
    depth = fuse(list(s['depth'])) if len(s['depth']) > 1 else s['depth'][0]
    intrinsics, rotation, translation = s['intrinsics'], s['rotation'], s['translation']
    x0, x1, y0, y1 = LAYOUTS[cell_layout]['staging']
    workspace = Workspace(x0 - .02, x1 + .02, y0 - .02, y1 + .02)
    valid = depth > 0
    world = world_points(depth, intrinsics, rotation, translation)
    print(f'{path.name}: {meta}')
    print(f'  depth valid {valid.mean() * 100:.1f}% of {depth.shape[1]}x{depth.shape[0]}, '
          f'camera {np.round(translation, 3).tolist()} m')
    plane = table_plane(world, valid, workspace)
    if plane is None:
        print('  table plane: too few points in the workspace (is the camera looking at the staging area?)')
    else:
        print(f'  table plane at the workspace centre: Z {plane["z_centre"] * 1000:+.1f} mm, '
              f'tilt X {plane["slope_x_deg"]:+.2f}°, Y {plane["slope_y_deg"]:+.2f}°, '
              f'noise {plane["noise_mm"]:.1f} mm ({plane["share"] * 100:.0f}% of workspace points)')
    params = Params(min_top_area=.0011, split_merged_tops=cell_layout in COMPACT_LAYOUTS)
    params.table_z = table_z if table_z is not None else (plane['z_centre'] if plane else params.table_z)
    print(f'  detector table_z = {params.table_z * 1000:+.1f} mm '
          f'({"given" if table_z is not None else "from the plane fit"})')
    debug = {}
    if green_screen:
        estimates = detect_green(depth, s['colour'], intrinsics, rotation, translation, params, workspace, debug)
    else:
        estimates = detect_objects(depth, intrinsics, rotation, translation, params, workspace, debug)
    for e in estimates:
        print(f'  {"OK " if e.ok else "-- "} {e.code or "?":3s} centre {np.round(e.center * 1000).astype(int).tolist()} mm, '
              f'size {e.length * 1000:.0f}x{e.width * 1000:.0f}x{e.height * 1000:.0f} mm, '
              f'yaw {np.degrees(e.yaw):+.0f}°, error {e.match_error:.2f} {e.reason}')
    print(f'  {sum(e.ok for e in estimates)}/{len(estimates)} accepted')
    left = debug_view.camera_panel(s['colour'], estimates, intrinsics, rotation, translation, workspace,
                                   params.table_z, f'{path.stem} colour + estimates')
    title = ('Green cloth removed | measured depth' if green_screen else
             f'height above table_z, steep threshold {debug.get("threshold", 0) * 1000:.0f} mm')
    right = debug_view.cv_panel(debug, estimates, title)
    if right.shape[:2] != left.shape[:2]:
        right = cv2.resize(right, (left.shape[1], left.shape[0]))
    out = path.with_name(path.stem + '_green.png') if green_screen else path.with_suffix('.png')
    cv2.imwrite(str(out), np.hstack([left, right]))
    print(f'  debug view: {out}')
    return plane, estimates


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('capture')
    c.add_argument('--frames', type=int, default=10)
    c.add_argument('--note', default='')
    c.add_argument('--table-z', type=float)
    a = sub.add_parser('analyse')
    a.add_argument('path', type=Path)
    a.add_argument('--table-z', type=float)
    for command in (c, a):
        command.add_argument('--cell-layout', choices=tuple(LAYOUTS), default='current')
        command.add_argument('--green-screen', action='store_true')
    args = parser.parse_args()
    path = capture(args.frames, args.note) if args.cmd == 'capture' else args.path
    analyse(path, args.table_z, args.cell_layout, args.green_screen)


if __name__ == '__main__':
    main()
