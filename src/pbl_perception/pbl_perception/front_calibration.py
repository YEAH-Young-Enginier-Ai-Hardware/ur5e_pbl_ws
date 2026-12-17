"""Measure world <- fixed colour optical with a common ChArUco board. No motion APIs."""
import argparse
import io
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

WRIST = 'camera_color_optical_frame'
FRONT = 'front_camera_color_optical_frame'


def board():
    if not hasattr(getattr(cv2, 'aruco', None), 'CharucoDetector'):
        raise ValueError('OpenCV with aruco.CharucoDetector required')
    return cv2.aruco.CharucoBoard((7, 5), .030, .022,
                                  cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))


def print_board(path):
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas
    image = board().generateImage((2100, 1500))
    pdf = Canvas(str(path), pagesize=landscape(A4))
    png = io.BytesIO(cv2.imencode('.png', image)[1].tobytes())
    pdf.drawImage(ImageReader(png), 43.5*mm, 30*mm, 210*mm, 150*mm)
    pdf.drawString(43.5*mm, 190*mm, 'PBL   /   7 x 5    DICT_4X4_50    Square 30 mm    Marker 22 mm')
    pdf.drawString(43.5*mm, 17*mm, 'Print A4 at 100%. Verify the full grid measures 210 x 150 mm.')
    pdf.save()


def detect(image, k, d):
    target = board()
    corners, ids, _, _ = cv2.aruco.CharucoDetector(target).detectBoard(image)
    if ids is None or len(ids) < 12:
        raise ValueError('show at least 12 internal ChArUco corners in both cameras')
    xy = corners.reshape(-1, 2).astype(float)
    xyz = target.getChessboardCorners()[ids.ravel()].astype(float)
    if min(np.ptp(xyz[:, :2], axis=0)) < .059:
        raise ValueError('insufficient ChArUco coverage')
    ok, rot, trans = cv2.solvePnP(xyz, xy, k, d)
    if not ok or trans[2, 0] <= 0:
        raise ValueError('board pose failed')
    predicted = cv2.projectPoints(xyz, rot, trans, k, d)[0].reshape(-1, 2)
    if np.sqrt(np.mean(np.sum((predicted-xy)**2, axis=1))) > 1.2:
        raise ValueError('high corner reprojection error')
    matrix = np.eye(4)
    matrix[:3, :3] = cv2.Rodrigues(rot)[0]
    matrix[:3, 3] = trans.ravel()
    return matrix, xyz, xy


def capture(path):
    import rclpy
    import message_filters
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import Buffer, TransformListener
    from .object_node import colour_bgr, rotation_matrix

    rclpy.init(args=[])
    node = rclpy.create_node('pbl_board_capture')
    tf = Buffer()
    listener = TransformListener(tf, node)
    pair = []
    subs = [message_filters.Subscriber(node, cls, f'/{prefix}/camera/color/{name}',
                                      qos_profile=qos_profile_sensor_data)
            for prefix in ('camera', 'front_camera')
            for cls, name in ((Image, 'image_raw'), (CameraInfo, 'camera_info'))]
    sync = message_filters.ApproximateTimeSynchronizer(subs, 8, .045)
    sync.registerCallback(lambda *frames: pair.append(frames))
    try:
        end = time.monotonic()+12
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.05)
            if not pair:
                continue
            wi, wk, fi, fk = pair.pop(0)
            stamp = Time.from_msg(wi.header.stamp)
            if not tf.can_transform('world', WRIST, stamp):
                if (node.get_clock().now()-stamp).nanoseconds < 500_000_000:
                    pair.insert(0, (wi, wk, fi, fk))
                continue
            if not 0 <= (node.get_clock().now()-stamp).nanoseconds < 1_000_000_000:
                continue
            tr = tf.lookup_transform('world', WRIST, stamp).transform
            world = np.eye(4)
            world[:3, :3] = rotation_matrix(tr.rotation)
            world[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
            poses = []
            for img, info, frame in ((wi, wk, WRIST), (fi, fk, FRONT)):
                if (img.header.frame_id != frame or info.header.frame_id != frame or
                        (img.width, img.height) != (info.width, info.height)):
                    raise ValueError('incorrect optical frame or profile')
                k = np.array(info.k).reshape(3, 3)
                d = np.array(info.d)
                pose, obj, px = detect(colour_bgr(img), k, d)
                poses.append(pose)
            with path.open('xb') as out:
                np.savez(out, world_board=world @ poses[0], front_board=poses[1], xyz=obj, pixels=px,
                         k=k, d=d, size=[fi.width, fi.height], stamp=stamp.nanoseconds)
            return
        raise ValueError('no fresh synchronised colour pair with world to wrist TF')
    finally:
        listener.unregister()
        node.destroy_node()
        rclpy.try_shutdown()


def transform(xyz, pose):
    return xyz @ pose[:3, :3].T + pose[:3, 3]


def solve(samples):
    """Fit across board positions. Never use the last position in optimisation."""
    if len(samples) < 4:
        raise ValueError('need at least 3 training positions and a separate validation position')
    *train, test = samples
    k, d = test['k'], test['d']
    centers = np.array([s['world_board'][:3, 3] for s in samples])
    if (min(np.linalg.norm(centers[i]-centers[j]) for i in range(len(samples))
            for j in range(i)) < .04 or np.linalg.svd(centers[:-1]-centers[:-1].mean(0),
                                                       compute_uv=False)[1] < .04):
        raise ValueError('spread distinct board positions across X and Y')
    for s in samples:
        if not all(np.allclose(s[key], test[key]) for key in ('k', 'd', 'size')):
            raise ValueError('camera profile changed')
    world = np.vstack([transform(s['xyz'], s['world_board']) for s in train])
    image = np.vstack([s['pixels'] for s in train])
    ok, rot, t = cv2.solvePnP(world, image, k, d, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError('fixed camera solve failed')
    rot, t = cv2.solvePnPRefineLM(world, image, k, d, rot, t)
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(rot)[0].T
    pose[:3, 3] = -pose[:3, :3] @ t.ravel()
    errors = []
    for s in samples:
        corners = transform(s['xyz'], s['world_board'])
        projected = cv2.projectPoints(corners, rot, t, k, d)[0].reshape(-1, 2)
        predicted = transform(s['xyz'], pose @ s['front_board'])
        errors.append([np.sqrt(np.mean(np.sum((projected-s['pixels'])**2, axis=1))),
                       np.sqrt(np.mean(np.sum((predicted-corners)**2, axis=1)))*1000])
    record = dict(method='charuco-7x5-30-22-v1', frame=FRONT, parent='world',
                  xyz=pose[:3, 3].tolist(), quat_xyzw=Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
                  errors=np.asarray(errors).tolist(), size=test['size'].tolist(), k=k.ravel().tolist())
    validate(record)
    return record


def difference(nominal, measured):
    """World-frame displacement of the optical centre and geodesic rotation angle."""
    offset = 1000*(np.asarray(measured['xyz'])-nominal['xyz'])
    rotation = (Rotation.from_quat(measured['quat_xyzw']) *
                Rotation.from_quat(nominal['quat_xyzw']).inv())
    return offset, float(np.degrees(rotation.magnitude()))


def compare_cad(measured, config=None):
    import yaml
    if config is None:
        from ament_index_python.packages import get_package_share_directory
        config = Path(get_package_share_directory('ur5e_ag95_moveit_config'))/'config/real/cameras.yaml'
    camera = yaml.safe_load(Path(config).read_text())['cameras']['front']
    if camera['parent'] != 'world' or camera['camera_name']+'_color_optical_frame' != FRONT:
        raise ValueError('front camera parent or optical frame mismatch')
    offset, angle = difference(camera['optical_pose'], measured)
    return f'CAD -> measured optical centre XYZ {offset.round(2)} mm, rotation {angle:.3f} deg'


def validate(data):
    errors = np.asarray(data['errors'], float)
    q, xyz = np.array(data['quat_xyzw']), np.array(data['xyz'])
    k, size = np.asarray(data['k']), np.asarray(data['size'])
    if (data['method'] != 'charuco-7x5-30-22-v1' or data['frame'] != FRONT or data['parent'] != 'world'
            or k.shape != (9,) or not np.isfinite(k).all() or min(k[0], k[4]) <= 0
            or size.shape != (2,) or not (size > 0).all()
            or q.shape != (4,) or not np.isclose(np.linalg.norm(q), 1.) or xyz.shape != (3,)
            or not np.isfinite(xyz).all() or errors.ndim != 2 or errors.shape[1] != 2 or len(errors) < 4
            or not np.isfinite(errors).all() or np.any(errors < 0) or np.any(errors > [2., 5.])
            or np.any(errors[-1] > [1.5, 3.])):
        raise ValueError(f'calibration failed; per-position RMS [pixels, mm], last held out: {errors}')
    return data


def load(path):
    if not path:
        raise ValueError('dual mode requires a measured front_calibration file')
    return validate(json.loads(Path(path).read_text()))


def save_solution(paths, output):
    samples = []
    for path in paths:
        with np.load(path, allow_pickle=False) as sample:
            samples.append(dict(sample))
    record = solve(samples)
    delta = compare_cad(record)
    with output.open('x') as out:
        json.dump(record, out, indent=2, allow_nan=False)
    return f"{delta}\nRMS [px, mm] (last held out):\n{np.round(record['errors'], 2)}"


def panel(output):
    """One click per stationary pair, with individual retakes. No motion controls."""
    import subprocess
    import sys
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title('고정 카메라 보정  |  UR5e')
    body = ttk.Frame(root, padding=18)
    body.pack(fill='both', expand=True)
    ttk.Label(body, text='ChArUco 보드  ·  3개 위치로 보정하고 1개로 검증', font=('Sans', 14, 'bold')).pack()
    ttk.Label(body, text='현장 안전 정지 및 재시작 방지 후 보드만 옮기세요.\n'
              '두 카메라에 보드가 보이고 움직임이 없을 때 촬영하세요. 로봇을 제어하지 않습니다.').pack(pady=12)
    row = ttk.Frame(body)
    row.pack(fill='x')
    paths = [None]*4
    buttons = []
    labels = ['① 왼쪽 위', '② 오른쪽 위', '③ 왼쪽 아래', '④ 오른쪽 아래 검증']
    state = tk.StringVar(value='공급 영역 내 서로 다른 네 위치에서 한 번씩 촬영하세요.')
    ttk.Label(body, textvariable=state, wraplength=570, justify='left').pack(pady=14, anchor='w')

    def shoot(i):
        for b in buttons+[finish]:
            b.configure(state='disabled')
        state.set('양쪽 카메라 촬영 중…')
        path = output.with_name(f'{output.stem}_{i+1}_{time.time_ns()}.npz')
        proc = subprocess.Popen([sys.executable, '-m', 'pbl_perception.front_calibration', 'capture', str(path)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        def check():
            if proc.poll() is None:
                root.after(100, check)
                return
            message = proc.communicate()[0]
            if proc.returncode == 0:
                paths[i] = path
                buttons[i].configure(text=labels[i]+' ✓')
                state.set('촬영 완료 · 같은 버튼으로 다시 찍을 수 있습니다.')
            else:
                state.set('촬영 실패 · '+message[-420:])
            for b in buttons:
                b.configure(state='normal')
            if all(paths):
                finish.configure(state='normal')
        check()

    def validate_and_save():
        try:
            result = save_solution(paths, output)
        except (OSError, ValueError, cv2.error) as exc:
            state.set('검증 실패 · 보드 위치와 평탄도를 확인하고 다시 촬영하세요.\n'+str(exc))
            return
        state.set(f'검증 완료 · {output}\n{result}\n다음 dual 실행 시 보정값이 적용됩니다.')
        for b in buttons+[finish]:
            b.configure(state='disabled')

    for i, label in enumerate(labels):
        b = ttk.Button(row, text=label, command=lambda i=i: shoot(i))
        b.pack(side='left', expand=True, fill='x')
        buttons.append(b)
    finish = ttk.Button(body, text='보정 계산 및 검증 후 저장', command=validate_and_save, state='disabled')
    finish.pack(fill='x')
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for cmd in ['board', 'capture', 'solve', 'panel']:
        p = sub.add_parser(cmd)
        p.add_argument('output', type=Path)
        if cmd == 'solve':
            p.add_argument('samples', type=Path, nargs='+')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'{args.output} already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        if args.action == 'board':
            print_board(args.output)
        elif args.action == 'capture':
            capture(args.output)
        elif args.action == 'panel':
            panel(args.output.resolve())
            return
        else:
            print(save_solution(args.samples, args.output))
        print('saved', args.output)
    except (ValueError, OSError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
