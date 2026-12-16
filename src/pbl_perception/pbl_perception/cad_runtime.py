"""ROS adapter for the optional 3D estimator, using aligned depth and CameraInfo."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import message_filters
import numpy as np
from geometry_msgs.msg import Point
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import ColorRGBA
from std_srvs.srv import Trigger
from tf2_ros import TransformException
from visualization_msgs.msg import Marker

from . import cad, front_calibration, multiview, scene_alignment
from .geometry import fuse
from .object_node import depth_metres


def matched_frames(stamps, buffer, now, max_age, *, pairs=False):
    """Pair distinct depth exposures in chronological order. Never reuse the last front frame."""
    frames = sorted((f for f in buffer if -.05 <= now-f[0] <= max_age), key=lambda f: f[0])
    result = []
    for stamp in sorted(stamps):
        for f in frames:
            if abs(f[0]-stamp) <= cad.MAX_SKEW and (not result or f[0] > result[-1][0]):
                result.append(f)
                break
        else:
            raise ValueError('no fresh synchronised front depth for every wrist frame')
    return result if pairs else [f[1] for f in result]


def verified_pose(calibration, tr):
    pose = dict(xyz=[tr.translation.x, tr.translation.y, tr.translation.z],
                quat_xyzw=[tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w])
    offset, angle = front_calibration.difference(calibration, pose)
    if not np.isfinite(offset).all() or np.linalg.norm(offset) > .5 or angle > .05:
        raise ValueError(f'front TF differs from calibration: {offset.round(2)} mm, {angle:.3f} deg')
    return Rotation.from_quat(pose['quat_xyzw']).as_matrix(), np.array(pose['xyz'])


def cloud_message(header, points, view_ids):
    # RViz RGB8 uses the bit pattern of a float field. Cyan wrist, orange mast.
    data = np.empty((len(points), 4), dtype='<f4')
    data[:, :3] = points
    data.view('<u4')[:, 3] = np.choose(view_ids, [0x48D8FF, 0xFFB341, 0xB19CFF, 0x45E698])
    return PointCloud2(header=header, height=1, width=len(data), is_dense=True,
                       fields=[PointField(name=axis, offset=i*4, datatype=PointField.FLOAT32, count=1)
                               for i, axis in enumerate(('x', 'y', 'z', 'rgb'))],
                       point_step=16, row_step=len(data)*16, data=data.tobytes())


def add_stl(markers, header, estimates, table):
    for i, e in enumerate(estimates):
        if not getattr(e, 'cad', None):
            continue
        _, vertices = cad.model(e.code)
        body = Marker(header=header, ns='stl', id=i, type=Marker.TRIANGLE_LIST)
        body.pose.position.x, body.pose.position.y = map(float, e.center[:2])
        body.pose.position.z = float(table)
        body.pose.orientation.z = float(np.sin(e.yaw/2))
        body.pose.orientation.w = float(np.cos(e.yaw/2))
        body.scale.x = body.scale.y = body.scale.z = .001
        body.color = ColorRGBA(r=.15 if e.ok else 1., g=.8 if e.ok else .25, b=.4, a=.45)
        body.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in vertices]
        markers.markers.append(body)
        label = Marker(header=header, ns='cad_scores', id=i, type=Marker.TEXT_VIEW_FACING)
        label.pose.position.x, label.pose.position.y = map(float, e.center[:2])
        label.pose.position.z = float(e.center[2]+.035)
        label.pose.orientation.w = 1.
        label.scale.z = .012
        label.color = ColorRGBA(r=1., g=1., b=1., a=1.)
        label.text = f'{e.code} {e.cad[0].median:.1f} mm' + ('' if e.ok else ' X')
        markers.markers.append(label)


class CadRuntime:
    def __init__(self, node, front):
        self.node = node
        self.cloud = node.create_publisher(PointCloud2, '/pbl/perception/cloud', 1)
        self.snapshot = None
        self.last_multiview = None
        self.sequence = multiview.Sequence()
        self.directory = Path(node.declare_parameter('cad_directory', str(Path.home()/'.ros/pbl_cad')).value)
        node.create_service(Trigger, '/pbl/perception/save_cad', self.save)
        node.create_service(Trigger, '/pbl/perception/multiview/save', self.save_multiview)
        self.dual = node.detector == 'cad_dual'
        self.multi_front = node.declare_parameter('multiview_front', False).value
        if not 3 <= node.frames_wanted <= 15:
            raise ValueError('use 3..15 stationary frames for CAD')
        for code in cad.CATALOG:
            cad.model(code)
        if self.dual or self.multi_front:
            path = node.declare_parameter('front_calibration', '').value
            if self.dual or path:
                cal = self.calibration = front_calibration.load(path)
                self.k = np.array(cal['k'])[[0, 4, 2, 5]]
            else:
                self.calibration = None
                self.preview_path = Path(node.declare_parameter('front_preview', '').value)
                cal = json.loads(self.preview_path.read_text())
                self.k = np.asarray(cal['intrinsics'])
            if node.world != cal['parent']:
                raise ValueError('fixed camera requires world frame')
            self.size = tuple(cal['size'])
            self.frames = deque(maxlen=node.frames_wanted*3)
            base = front+'/aligned_depth_to_color/'
            subs = [message_filters.Subscriber(node, typ, base+name, qos_profile=qos_profile_sensor_data)
                    for typ, name in ((Image, 'image_raw'), (CameraInfo, 'camera_info'))]
            self.sync = message_filters.ApproximateTimeSynchronizer(subs, 10, .02)
            self.sync.registerCallback(self.on_front)

    def on_front(self, image, info):
        if (image.header.frame_id != front_calibration.FRONT or info.header.frame_id != image.header.frame_id
                or (image.width, image.height) != self.size or (info.width, info.height) != self.size
                or not np.allclose(np.array(info.k)[[0, 4, 2, 5]], self.k, atol=.1)):
            self.frames.clear()
            self.node.get_logger().error('front camera differs from calibration', throttle_duration_sec=5.)
            return
        try:
            self.frames.append((Time.from_msg(image.header.stamp).nanoseconds*1e-9, depth_metres(image)))
        except ValueError as exc:
            self.node.get_logger().error(str(exc), throttle_duration_sec=5.)

    def reset(self, request, response):
        self.sequence.clear()
        self.snapshot = None
        self.last_multiview = None
        response.success, response.message = True, '다각도 촬영 데이터 초기화 완료'
        return response

    def fixed_burst(self, stamps):
        node = self.node
        pairs = matched_frames(stamps, self.frames, node.get_clock().now().nanoseconds*1e-9,
                               node.max_age, pairs=True)
        tr = node.tf.lookup_transform(node.world, front_calibration.FRONT, Time()).transform
        if self.calibration:
            r, t = verified_pose(self.calibration, tr)
        else:
            q = tr.rotation
            r = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            t = np.array([tr.translation.x, tr.translation.y, tr.translation.z])
        view = cad.View(fuse([d for _, d in pairs]), self.k, r, t)
        if not self.calibration:
            view, _ = scene_alignment.preview(view, self.preview_path)
        return view, [stamp for stamp, _ in pairs]

    def estimate(self, wrist, stamps, debug, *, close=False, stage=None, stamp_ns=None):
        node = self.node
        front = None
        self.snapshot = None
        if self.dual:
            depths = matched_frames(stamps, self.frames, node.get_clock().now().nanoseconds*1e-9, node.max_age)
            try:
                tr = node.tf.lookup_transform(node.world, front_calibration.FRONT, Time()).transform
            except TransformException as exc:
                raise ValueError('missing fixed optical TF') from exc
            rotation, translation = verified_pose(self.calibration, tr)
            front = cad.View(fuse(depths), self.k, rotation, translation)
        if stage:
            if close or self.dual or node.world != 'world':
                raise ValueError('다각도 촬영은 손목 단독 world 모드에서만 가능합니다.')
            if stage == 'finish' and getattr(self, 'multi_front', False):
                try:
                    front, front_stamps = self.fixed_burst(stamps)
                except (TransformException, ValueError, OSError, KeyError) as exc:
                    debug['front_status'] = f'고정 제외 · {exc} · 손목 3시점 유지'
            def capture():
                return self.sequence.capture(stage, wrist, stamps, stamp_ns,
                                             node.params, node.workspace, debug, diagnostic=True)

            if front is None:
                estimates, batch = capture()
            else:
                # Process only immutable depth data off-thread. ROS and the
                # ordered capture sequence stay on the estimator's executor.
                with ThreadPoolExecutor(max_workers=1) as pool:
                    cloud = pool.submit(cad._cloud, front, node.params, node.workspace, {},
                                        min_z=multiview.MIN_SIDE_Z)
                    estimates, batch = capture()
                multiview.fuse_front(front, node.params, node.workspace, debug, estimates,
                                     calibrated=bool(self.calibration), raw=cloud.result())
        else:
            if hasattr(self, 'sequence'):
                self.sequence.clear()
            estimates = cad.detect_cad(wrist, node.params, node.workspace, front, debug, close=close)
        self.snapshot = dict(stamps=stamps, table_z=node.params.table_z, close=close,
                             workspace=list(vars(node.workspace).values()))
        for prefix, view in [('', wrist), ('front_', front)]:
            if view is not None:
                self.snapshot.update({prefix+k: v for k, v in vars(view).items()})
        if stage:
            self.snapshot.update(stage=stage, history_ns=[s.stamp_ns for s in batch])
            if stage == 'finish':
                self.snapshot['quality'] = debug.get('quality', '')
                if front is not None:
                    self.snapshot.update(front_stamps=front_stamps, front_validated=bool(self.calibration))
                for key in ('front_status', 'front_shift', 'angles'):
                    if key in debug:
                        self.snapshot[key] = debug[key]
                if 'registration_error' in debug:
                    self.snapshot['registration_error'] = debug['registration_error']
                else:
                    self.snapshot['shifts_mm'] = debug['shifts']
                    self.snapshot['side_stats'] = debug['side_stats']
                for key, sample in zip(multiview.STAGES, batch[:-1]):
                    self.snapshot.update({key+'_'+k: v for k, v in vars(sample.view).items()})
                    self.snapshot[key+'_stamps'] = sample.stamps
                # One diagnostic copy survives a subsequent close-up. This is
                # never consumed by capture(), registration or object selection.
                self.last_multiview = self.snapshot
        return estimates

    def save(self, request, response):
        return self._save(self.snapshot, response)

    def save_multiview(self, request, response):
        return self._save(self.last_multiview, response)

    def _save(self, snapshot, response):
        if snapshot is None:
            response.message = 'no CAD result to save'
            return response
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory/f'cad_{time.time_ns()}.npz'
            with path.open('xb') as out:
                np.savez_compressed(out, **snapshot)
            response.message = str(path)
            response.success = True
        except OSError as exc:
            response.message = str(exc)
        return response
