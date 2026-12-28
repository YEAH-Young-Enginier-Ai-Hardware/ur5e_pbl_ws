"""ROS adapter for the optional 3D estimator, using aligned depth and CameraInfo."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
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

from . import cad, front_calibration, grasp_obstacles, lower_preview, multiview, scene_alignment, side_box, side_hex
from .geometry import fuse
from .green_screen import fuse_cloth
from .object_node import after_cutoff, aligned_cloth, depth_metres
from .wrist_views import EXTRA, VIEW_RGB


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
    data.view('<u4')[:, 3] = np.choose(view_ids, VIEW_RGB)
    return PointCloud2(header=header, height=1, width=len(data), is_dense=True,
                       fields=[PointField(name=axis, offset=i*4, datatype=PointField.FLOAT32, count=1)
                               for i, axis in enumerate(('x', 'y', 'z', 'rgb'))],
                       point_step=16, row_step=len(data)*16, data=data.tobytes())


def add_stl(markers, header, estimates, table):
    for i, e in enumerate(estimates):
        if not getattr(e, 'cad', None):
            continue
        _, vertices = cad.model(e.code)
        if e.shape == side_hex.SHAPE:
            vertices = side_hex.from_stl(e.code, vertices)
        elif side_box.fitted_pose(e):
            vertices = side_box.from_stl(e.code, side_box.fitted_pose(e), vertices)
        body = Marker(header=header, ns='stl', id=i, type=Marker.TRIANGLE_LIST)
        body.pose.position.x, body.pose.position.y = map(float, e.center[:2])
        body.pose.position.z = float(table + getattr(e, 'floor_info', {}).get('offset_mm', 0.)/1000)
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
        if e.shape == side_hex.SHAPE:
            label.text = f'{e.code} side' + ('?' if e.reason != side_hex.CONFIRMED else '') + ' / no pick'
        elif e.reason == side_box.AMBIGUOUS:
            label.text = f'{e.code} pose? / no pick'
        elif e.shape in side_box.SHAPES:
            label.text = f'{e.code} side' + ('?' if e.reason != side_box.CONFIRMED else '') + ' / no pick'
        markers.markers.append(label)


RECORD_FREE_BYTES = 5e9     # stop recording below this much free disk space, never delete a record


class CadRuntime:
    record_pool = None       # set by __init__ on a live node

    def __init__(self, node, front):
        self.node = node
        self.cloud = node.create_publisher(PointCloud2, '/pbl/perception/cloud', 1)
        self.front_preview = node.create_publisher(PointCloud2, '/pbl/perception/fixed_preview', 1)
        self.snapshot = None
        self.last_multiview = None
        self.sequence = multiview.Sequence()
        self.directory = Path(node.declare_parameter('cad_directory', str(Path.home()/'.ros/pbl_cad')).value)
        # Every check of a scan target above the part, passed or not, for offline replay.
        node.declare_parameter('save_close', True)
        node.declare_parameter('save_scans', True)
        self.record_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='save_cad')
        self.pending_scans = deque()
        node.create_service(Trigger, '/pbl/perception/save_cad', self.save)
        node.create_service(Trigger, '/pbl/perception/multiview/save', self.save_multiview)
        self.dual = node.detector == 'cad_dual'
        self.multi_front = node.declare_parameter('multiview_front', False).value
        if not 3 <= node.frames_wanted <= 15:
            raise ValueError('use 3..15 stationary frames for CAD')
        for code in cad.CATALOG:
            cad.model(code)
            for pose in side_box.poses(code):
                cad.model(code, pose)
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
            if node.cad_green:
                subs.append(message_filters.Subscriber(node, Image, front+'/color/image_raw',
                                                       qos_profile=qos_profile_sensor_data))
            self.sync = message_filters.ApproximateTimeSynchronizer(subs, 10, .034 if node.cad_green else .02)
            self.sync.registerCallback(self.on_front)

    def on_front(self, image, info, colour=None):
        if not after_cutoff(self.node, image, info, colour):
            return
        if (image.header.frame_id != front_calibration.FRONT or info.header.frame_id != image.header.frame_id
                or (image.width, image.height) != self.size or (info.width, info.height) != self.size
                or not np.allclose(np.array(info.k)[[0, 4, 2, 5]], self.k, atol=.1)):
            self.frames.clear()
            self.node.get_logger().error('front camera differs from calibration', throttle_duration_sec=5.)
            return
        try:
            mask = aligned_cloth(image, colour) if self.node.cad_green else None
            self.frames.append((Time.from_msg(image.header.stamp).nanoseconds*1e-9, depth_metres(image), mask))
        except ValueError as exc:
            self.frames.clear()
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
        view = cad.View(fuse([f[1] for f in pairs]), self.k, r, t)
        if node.cad_green:
            view.cloth = fuse_cloth([f[2] for f in pairs])
        if not self.calibration:
            view, _ = scene_alignment.preview(view, self.preview_path)
        return view, [f[0] for f in pairs]

    def estimate(self, wrist, stamps, debug, *, close=False, stage=None, stamp_ns=None, target=None):
        node = self.node
        front = None
        reference = None
        if target is not None:
            from .close_top import scan_reference
            if not close or node.world != 'world':
                raise ValueError('근접 대조에는 world 좌표계의 스캔 대상이 필요합니다.')
            reference = scan_reference(target)
        self.snapshot = None
        if self.dual:
            try:
                front, front_stamps = self.fixed_burst(stamps)
            except TransformException as exc:
                raise ValueError('missing fixed optical TF') from exc
        if stage:
            if close or self.dual or node.world != 'world':
                raise ValueError('다각도 촬영은 손목 단독 world 모드에서만 가능합니다.')
            if stage == 'finish' and getattr(self, 'multi_front', False):
                try:
                    front, front_stamps = self.fixed_burst(stamps)
                except (TransformException, ValueError, OSError, KeyError) as exc:
                    debug['front_status'] = f'고정 제외 · {exc}'
        if front is not None:
            # Keep this exposure available for diagnosis even if the fit raises.
            debug['front_inputs'] = {f'front_{k}': v for k, v in vars(front).items()}
            debug['front_inputs'].update(front_stamps=front_stamps, front_validated=bool(self.calibration))
        if stage:
            def capture():
                return self.sequence.capture(stage, wrist, stamps, stamp_ns,
                                             node.params, node.workspace, debug, diagnostic=True)

            fixed = None
            if front is None:
                estimates, batch = capture()
            else:
                # Process only immutable view data off-thread. ROS and the
                # ordered capture sequence stay on the estimator's executor.
                front_debug = {}
                with ThreadPoolExecutor(max_workers=1) as pool:
                    cloud = pool.submit(cad._cloud, front, node.params, node.workspace, front_debug,
                                        min_z=multiview.MIN_SIDE_Z)
                    estimates, batch = capture()
                fixed = multiview.fuse_front(
                    front, node.params, node.workspace, debug, estimates,
                    calibrated=bool(self.calibration), raw=cloud.result(), floor_plane=front_debug.get('floor_plane'))
            if stage == 'finish':
                estimates = grasp_obstacles.separate(estimates, batch, debug, node.params.table_z)
                lower_preview.collect(estimates, batch, fixed, debug, node.params.table_z, multiview.MIN_SIDE_Z)
        else:
            if hasattr(self, 'sequence'):
                self.sequence.clear()
            vertical = not close and -wrist.rotation[2, 2] >= 0.996194698
            try:
                estimates = cad.detect_cad(wrist, node.params, node.workspace, front, debug,
                                           close=close, top_only=close, reference=reference,
                                           merge_near_surface_for_replay=vertical and front is None,
                                           **({'min_z': multiview.VERTICAL_VIEW_MIN_Z} if vertical else {}))
            except ValueError as exc:
                if reference is not None:
                    self.record_close(self.inputs(stamps, close, reference), wrist, reference, error=str(exc))
                raise
        self.snapshot = self.inputs(stamps, close, reference)
        if wrist.cloth.size:
            counts = f"손목 {debug['cloth_pixels']}"
            if stage == 'finish':
                labels = {'start': '수직 시작', 'left': '좌', 'right': '우', 'finish': '수직 종료',
                          **{k: v.label for k, v in EXTRA.items()}}
                counts = ' / '.join(f'{labels[s.stage]} {s.cloth_pixels}' for s in batch)
                if front is not None and 'cloth_pixels' in front_debug:
                    counts += f" · 고정 {front_debug['cloth_pixels']}"
            self.snapshot['cloth_report'] = '초록 천 마스크 · 높이 필터 후 제외 픽셀 수 · '+counts
        self.snapshot.update(vars(wrist))
        self.snapshot.update(debug.pop('front_inputs', {}))
        if stage:
            self.snapshot.update(stage=stage, stages=[s.stage for s in batch],
                                 history_ns=[s.stamp_ns for s in batch])
            if stage == 'tilt30':
                self.snapshot['followups'] = debug['followups']
            if stage == 'finish':
                self.snapshot['quality'] = debug.get('quality', '')
                if 'lower_cloud' in debug:
                    self.snapshot['lower_points'] = len(debug['lower_cloud'])
                self.snapshot['view_yaw_tolerance_deg'] = cad.VIEW_YAW_TOLERANCE_DEG
                self.snapshot['min_view_overlap'] = cad.MIN_VIEW_OVERLAP
                for key in ('front_status', 'front_shift', 'angles', 'extra_stats',
                            'noise_report', 'obstacle_report'):
                    if key in debug:
                        self.snapshot[key] = debug[key]
                if 'registration_error' in debug:
                    self.snapshot['registration_error'] = debug['registration_error']
                else:
                    self.snapshot['shifts_mm'] = debug['shifts']
                    self.snapshot['side_stats'] = debug['side_stats']
                    self.snapshot['overlap_stats'] = np.asarray(debug['overlap_stats'])
                self.add_history(self.snapshot, batch[:-1])
                # One diagnostic copy survives a subsequent close-up. This is
                # never consumed by capture(), registration or object selection.
                self.last_multiview = self.snapshot
        if reference is not None:
            self.record_close(self.snapshot, wrist, reference, estimates)
        return estimates

    def inputs(self, stamps, close, reference):
        node = self.node
        snapshot = dict(stamps=stamps, table_z=node.params.table_z, close=close, top_only=close,
                        view_tolerance_mm=cad.VIEW_TOLERANCE_MM,
                        stl_tolerance_mm=cad.STL_TOLERANCE_MM,
                        workspace=list(vars(node.workspace).values()))
        if reference is not None:
            snapshot['top_reference'] = json.dumps(reference, allow_nan=False)
        return snapshot

    @staticmethod
    def add_history(snapshot, history):
        for sample in history:
            key = sample.stage + '_'
            snapshot.update({key+k: v for k, v in vars(sample.view).items()})
            snapshot[key+'stamps'] = sample.stamps

    def record_scan(self, report, estimates=(), *, failed_view=None, history=(), stage=None,
                    stamps=(), stamp_ns=None, front_inputs=None):
        """Record one requested scan, including rejected and empty scenes, outside the ROS hot path."""
        if self.record_pool is None:
            return
        try:
            if not self.node.get_parameter('save_scans').value:
                return
            # A multiview record can hold many full-resolution depth arrays.
            while self.pending_scans and self.pending_scans[0].done():
                self.pending_scans.popleft()
            if len(self.pending_scans) >= 2:
                raise RuntimeError('이전 3D 검사 2건 저장 중')
            if failed_view is not None:
                # Sequence.capture clears its state on failure. Use only this attempt's views.
                record = dict(self.inputs(stamps, False, None), **vars(failed_view))
                if front_inputs:
                    record.update(front_inputs)
                if stage:
                    record.update(stage=stage, stages=[s.stage for s in history]+[stage],
                                  history_ns=[s.stamp_ns for s in history]+[stamp_ns])
                    self.add_history(record, history)
                error = report
            else:
                record = dict(self.snapshot)
                error = record.get('registration_error', '')
            objects = [dict(code=e.code, shape=e.shape, ok=bool(e.ok), reason=e.reason,
                            center=e.center, yaw=e.yaw, grip=e.grip, num_points=e.num_points,
                            length=e.length, width=e.width, height=e.height, fit=cad.fit_metrics(e),
                            floor=getattr(e, 'floor_info', None), consensus=getattr(e, 'consensus', None),
                            extra=getattr(e, 'extra', None)) for e in estimates]
            accepted = sum(obj['ok'] for obj in objects)
            result = dict(report=report, error=error, objects=objects, accepted=accepted,
                          detector=self.node.detector, params=vars(self.node.params))
            record['scan_result'] = json.dumps(result, ensure_ascii=False, default=lambda v: np.asarray(v).tolist())
            now = time.time_ns()
            date = time.strftime('%Y%m%d_%H%M%S', time.localtime(now//10**9))
            kind = 'multi' if 'stage' in record else 'single'
            status = 'error' if error else f'{accepted}of{len(objects)}'
            path = self.directory/'scans'/f'scan_{date}_{now % 10**9:09d}_{kind}_{status}.npz'
            self.pending_scans.append(self.record_pool.submit(self._write_record, path, record, '3D 검사'))
        except Exception as exc:
            self.node.get_logger().warning(f'3D 검사 자동 저장 실패 · {exc}')

    def record_close(self, snapshot, wrist, reference, estimates=(), error=''):
        """Queue one close check for writing. A failure here never reaches the detection."""
        if self.record_pool is None:
            return
        try:
            if not self.node.get_parameter('save_close').value:
                return
            result = dict(ok=False, reason=error, summary='')
            for e in estimates:
                if hasattr(e, 'close'):
                    result = dict(ok=bool(e.ok), reason=e.reason, summary=cad.close_summary(e),
                                  code=e.code, shape=e.shape, center=e.center, yaw=e.yaw, close=e.close)
                    break
            now = time.time()
            name = f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}_{int(now*1000) % 1000:03d}_{reference['code']}"
            record = dict(snapshot, **vars(wrist),
                          close_result=json.dumps(result, ensure_ascii=False, default=lambda v: np.asarray(v).tolist()))
            self.record_pool.submit(self._write_record, self.directory/'close'/f'close_{name}.npz', record)
        except Exception as exc:
            self.node.get_logger().warning(f'근접 촬영 자동 저장 실패 · {exc}')

    def _write_record(self, path, record, kind='근접 촬영'):
        partial = path.with_suffix('.part')
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(path.parent).free < RECORD_FREE_BYTES:
                raise OSError(f'디스크 여유 {RECORD_FREE_BYTES/1e9:.0f} GB 미만')
            with partial.open('xb') as out:
                np.savez_compressed(out, **record)
            os.replace(partial, path)       # a file with the final name is always complete
            self.node.get_logger().info(f'{kind} 자동 저장 · {path}')
        except Exception as exc:
            partial.unlink(missing_ok=True)
            self.node.get_logger().warning(f'{kind} 자동 저장 실패 · {exc}')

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
