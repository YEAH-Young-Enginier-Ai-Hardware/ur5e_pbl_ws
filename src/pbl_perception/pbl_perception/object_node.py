"""ROS 2 node: aligned depth (and optional 2D detections) -> objects on the staging table.

Parameter ``detector`` picks the method:
  depth  (default) objects are found from depth alone (segmentation.py). No labels.
  cad_wrist / cad_dual  fit upright objects and detect side-lying hexagons and boxes.
  green  aligned colour outlines against a green cloth, with depth verification.
  boxes  2D boxes from ``detections_topic`` select the objects (geometry.py).

Input
  depth_topic        sensor_msgs/Image, depth aligned to colour (16UC1 mm or 32FC1 m)
  info_topic         sensor_msgs/CameraInfo of that depth image
  detections_topic   (boxes only) vision_msgs/Detection2DArray in the colour image.
                     class_id is box | cylinder | hex for objects and label_N |
                     label_H | label_F for stickers. The simulator publishes
                     ground-truth boxes here; a YOLO node publishes the same
                     classes on the real robot.
Output
  /pbl/objects            pbl_interfaces/DetectedObjectArray (world frame)
  /pbl/objects/markers    visualization_msgs/MarkerArray
  /pbl/perception/debug_image  sensor_msgs/Image (bgr8), when debug_image is true.
                          Left: live colour image with the last detection drawn
                          on it. Right: the depth processing of the last detection
                          (height map, removed edges, top faces). Second row (when
                          front_view is true): the fixed mast camera with the
                          sticker detections, whole and zoomed on the inspection
                          area, and the pick demo's /pbl/labels/status line.
                          Top right: the pick demo's /pbl/refill signal for the
                          operator (green REFILL OK / red WAIT), once it publishes.
                          See debug_view.py.
Service
  /pbl/perception/begin_capture  Start a fresh RGB-D window at the settled robot pose.
  /pbl/perception/detect_close  Wrist-only CAD, local support check and a stamped
                                JSON report for the vertical task.
  /pbl/perception/detect  std_srvs/Trigger. Hold the camera still (e.g. at the
                          scan pose) and call it; it fuses the newest frames that
                          share one camera pose.
"""
from collections import deque
import json
import math
import time

import cv2
import message_filters
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from pbl_interfaces.msg import DetectedObject, DetectedObjectArray
from pbl_interfaces.srv import VerifyTop
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, ColorRGBA, Header, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray
from vision_msgs.msg import BoundingBox2D, Detection2DArray

from . import debug_view
from .depth_noise import d435_like
from .geometry import Params, estimate_all, fuse
from .green_screen import cloth_mask, detect_green, fuse_cloth
from .segmentation import Workspace, detect_objects, world_points
from .wrist_views import EXTRA, POSITION_TOLERANCE, WIDE

LABEL_COLORS = {'N': (.15, .45, .9), 'H': (.95, .55, .1), 'F': (.9, .2, .2), '': (.6, .6, .6)}
# Without a label (depth detector) markers are coloured by shape instead.
SHAPE_COLORS = {'box': (.3, .75, .95), 'cylinder': (.95, .8, .2), 'hex': (.4, .85, .4)}


def after_cutoff(node, *messages):
    """The synchronizer can deliver an old RGB exposure paired with newer depth."""
    cutoff = getattr(node, 'capture_after_ns', None)
    return cutoff is None or all(Time.from_msg(msg.header.stamp).nanoseconds > cutoff
                                 for msg in messages if msg is not None)


def rotation_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


BURST_PERIOD = .12      # s per fused frame, longest still burst. Only virtual_estimator.py changes it.


class StillBurstError(ValueError):
    """Too few fresh, still wrist depth frames. Raised before any frame is used."""


def colour_bgr(image):
    if image.encoding not in ('rgb8', 'bgr8'):
        raise ValueError(f'Unsupported colour encoding {image.encoding}')
    rows = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.step)
    pixels = rows[:, :image.width * 3].reshape(image.height, image.width, 3)
    return np.ascontiguousarray(pixels[..., ::-1] if image.encoding == 'rgb8' else pixels)


def aligned_cloth(image, colour):
    if (colour is None or (colour.width, colour.height) != (image.width, image.height)
            or colour.header.frame_id != image.header.frame_id
            or abs((Time.from_msg(colour.header.stamp)-Time.from_msg(image.header.stamp)).nanoseconds) > 34_000_000):
        raise ValueError('CAD requires synchronised RGB and aligned depth in the same optical frame and size')
    return cloth_mask(colour_bgr(colour))


def depth_metres(image):
    if image.encoding == '16UC1':
        dtype, scale = ('>u2' if image.is_bigendian else '<u2'), .001
    elif image.encoding == '32FC1':
        dtype, scale = ('>f4' if image.is_bigendian else '<f4'), 1.
    else:
        raise ValueError(f'Unsupported depth encoding {image.encoding}')
    item = np.dtype(dtype).itemsize
    rows = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.step)
    values = rows[:, :image.width * item].copy().view(dtype).reshape(image.height, image.width)
    depth = values.astype(np.float32) * scale
    depth[~np.isfinite(depth)] = 0
    return depth


class ObjectEstimator(Node):
    def __init__(self):
        super().__init__('pbl_object_estimator')
        declare = self.declare_parameter
        self.world = declare('world_frame', 'world').value
        depth_topic = declare('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw').value
        info_topic = declare('info_topic', '/camera/camera/aligned_depth_to_color/camera_info').value
        boxes_topic = declare('detections_topic', '/pbl/detections_2d').value
        self.frames_wanted = int(declare('frames', 5).value)
        self.max_age = float(declare('max_age', 1.5).value)
        self.max_motion = float(declare('max_camera_motion', .002).value)
        defaults = Params()
        self.params = Params(**{
            name: type(value)(declare(name, value).value)
            for name, value in vars(defaults).items()})
        self.noise = bool(declare('sim_depth_noise', False).value)
        self.rng = np.random.default_rng(int(declare('noise_seed', 0).value))
        rate = float(declare('publish_rate', 0.).value)
        self.detector = declare('detector', 'depth').value
        if self.detector not in ('depth', 'green', 'boxes', 'cad_wrist', 'cad_dual'):
            raise ValueError(f"Unknown detector {self.detector!r}")
        self.workspace = Workspace(*declare('workspace', list(vars(Workspace()).values())).value)
        colour_topic = declare('color_topic', '/camera/camera/color/image_raw').value
        self.debug_image = bool(declare('debug_image', True).value)
        self.camera_overlay = bool(declare('camera_overlay', True).value)
        # Drawn on the debug image only. The task decides what it may grasp.
        self.supply_area = tuple(declare('supply_area', [.48, .83, -.25, .25]).value)
        self.last = None  # last detection, for the debug image
        self.front_view = self.debug_image and bool(declare('front_view', True).value)
        front = declare('front_namespace', '/front_camera/camera').value
        front_boxes = declare('front_detections_topic', '/front_camera/detections_2d').value
        # Where the pick demo holds objects for label reading (its inspection_centre).
        self.zoom_point = np.array(declare('front_zoom_point', [.84, 0., .30]).value, float)
        self.front = dict(colour=None, info=None, boxes=None, status='')

        self.cad_green = self.detector.startswith('cad_') and bool(declare('cad_green_screen', False).value)
        self.scan_floor = self.detector.startswith('cad_') and bool(declare('cad_local_floor', self.cad_green).value)
        sync_rgb = self.detector == 'green' or self.cad_green
        if self.detector.startswith('cad_'):
            from .cad_runtime import CadRuntime
            self.cad = CadRuntime(self, front)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.frames = deque(maxlen=max(3 * self.frames_wanted, 10))
        subscribers = [
            message_filters.Subscriber(self, Image, depth_topic, qos_profile=qos_profile_sensor_data),
            message_filters.Subscriber(self, CameraInfo, info_topic, qos_profile=qos_profile_sensor_data),
        ]
        if self.detector == 'boxes':
            subscribers.append(message_filters.Subscriber(
                self, Detection2DArray, boxes_topic, qos_profile=qos_profile_sensor_data))
        if sync_rgb:
            colour_sub = message_filters.Subscriber(self, Image, colour_topic, qos_profile=qos_profile_sensor_data)
            subscribers.append(colour_sub)
        # Pair RGB with the nearest aligned depth exposure (15 Hz on the wrist).
        self.sync = message_filters.ApproximateTimeSynchronizer(
            subscribers, 10, .034 if sync_rgb else .02)
        if sync_rgb:
            self.sync.registerCallback(lambda d, info, rgb: self.on_frame(d, info, colour=rgb))
        else:
            self.sync.registerCallback(self.on_frame)
        self.objects = self.create_publisher(DetectedObjectArray, '/pbl/objects', 10)
        self.markers = self.create_publisher(MarkerArray, '/pbl/objects/markers', 10)
        self.create_service(Trigger, '/pbl/perception/begin_capture', self.begin_capture)
        self.create_service(Trigger, '/pbl/perception/detect', self.on_detect)
        if self.detector == 'cad_wrist':
            from functools import partial
            from .multiview import STAGES
            for stage in (*STAGES, *EXTRA):
                self.create_service(Trigger, '/pbl/perception/multiview/'+stage,
                                    partial(self.on_detect, stage=stage))
            # Dedicated entry point lets the panel detect an older estimator
            # before leaving the wide view. The capture history still starts at "start".
            self.create_service(Trigger, '/pbl/perception/multiview/start_585',
                                partial(self.on_detect, stage='start_585'))
            self.create_service(Trigger, '/pbl/perception/multiview/reset', self.cad.reset)
            # A distinct endpoint lets the real task detect an old estimator before approaching.
            for service in ('detect_close', 'detect_close_top'):
                self.create_service(Trigger, '/pbl/perception/'+service,
                                    partial(self.on_detect, close=True))
            self.create_service(VerifyTop, '/pbl/perception/verify_top',
                                lambda req, res: self.on_detect(req, res, close=True, target=req.target))
            self.create_service(VerifyTop, '/pbl/perception/verify_buffer_top', self.verify_buffer_top)
        if self.debug_image:
            self.debug_pub = self.create_publisher(Image, '/pbl/perception/debug_image', 2)
            # Sticker YOLO boxes published by the real task, per processed frame.
            self.yolo = dict(front=None, wrist=None)
            # The frame each sticker decision used, kept until the next decision.
            self.yolo_frames = dict(wrist=None, front=None)
            for name in self.yolo:
                self.create_subscription(
                    Detection2DArray, f'/pbl/sticker_yolo/{name}',
                    lambda message, name=name: self.yolo.__setitem__(name, (time.monotonic(), message)), 10)
                self.create_subscription(
                    Image, f'/pbl/sticker_yolo/{name}/image',
                    lambda message, name=name: self.yolo_frames.__setitem__(name, (time.monotonic(), message)), 1)
            self.refill = None   # pick demo's refill signal (None: not running)
            self.create_subscription(Bool, '/pbl/refill', lambda message: setattr(self, 'refill', message.data),
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            if sync_rgb:
                colour_sub.registerCallback(self.on_colour)
            else:
                self.create_subscription(Image, colour_topic, self.on_colour, qos_profile_sensor_data)
        if self.front_view:
            keep = lambda key: lambda message: self.front.__setitem__(key, message)
            self.create_subscription(Image, f'{front}/color/image_raw', keep('colour'), qos_profile_sensor_data)
            self.create_subscription(CameraInfo, f'{front}/color/camera_info', keep('info'),
                                     qos_profile_sensor_data)
            self.create_subscription(Detection2DArray, front_boxes, keep('boxes'), qos_profile_sensor_data)
            self.create_subscription(String, '/pbl/labels/status',
                                     lambda message: self.front.__setitem__('status', message.data), 10)
        if rate > 0:
            self.create_timer(1 / rate, self.on_timer)
        inputs = depth_topic + (f' and {boxes_topic}' if self.detector == 'boxes' else '')
        if sync_rgb:
            inputs += f' and {colour_topic}'
        if self.detector.startswith('cad_'):
            self.get_logger().info(f'CAD green mask={self.cad_green}, scan local floor={self.scan_floor}')
        self.get_logger().info(
            f'Detector "{self.detector}". Waiting for {inputs}. Call /pbl/perception/detect '
            f'({self.frames_wanted}-frame fusion{", simulated D435 noise" if self.noise else ""}).')

    def begin_capture(self, request, response):
        # Leave verified earlier views in the multiview sequence intact.
        self.capture_after_ns = self.get_clock().now().nanoseconds
        self.frames.clear()
        fixed = getattr(getattr(self, 'cad', None), 'frames', None)
        if fixed is not None:
            fixed.clear()
        response.success = True
        response.message = str(self.capture_after_ns)
        return response

    def on_frame(self, image, info, boxes=None, colour=None):
        if not after_cutoff(self, image, info, colour, boxes):
            return
        try:
            depth = depth_metres(image)
            mask = None
            if getattr(self, 'cad_green', False):
                mask = aligned_cloth(image, colour)
                colour = None  # retain the mask only, not a second full-resolution video buffer
            bgr = colour_bgr(colour) if colour is not None else None
            if colour is not None and (bgr.shape[:2] != depth.shape or
                                       colour.header.frame_id != image.header.frame_id):
                raise ValueError('Colour and aligned depth must have the same resolution and optical frame')
        except ValueError as error:
            if getattr(self, 'cad_green', False):
                self.frames.clear()
            self.get_logger().error(str(error), throttle_duration_sec=5.)
            return
        if (image.width, image.height) != (info.width, info.height):
            self.get_logger().error('Depth and CameraInfo sizes differ', throttle_duration_sec=5.)
            return
        if getattr(self, 'detector', '').startswith('cad_') and (
                info.header.frame_id != image.header.frame_id or image.header.frame_id != 'camera_color_optical_frame'):
            self.frames.clear()
            self.get_logger().error('unexpected wrist optical frame', throttle_duration_sec=5.)
            return
        if self.noise:
            depth = d435_like(depth, self.rng)
        detections = []
        for detection in (boxes.detections if boxes is not None else []):
            if not detection.results:
                continue
            best = max(detection.results, key=lambda r: r.hypothesis.score).hypothesis
            box = detection.bbox
            cx, cy = box.center.position.x, box.center.position.y
            detections.append((best.class_id, best.score, (
                cx - box.size_x / 2, cy - box.size_y / 2, cx + box.size_x / 2, cy + box.size_y / 2)))
        k = info.k
        intrinsics = (k[0], k[4], k[2], k[5])
        if self.frames and (self.frames[-1]['depth'].shape != depth.shape or
                            self.frames[-1]['intrinsics'] != intrinsics or
                            self.frames[-1]['header'].frame_id != image.header.frame_id):
            # Never fuse frames or display an overlay from a previous camera profile.
            self.frames.clear()
            self.last = None
        self.frames.append(dict(header=image.header, depth=depth, colour=bgr, detections=detections,
                                intrinsics=intrinsics, cloth=mask))

    def capture(self):
        now = self.get_clock().now()
        reference, chosen, stamps, masks = None, [], [], []
        for frame in reversed(self.frames):
            stamp = Time.from_msg(frame['header'].stamp)
            if (now - stamp).nanoseconds * 1e-9 > self.max_age:
                break
            source = frame['header'].frame_id
            if not self.tf.can_transform(self.world, source, stamp):
                continue
            pose = self.tf.lookup_transform(self.world, source, stamp).transform
            rotation = rotation_matrix(pose.rotation)
            translation = np.array([pose.translation.x, pose.translation.y, pose.translation.z])
            if reference is None:
                reference = (frame, rotation, translation)
            else:
                moved = np.linalg.norm(translation - reference[2])
                turned = math.acos(np.clip((np.trace(rotation.T @ reference[1]) - 1) / 2, -1, 1))
                # Rotation is converted to its displacement on a table about 0.7 m away.
                if moved > self.max_motion or turned * .7 > self.max_motion:
                    break  # camera moved; older frames show another view
            chosen.append(frame['depth'])
            if getattr(self, 'cad_green', False):
                masks.append(frame['cloth'])
            stamps.append(stamp.nanoseconds*1e-9)
            if len(chosen) == self.frames_wanted:
                break
        if reference is None:
            if self.detector == 'green' or getattr(self, 'cad_green', False):
                raise ValueError('No fresh aligned colour/depth pair with camera TF. Check both wrist streams')
            raise ValueError('No fresh depth frame with a camera TF. '
                             'Is the camera publishing and the robot still?')
        frame, rotation, translation = reference
        if self.detector.startswith('cad_'):
            if (len(set(stamps)) != self.frames_wanted or max(stamps) > now.nanoseconds*1e-9+.05 or
                    max(stamps)-min(stamps) > BURST_PERIOD*self.frames_wanted):
                raise StillBurstError('need a fresh stationary wrist depth burst')
            frame = dict(frame, stamps=stamps)
            if masks:
                frame['cloth'] = fuse_cloth(masks)
        depth = fuse(chosen) if len(chosen) > 1 else chosen[0]
        return frame, depth, rotation, translation, len(chosen)

    def run(self, *, close=False, stage=None, target=None, periodic=False):
        if self.detector.startswith('cad_'):
            self.cad.snapshot = None
        frame, depth, rotation, translation, used = self.capture()
        if stage == 'start_585':
            if not np.linalg.norm(translation-WIDE) <= POSITION_TOLERANCE:
                raise ValueError('다각도 촬영은 585 mm 수직 스캔에서 시작하세요.')
            stage = 'start'
        debug = {}
        if self.detector.startswith('cad_'):
            from .cad import View
            view = View(depth, frame['intrinsics'], rotation, translation,
                        scan_floor=getattr(self, 'scan_floor', False))
            if frame.get('cloth') is not None:
                view.cloth = frame['cloth']
            stamp_ns = Time.from_msg(frame['header'].stamp).nanoseconds
            history = tuple(self.cad.sequence.samples) if stage and stage != 'start' else ()
            try:
                estimates = self.cad.estimate(view, frame['stamps'], debug, close=close, stage=stage,
                                              target=target, stamp_ns=stamp_ns)
            except ValueError as error:
                if not close and not periodic:
                    self.cad.record_scan(str(error), failed_view=view, stage=stage, history=history,
                                         stamps=frame['stamps'], stamp_ns=stamp_ns,
                                         front_inputs=debug.get('front_inputs'))
                raise
        elif self.detector == 'depth':
            estimates = detect_objects(depth, frame['intrinsics'], rotation, translation,
                                       self.params, self.workspace, debug)
        elif self.detector == 'green':
            estimates = detect_green(depth, frame['colour'], frame['intrinsics'], rotation, translation,
                                     self.params, self.workspace, debug)
        else:
            estimates = estimate_all(depth, frame['intrinsics'], rotation, translation,
                                     frame['detections'], self.params)
            height = world_points(depth, frame['intrinsics'], rotation, translation)[..., 2] - self.params.table_z
            height = np.where(depth > 0, height, 0.)
            debug = dict(height=height, above=height > self.params.min_height,
                         steep=np.zeros(depth.shape, bool), threshold=0.)
        if self.debug_image:
            self.last = dict(estimates=estimates, debug=debug, used=used, time=time.monotonic())
        header = Header(stamp=frame['header'].stamp, frame_id=self.world)
        self.objects.publish(DetectedObjectArray(header=header, objects=[self.to_message(e) for e in estimates]))
        if self.detector.startswith('cad_'):
            from .cad_runtime import add_stl, cloud_message
            from .lower_preview import display_cloud
            markers = self.to_markers(header, estimates if close else [])
            if not close:
                add_stl(markers, header, estimates, self.params.table_z)
            extra = debug.pop('front_unshared', None)
            if extra is not None and hasattr(self.cad, 'front_preview'):
                self.cad.front_preview.publish(cloud_message(header, extra, np.full(len(extra), 3)))
            points, ids = display_cloud(debug)
            self.cad.cloud.publish(cloud_message(header, points, ids))
            if not periodic and not close and stage in (None, 'finish'):
                self.cad.snapshot.update(scan_cloud=points, scan_view_ids=ids)
                if extra is not None:
                    self.cad.snapshot['scan_front_unshared'] = extra
            for key in ('cloud', 'view_ids', 'lower_cloud', 'lower_view_ids'):
                debug.pop(key, None)
        else:
            markers = self.to_markers(header, estimates)
        self.markers.publish(markers)
        return estimates, used, header

    def verify_buffer_top(self, request, response):
        request.target.reason = 'buffer_repick'
        return self.on_detect(request, response, close=True, target=request.target)

    def on_detect(self, request, response, *, close=False, stage=None, target=None):
        try:
            estimates, used, header = self.run(close=close, stage=stage, target=target)
            if stage == 'start_585':
                stage = 'start'
        except ValueError as error:
            # A missing still burst fails before any view is used. Keep the
            # multi-view sequence so the caller may retry the same stage at rest.
            if stage and not isinstance(error, StillBurstError):
                self.cad.sequence.clear()
            response.success, response.message = False, str(error)
            self.get_logger().warning(response.message)
            return response
        lines = [self.describe(e) for e in estimates]
        registration_error = ''
        if self.detector.startswith('cad_'):
            from .cad import MIN_VIEW_OVERLAP, STL_TOLERANCE_MM, VIEW_TOLERANCE_MM, summary
            lines.insert(0, '3D '+self.detector)
            if self.cad.snapshot and 'cloth_report' in self.cad.snapshot:
                lines.append('3D '+self.cad.snapshot['cloth_report'])
            if stage == 'tilt30':
                plan = self.cad.snapshot['followups']
                lines.append('3D 30° 예비 판정 · 추가 촬영 ' +
                             (' / '.join(EXTRA[key].label for key in plan) or '없음'))
            if stage == 'finish':
                snapshot = self.cad.snapshot
                lines.append(f'3D 정합 한도 {VIEW_TOLERANCE_MM:g} mm · 손목·고정 ICP, 중심 XY·윗면 Z'
                             f" · 시점 간 물체 회전 한도 {snapshot['view_yaw_tolerance_deg']:g}°")
                lines.append(f'3D STL 표면 거리 기준 {STL_TOLERANCE_MM:g} mm · 중앙값, 전체·시점별·상부 일치율')
                lines.append(f'3D 공통 표면 · 수직 기준 {VIEW_TOLERANCE_MM:g} mm 이내 {MIN_VIEW_OVERLAP:.0%} 이상')
                if snapshot['quality']:
                    lines.append('3D '+snapshot['quality'])
                registration_error = snapshot.get('registration_error', '')
                if registration_error:
                    lines.append('3D 정합 보류 · '+registration_error+' · 원본 점군만 표시 · 파지 차단')
                    if 'front_status' in snapshot:
                        lines.append('3D '+snapshot['front_status'])
                else:
                    shifts = snapshot['shifts_mm']
                    labels = {'left': '좌', 'right': '우', **{k: v.label for k, v in EXTRA.items()}}
                    for key, (overlap, fine) in zip(snapshot['stages'][1:-1], snapshot['overlap_stats']):
                        lines.append(f'3D {labels[key]} · ICP 직후 공통 영역 · '
                                     f'{VIEW_TOLERANCE_MM:g} mm 이내 {overlap:.1%} · 5 mm 이내 {fine:.1%}')
                    if 'angles' in snapshot:
                        lines.append('3D 좌 / 우 회전 보정 ' + ' / '.join(f'{v:.2f}°' for v in snapshot['angles']))
                    if 'front_status' in snapshot:
                        lines.append('3D '+snapshot['front_status'])
                    if snapshot.get('lower_points'):
                        lines.append(f"3D 하단 실측점 {snapshot['lower_points']:,}개 추가 · 화면 표시 전용")
                    lines.extend('3D '+line for line in snapshot.get('extra_stats', ()))
                    if 'noise_report' in snapshot:
                        lines.append('3D '+snapshot['noise_report'])
                    if 'obstacle_report' in snapshot:
                        lines.append('3D '+snapshot['obstacle_report'])
                    lines.append('3D 다각도 정합 · 수직 / 좌 / 우 · ICP 이동량(mm) ' +
                                 ' / '.join(f'{np.linalg.norm(v):.2f}' for v in shifts))
                    for name, (median, matched, removed) in zip(('좌', '우'), snapshot['side_stats']):
                        lines.append(f'3D {name} · 수직 기준 거리 중앙값 {median:.2f} mm · '
                                     f'5 mm 이내 {matched:.1%} · 미확인 {removed:.0f}점 분리')
            lines.extend('3D '+summary(e) for e in estimates if getattr(e, 'cad', None))
        if close:
            from .cad import close_summary
            lines.extend('3D close '+close_summary(e) for e in estimates if hasattr(e, 'close'))
        accepted = sum(e.ok for e in estimates)
        response.success = True
        response.message = f'{accepted}/{len(estimates)} objects accepted ({used} frames fused)\n' + '\n'.join(lines)
        self.get_logger().info(response.message)
        if self.detector.startswith('cad_') and not close and stage in (None, 'finish'):
            self.cad.record_scan(response.message, estimates)
        if close or stage:
            from .cad import fit_metrics
            # Bind each dedicated response to its exact exposure and scan session.
            entries = [dict(code=e.code, accepted=bool(e.ok), fit=fit_metrics(e), extra=getattr(e, 'extra', None),
                            consensus=getattr(e, 'consensus', None),
                            close=getattr(e, 'close', None), floor=getattr(e, 'floor_info', None))
                       for e in estimates]
            response.message = json.dumps(dict(report=response.message, entries=entries,
                                                registration_error=registration_error,
                                                followups=self.cad.snapshot.get('followups'),
                                                stages=self.cad.snapshot.get('stages'),
                                                stage=stage, history_ns=self.cad.snapshot.get('history_ns', []),
                                                oldest_ns=int(min(self.cad.snapshot['stamps'])*1e9),
                                                stamp_ns=Time.from_msg(header.stamp).nanoseconds),
                                          allow_nan=False)
        return response

    def on_colour(self, image):
        """Publish the debug image: live camera + last detection, and the depth processing."""
        if self.debug_pub.get_subscription_count() == 0 or not self.frames:
            return
        try:
            colour = colour_bgr(image)
        except ValueError as error:
            self.get_logger().error(str(error), throttle_duration_sec=5.)
            return
        source = image.header.frame_id
        stamp = Time.from_msg(image.header.stamp)
        if not self.tf.can_transform(self.world, source, stamp):
            stamp = Time()  # latest available
            if not self.tf.can_transform(self.world, source, stamp):
                return
        pose = self.tf.lookup_transform(self.world, source, stamp).transform
        rotation = rotation_matrix(pose.rotation)
        translation = np.array([pose.translation.x, pose.translation.y, pose.translation.z])
        # Only the monitor is reduced. Keep all measurements on the aligned grid.
        frame = self.frames[-1]
        if colour.shape[:2] != frame['depth'].shape:
            return
        size = (image.width, image.height)
        intrinsics = frame['intrinsics']
        if image.width > 640 and image.width * 9 == image.height * 16:
            size = (640, 360)
            colour = cv2.resize(colour, size, interpolation=cv2.INTER_AREA)
            intrinsics = np.asarray(intrinsics) * (size[0] / image.width)
        last = self.last
        if last is None:
            title = 'camera (live) - no detection yet, call /pbl/perception/detect'
            # Until the first detection: the live depth, so a missing or wrong depth stream shows.
            depth = cv2.resize(frame['depth'], size, interpolation=cv2.INTER_NEAREST)
            right = debug_view.live_height_panel(depth, intrinsics, rotation, translation,
                                                 self.params.table_z,
                                                 'depth (live) - processing shown after /pbl/perception/detect')
            estimates = []
        else:
            estimates = last['estimates']
            accepted = sum(e.ok for e in estimates)
            title = (f'camera (live) - last detect {time.monotonic() - last["time"]:.0f} s ago: '
                     f'{accepted}/{len(estimates)} accepted')
            if 'panel' not in last:
                last['panel'] = debug_view.cv_panel(last['debug'], estimates, (
                    f'depth processing at last detect ({self.detector}, {last["used"]} frames fused'
                    f'{", sim D435 noise" if self.noise else ""})'), size=size)
            right = last['panel']
        left = colour
        if self.camera_overlay:
            left = debug_view.camera_panel(colour, estimates, intrinsics, rotation, translation,
                                           self.workspace, self.params.table_z, title,
                                           supply=getattr(self, 'supply_area', None))
            debug_view.draw_yolo(left, self.yolo_boxes('wrist'), left.shape[1] / image.width)
        both = np.hstack((left, right))
        if self.front_view:
            both = np.vstack((both, self.front_row((left.shape[1], left.shape[0]))))
        row = self.yolo_row((left.shape[1], left.shape[0]))
        if row is not None and row.shape[1] == both.shape[1]:
            both = np.vstack((both, row))
        if self.refill is not None:
            debug_view.refill_badge(both, self.refill)
        both = np.ascontiguousarray(both)
        self.debug_pub.publish(Image(header=image.header, height=both.shape[0], width=both.shape[1],
                                     encoding='bgr8', step=both.shape[1] * 3, data=both.tobytes()))

    def front_row(self, size):
        front = self.front
        if front['colour'] is None:
            half = debug_view.placeholder((size[1], size[0], 3), ['fixed camera: waiting for',
                                                                    '/front_camera/camera/color/image_raw'])
            return np.hstack((half, half))
        try:
            colour = colour_bgr(front['colour'])
        except ValueError as error:
            self.get_logger().error(str(error), throttle_duration_sec=5.)
            return np.zeros((size[1], 2 * size[0], 3), np.uint8)
        stickers = []
        boxes = front['boxes']
        if self.camera_overlay and boxes is not None:
            for detection in boxes.detections:
                if detection.results:
                    best = max(detection.results, key=lambda r: r.hypothesis.score).hypothesis
                    c, w, h = detection.bbox.center.position, detection.bbox.size_x, detection.bbox.size_y
                    stickers.append((best.class_id, best.score, (c.x - w / 2, c.y - h / 2, c.x + w / 2, c.y + h / 2)))
        return debug_view.front_panel(colour, stickers, self.zoom_pixel(front['colour'].header.frame_id),
                                      size, front['status'], overlay=self.camera_overlay,
                                      yolo=self.yolo_boxes('front'))

    def yolo_row(self, size):
        """Last sticker YOLO evidence frames (wrist close top | front90), or None before the first."""
        frames = getattr(self, 'yolo_frames', {})
        if not any(frames.values()):
            return None
        panels = []
        for name, title in (('wrist', 'wrist close top'), ('front', 'front90')):
            entry = frames.get(name)
            if entry is None:
                panels.append(debug_view.placeholder((size[1], size[0], 3), [f'sticker YOLO {title}:',
                                                                             'no decision yet']))
                continue
            try:
                panels.append(debug_view.letterbox(colour_bgr(entry[1]), size,
                                                   f'last YOLO decision {time.monotonic() - entry[0]:.0f} s ago'))
            except ValueError as error:
                self.get_logger().error(str(error), throttle_duration_sec=5.)
                panels.append(np.zeros((size[1], size[0], 3), np.uint8))
        return np.hstack(panels)

    def yolo_boxes(self, name, max_age=3.):
        """Recent sticker YOLO boxes: [(class, score, xyxy, drop reason or '')]."""
        entry = getattr(self, 'yolo', {}).get(name)
        if entry is None or time.monotonic() - entry[0] > max_age:
            return []
        boxes = []
        for detection in entry[1].detections:
            if not detection.results:
                continue
            best = max(detection.results, key=lambda r: r.hypothesis.score).hypothesis
            c, w, h = detection.bbox.center.position, detection.bbox.size_x, detection.bbox.size_y
            boxes.append((best.class_id, best.score, (c.x - w / 2, c.y - h / 2, c.x + w / 2, c.y + h / 2),
                          detection.id))
        return boxes

    def zoom_pixel(self, frame):
        """Pixel of the inspection point in the fixed camera, or None."""
        info = self.front['info']
        if info is None or not self.tf.can_transform(frame, self.world, Time()):
            return None
        pose = self.tf.lookup_transform(self.world, frame, Time()).transform
        rotation = rotation_matrix(pose.rotation)
        translation = np.array([pose.translation.x, pose.translation.y, pose.translation.z])
        k = info.k
        return debug_view.project([self.zoom_point], (k[0], k[4], k[2], k[5]), rotation, translation)[0]

    def on_timer(self):
        try:
            self.run(periodic=True)
        except ValueError as error:
            self.get_logger().debug(str(error))

    @staticmethod
    def describe(e):
        if not e.ok:
            return f'  {e.shape:8s} REJECTED: {e.reason} (closest {e.code or "-"})'
        return (f'  {e.code} {e.label or "-"}  top=({e.center[0]:.3f}, {e.center[1]:.3f}, {e.center[2]:.3f}) m'
                f'  yaw={math.degrees(e.yaw):+6.1f} deg  grip={e.grip * 1000:.0f} mm'
                f'  measured {e.length * 1000:.0f}x{e.width * 1000:.0f}x{e.height * 1000:.0f} mm')

    @staticmethod
    def to_message(e):
        message = DetectedObject(
            code=e.code, shape=e.shape, label=e.label, label_score=float(e.label_score),
            yaw_symmetry=float(e.symmetry), length=float(e.length), width=float(e.width),
            height=float(e.height), grasp_width=float(e.grip), accepted=bool(e.ok),
            match_error=float(min(e.match_error, 1e6)), reason=e.reason, num_points=e.num_points)
        message.pose.position.x, message.pose.position.y, message.pose.position.z = map(float, e.center)
        message.pose.orientation.z = math.sin(e.yaw / 2)
        message.pose.orientation.w = math.cos(e.yaw / 2)
        x0, y0, x1, y1 = e.box
        message.bbox = BoundingBox2D(size_x=float(x1 - x0), size_y=float(y1 - y0))
        message.bbox.center.position.x, message.bbox.center.position.y = (x0 + x1) / 2, (y0 + y1) / 2
        return message

    @staticmethod
    def to_markers(header, estimates):
        markers = [Marker(header=header, action=Marker.DELETEALL)]
        for index, e in enumerate(estimates):
            if not e.ok:
                continue
            r, g, b = LABEL_COLORS[e.label] if e.label in LABEL_COLORS and e.label else SHAPE_COLORS.get(e.shape, LABEL_COLORS[''])
            body = Marker(header=header, ns='objects', id=index, color=ColorRGBA(r=r, g=g, b=b, a=.55))
            body.type = Marker.CUBE if e.shape == 'box' else Marker.CYLINDER
            body.pose.position.x, body.pose.position.y = float(e.center[0]), float(e.center[1])
            body.pose.position.z = float(e.center[2] - e.height / 2)
            body.pose.orientation.z, body.pose.orientation.w = math.sin(e.yaw / 2), math.cos(e.yaw / 2)
            # Marker +X is the closing direction, so the width runs along it.
            body.scale.x = float(e.width if e.shape == 'box' else e.length)
            body.scale.y = float(e.length)
            body.scale.z = float(e.height)
            markers.append(body)
            half = e.grip / 2 + .01
            ends = [Point(x=float(e.center[0] + s * half * math.cos(e.yaw)),
                          y=float(e.center[1] + s * half * math.sin(e.yaw)),
                          z=float(e.center[2] + .005)) for s in (-1, 1)]
            closing = Marker(header=header, ns='closing_axis', id=index, type=Marker.LINE_LIST,
                             points=ends, color=ColorRGBA(r=1., g=1., b=1., a=1.))
            closing.scale.x = .004
            closing.pose.orientation.w = 1.
            markers.append(closing)
            text = Marker(header=header, ns='labels', id=index, type=Marker.TEXT_VIEW_FACING,
                          text=f'{e.code} {e.label}' if e.label else e.code, color=ColorRGBA(r=1., g=1., b=1., a=1.))
            text.pose.position.x, text.pose.position.y = float(e.center[0]), float(e.center[1])
            text.pose.position.z = float(e.center[2] + .04)
            text.pose.orientation.w = 1.
            text.scale.z = .025
            markers.append(text)
        return MarkerArray(markers=markers)


def main():
    rclpy.init()
    node = ObjectEstimator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.detector.startswith('cad_'):
            node.cad.record_pool.shutdown(wait=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
