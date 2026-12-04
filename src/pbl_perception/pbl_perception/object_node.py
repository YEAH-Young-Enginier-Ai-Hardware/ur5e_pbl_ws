"""ROS 2 node: aligned depth (and optional 2D detections) -> objects on the staging table.

Parameter ``detector`` picks the method:
  depth  (default) objects are found from depth alone (segmentation.py). No labels.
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
                          Third row (when extra_view is true and one of them
                          publishes): extra_cameras, e.g. the UR5e wrist D435
                          when a fixed camera has the main topics, and NERO's
                          camera, with the last detection drawn through each.
                          See debug_view.py.
Service
  /pbl/perception/detect  std_srvs/Trigger. Hold the camera still (e.g. at the
                          scan pose) and call it; it fuses the newest frames that
                          share one camera pose.
"""
from collections import deque
import math
import time

import cv2
import message_filters
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from pbl_interfaces.msg import DetectedObject, DetectedObjectArray
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import ColorRGBA, Header, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray
from vision_msgs.msg import BoundingBox2D, Detection2DArray

from . import debug_view
from .depth_noise import d435_like
from .geometry import Params, estimate_all, fuse
from .segmentation import Workspace, detect_objects, world_points

LABEL_COLORS = {'N': (.15, .45, .9), 'H': (.95, .55, .1), 'F': (.9, .2, .2), '': (.6, .6, .6)}
# Without a label (depth detector) markers are coloured by shape instead.
SHAPE_COLORS = {'box': (.3, .75, .95), 'cylinder': (.95, .8, .2), 'hex': (.4, .85, .4)}


# Extra cameras for the camera window (third row), shown once they publish.
EXTRA_TITLES = {
    '/wrist_camera/camera': 'UR5e wrist D435',   # fixed-camera cells: the wrist camera's own topics
    '/nero_camera/camera': 'NERO camera',
}


def rotation_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def colour_bgr(image):
    if image.encoding not in ('rgb8', 'bgr8'):
        raise ValueError(f'Unsupported colour encoding {image.encoding}')
    rows = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.step)
    pixels = rows[:, :image.width * 3].reshape(image.height, image.width, 3)
    return np.ascontiguousarray(pixels[..., ::-1] if image.encoding == 'rgb8' else pixels)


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
        if self.detector not in ('depth', 'boxes'):
            raise ValueError(f"detector must be 'depth' or 'boxes', not {self.detector!r}")
        self.workspace = Workspace(*declare('workspace', list(vars(Workspace()).values())).value)
        colour_topic = declare('color_topic', '/camera/camera/color/image_raw').value
        self.debug_image = bool(declare('debug_image', True).value)
        self.last = None  # last detection, for the debug image
        self.front_view = self.debug_image and bool(declare('front_view', True).value)
        front = declare('front_namespace', '/front_camera/camera').value
        front_boxes = declare('front_detections_topic', '/front_camera/detections_2d').value
        # Where the pick demo holds objects for label reading (its inspection_centre).
        self.zoom_point = np.array(declare('front_zoom_point', [.84, 0., .30]).value, float)
        self.front = dict(colour=None, info=None, boxes=None, status='')
        # Other live cameras shown in a third row once they publish (see EXTRA_TITLES).
        self.extra_view = self.debug_image and bool(declare('extra_view', True).value)
        self.extra = {namespace: dict(colour=None, info=None)
                      for namespace in declare('extra_cameras', list(EXTRA_TITLES)).value}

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
        self.sync = message_filters.ApproximateTimeSynchronizer(subscribers, 10, .02)
        self.sync.registerCallback(self.on_frame)
        self.objects = self.create_publisher(DetectedObjectArray, '/pbl/objects', 10)
        self.markers = self.create_publisher(MarkerArray, '/pbl/objects/markers', 10)
        self.create_service(Trigger, '/pbl/perception/detect', self.on_detect)
        if self.debug_image:
            self.debug_pub = self.create_publisher(Image, '/pbl/perception/debug_image', 2)
            self.create_subscription(Image, colour_topic, self.on_colour, qos_profile_sensor_data)
        if self.front_view:
            keep = lambda key: lambda message: self.front.__setitem__(key, message)
            self.create_subscription(Image, f'{front}/color/image_raw', keep('colour'), qos_profile_sensor_data)
            self.create_subscription(CameraInfo, f'{front}/color/camera_info', keep('info'),
                                     qos_profile_sensor_data)
            self.create_subscription(Detection2DArray, front_boxes, keep('boxes'), qos_profile_sensor_data)
            self.create_subscription(String, '/pbl/labels/status',
                                     lambda message: self.front.__setitem__('status', message.data), 10)
        if self.extra_view:
            for namespace, camera in self.extra.items():
                store = lambda key, camera=camera: lambda message: camera.__setitem__(key, message)
                self.create_subscription(Image, f'{namespace}/color/image_raw', store('colour'),
                                         qos_profile_sensor_data)
                self.create_subscription(CameraInfo, f'{namespace}/color/camera_info', store('info'),
                                         qos_profile_sensor_data)
        if rate > 0:
            self.create_timer(1 / rate, self.on_timer)
        inputs = depth_topic + (f' and {boxes_topic}' if self.detector == 'boxes' else '')
        self.get_logger().info(
            f'Detector "{self.detector}". Waiting for {inputs}. Call /pbl/perception/detect '
            f'({self.frames_wanted}-frame fusion{", simulated D435 noise" if self.noise else ""}).')

    def on_frame(self, image, info, boxes=None):
        try:
            depth = depth_metres(image)
        except ValueError as error:
            self.get_logger().error(str(error), throttle_duration_sec=5.)
            return
        if (image.width, image.height) != (info.width, info.height):
            self.get_logger().error('Depth and CameraInfo sizes differ', throttle_duration_sec=5.)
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
        self.frames.append(dict(header=image.header, depth=depth, detections=detections,
                                intrinsics=(k[0], k[4], k[2], k[5])))

    def capture(self):
        now = self.get_clock().now()
        reference, chosen = None, []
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
            if len(chosen) == self.frames_wanted:
                break
        if reference is None:
            raise ValueError('No fresh depth frame with a camera TF. '
                             'Is the camera publishing and the robot still?')
        frame, rotation, translation = reference
        depth = fuse(chosen) if len(chosen) > 1 else chosen[0]
        return frame, depth, rotation, translation, len(chosen)

    def run(self):
        frame, depth, rotation, translation, used = self.capture()
        debug = {}
        if self.detector == 'depth':
            estimates = detect_objects(depth, frame['intrinsics'], rotation, translation,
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
        self.markers.publish(self.to_markers(header, estimates))
        return estimates, used

    def on_detect(self, request, response):
        try:
            estimates, used = self.run()
        except ValueError as error:
            response.success, response.message = False, str(error)
            self.get_logger().warning(response.message)
            return response
        lines = [self.describe(e) for e in estimates]
        accepted = sum(e.ok for e in estimates)
        response.success = True
        response.message = f'{accepted}/{len(estimates)} objects accepted ({used} frames fused)\n' + '\n'.join(lines)
        self.get_logger().info(response.message)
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
        intrinsics = self.frames[-1]['intrinsics']  # depth is aligned to colour: same camera
        last = self.last
        if last is None:
            title = 'camera (live) - no detection yet, call /pbl/perception/detect'
            right = debug_view.placeholder(colour.shape, ['depth processing',
                                                         'shown after the first /pbl/perception/detect'])
            estimates = []
        else:
            estimates = last['estimates']
            accepted = sum(e.ok for e in estimates)
            title = (f'camera (live) - last detect {time.monotonic() - last["time"]:.0f} s ago: '
                     f'{accepted}/{len(estimates)} accepted')
            right = debug_view.cv_panel(last['debug'], estimates, (
                f'depth processing at last detect ({self.detector}, {last["used"]} frames fused'
                f'{", sim D435 noise" if self.noise else ""})'))
        left = debug_view.camera_panel(colour, estimates, intrinsics, rotation, translation,
                                       self.workspace, self.params.table_z, title)
        if right.shape[:2] != left.shape[:2]:
            right = cv2.resize(right, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_NEAREST)
        both = np.hstack((left, right))
        if self.front_view:
            both = np.vstack((both, self.front_row((left.shape[1], left.shape[0]))))
        extra = self.extra_row((left.shape[1], left.shape[0]), estimates) if self.extra_view else None
        if extra is not None:
            both = np.vstack((both, extra))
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
        if boxes is not None:
            for detection in boxes.detections:
                if detection.results:
                    best = max(detection.results, key=lambda r: r.hypothesis.score).hypothesis
                    c, w, h = detection.bbox.center.position, detection.bbox.size_x, detection.bbox.size_y
                    stickers.append((best.class_id, best.score, (c.x - w / 2, c.y - h / 2, c.x + w / 2, c.y + h / 2)))
        return debug_view.front_panel(colour, stickers, self.zoom_pixel(front['colour'].header.frame_id),
                                      size, front['status'])

    def extra_row(self, size, estimates):
        """Third row: up to two extra cameras that have sent a frame, or None."""
        live = [(namespace, camera) for namespace, camera in self.extra.items() if camera['colour'] is not None]
        if not live:
            return None
        panels = [self.extra_panel(namespace, camera, size, estimates) for namespace, camera in live[:2]]
        if len(panels) == 1:
            panels.append(debug_view.placeholder((size[1], size[0], 3), ['no other camera']))
        return np.hstack(panels)

    def extra_panel(self, namespace, camera, size, estimates):
        """One extra camera, live, with the last detection drawn through its current pose."""
        title = f'{EXTRA_TITLES.get(namespace, namespace)} (live)'
        try:
            colour = colour_bgr(camera['colour'])
        except ValueError as error:
            self.get_logger().error(str(error), throttle_duration_sec=5.)
            return debug_view.placeholder((size[1], size[0], 3), [title, str(error)])
        pose = self.pose_of(camera['colour'].header.frame_id, camera['colour'].header.stamp)
        info = camera['info']
        if pose is None or info is None:
            image = colour.copy()
            debug_view.banner(image, [title, 'waiting for its camera_info / TF'])
        else:
            rotation, translation = pose
            # Only objects in front of the camera (a tilted wrist can face away from the table).
            ahead = [e for e in estimates if ((np.asarray(e.center) - translation) @ rotation)[2] > .05]
            k = info.k
            image = debug_view.camera_panel(colour, ahead, (k[0], k[4], k[2], k[5]), rotation, translation,
                                            self.workspace, self.params.table_z, title)
        return debug_view.fit(image, size)

    def pose_of(self, frame, stamp):
        """(rotation, translation) of a frame in the world at stamp (or the latest), or None."""
        when = Time.from_msg(stamp)
        if not self.tf.can_transform(self.world, frame, when):
            when = Time()
            if not self.tf.can_transform(self.world, frame, when):
                return None
        pose = self.tf.lookup_transform(self.world, frame, when).transform
        return (rotation_matrix(pose.rotation),
                np.array([pose.translation.x, pose.translation.y, pose.translation.z]))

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
            self.run()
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
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
