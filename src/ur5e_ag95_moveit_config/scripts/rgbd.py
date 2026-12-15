"""Publish a rectified color stream and depth aligned to its optical frame.

While someone subscribes, it also publishes YOLO-like 2D boxes made from the
segmentation (``/pbl/detections_2d``, same stamp as the depth frame).
"""

from concurrent.futures import ThreadPoolExecutor
import math
import os

import mujoco
import numpy as np
from geometry_msgs.msg import TransformStamped
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from sim_detections import SegmentationDetector

# Box edges move by up to this many pixels to mimic YOLO box noise.
BOX_JITTER_PX = 2


class RgbdCamera:
    """One simulated RealSense: colour, aligned depth and camera_info under
    /<namespace>/{color,aligned_depth_to_color}/..., like realsense2_camera.

    Streams are rendered only while someone subscribes to them.
    """

    def __init__(self, node, model, data, camera_name, namespace='/camera/camera',
                 frame='camera_color_optical_frame', boxes='/pbl/detections_2d'):
        self.node = node
        self.model = model
        self.data = data
        self._worker = self._pending = None
        # Software EGL can spend over a second rendering a frame. Keep MoveIt
        # joint feedback on time. One snapshot per camera, no backlog. The
        # worker owns its GL context from construction through close().
        if (os.getenv('MUJOCO_GL', '').lower() == 'egl'
                and os.getenv('LIBGL_ALWAYS_SOFTWARE', '').lower() in ('1', 'true')):
            self._live = data
            self.data = mujoco.MjData(model)
            self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix=camera_name)
        self.camera_name = camera_name
        self.frame = frame
        camera = model.camera(camera_name)
        self.width, self.height = map(int, model.cam_resolution[camera.id])
        focal = self.height / (2 * math.tan(math.radians(float(camera.fovy[0])) / 2))
        cx, cy = (self.width - 1) / 2, (self.height - 1) / 2
        self.info = CameraInfo(
            width=self.width,
            height=self.height,
            distortion_model='plumb_bob',
            d=[0.] * 5,
            k=[focal, 0., cx, 0., focal, cy, 0., 0., 1.],
            r=[1., 0., 0., 0., 1., 0., 0., 0., 1.],
            p=[focal, 0., cx, 0., 0., focal, cy, 0., 0., 0., 1., 0.],
        )
        self.color = node.create_publisher(Image, f'{namespace}/color/image_raw', qos_profile_sensor_data)
        self.depth = node.create_publisher(Image, f'{namespace}/aligned_depth_to_color/image_raw', qos_profile_sensor_data)
        self.info_publishers = [
            node.create_publisher(CameraInfo, f'{namespace}/{stream}/camera_info', qos_profile_sensor_data)
            for stream in ('color', 'aligned_depth_to_color')
        ]
        # Ground-truth 2D boxes (YOLO stand-in): objects and label stickers.
        self.boxes = (node.create_publisher(Detection2DArray, boxes, qos_profile_sensor_data)
                      if boxes else None)
        self.detector = SegmentationDetector(model)
        self.rng = np.random.default_rng(0)
        self.renderer = None
        self.tf = StaticTransformBroadcaster(node)
        optical_rotation = np.empty(4)
        # MuJoCo cameras look along -Z with +Y up. ROS optical uses +Z forward and +Y down.
        mujoco.mju_mulQuat(optical_rotation, camera.quat, np.array([0., 1., 0., 0.]))
        transform = TransformStamped(
            header=Header(stamp=node.get_clock().now().to_msg(),
                          frame_id=model.body(int(camera.bodyid[0])).name),
            child_frame_id=self.frame,
        )
        translation = transform.transform.translation
        translation.x, translation.y, translation.z = map(float, camera.pos)
        rotation = transform.transform.rotation
        rotation.w, rotation.x, rotation.y, rotation.z = map(float, optical_rotation)
        self.tf.sendTransform(transform)

    def publish(self, stamp):
        if self._worker is None:
            return self._publish_frame(stamp)
        if self._pending is not None:
            if not self._pending.done():
                return
            self._pending.result()  # propagate renderer failures to the bridge
        mujoco.mj_copyData(self.data, self.model, self._live)
        self._pending = self._worker.submit(self._publish_frame, stamp)

    def _publish_frame(self, stamp):
        header = Header(stamp=stamp, frame_id=self.frame)
        self.info.header = header
        for publisher in self.info_publishers:
            publisher.publish(self.info)
        wants_color = self.color.get_subscription_count() > 0
        wants_depth = self.depth.get_subscription_count() > 0
        wants_boxes = self.boxes is not None and self.boxes.get_subscription_count() > 0
        if not (wants_color or wants_depth or wants_boxes):
            return
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        # Refresh camera kinematics from the same joint positions published with this stamp.
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera_name)
        if wants_color:
            self.renderer.disable_depth_rendering()
            self.send(self.color, header, 'rgb8', self.width * 3, self.renderer.render())
        if wants_boxes or wants_depth:
            # Use the same depth frame for pad occlusion and the aligned depth topic.
            self.renderer.enable_depth_rendering()
            meters = self.renderer.render()
            self.renderer.disable_depth_rendering()
        if wants_boxes:
            cam = self.model.camera(self.camera_name).id
            forward = -self.data.cam_xmat[cam].reshape(3, 3)[:, 2]   # MuJoCo cameras look along -Z
            geom_depth = (self.data.geom_xpos - self.data.cam_xpos[cam]) @ forward
            self.renderer.enable_segmentation_rendering()
            try:
                segmentation = self.renderer.render()
            except IndexError:
                # Once in a long run (2026-12-01, seed 13, after ~6 min) the
                # segmentation read back a pixel that is no geom id and
                # mujoco.Renderer raised; the whole simulator died with it.
                # Not reproducible offline. Skip that frame's boxes instead:
                # the label readers wait for the next frame.
                segmentation = None
            finally:
                self.renderer.disable_segmentation_rendering()
            if segmentation is None:
                self.node.get_logger().warning(f'{self.camera_name}: bad segmentation frame skipped',
                                               throttle_duration_sec=10.)
            else:
                found = self.detector.detect(segmentation, self.rng, BOX_JITTER_PX,
                                             depth=meters, geom_depth=geom_depth)
                self.boxes.publish(self.detections(header, found))
        if wants_depth:
            valid = np.isfinite(meters) & (meters > 0) & (meters < 65.535)
            depth_mm = np.zeros(meters.shape, dtype='<u2')
            depth_mm[valid] = np.rint(meters[valid] * 1000).astype('<u2')
            self.send(self.depth, header, '16UC1', self.width * 2, depth_mm)

    @staticmethod
    def detections(header, found):
        message = Detection2DArray(header=header)
        for item in found:
            x0, y0, x1, y1 = item['box']
            detection = Detection2D(header=header, id=item['source'])
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = item['class_id']
            hypothesis.hypothesis.score = float(item['score'])
            detection.results.append(hypothesis)
            detection.bbox.center.position.x = (x0 + x1) / 2
            detection.bbox.center.position.y = (y0 + y1) / 2
            detection.bbox.size_x, detection.bbox.size_y = x1 - x0, y1 - y0
            message.detections.append(detection)
        return message

    def send(self, publisher, header, encoding, step, pixels):
        publisher.publish(Image(
            header=header, height=self.height, width=self.width, encoding=encoding,
            step=step, is_bigendian=0, data=pixels.tobytes(),
        ))

    def close(self):
        if self._worker is None:
            return self._close_renderer()
        with self._worker:
            self._worker.submit(self._close_renderer).result()

    def _close_renderer(self):
        if self.renderer is not None:
            self.renderer.close()
