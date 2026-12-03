"""Generate AnyGrasp proposals from the wrist camera, without commanding motion."""

import argparse
from collections import deque
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

import message_filters
import rclpy
from geometry_msgs.msg import Point, Pose, PoseArray
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


TABLE_MIN = np.array([.30, -.25, 0.])
TABLE_MAX = np.array([.65, .25, .25])
MAX_OPENING = .095
OPENING_MARGIN = .003
DOWN = np.array([0., 0., -1.])
ANGLE_LIMIT = np.deg2rad(25.)
MAX_CANDIDATES = 10
DEPTH_TOPIC = '/camera/camera/aligned_depth_to_color'


def depth_points(image, info, stride=2):
    if (image.width, image.height) != (info.width, info.height):
        raise ValueError('Depth image size does not match CameraInfo')
    if image.header.frame_id != info.header.frame_id or not image.header.frame_id:
        raise ValueError('Depth and CameraInfo need the same optical frame')
    formats = {'16UC1': ('u2', .001), '32FC1': ('f4', 1.)}
    if image.encoding not in formats:
        raise ValueError(f'Unsupported depth encoding: {image.encoding}')
    scalar, scale = formats[image.encoding]
    dtype = np.dtype(('>' if image.is_bigendian else '<') + scalar)
    image_array = np.ndarray((image.height, image.width), dtype=dtype, buffer=image.data,
                             strides=(image.step, dtype.itemsize))
    z = image_array[::stride, ::stride].astype(np.float32) * scale
    rows, cols = np.nonzero(np.isfinite(z) & (z > 0))
    z = z[rows, cols]
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    if fx <= 0 or fy <= 0:
        raise ValueError('CameraInfo has no valid focal length')
    return np.column_stack(((cols * stride - cx) * z / fx,
                            (rows * stride - cy) * z / fy, z)).astype(np.float32)


def detector_from_sdk(sdk_dir, checkpoint):
    sdk_dir = Path(sdk_dir).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not sdk_dir.is_dir() or not (sdk_dir / 'license').is_dir() or not checkpoint.is_file():
        raise RuntimeError('Provide AnyGrasp grasp_detection directory with gsnet.so and license/, and a checkpoint file')
    os.chdir(sdk_dir)  # The SDK looks for license/ relative to its process.
    sys.path.insert(0, str(sdk_dir))
    from gsnet import create_detector

    detector = create_detector(argparse.Namespace(
        checkpoint_path=str(checkpoint), max_gripper_width=MAX_OPENING - OPENING_MARGIN,
        gripper_height=.021,
    ))
    if detector is None:
        raise RuntimeError('AnyGrasp initialization failed. Verify the official SDK license and checkpoint.')
    return detector


class AnyGraspNode(Node):
    def __init__(self, detector):
        super().__init__('pbl_anygrasp')
        self.detector = detector
        self.frames = deque(maxlen=8)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.depth_sub = message_filters.Subscriber(
            self, Image, DEPTH_TOPIC + '/image_raw', qos_profile=qos_profile_sensor_data)
        self.info_sub = message_filters.Subscriber(
            self, CameraInfo, DEPTH_TOPIC + '/camera_info', qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.TimeSynchronizer((self.depth_sub, self.info_sub), 8)
        self.sync.registerCallback(lambda depth, info: self.frames.append((depth, info)))
        self.cloud = self.create_publisher(PointCloud2, '/anygrasp/input_cloud', qos_profile_sensor_data)
        self.markers = self.create_publisher(MarkerArray, '/anygrasp/markers', 10)
        self.poses = self.create_publisher(PoseArray, '/anygrasp/grasp_poses', 10)
        self.trigger = self.create_service(Trigger, '/anygrasp/detect', self.detect)
        mode = 'AnyGrasp SDK' if detector is not None else 'point cloud only'
        self.get_logger().info(f'{mode}. Call /anygrasp/detect from the scan pose.')

    def snapshot(self):
        for image, info in reversed(self.frames):
            stamp = Time.from_msg(image.header.stamp)
            if (self.get_clock().now() - stamp).nanoseconds > 1_000_000_000:
                continue
            if self.tf.can_transform('world', image.header.frame_id, stamp):
                transform = self.tf.lookup_transform('world', image.header.frame_id, stamp).transform
                q, p = transform.rotation, transform.translation
                rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                position = np.array([p.x, p.y, p.z])
                camera = depth_points(image, info)
                world = camera @ rotation.T + position
                # Retain the table and nearby visible material for collision filtering.
                mask = ((world >= TABLE_MIN - [.015, .015, .012]) &
                        (world <= TABLE_MAX + [.015, .015, .025])).all(axis=1)
                return image.header.stamp, camera[mask], world[mask], rotation, position
        raise ValueError('No fresh depth/CameraInfo pair with TF at the capture timestamp. Move to scan and try again.')

    def detect(self, request, response):
        try:
            stamp, camera, world, rotation, position = self.snapshot()
            header = Header(stamp=stamp, frame_id='world')
            self.publish_proposals(header, [])
            self.cloud.publish(create_cloud_xyz32(header, world.astype(np.float32)))
            region = ((world >= TABLE_MIN + [0., 0., .012]) & (world <= TABLE_MAX)).all(axis=1)
            if not region.any():
                raise ValueError('No above-table depth points in the work area')
            if self.detector is None:
                response.message = f'Published {len(world)} points. Cloud mode does not generate grasps.'
                response.success = True
                return response
            grasps = self.detector.get_grasp(camera, {
                'dense_grasp': False, 'collision_detection': True, 'region_steering': region,
                'approach_steering': rotation.T @ DOWN, 'approach_thresh': float(ANGLE_LIMIT),
            })
            proposals = []
            if grasps is not None and len(grasps):
                for grasp in grasps.nms().sort_by_score():
                    orientation = rotation @ grasp.rotation_matrix
                    if not np.isfinite(orientation).all():
                        continue
                    approach = orientation[:, 0]
                    tip = rotation @ grasp.translation + position + grasp.depth * approach
                    if (not np.isfinite(tip).all() or
                            not 0 < grasp.width <= MAX_OPENING - OPENING_MARGIN or
                            approach @ DOWN < np.cos(ANGLE_LIMIT) or
                            not ((tip >= TABLE_MIN) & (tip <= TABLE_MAX)).all()):
                        continue
                    proposals.append((tip, orientation, float(grasp.width)))
                    if len(proposals) == MAX_CANDIDATES:
                        break
            self.publish_proposals(header, proposals)
            response.success = bool(proposals)
            response.message = f'{len(proposals)} AnyGrasp candidates in world frame'
        except Exception as exc:
            response.success = False
            response.message = str(exc)
            self.get_logger().error(response.message)
        return response

    def publish_proposals(self, header, proposals):
        poses = PoseArray(header=header)
        markers = [Marker(header=header, action=Marker.DELETEALL)]
        for index, (tip, rotation, width) in enumerate(proposals):
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = map(float, tip)
            orientation = Rotation.from_matrix(rotation).as_quat()
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, orientation)
            poses.poses.append(pose)
            offset = rotation[:, 1] * width / 2
            back = tip - .055 * rotation[:, 0]
            joints = [tip + offset, back + offset, back - offset, tip - offset]
            marker = Marker(header=header, ns='anygrasp', id=index,
                            type=Marker.LINE_STRIP, action=Marker.ADD)
            marker.pose.orientation.w = 1.
            marker.scale.x = .004 if index == 0 else .002
            marker.color.r = .2
            marker.color.g = 1. if index == 0 else .65
            marker.color.b = .2 if index == 0 else 1.
            marker.color.a = .95
            marker.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in joints]
            markers.append(marker)
        self.poses.publish(poses)
        self.markers.publish(MarkerArray(markers=markers))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('cloud', 'sdk'), required=True)
    parser.add_argument('--sdk-dir', default='')
    parser.add_argument('--checkpoint', default='')
    args = parser.parse_args()
    detector = None
    if args.mode == 'sdk':
        if not args.sdk_dir or not args.checkpoint:
            parser.error('SDK mode requires --sdk-dir and --checkpoint')
        try:
            detector = detector_from_sdk(args.sdk_dir, args.checkpoint)
        except Exception as exc:
            parser.exit(1, f'AnyGrasp SDK unavailable: {exc}\n')
    rclpy.init(args=[])
    node = AnyGraspNode(detector)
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
