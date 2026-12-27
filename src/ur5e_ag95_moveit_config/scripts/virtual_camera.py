#!/usr/bin/env python3
"""One virtual D435i with the topics, frames and stamps of realsense2_camera (hardware:=virtual).

Renders the state virtual_hardware.py publishes, in its own process so that drawing never
delays the controllers. Both cameras use the stamp of the same state, 10 Hz. A scene at rest is
drawn once; each depth frame still gets its own noise. That leaves the computer to the
reconstruction, which has 3 s on the real cell and here.
"""
import argparse
import array
import math
import os
import sys
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
import yaml  # noqa: E402
from ament_index_python.packages import get_package_share_directory  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, JointState  # noqa: E402
from tf2_ros import StaticTransformBroadcaster  # noqa: E402

sys.path.insert(0, get_package_share_directory('pbl_cell'))
import virtual_cell as vc  # noqa: E402
from virtual_d435i import D435i, Renderer  # noqa: E402
from virtual_hardware import isolated  # noqa: E402

STILL = 3e-4        # rad or m; resting contacts tremble by about 1e-4
# s between frames while the arm moves. Nothing is recognised in motion, and a full rate fills
# the estimator's single thread until its TF queue lags behind the first still frames.
MOVING_PERIOD = .19


class VirtualCamera(Node):
    def __init__(self, args):
        super().__init__('virtual_camera_'+args.camera)
        cameras = yaml.safe_load(Path(args.cameras).read_text())['cameras']
        camera = cameras[args.camera]
        self.model, _ = vc.build(Path(args.urdf).read_text(), cameras, args.front_preview, args.seed, args.mount_error)
        self.data = mujoco.MjData(self.model)
        self.sensor = D435i(Renderer(self.model), args.camera, args.seed, args.noise)
        self.arm = [self.model.jnt_qposadr[self.model.joint(n).id] for n in vc.ARM_JOINTS]
        self.pose = self.drawn = None
        self.drawn_at = 0.
        self.optical = camera['camera_name']+'_color_optical_frame'
        w, h, fx, fy, cx, cy = vc.CAMERAS[args.camera]['color']
        self.info = CameraInfo(width=w, height=h, distortion_model='plumb_bob', d=[0.]*5,
                               k=[fx, 0., cx, 0., fy, cy, 0., 0., 1.], r=[1., 0., 0., 0., 1., 0., 0., 0., 1.],
                               p=[fx, 0., cx, 0., 0., fy, cy, 0., 0., 0., 1., 0.])
        base = f"/{camera['namespace']}/camera/"
        self.color, self.color_info, self.depth, self.depth_info = [
            self.create_publisher(kind, base+name, qos_profile_sensor_data) for kind, name in (
                (Image, 'color/image_raw'), (CameraInfo, 'color/camera_info'),
                (Image, 'aligned_depth_to_color/image_raw'), (CameraInfo, 'aligned_depth_to_color/camera_info'))]
        # The factory extrinsics camera_tf.py expects from the driver: X forward, Z up at the depth origin.
        self.tf = StaticTransformBroadcaster(self)
        link = TransformStamped()
        link.header.stamp = self.get_clock().now().to_msg()
        link.header.frame_id, link.child_frame_id = camera['camera_name']+'_link', self.optical
        link.transform.translation.y = vc.DEPTH_X
        q = link.transform.rotation
        q.x, q.y, q.z, q.w = -.5, .5, -.5, .5
        self.tf.sendTransform(link)
        self.create_subscription(JointState, '/virtual_cell/state', self.on_state, 1)
        self.get_logger().info(f'virtual {args.camera} D435i {w}x{h} on {self.sensor.device}')

    @staticmethod
    def image(header, pixels, encoding, step):
        return Image(header=header, height=pixels.shape[0], width=pixels.shape[1], encoding=encoding, step=step,
                     is_bigendian=0, data=array.array('B', np.ascontiguousarray(pixels).tobytes()))

    def on_state(self, msg):
        if len(msg.position) != self.model.nq:
            self.get_logger().error('state of another model', throttle_duration_sec=5.)
            return
        position = np.array(msg.position)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        change = np.inf if self.drawn is None else np.abs(position-self.drawn)
        if np.max(change) > STILL:
            # A stacked part may still tremble. Only a moving arm lowers the rate.
            if self.drawn is not None and change[self.arm].max() > STILL and stamp - self.drawn_at < MOVING_PERIOD:
                return
            self.drawn, self.drawn_at = position, stamp
            self.sensor.renderer.held = {}
        self.data.qpos[:] = self.drawn
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        arm = self.data.qpos[self.arm].copy()
        if self.pose is None or np.abs(arm-self.pose).max() > math.radians(.2):
            self.pose = arm
            self.sensor.settle()
        header = msg.header
        header.frame_id = self.info.header.frame_id = self.optical
        self.info.header = header
        if self.color.get_subscription_count():
            pixels = self.sensor.color(self.data)
            self.color.publish(self.image(header, pixels, 'rgb8', 3*pixels.shape[1]))
        self.color_info.publish(self.info)
        if self.depth.get_subscription_count():
            pixels = self.sensor.depth(self.data)
            self.depth.publish(self.image(header, pixels, '16UC1', 2*pixels.shape[1]))
        self.depth_info.publish(self.info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', choices=tuple(vc.CAMERAS), required=True)
    parser.add_argument('--urdf', required=True)
    parser.add_argument('--cameras', required=True)
    parser.add_argument('--front-preview', required=True)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--mount-error', type=lambda t: [float(v) for v in t.split(',')], default=[0.]*6,
                        help='wrist mount against its TF: x,y,z mm and rx,ry,rz deg in the optical frame')
    parser.add_argument('--no-noise', dest='noise', action='store_false')
    args, ros_args = parser.parse_known_args()
    if not isolated():
        raise SystemExit('virtual_camera needs the isolated domain of virtual_cell.launch.py')
    cv2.setNumThreads(2)
    rclpy.init(args=ros_args)
    node = VirtualCamera(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
