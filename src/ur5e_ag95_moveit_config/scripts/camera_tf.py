#!/usr/bin/env python3
"""Attach each RealSense TF tree (<name>_link -> optical frames) to the cell.

config/real/cameras.yaml gives where each colour optical frame should be
(parent frame + pose). realsense2_camera publishes <name>_link ->
<name>_color_optical_frame from the camera's factory extrinsics, so this node
publishes parent -> <name>_link = (parent -> optical) * (link -> optical)^-1.
"""
import argparse
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformListener


def matrix(xyz, quat_xyzw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = xyz
    return T


class CameraTf(Node):
    def __init__(self, config, front_calibration=None):
        super().__init__('pbl_camera_tf')
        self.cameras = yaml.safe_load(Path(config).read_text())['cameras']
        if front_calibration:
            from pbl_perception.front_calibration import compare_cad, load
            measured = load(front_calibration)
            self.get_logger().info(compare_cad(measured, config))
            self.cameras['front']['optical_pose'] = measured
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = StaticTransformBroadcaster(self)
        self.done, self.sent = set(), []
        self.create_timer(0.5, self.tick)

    def tick(self):
        for key, cam in self.cameras.items():
            if key in self.done:
                continue
            name = cam['camera_name']
            link, optical = f'{name}_link', f'{name}_color_optical_frame'
            try:
                t = self.buffer.lookup_transform(link, optical, Time(), Duration(seconds=0.1)).transform
            except Exception:
                continue  # camera not up yet
            link_optical = matrix([t.translation.x, t.translation.y, t.translation.z],
                                  [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])
            pose = cam['optical_pose']
            parent_link = matrix(pose['xyz'], pose['quat_xyzw']) @ np.linalg.inv(link_optical)
            msg = TransformStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id, msg.child_frame_id = cam['parent'], link
            msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = \
                map(float, parent_link[:3, 3])
            x, y, z, w = Rotation.from_matrix(parent_link[:3, :3]).as_quat()
            msg.transform.rotation.x, msg.transform.rotation.y = float(x), float(y)
            msg.transform.rotation.z, msg.transform.rotation.w = float(z), float(w)
            self.sent.append(msg)
            self.broadcaster.sendTransform(self.sent)   # static: send all of them together
            self.done.add(key)
            self.get_logger().info(f'{key} camera: {cam["parent"]} -> {link} published ({optical} at the configured pose)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--front-calibration')
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = CameraTf(args.config, args.front_calibration)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
