#!/usr/bin/env python3
"""All camera streams in one image, for a single rqt_image_view window.

Publishes /pbl/camera_grid (bgr8): one row per camera, colour on the left and the
aligned depth (colour map, near = warm) on the right, each tile labelled. A camera
that sends nothing shows a grey "waiting" tile, so the window opens straight away.

    ros2 run rqt_image_view rqt_image_view /pbl/camera_grid
"""
import argparse
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

TILE_W, TILE_H = 640, 360
DEPTH_RANGE_MM = (200, 1500)   # colour map range; table from the scan pose is ~700 mm
STALE_S = 2.0                  # older frames are drawn dimmed with "no new frames"


def to_bgr(msg):
    """sensor_msgs/Image -> BGR uint8 (colour) without cv_bridge."""
    if msg.encoding in ('rgb8', 'bgr8'):
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step // 3 if msg.step else msg.width, 3)
        img = img[:, :msg.width]
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else img.copy()
    if msg.encoding in ('16UC1', 'mono16'):
        depth = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2 if msg.step else msg.width)
        depth = depth[:, :msg.width].astype(np.float32)
        lo, hi = DEPTH_RANGE_MM
        scaled = np.clip((hi - depth) / (hi - lo), 0, 1) * 255   # near = high = warm
        img = cv2.applyColorMap(scaled.astype(np.uint8), cv2.COLORMAP_TURBO)
        img[depth == 0] = (40, 40, 40)   # no depth
        return img
    raise ValueError(f'unsupported encoding {msg.encoding}')


def fit(img):
    """Letterbox into one tile, keeping the aspect ratio."""
    h, w = img.shape[:2]
    scale = min(TILE_W / w, TILE_H / h)
    resized = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    tile = np.zeros((TILE_H, TILE_W, 3), np.uint8)
    y, x = (TILE_H - resized.shape[0]) // 2, (TILE_W - resized.shape[1]) // 2
    tile[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return tile


def caption(tile, text):
    cv2.rectangle(tile, (0, 0), (TILE_W, 26), (0, 0, 0), -1)
    cv2.putText(tile, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


class CameraGrid(Node):
    def __init__(self, cameras, rate):
        super().__init__('pbl_camera_grid')
        self.latest = {}   # topic -> (image, arrival time)
        self.rows = []
        for name, ns in cameras:
            row = []
            for kind, topic in (('colour', f'{ns}/color/image_raw'),
                                ('depth', f'{ns}/aligned_depth_to_color/image_raw')):
                self.create_subscription(Image, topic, lambda m, t=topic: self.on_image(t, m), qos_profile_sensor_data)
                row.append((f'{name} {kind}', topic))
            self.rows.append(row)
        self.pub = self.create_publisher(Image, '/pbl/camera_grid', 2)
        self.create_timer(1.0 / rate, self.publish)
        self.get_logger().info('publishing /pbl/camera_grid: ' + ', '.join(t for row in self.rows for _, t in row))

    def on_image(self, topic, msg):
        # Converted lazily in publish(): keep only the newest message per topic.
        self.latest[topic] = (msg, time.monotonic())

    def tile(self, label, topic):
        entry = self.latest.get(topic)
        if entry is None:
            tile = np.full((TILE_H, TILE_W, 3), 60, np.uint8)
            cv2.putText(tile, 'waiting for ' + topic, (12, TILE_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1, cv2.LINE_AA)
            return caption(tile, label)
        msg, arrived = entry
        try:
            tile = fit(to_bgr(msg))
        except ValueError as error:
            tile = np.full((TILE_H, TILE_W, 3), 60, np.uint8)
            cv2.putText(tile, str(error), (12, TILE_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        age = time.monotonic() - arrived
        if age > STALE_S:
            tile = (tile * 0.4).astype(np.uint8)
            label += f'  (no new frames for {age:.0f} s)'
        else:
            label += f'  {msg.width}x{msg.height}'
        return caption(tile, label)

    def publish(self):
        if self.pub.get_subscription_count() == 0:
            return   # nobody is looking: skip the conversion work
        grid = np.vstack([np.hstack([self.tile(label, topic) for label, topic in row]) for row in self.rows])
        out = Image(height=grid.shape[0], width=grid.shape[1], encoding='bgr8', step=grid.shape[1] * 3,
                    data=grid.tobytes())
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = 'camera_grid'
        self.pub.publish(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', action='append', default=[],
                        help='name=namespace, e.g. wrist=/camera/camera (repeatable)')
    parser.add_argument('--rate', type=float, default=10.0)
    args, ros_args = parser.parse_known_args()
    cameras = [tuple(c.split('=', 1)) for c in args.camera] or [
        ('wrist', '/camera/camera'), ('front', '/front_camera/camera')]
    rclpy.init(args=ros_args)
    node = CameraGrid(cameras, args.rate)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
