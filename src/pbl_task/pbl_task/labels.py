"""Read N/H/F labels with the fixed camera on the Table_Plus mast.

Rules (team, 2026-11-28): an object carries at most one sticker, on any face
including the bottom; H and F have five designs each; no sticker means N.

Input (any detector, the simulator publishes ground-truth boxes here):
  detections  vision_msgs/Detection2DArray in the fixed camera's colour image.
              class_id label_H / label_F (or a design such as H3 / F5); score
              near 1 when the sticker is readable, low when only a strip of it
              shows (e.g. beside a gripper pad).
  depth       depth aligned to that colour image + camera_info, same stamp.

A sticker belongs to an object when its 3D point (depth at the box centre)
lies inside the object's box, so stickers of other objects in the background
are ignored. A box too large or too thin for one sticker at that depth is
dropped (MAX_SIDE, MIN_SIDE): its centre is on something in front of it.
Results per object:
  'H' / 'F'   readable sticker
  '?'         a sticker is there but unreadable (H or F, not N)
  None        no sticker seen
"""
import math
import time

import numpy as np
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection2DArray

READABLE = .9   # detection score from which the sticker class is trusted
PRESENT = .05   # detection score from which a sticker is counted at all
MARGIN = .012   # m added around an object's box when assigning stickers
# A detection box that, at the depth found at its centre, is larger than a
# whole 35 mm sticker (its diagonal plus a margin) or thinner than 3 mm is not
# one sticker at that depth: a sticker on the table partly hidden behind the
# held object or a gripper finger, whose box centre then lands on the
# occluder. Without this check 7 of 199 objects held in front of the fixed
# camera (offline, 40 feed scenes with stickered objects in the F buffer and
# on the pallet) took another object's sticker ('?' or a wrong H), and in the
# seed 13 run most N objects came out '?'. No own sticker was lost.
MAX_SIDE, MIN_SIDE = .052, .003


def depth_matches_edges(depth_mm, bbox, z):
    """Check whether a 35 mm sticker can extend to the detection's edges.

    During inspection a foreground part can cover the middle of a sticker
    on the pallet. If an entire edge is farther than the centre by over
    the sticker diagonal plus 10 mm, the centre is on the occluder. Allow
    three pixels of box uncertainty and ignore edges with sparse depth.
    """
    u, v = bbox.center.position.x, bbox.center.position.y
    x0, x1 = max(0, math.ceil(u-bbox.size_x/2)), math.floor(u+bbox.size_x/2)+1
    y0, y1 = max(0, math.ceil(v-bbox.size_y/2)), math.floor(v+bbox.size_y/2)+1
    patch = depth_mm[y0:y1, x0:x1]
    limit = 1000*(z + .035*math.sqrt(2) + .010)
    for edge in (patch[:3], patch[-3:], patch[:, :3], patch[:, -3:]):
        valid = edge[edge > 0]
        if valid.size >= max(3, edge.size/2) and valid.min() > limit:
            return False
    return True


def letter(class_id):
    """'label_H', 'H3', 'H' -> 'H'; anything else -> None."""
    name = class_id[len('label_'):] if class_id.startswith('label_') else class_id
    return name[0] if name[:1] in ('H', 'F') else None


def decide(found):
    """found: [(letter, score)] of one object's stickers -> 'H', 'F', '?' or None."""
    readable = [(score, which) for which, score in found if score >= READABLE]
    if readable:
        return max(readable)[1]
    return '?' if any(score >= PRESENT for _, score in found) else None


class Box:
    """Oriented box in the world: centre, unit axes (3 x 3, rows) and half sizes."""

    def __init__(self, centre, axes, half):
        self.centre, self.axes, self.half = np.asarray(centre), np.asarray(axes), np.asarray(half)

    def contains(self, point, margin=MARGIN):
        local = self.axes @ (np.asarray(point) - self.centre)
        return bool(np.all(np.abs(local) <= self.half + margin))


def standing_box(obj, item):
    """Box of an object standing on the table (DetectedObject: top-face centre, +X = closing)."""
    yaw = 2 * math.atan2(obj.pose.orientation.z, obj.pose.orientation.w)
    c, s = math.cos(yaw), math.sin(yaw)
    centre = (obj.pose.position.x, obj.pose.position.y, obj.pose.position.z - item.height / 2)
    return Box(centre, [[c, s, 0.], [-s, c, 0.], [0., 0., 1.]], [item.width / 2, item.length / 2, item.height / 2])


def held_box(tcp_rotation, tcp_position, item, tcp_above_centre):
    """Box of a held object from the TCP pose (columns: approach, closing, third)."""
    approach, closing, third = tcp_rotation[:, 0], tcp_rotation[:, 1], tcp_rotation[:, 2]
    centre = np.asarray(tcp_position) + approach * tcp_above_centre
    return Box(centre, [closing, third, approach], [item.width / 2, item.length / 2, item.height / 2])


def rotation_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class LabelCamera:
    def __init__(self, node, tf, world='world', namespace='/front_camera/camera',
                 detections='/front_camera/detections_2d'):
        self.node, self.tf, self.world = node, tf, world
        self.depths, self.boxes, self.info = {}, None, None
        node.create_subscription(Detection2DArray, detections, self.on_boxes, qos_profile_sensor_data)
        node.create_subscription(Image, f'{namespace}/aligned_depth_to_color/image_raw', self.on_depth,
                                 qos_profile_sensor_data)
        node.create_subscription(CameraInfo, f'{namespace}/aligned_depth_to_color/camera_info',
                                 self.on_info, qos_profile_sensor_data)

    @staticmethod
    def key(stamp):
        return stamp.sec * 1_000_000_000 + stamp.nanosec

    def on_boxes(self, message):
        self.boxes = message

    def on_info(self, message):
        self.info = message

    def on_depth(self, message):
        self.depths[self.key(message.header.stamp)] = message
        for old in sorted(self.depths)[:-5]:
            del self.depths[old]

    def snapshot(self, timeout=3., *, check_edges=False):
        """Stickers in the newest frame taken after this call: [(letter, score, world point)]."""
        start = self.node.get_clock().now()
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.node.pause(.05)
            boxes = self.boxes
            if boxes is None or self.info is None or Time.from_msg(boxes.header.stamp) <= start:
                continue
            depth = self.depths.get(self.key(boxes.header.stamp))
            if depth is None:
                continue
            return self.locate(boxes, depth, check_edges=check_edges)
        raise TimeoutError('no fresh detections and depth from the fixed camera')

    def locate(self, boxes, depth_message, *, check_edges=False):
        stamp = Time.from_msg(boxes.header.stamp)
        frame = boxes.header.frame_id
        if not self.tf.can_transform(self.world, frame, stamp):
            stamp = Time()
        pose = self.tf.lookup_transform(self.world, frame, stamp).transform
        rotation = rotation_matrix(pose.rotation)
        translation = np.array([pose.translation.x, pose.translation.y, pose.translation.z])
        depth = np.frombuffer(depth_message.data, dtype='<u2').reshape(depth_message.height, depth_message.width)
        fx, fy, cx, cy = self.info.k[0], self.info.k[4], self.info.k[2], self.info.k[5]
        stickers = []
        for detection in boxes.detections:
            if not detection.results:
                continue
            best = max(detection.results, key=lambda r: r.hypothesis.score).hypothesis
            which = letter(best.class_id)
            if which is None:
                continue
            u, v = detection.bbox.center.position.x, detection.bbox.center.position.y
            half_u, half_v = max(detection.bbox.size_x / 4, 1.), max(detection.bbox.size_y / 4, 1.)
            patch = depth[max(int(v - half_v), 0):int(v + half_v) + 1, max(int(u - half_u), 0):int(u + half_u) + 1]
            values = patch[patch > 0]
            if not values.size:
                continue
            z = float(np.median(values)) / 1000
            side_u, side_v = detection.bbox.size_x * z / fx, detection.bbox.size_y * z / fy
            if max(side_u, side_v) > MAX_SIDE or min(side_u, side_v) < MIN_SIDE:
                continue
            if check_edges and not depth_matches_edges(depth, detection.bbox, z):
                continue
            point = rotation @ np.array([(u - cx) * z / fx, (v - cy) * z / fy, z]) + translation
            stickers.append((which, float(best.score), point))
        return stickers

    @staticmethod
    def labels_of(stickers, box):
        return decide([(which, score) for which, score, point in stickers if box.contains(point)])
