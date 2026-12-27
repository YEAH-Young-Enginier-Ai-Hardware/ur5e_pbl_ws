"""Run the released sticker classifier on the held part (front90) and on the top face (close view).

One detector serves both cameras. Each camera keeps its own synchronised RGB,
aligned depth and camera info frames, collected only while the arm is at rest
at that view. Every frame's boxes are published for the perception debug image.
"""
from collections import Counter, deque
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import NamedTuple
import hashlib
import importlib.util
import shutil
import time
from zipfile import ZipFile
from zipimport import zipimporter

import cv2
import message_filters
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformException
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from pbl_perception import side_box
from pbl_perception.catalog import CATALOG
from pbl_perception.object_node import colour_bgr, depth_metres

from .labels import MARGIN, MIN_SIDE, depth_matches_edges, held_box, rotation_matrix, standing_box
from . import pick_demo as pd

RELEASE = 'sticker_hfn_release'
FRONT = '/front_camera/camera'
WRIST = '/camera/camera'
# Published for /pbl/perception/debug_image (object_node draws them):
# the boxes of every processed frame, and one annotated evidence frame per decision.
TOPICS = {'front': '/pbl/sticker_yolo/front', 'wrist': '/pbl/sticker_yolo/wrist'}
IMAGE_WIDTH = 960
LABELS = ('H', 'F', 'N')
# The released Vote needs 10 frames and restarts after any frame without a
# single candidate. Here a frame without exactly one candidate abstains.
MIN_VOTES = 5
AGREEMENT = .8
FRAME_LIMIT = 10
# A subscription created at the view needs discovery time before its first frame.
WAIT = 2.
# The YOLO box of a real sticker on the C3 base measured about 53 mm at the
# front90 stop (172 px at ~0.28 m), above the 52 mm limit kept for the old
# 35 mm design in labels.py. A box must still lie on the held part in depth.
MAX_SIDE = .065
# Only for a second check of front boxes rejected by the centre or edge test.
RECHECK_SCORE = .80
MAX_CENTRE_OVERRUN = .006  # m beyond the usual association margin, tangential to a face
REASONS = {'image': '화면 경계', 'depth': '깊이 없음', 'size': '크기', 'outside': '물체 밖', 'occluded': '가림'}


def load_release(archive, folder):
    """Use the release's Detector with its verified best.pt."""
    module = zipimporter(f'{archive}/{RELEASE}').find_spec('inference')
    inference = importlib.util.module_from_spec(module)
    module.loader.exec_module(inference)
    weights = Path(folder) / 'best.pt'
    with ZipFile(archive) as release:
        checksums = release.read(f'{RELEASE}/SHA256SUMS').decode().splitlines()
        expected, = [digest for digest, name in (line.split() for line in checksums) if name == 'best.pt']
        with release.open(f'{RELEASE}/best.pt') as source, weights.open('wb') as target:
            shutil.copyfileobj(source, target)
    if hashlib.sha256(weights.read_bytes()).hexdigest() != expected:
        raise ValueError('best.pt checksum mismatch')
    import torch
    torch.set_num_threads(2)
    return inference.Detector(weights, device=0 if torch.cuda.is_available() else 'cpu')


def _on_visible_face(patch, left, top, intrinsics, rotation, translation, held, point):
    """Check the inner half of a front detection against a single camera-facing plane.

    A loose box can extend onto the gripper. Use each pixel's measured depth
    so that a sloping face is not flattened to the centre's median depth.
    """
    centre = held.axes @ (point - held.centre)
    if np.any(np.abs(centre) > held.half + MARGIN + MAX_CENTRE_OVERRUN):
        return False
    rows, cols = np.nonzero(np.isfinite(patch) & (patch > 0))
    if len(rows) < max(25, .50 * patch.size):
        return False
    fx, fy, cx, cy = intrinsics
    z = patch[rows, cols]
    camera = np.column_stack(((cols + left - cx) * z / fx, (rows + top - cy) * z / fy, z))
    eye = held.axes @ (translation - held.centre)
    local = camera @ (held.axes @ rotation).T + eye
    inside = np.all(np.abs(local) <= held.half + MARGIN, axis=1)
    quadrants = 2 * (rows >= patch.shape[0] // 2) + (cols >= patch.shape[1] // 2)
    for axis in np.flatnonzero(np.abs(eye) > held.half):
        plane = np.copysign(held.half[axis], eye[axis])
        if abs(centre[axis] - plane) > MARGIN:
            continue
        surface = np.abs(local[:, axis] - plane) <= MARGIN
        # Demand support across the sticker, including substantial overlap
        # with the original volume even when its centre just missed.
        if (surface.mean() >= .85 and np.count_nonzero(surface & inside) >= .30 * patch.size
                and np.min(np.bincount(quadrants[surface], minlength=4)) >= .05 * patch.size):
            return True
    return False


def held_detections(boxes, depth, intrinsics, rotation, translation, held, reasons=None, *, occlusion=True):
    """Associate image boxes with one part using aligned depth and world TF.

    reasons, a Counter, collects why the other boxes were dropped (keys of REASONS).
    Only front90 checks occlusion and can recover an edge/centre rejection
    using measured support across the interior. Wrist association is unchanged.
    """
    fx, fy, cx, cy = intrinsics[0], intrinsics[4], intrinsics[2], intrinsics[5]
    depth_mm = depth*1000
    reasons = Counter() if reasons is None else reasons
    selected = []
    for box in boxes:
        box.pop('recovered', None)
        x0, y0, x1, y1 = box['xyxy']
        if not (0 <= x0 < x1 < depth.shape[1] and 0 <= y0 < y1 < depth.shape[0]):
            box['drop'] = 'image'
            reasons['image'] += 1
            continue
        u, v = (x0+x1)/2, (y0+y1)/2
        half_u, half_v = max((x1-x0)/4, 1.), max((y1-y0)/4, 1.)
        left, top = int(u-half_u), int(v-half_v)
        patch = depth[top:int(v+half_v)+1, left:int(u+half_u)+1]
        valid = patch[patch > 0]
        if valid.size:
            z = float(np.median(valid))
        else:
            # No depth, e.g. closer than the D435 minimum range (closer front
            # view): take the first point of the box's ray inside the held part.
            z = ray_depth(u, v, (fx, fy, cx, cy), rotation, translation, held)
            if z is None:
                box['drop'] = 'depth'
                reasons['depth'] += 1
                continue
        if not all(MIN_SIDE <= size <= MAX_SIDE for size in ((x1-x0)*z/fx, (y1-y0)*z/fy)):
            box['drop'] = 'size'
            reasons['size'] += 1
            continue
        point = translation + rotation @ np.array([(u-cx)*z/fx, (v-cy)*z/fy, z])
        bbox = SimpleNamespace(center=SimpleNamespace(position=SimpleNamespace(x=u, y=v)),
                               size_x=x1-x0, size_y=y1-y0)
        rejected = ''
        if not held.contains(point):
            rejected = 'outside'
        elif occlusion and valid.size and not depth_matches_edges(depth_mm, bbox, z):
            rejected = 'occluded'
        if rejected:
            # The outer edge may be background, but a whole edge still far
            # behind the centre after trimming 20% per side is an occlusion.
            bbox.size_x *= .60
            bbox.size_y *= .60
            if (occlusion and valid.size and box.get('score', 0.) >= RECHECK_SCORE
                    and depth_matches_edges(depth_mm, bbox, z)
                    and _on_visible_face(patch, left, top, (fx, fy, cx, cy), rotation, translation, held, point)):
                box['recovered'] = rejected
            else:
                box['drop'] = rejected
                reasons[rejected] += 1
                continue
        box['drop'] = ''
        selected.append(box)
    return selected


def ray_depth(u, v, intrinsics, rotation, translation, held, near=.10, far=.60, step=.002):
    """Optical-axis depth where pixel (u, v)'s ray first enters the held volume, or None."""
    fx, fy, cx, cy = intrinsics
    ray = rotation @ np.array([(u-cx)/fx, (v-cy)/fy, 1.])
    for z in np.arange(near, far, step):
        if held.contains(translation + ray*z):
            return float(z)
    return None


def vote(per_frame):
    """(label or '?', reason) from the associated candidates of each frame.

    A frame counts only with exactly one candidate. A label needs MIN_VOTES
    such frames and AGREEMENT of them. A missing sticker is never N.
    """
    codes = [frame[0]['code'] for frame in per_frame if len(frame) == 1]
    if not codes:
        if any(per_frame):
            return '?', '복수 후보만 검출'
        return '?', '물체 위 스티커 없음'
    best, count = Counter(codes).most_common(1)[0]
    if len(codes) < MIN_VOTES:
        return '?', f'유효 프레임 부족 {len(codes)}/{MIN_VOTES}'
    if count/len(codes) < AGREEMENT:
        return '?', f'투표 불일치 {best} {count}/{len(codes)} < {AGREEMENT:.0%}'
    if best not in LABELS:
        return '?', f'알 수 없는 클래스 {best}'
    return best, ''


class PreviewFrame(NamedTuple):
    """Read-only references to one exposure, never a box from a different frame."""
    colour: Image | None
    boxes: tuple = ()
    status: str = ''
    result: str = ''


class CameraFrames:
    """RGB, aligned depth and camera info of one camera, subscribed only while collecting.

    Full HD wrist frames are large. Keeping them subscribed between readings
    loads the system that also has to deliver the perception depth bursts.
    """

    def __init__(self, node, namespace):
        self.node, self.namespace = node, namespace
        self.frames = deque(maxlen=FRAME_LIMIT)
        self.since = None
        self.inputs, self.sync = [], None
        self.on_preview = self.preview = None

    def start(self, since):
        self.stop()
        self.since = since
        if self.on_preview:
            # One slot per reading. The panel may skip frames, the voter never does.
            self.preview = deque(maxlen=1)
            self.on_preview((self.namespace, self.preview))
        self.inputs = [message_filters.Subscriber(self.node, msg, f'{self.namespace}/{suffix}',
                                                  qos_profile=qos_profile_sensor_data)
                       for msg, suffix in ((Image, 'color/image_raw'),
                                           (Image, 'aligned_depth_to_color/image_raw'),
                                           (CameraInfo, 'aligned_depth_to_color/camera_info'))]
        self.sync = message_filters.ApproximateTimeSynchronizer(self.inputs, 10, .034)
        self.sync.registerCallback(self.on_pair)

    def stop(self, *, deciding=False):
        preview, self.preview = self.preview, None
        if preview is not None and not deciding:
            # The view ended before a sticker reading was requested.
            preview.append(PreviewFrame(None, status='검사 취소', result='?'))
        self.since = None
        self.frames.clear()
        for subscriber in self.inputs:
            self.node.destroy_subscription(subscriber.sub)
        self.inputs, self.sync = [], None
        return preview

    @property
    def active(self):
        return bool(self.inputs)

    def on_pair(self, colour, depth, info):
        stamp = Time.from_msg(colour.header.stamp)
        if (self.since is not None and stamp > self.since
                and Time.from_msg(depth.header.stamp) > self.since
                and Time.from_msg(info.header.stamp) > self.since
                and colour.encoding in ('rgb8', 'bgr8')
                and colour.header.frame_id == depth.header.frame_id == info.header.frame_id
                and (colour.width, colour.height) == (depth.width, depth.height) == (info.width, info.height)
                and min(info.k[0], info.k[4]) > 0
                and (not self.frames or self.frames[-1][0] < stamp)):
            self.frames.append((stamp, colour, depth, info))
            if self.preview is not None:
                self.preview.append(PreviewFrame(colour))


class FrontYolo:
    """Sticker reading for the front90 stop and, optionally, the close top view."""

    def __init__(self, node, *, top=True):
        from ament_index_python.packages import get_package_share_directory

        archive = Path(get_package_share_directory('pbl_task')) / 'models' / f'{RELEASE}.zip'
        self.node = node
        self.model_directory = TemporaryDirectory(prefix='pbl-front-yolo-')
        self.detector = load_release(archive, self.model_directory.name)
        self.detector.detect(np.zeros((360, 640, 3), dtype=np.uint8))
        self.cameras = {'front': CameraFrames(node, FRONT)}
        if top:
            self.cameras['wrist'] = CameraFrames(node, WRIST)
        self.boxes = {name: node.create_publisher(Detection2DArray, TOPICS[name], 2) for name in self.cameras}
        self.images = {name: node.create_publisher(Image, TOPICS[name]+'/image', 1) for name in self.cameras}
        self.report = ''
        self.raw = 0          # raw YOLO boxes of the last reading, before association
        self.associated_frames = 0
        self.banner = []
        self.evidence = None

    # Backwards-compatible handles for the front camera.
    @property
    def frames(self):
        return self.cameras['front'].frames

    @property
    def since(self):
        return self.cameras['front'].since

    def decide(self, grasp):
        """Front90: the part is held. Associate boxes with the attached volume."""
        item = side_box.part_of(grasp.obj)

        def volume(stamp):
            tcp = self.node.tf.lookup_transform(pd.WORLD, pd.TCP, stamp).transform
            return held_box(rotation_matrix(tcp.rotation),
                            (tcp.translation.x, tcp.translation.y, tcp.translation.z),
                            item, grasp.tcp_z-pd.TABLE_Z-item.height/2)

        return self._decide('front', volume, f'정면 YOLO · {grasp.obj.code}')

    def decide_top(self, obj):
        """Close top view: the part stands on the supply at its aligned pose."""
        box = standing_box(obj, side_box.envelope_of(obj))
        return self._decide('wrist', lambda stamp: box, f'근접 윗면 YOLO · {obj.code}')

    def _decide(self, name, volume, title):
        camera = self.cameras[name]
        deadline = time.monotonic()+pd.patience(WAIT)
        while len(camera.frames) < MIN_VOTES and time.monotonic() < deadline:
            self.node.pause(.05)
        frames = list(camera.frames)
        preview = camera.stop(deciding=True)
        self.evidence = None
        try:
            label, reason = self._read(name, volume, title, frames, preview)
            self.publish_evidence(name)
        except Exception:
            if preview is not None:
                preview.append(PreviewFrame(None, status='판독 중단', result='?'))
            raise
        if preview is not None:
            # Use the same exposure as the ROS evidence image, even if the last
            # processed frame had no box. Never reuse a previous reading.
            colour, boxes = self.evidence or (frames[-1][1] if frames else None, ())
            preview.append(PreviewFrame(colour, tuple(boxes), reason or f'{len(frames)}장 판독', label))
        return label

    def _read(self, name, volume, title, frames, preview):
        self.valid_inspection = False
        if len(frames) < MIN_VOTES:
            if frames:
                self.evidence = (frames[-1][1], [])
            reason = f'프레임 부족 {len(frames)}/{MIN_VOTES}'
            label = self._finish(title, '?', reason, len(frames), 0, [], Counter(), 0)
            return label, reason
        per_frame, reasons, raw, tf_errors = [], Counter(), 0, 0
        for stamp, colour, depth, info in frames:
            try:
                pose = self.node.tf.lookup_transform(pd.WORLD, colour.header.frame_id, stamp).transform
                held = volume(stamp)
            except TransformException:
                tf_errors += 1
                per_frame.append([])
                continue
            boxes = self.detector.detect(colour_bgr(colour))
            raw += len(boxes)
            selected = held_detections(boxes, depth_metres(depth), info.k, rotation_matrix(pose.rotation),
                                       np.array([pose.translation.x, pose.translation.y, pose.translation.z]),
                                       held, reasons, occlusion=name == 'front')
            per_frame.append(selected)
            self.publish(name, colour.header, boxes)
            if preview is not None:
                preview.append(PreviewFrame(colour, tuple(boxes), f'판독 중  {len(per_frame)}/{len(frames)}'))
            # Show the latest frame with a box on the part, else the latest frame.
            if selected or self.evidence is None or not any(not b.get('drop', '') for b in self.evidence[1]):
                self.evidence = (colour, boxes)
            self.node.pause(.01)
        self.valid_inspection = len(frames) - tf_errors >= MIN_VOTES
        label, reason = vote(per_frame)
        if name == 'front' and raw and not any(per_frame) and reasons:
            reason = '검출 후보 모두 필터 탈락'
        label = self._finish(title, label, reason, len(frames), raw, per_frame, reasons, tf_errors)
        return label, 'TF 확인 실패' if tf_errors == len(frames) else reason

    def _finish(self, title, label, reason, frames, raw, per_frame, reasons, tf_errors):
        self.raw = raw
        single = sum(len(f) == 1 for f in per_frame)
        many = sum(len(f) > 1 for f in per_frame)
        self.associated_frames = single + many
        votes = Counter(f[0]['code'] for f in per_frame if len(f) == 1)
        parts = [f'프레임 {frames}장', f'원본 검출 {raw}개',
                 f'물체 연관 1개 {single}장' + (f' · 2개 이상 {many}장' if many else '')]
        recovered = Counter(b['recovered'] for frame in per_frame for b in frame if b.get('recovered'))
        if recovered:
            parts.append('표면 재확인 통과 ' + ' / '.join(f'{REASONS[k]} {v}' for k, v in recovered.most_common()))
        if reasons:
            parts.append('탈락 ' + ' / '.join(f'{REASONS[k]} {v}' for k, v in reasons.most_common()))
        if tf_errors:
            parts.append(f'TF 실패 {tf_errors}장')
        if votes:
            parts.append('표 ' + ' / '.join(f'{k} {v}' for k, v in votes.most_common()))
        result = label if label != '?' else '미확인 (?)'
        self.report = f'{title} · {result}' + (f' · {reason}' if reason else '') + ' | ' + ' · '.join(parts)
        # OpenCV text has no Hangul. The image banner uses English.
        why = {'프레임 부족': 'too few frames', '물체 위 스티커 없음': 'no sticker on the part',
               '검출 후보 모두 필터 탈락': 'all boxes filtered out',
               '복수 후보만 검출': 'multiple candidates only',
               '유효 프레임 부족': 'too few single-box frames', '투표 불일치': 'votes disagree',
               '알 수 없는 클래스': 'unknown class'}
        cause = next((v for k, v in why.items() if reason.startswith(k)), reason)
        self.banner = [f'{title.split(" · ")[-1]}  result {label}' + (f'  ({cause})' if cause else ''),
                       f'frames {frames}  raw boxes {raw}  one box on part {single}'
                       + (f'  multi {many}' if many else '')
                       + ('  votes ' + ' '.join(f'{k}{v}' for k, v in votes.most_common()) if votes else '')]
        self.node.get_logger().info(self.report)
        return label

    def publish_evidence(self, name):
        """One annotated frame the decision used, for the debug image."""
        if self.evidence is None:
            return
        from pbl_perception import debug_view

        colour, boxes = self.evidence
        image = colour_bgr(colour).copy()
        scale = min(1., IMAGE_WIDTH/image.shape[1])
        if scale < 1.:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        debug_view.draw_yolo(image, [(b['code'], b['score'], b['xyxy'], b.get('drop', '')) for b in boxes], scale)
        camera = 'wrist close top' if name == 'wrist' else 'front90'
        debug_view.banner(image, [f'YOLO {camera}: ' + self.banner[0], *self.banner[1:]])
        image = np.ascontiguousarray(image)
        self.images[name].publish(Image(header=colour.header, height=image.shape[0], width=image.shape[1],
                                        encoding='bgr8', step=image.shape[1]*3, data=image.tobytes()))

    def publish(self, name, header, boxes):
        """Every box of one frame. id is '' if it lies on the part, else the drop reason."""
        message = Detection2DArray(header=header)
        for box in boxes:
            x0, y0, x1, y1 = box['xyxy']
            detection = Detection2D(header=header, id=box.get('drop', ''))
            detection.bbox.center.position.x, detection.bbox.center.position.y = (x0+x1)/2, (y0+y1)/2
            detection.bbox.size_x, detection.bbox.size_y = x1-x0, y1-y0
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id, hypothesis.hypothesis.score = box['code'], float(box['score'])
            detection.results.append(hypothesis)
            message.detections.append(detection)
        self.boxes[name].publish(message)
