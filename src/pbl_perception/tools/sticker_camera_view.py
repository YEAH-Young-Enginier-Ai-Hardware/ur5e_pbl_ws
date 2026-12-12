"""Run the handoff model on saved or live D435i colour images."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


DEFAULT_OUTPUT = Path("data/real/sticker_handoff_check")
TOPICS = {
    'wrist': '/camera/camera/color/image_raw',
    'front': '/front_camera/camera/color/image_raw',
}


def infer(model, frame, confidence, device):
    result = model.predict(frame, imgsz=320, conf=confidence, device=device, verbose=False)[0]
    detections = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        detections.append({
            'class_id': class_id,
            'label': result.names[class_id],
            'confidence': round(box.conf.item(), 5),
            'xyxy_px': box.xyxy[0].tolist(),
        })
    return result, detections


def image_to_bgr(message):
    if message.encoding not in {'rgb8', 'bgr8'}:
        raise ValueError(f'Unsupported camera encoding {message.encoding!r}')
    pixels = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    pixels = pixels[:, :message.width * 3].reshape(message.height, message.width, 3)
    return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR) if message.encoding == 'rgb8' else pixels.copy()


def saved_frames(paths):
    for path in paths:
        if path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as capture:
                frame = capture['colour'].copy()
        else:
            frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f'Unable to read {path}')
        yield path.stem, frame, {'source': str(path)}


def live_frames(samples):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    frames = {name: [] for name in TOPICS}
    last = {name: float('-inf') for name in TOPICS}
    encodings = {name: set() for name in TOPICS}

    def collect(name, message):
        encodings[name].add(message.encoding)
        if len(frames[name]) == samples or message.encoding not in {'rgb8', 'bgr8'}:
            return
        stamp = message.header.stamp.sec + message.header.stamp.nanosec / 1e9
        if stamp - last[name] < 0.3:
            return
        bgr = image_to_bgr(message)
        last[name] = stamp
        frames[name].append((bgr, stamp))

    rclpy.init(args=[])
    node = rclpy.create_node('b5_sticker_handoff_smoke_test')
    try:
        for name, topic in TOPICS.items():
            node.create_subscription(Image, topic, lambda msg, camera=name: collect(camera, msg),
                                     qos_profile_sensor_data)
        deadline = time.monotonic() + 10.
        while time.monotonic() < deadline and any(len(pictures) < samples for pictures in frames.values()):
            rclpy.spin_once(node, timeout_sec=0.15)
        status = {name: {'topic': topic, 'publishers': node.count_publishers(topic),
                         'encodings': sorted(encodings[name]), 'frames_received': len(frames[name])}
                  for name, topic in TOPICS.items()}
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    items = [(f'{name}_{i:02d}', bgr, {'topic': TOPICS[name], 'stamp_seconds': stamp})
             for name, pictures in frames.items() for i, (bgr, stamp) in enumerate(pictures, start=1)]
    return status, items


def save_example(output_dir, camera, expected, confidence, frame, overlay, detections, stamp):
    output = output_dir / 'labeled_examples' / f'{time.strftime("%Y%m%d_%H%M%S")}_{time.time_ns()}_{expected}'
    output.mkdir(parents=True)
    for filename, image in [('frame.jpg', frame), ('prediction.jpg', overlay)]:
        if not cv2.imwrite(str(output / filename), image):
            raise OSError(f'Could not save {output / filename}')
    report = {'topic': TOPICS[camera], 'expected_label': expected,
              'confidence_threshold': confidence, 'stamp_ns': stamp, 'detections': detections}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return output


def show_stream(weights, output, camera, confidence):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image

    torch.set_num_threads(2)
    model = YOLO(str(weights))
    topic = TOPICS[camera]
    title = f'D435i {camera} | conf >= {confidence:.2f} | c: caution, h: heavy, q: quit'
    latest = None
    displayed = None
    last_frame_time = time.monotonic()

    def receive(message):
        nonlocal latest
        latest = message

    rclpy.init(args=[])
    node = rclpy.create_node('b5_sticker_live_view')
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(Image, topic, receive, qos)
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        placeholder = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(placeholder, f'Waiting for {camera} camera ...', (28, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (235, 235, 235), 2)
        cv2.imshow(title, placeholder)
        print(f'Subscribed to {topic}. Capture known labels with c (caution) or h (heavy).', flush=True)
        showing_stale = False
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            if latest is not None:
                frame = image_to_bgr(latest)
                stamp = latest.header.stamp.sec * 10**9 + latest.header.stamp.nanosec
                latest = None
                result, detections = infer(model, frame, confidence=confidence, device='cpu')
                overlay = result.plot()
                displayed = frame, overlay, detections, stamp
                cv2.imshow(title, overlay)
                last_frame_time = time.monotonic()
                showing_stale = False
            elif not showing_stale and time.monotonic() - last_frame_time >= 2.:
                cv2.imshow(title, placeholder)
                showing_stale = True
                displayed = None
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if displayed is not None and key in (ord('c'), ord('h')):
                expected = 'caution' if key == ord('c') else 'heavy'
                path = save_example(output, camera, expected, confidence, *displayed)
                print(f'Saved confirmed {expected} example to {path}', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='*', type=Path)
    parser.add_argument('--weights', type=Path, required=True, help='path to the handoff best.pt checkpoint')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--show', choices=TOPICS, help='display continuous predictions from the chosen camera')
    parser.add_argument('--conf', type=float, help='confidence threshold (viewer 0.50, batch 0.25)')
    args = parser.parse_args()
    weights = args.weights.resolve()
    if not weights.is_file():
        parser.error(f'weights file does not exist: {weights}')
    confidence = args.conf if args.conf is not None else (0.50 if args.show else 0.25)
    if not 0. <= confidence <= 1.:
        parser.error('--conf must be between 0 and 1')
    if args.show:
        if args.images:
            parser.error('--show cannot be combined with saved images')
        show_stream(weights, args.output_dir, args.show, confidence)
        return 0
    live = not args.images
    output = args.output_dir / f'{"live" if live else "offline"}_{time.strftime("%Y%m%d_%H%M%S")}'
    output.mkdir(parents=True, exist_ok=False)
    report = {'weights': str(weights), 'confidence_threshold': confidence, 'images': []}
    if live:
        report['camera_status'], items = live_frames(samples=3)
    else:
        items = list(saved_frames(args.images))
    if items:
        torch.set_num_threads(2)
        model = YOLO(str(weights))
        for name, frame, origin in items:
            result, detections = infer(model, frame, confidence=confidence, device='cpu')
            image_path = output / f'{name}_annotated.jpg'
            if not cv2.imwrite(str(image_path), result.plot()):
                raise OSError(f'Could not save {image_path}')
            report['images'].append({**origin, 'dimensions_px': [frame.shape[1], frame.shape[0]],
                                     'detections': detections, 'timings_ms': result.speed,
                                     'annotated_image': str(image_path)})
    else:
        report['error'] = 'Neither ROS colour topic delivered an RGB/BGR frame.'
    report_path = output / 'report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(report_path.read_text(), end='')
    print(f'Report saved to {report_path}')
    return int('error' in report)


if __name__ == '__main__':
    raise SystemExit(main())
