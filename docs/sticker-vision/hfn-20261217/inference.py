"""Offline H/F/N inference on BGR frames. No ROS or camera driver required."""
import argparse
import json
import os
from pathlib import Path
from collections import Counter, deque
from math import hypot

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
NAMES = {0: "heavy", 1: "fragile", 2: "normal"}
DEFAULT_ROI = (0.25, 0.31, 0.725, 0.97)


class Detector:
    def __init__(self, weights=ROOT / "best.pt", device=None):
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        if not Path(weights).is_file():
            raise FileNotFoundError(weights)
        self.model = YOLO(str(weights))
        if self.model.names != NAMES:
            raise ValueError(f"Unexpected labels: {self.model.names}")

    def detect(self, bgr):
        """Return all boxes. Coordinates refer to the original BGR image."""
        result = self.model.predict(bgr, imgsz=512, conf=0.50, iou=0.70,
                                    rect=True, device=self.device, verbose=False)[0]
        return [dict(code="HFN"[int(c)], score=float(s), xyxy=xyxy)
                for *xyxy, s, c in result.boxes.data.cpu().tolist()]


class Vote:
    """One instance per tracked object. Input must already be filtered for that object."""
    def __init__(self):
        self.history = deque(maxlen=30)
        self.previous = None

    def reset(self):
        self.history.clear()
        self.previous = None

    def update(self, candidates, time_s):
        if len(candidates) != 1:
            self.reset()
            return "HOLD"
        box = candidates[0]
        a, b, c, d = box["xyxy"]
        x, y, size = (a+c)/2, (b+d)/2, hypot(c-a, d-b)
        if self.previous:
            t, px, py, last_size = self.previous
            if not 0 < time_s-t <= 0.5 or hypot(x-px, y-py) > max(last_size, size):
                self.reset()
        self.previous = (time_s, x, y, size)
        self.history.append((time_s, box["code"]))
        while time_s-self.history[0][0] > 2.5:
            self.history.popleft()
        best, count = Counter(k for _, k in self.history).most_common(1)[0]
        if len(self.history) >= 10 and count/len(self.history) >= 0.8 and best == box["code"]:
            return best
        return "HOLD"


def in_roi(boxes, shape, roi=DEFAULT_ROI):
    """2D preview filter only. Use pose and depth for actual held-object association."""
    h, w = shape[:2]
    x0, y0, x1, y1 = roi
    selected = []
    for box in boxes:
        a, b, c, d = box["xyxy"]
        if x0*w <= (a+c)/2 < x1*w and y0*h <= (b+d)/2 < y1*h:
            selected.append(box)
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", nargs="*", type=Path)
    p.add_argument("--output", type=Path, default=Path("predictions"))
    p.add_argument("--device", help="cpu or CUDA device number")
    args = p.parse_args()
    paths = args.images or sorted((ROOT/"test_images").glob("*.jpg"))
    if not paths:
        p.error("No input images")
    model = Detector(device=args.device)
    args.output.mkdir(exist_ok=True, parents=True)
    reports = []
    for index, path in enumerate(paths):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        boxes = model.detect(image)
        for box in boxes:
            x, y, u, v = map(round, box["xyxy"])
            label = f"{box['code']} {box['score']:.2f}"
            cv2.rectangle(image, (x, y), (u, v), (72, 242, 90), 2)
            baseline = max(29, y)
            cv2.rectangle(image, (x, baseline-29), (x+112, baseline), (32, 34, 38), -1)
            cv2.putText(image, label, (x+5, baseline-7), cv2.FONT_HERSHEY_SIMPLEX,
                        0.72, (72, 242, 90), 2, cv2.LINE_AA)
        dest = args.output/f"{index:03d}_{path.stem}.jpg"
        if not cv2.imwrite(str(dest), image):
            raise OSError(dest)
        reports.append(dict(image=path.name, detections=boxes, annotated=dest.name))
        print(path.name, [(b['code'], round(b['score'], 3)) for b in boxes])
    (args.output/"results.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
