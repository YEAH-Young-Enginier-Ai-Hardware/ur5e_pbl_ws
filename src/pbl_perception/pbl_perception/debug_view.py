"""Debug image of the perception: what the camera sees and what the depth processing did.

Left panel (live): the colour image with the last detection projected onto it
through the current camera pose: top-face outline, code, gripper closing
direction, and the work area searched. Rejected candidates are red.

Right panel (from the last detect call): the depth processing itself. Height
above the table is coloured (dark = table), steep pixels removed as edges are
white, and each top face found is filled (green accepted, red rejected).

ROS-free: takes numpy images and Estimates, returns a BGR image.
"""
import math

import cv2
import numpy as np

from . import side_box, side_hex
from .catalog import CATALOG

FONT = cv2.FONT_HERSHEY_SIMPLEX
# BGR
SHAPE_BGR = {'box': (240, 190, 75), 'cylinder': (50, 205, 240), 'hex': (100, 215, 100)}
ACCEPTED_BGR = (90, 220, 90)
REJECTED_BGR = (60, 60, 235)
CLOSING_BGR = (0, 230, 255)
HEIGHT_RANGE = .12  # m, top of the colour scale (tallest object is 110 mm)


def outline(e, sides=24):
    """Top-face polygon (world XY) of an estimate: catalog size if accepted, measured otherwise."""
    x, y = e.center[0], e.center[1]
    item = CATALOG.get(e.code) if e.ok else None
    shape = item.shape if item else e.shape
    if shape in side_box.SHAPES:
        return side_box.footprint(e.code, shape) @ np.array([
            [math.cos(e.yaw), math.sin(e.yaw)], [-math.sin(e.yaw), math.cos(e.yaw)]]) + [x, y]
    if shape == side_hex.SHAPE:
        part = CATALOG[e.code]
        # Horizontal axis is the length of the prism. Only its top flat is at top Z.
        u = np.array([math.cos(e.yaw), math.sin(e.yaw)]) * part.height / 2
        v = np.array([-math.sin(e.yaw), math.cos(e.yaw)]) * part.length / 4
        return np.array([[x, y]+a*u+b*v for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    length, width = (item.length, item.width) if item else (e.length, e.width)
    if shape == 'box' or not shape:
        # +X of the estimate is the closing direction, across the short side.
        u = np.array([math.cos(e.yaw), math.sin(e.yaw)]) * width / 2
        v = np.array([-math.sin(e.yaw), math.cos(e.yaw)]) * length / 2
        return np.array([[x, y] + a * u + b * v for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    radius = length / 2
    phase, count = (e.yaw + math.pi / 6, 6) if shape == 'hex' else (0., sides)
    return np.array([[x + radius * math.cos(phase + 2 * math.pi * k / count),
                      y + radius * math.sin(phase + 2 * math.pi * k / count)] for k in range(count)])


def project(points, intrinsics, rotation, translation):
    """World points (N x 3) -> pixels (N x 2) for a camera at rotation/translation (world <- optical)."""
    fx, fy, cx, cy = intrinsics
    camera = (np.asarray(points, float) - translation) @ rotation
    camera[:, 2] = np.maximum(camera[:, 2], 1e-3)
    return np.stack((fx * camera[:, 0] / camera[:, 2] + cx, fy * camera[:, 1] / camera[:, 2] + cy), axis=1)


def text(image, line, origin, scale=.45, colour=(255, 255, 255)):
    cv2.putText(image, line, origin, FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, line, origin, FONT, scale, colour, 1, cv2.LINE_AA)


def banner(image, lines):
    height = 8 + 18 * len(lines)
    image[:height] = (image[:height] * .35).astype(np.uint8)
    for i, line in enumerate(lines):
        text(image, line, (6, 18 + 18 * i))


def refill_badge(image, refill):
    """Operator's refill signal in the top-right corner: True REFILL OK (green), False WAIT (red)."""
    line, colour = ('REFILL OK - put 1 object on the table', (40, 170, 40)) if refill else \
        ('WAIT - hands off the table', (40, 40, 200))
    (width, height), _ = cv2.getTextSize(line, FONT, .8, 2)
    x0 = image.shape[1] - width - 24
    cv2.rectangle(image, (x0, 0), (image.shape[1], height + 24), colour, -1)
    cv2.putText(image, line, (x0 + 12, height + 12), FONT, .8, (255, 255, 255), 2, cv2.LINE_AA)


SUPPLY_BGR = (0, 200, 255)


def camera_panel(colour_bgr, estimates, intrinsics, rotation, translation, workspace=None,
                 table_z=0., title='', supply=None):
    """Colour image with the estimates drawn through the current camera pose.

    supply: (x0, x1, y0, y1) supply area, drawn only. Parts may overhang it.
    """
    image = colour_bgr.copy()
    if workspace is not None:
        corners = [(workspace.x_min, workspace.y_min), (workspace.x_max, workspace.y_min),
                   (workspace.x_max, workspace.y_max), (workspace.x_min, workspace.y_max)]
        pixels = project([(x, y, table_z) for x, y in corners], intrinsics, rotation, translation)
        cv2.polylines(image, [np.round(pixels).astype(np.int32)], True, (170, 170, 170), 1, cv2.LINE_AA)
    if supply is not None:
        x0, x1, y0, y1 = supply
        pixels = project([(x0, y0, table_z), (x1, y0, table_z), (x1, y1, table_z), (x0, y1, table_z)],
                         intrinsics, rotation, translation)
        cv2.polylines(image, [np.round(pixels).astype(np.int32)], True, SUPPLY_BGR, 1, cv2.LINE_AA)
    for e in estimates:
        polygon = outline(e)
        top = np.column_stack((polygon, np.full(len(polygon), e.center[2])))
        pixels = np.round(project(top, intrinsics, rotation, translation)).astype(np.int32)
        colour = SHAPE_BGR.get(e.shape, ACCEPTED_BGR) if e.ok else REJECTED_BGR
        cv2.polylines(image, [pixels], True, colour, 2, cv2.LINE_AA)
        centre = project([e.center], intrinsics, rotation, translation)[0]
        if e.ok:
            half = e.grip / 2 + .012
            axis = np.array([math.cos(e.yaw), math.sin(e.yaw), 0.]) * half
            ends = np.round(project([e.center - axis, e.center + axis], intrinsics, rotation, translation)).astype(int)
            cv2.line(image, tuple(ends[0]), tuple(ends[1]), CLOSING_BGR, 2, cv2.LINE_AA)
            name = f'{e.code} {e.label}' if e.label else e.code
            text(image, f'{name} {e.grip * 1000:.0f}mm', (int(centre[0]) - 30, int(pixels[:, 1].min()) - 5))
        else:
            text(image, f'X {e.code or e.shape}', (int(centre[0]) - 20, int(centre[1])), colour=(120, 120, 255))
    banner(image, [title or 'camera', 'outline: last detection  yellow: gripper closing  grey: search area'
                   + ('  orange: supply area (shown only)' if supply is not None else '')])
    return image


def cv_panel(debug, estimates, title='', size=None):
    """Height map of the last detection with the steep pixels and the top faces found."""
    height = debug['height']
    above, steep = debug['above'], debug['steep']
    scale = np.clip(height / HEIGHT_RANGE, 0, 1)
    image = cv2.applyColorMap((scale * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    image[~above] = (image[~above] * .25).astype(np.uint8)
    if 'foreground' in debug:
        image[~debug['foreground']] = 0
    image[steep] = (255, 255, 255)
    overlay = image.copy()
    labels = []
    for e in estimates:
        if e.mask is None:
            continue
        u0, v0, u1, v1 = e.roi
        colour = ACCEPTED_BGR if e.ok else REJECTED_BGR
        overlay[v0:v1, u0:u1][e.mask] = colour
    image = cv2.addWeighted(overlay, .3, image, .7, 0)
    image[steep] = (255, 255, 255)  # on top, so the removed edges stay visible
    for e in estimates:
        if e.mask is None:
            continue
        u0, v0, u1, v1 = e.roi
        contours, _ = cv2.findContours(e.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        colour = ACCEPTED_BGR if e.ok else REJECTED_BGR
        cv2.drawContours(image, contours, -1, colour, 2, offset=(u0, v0))
        rows, cols = np.nonzero(e.mask)
        centre = (u0 + cols.mean(), v0 + rows.mean())
        line = (f'{e.code} h{e.height * 1000:.0f} e{e.match_error:.2f}' if e.ok
                else f'X {e.code or "?"} e{min(e.match_error, 99):.1f}')
        labels.append((line, centre))
    sx = sy = 1.
    if size and size != (image.shape[1], image.shape[0]):
        sx, sy = size[0] / image.shape[1], size[1] / image.shape[0]
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    for line, (u, v) in labels:
        text(image, line, (int(u * sx) - 22, int(v * sy) + 4), .4)
    detail = ('black: background' if 'foreground' in debug else
              f'white: edge (step > {debug["threshold"] * 1000:.0f} mm)')
    banner(image, [title or 'depth processing',
                   f'colour: height 0-{HEIGHT_RANGE * 1000:.0f} mm  {detail}  green: top face  red: rejected'])
    return image


# Same thresholds as pbl_task/labels.py: score >= READABLE -> class trusted,
# >= PRESENT -> a sticker is there but cannot be read ('?').
LABEL_READABLE, LABEL_PRESENT = .9, .05
LABEL_BGR = {'H': (60, 60, 235), 'F': (0, 165, 255)}
PARTIAL_BGR = (200, 200, 200)


def sticker_letter(class_id):
    name = class_id[len('label_'):] if class_id.startswith('label_') else class_id
    return name[0] if name[:1] in ('H', 'F') else None


def draw_stickers(image, stickers, scale=1., offset=(0, 0)):
    """stickers: [(class_id, score, (x0, y0, x1, y1))] in full-resolution pixels."""
    for class_id, score, (x0, y0, x1, y1) in stickers:
        which = sticker_letter(class_id)
        if which is None or score < LABEL_PRESENT:
            continue
        readable = score >= LABEL_READABLE
        colour = LABEL_BGR[which] if readable else PARTIAL_BGR
        a = (int(round(x0 * scale - offset[0])), int(round(y0 * scale - offset[1])))
        b = (int(round(x1 * scale - offset[0])), int(round(y1 * scale - offset[1])))
        cv2.rectangle(image, a, b, colour, 2, cv2.LINE_AA)
        text(image, f'{which} {score:.2f}' if readable else f'? {score:.2f}', (a[0], max(a[1] - 4, 12)),
             .45, colour)


# Sticker YOLO run by the real task (pbl_task.front_yolo): H, F and N classes.
YOLO_BGR = {'H': (60, 60, 235), 'F': (0, 165, 255), 'N': (255, 200, 0)}
YOLO_DROPS = {'image': 'edge', 'depth': 'no depth', 'size': 'size', 'outside': 'off part', 'occluded': 'occluded'}


def draw_yolo(image, boxes, scale=1., offset=(0, 0)):
    """boxes: [(class, score, (x0, y0, x1, y1), drop)] in full-resolution pixels.

    A box on the part (drop '') is drawn thick in its class colour. A dropped
    box is thin grey with the reason, so the reading can be diagnosed.
    """
    for code, score, (x0, y0, x1, y1), drop in boxes:
        kept = not drop
        colour = YOLO_BGR.get(code, (255, 255, 255)) if kept else PARTIAL_BGR
        a = (int(round(x0 * scale - offset[0])), int(round(y0 * scale - offset[1])))
        b = (int(round(x1 * scale - offset[0])), int(round(y1 * scale - offset[1])))
        cv2.rectangle(image, a, b, colour, 3 if kept else 1, cv2.LINE_AA)
        label = f'YOLO {code} {score:.2f}' + ('' if kept else f' x {YOLO_DROPS.get(drop, drop)}')
        text(image, label, (a[0], max(a[1] - 4, 12)), .45, colour)


def front_panel(colour_bgr, stickers, zoom_centre, size, status='', *, overlay=True, yolo=()):
    """Fixed camera: whole frame (left) and the inspection area at full resolution (right).

    stickers as in draw_stickers; zoom_centre: pixel the zoom is centred on, or None.
    size: (width, height) of each half.
    """
    width, height = size
    rows, cols = colour_bgr.shape[:2]
    scale = min(width / cols, height / rows)
    whole = cv2.resize(colour_bgr, (int(cols * scale), int(rows * scale)), interpolation=cv2.INTER_AREA)
    left = np.zeros((height, width, 3), np.uint8)
    left[:whole.shape[0], :whole.shape[1]] = whole
    if zoom_centre is None:
        zoom_centre = (cols / 2, rows / 2)
    x0 = int(np.clip(zoom_centre[0] - width / 2, 0, max(cols - width, 0)))
    y0 = int(np.clip(zoom_centre[1] - height / 2, 0, max(rows - height, 0)))
    right = np.zeros((height, width, 3), np.uint8)
    crop = colour_bgr[y0:y0 + height, x0:x0 + width]
    right[:crop.shape[0], :crop.shape[1]] = crop
    if not overlay:
        return np.hstack((left, right))
    draw_stickers(left, stickers, scale)
    draw_stickers(right, stickers, 1., (x0, y0))
    draw_yolo(left, yolo, scale)
    draw_yolo(right, yolo, 1., (x0, y0))
    cv2.rectangle(left, (int(x0 * scale), int(y0 * scale)),
                  (int((x0 + width) * scale), int((y0 + height) * scale)), (255, 255, 255), 1, cv2.LINE_AA)
    banner(left, ['fixed camera (mast D435i, live)',
                  'red: H  orange: F  cyan: N  grey: partly seen or dropped  white: zoom'])
    banner(right, ['inspection area (full resolution)', status or 'label reading: idle'])
    return np.hstack((left, right))


def live_height_panel(depth, intrinsics, rotation, translation, table_z, title=''):
    """Live depth as height above table_z (same colours as cv_panel); grey where depth is missing."""
    fx, fy, cx, cy = intrinsics
    rows, cols = depth.shape
    u, v = np.meshgrid(np.arange(cols), np.arange(rows))
    camera = np.stack(((u - cx) * depth / fx, (v - cy) * depth / fy, depth), axis=-1)
    height = (camera @ np.asarray(rotation).T + np.asarray(translation))[..., 2] - table_z
    valid = depth > 0
    scale = np.clip(height / HEIGHT_RANGE, 0, 1)
    image = cv2.applyColorMap((scale * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    image[~valid] = (60, 60, 60)
    banner(image, [title or 'depth (live)',
                   f'colour: height above table 0-{HEIGHT_RANGE * 1000:.0f} mm  grey: no depth  '
                   f'valid {valid.mean() * 100:.0f}%'])
    return image


def letterbox(image, size, footer=''):
    """Fit an image into (width, height) without distortion, with an optional bottom line."""
    width, height = size
    rows, cols = image.shape[:2]
    scale = min(width / cols, height / rows)
    fitted = cv2.resize(image, (max(1, int(cols * scale)), max(1, int(rows * scale))), interpolation=cv2.INTER_AREA)
    panel = np.zeros((height, width, 3), np.uint8)
    y, x = (height - fitted.shape[0]) // 2, (width - fitted.shape[1]) // 2
    panel[y:y + fitted.shape[0], x:x + fitted.shape[1]] = fitted
    if footer:
        text(panel, footer, (8, height - 8), .45)
    return panel


def placeholder(shape, lines):
    image = np.full(shape, 40, np.uint8)
    for i, line in enumerate(lines):
        text(image, line, (20, shape[0] // 2 + 22 * i))
    return image
