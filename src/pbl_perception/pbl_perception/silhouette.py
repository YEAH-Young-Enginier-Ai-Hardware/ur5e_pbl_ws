"""Colour silhouette detector for objects the depth camera cannot see (black PLA).

Matte black PLA absorbs the D435i's infrared pattern; its depth comes back at
table height (measured 2026-12-11: 0-20 mm above the deck for 45-110 mm tall
objects, with both cameras and any laser/exposure setting). On the bright
aluminium deck the same objects are the darkest thing in the colour image.

Method, per dark region inside the workspace:
  1. dark mask: grey level below `dark_level`, morphological opening removes the
     thin dark slots of the profile deck, holes are filled;
  2. every catalog object is a prism standing on the table (z = table_z): its
     silhouette from the camera is the convex hull of the projected top and
     bottom outlines, which depends on its height, so position, yaw and code
     are found together;
  3. for each code, x, y and yaw are refined by coordinate descent on the IoU
     between the predicted and the observed silhouette; the best code wins;
  4. a region no single object fits (IoU < 0.85: touching objects, or an object
     next to the black squares of a calibration board) is split greedily: from
     its most interior point, the object explaining the most dark pixels with the
     least spill (2 * overlap - silhouette area) is fitted, its pixels removed,
     and so on; leftovers smaller than an object are dropped. Such objects are
     judged by their local IoU (the region near the fitted silhouette only).
The result is an Estimate like the depth detector's (top-face centre, closing
yaw, catalog grip), with match_error = (1 - IoU) / 0.1 so that the usual
max_match_error 1.5 means IoU >= 0.85.

Limit: seen from straight above, a tall narrow cylinder and a low wide one can
project to almost the same circle (C3 72x110 vs C4 80x45: under 1 % apart near
the image centre). The side walls separate them further out. `second` and
`margin` on the estimate tell how clear the choice was.
"""
import math

import cv2
import numpy as np

from .catalog import CATALOG, yaw_symmetry
from .geometry import Estimate, Params, wrap

DARK_LEVEL = 70        # grey level (0-255) below which a pixel counts as black PLA
OPEN_PIXELS = 7        # opening kernel: removes the profile slots (a few pixels wide)
MIN_AREA = 900         # px; the ChArUco squares and slot fragments are smaller
MARGIN_PIXELS = 12     # ROI padding around a blob for the IoU
AMBIGUOUS_MARGIN = .02  # IoU difference below which the second code is a real candidate


def outline(code, sides=36):
    """Top-view outline of an object at yaw 0 in its own frame (m), +X = closing direction."""
    item = CATALOG[code]
    if item.shape == 'box':
        hx, hy = item.width / 2, item.length / 2          # short side across the closing axis
        return np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    if item.shape == 'cylinder':
        a = np.linspace(0, 2 * math.pi, sides, endpoint=False)
        r = item.length / 2
        return np.c_[r * np.cos(a), r * np.sin(a)]
    # hexagon: flats perpendicular to +X (across-flats = closing), corners on +-Y
    a = np.radians(np.arange(30, 390, 60))
    r = item.length / 2                                   # circumradius
    return np.c_[r * np.cos(a), r * np.sin(a)]


def project(points, intrinsics, rotation, translation):
    fx, fy, cx, cy = intrinsics
    cam = (np.asarray(points) - translation) @ rotation    # world -> optical frame
    return np.c_[fx * cam[:, 0] / cam[:, 2] + cx, fy * cam[:, 1] / cam[:, 2] + cy]


def back_project(pixels, intrinsics, rotation, translation, z):
    """Pixels -> world points on the horizontal plane at height z."""
    fx, fy, cx, cy = intrinsics
    rays = np.c_[(pixels[:, 0] - cx) / fx, (pixels[:, 1] - cy) / fy, np.ones(len(pixels))] @ rotation.T
    s = (z - translation[2]) / rays[:, 2]
    return translation + rays * s[:, None]


def silhouette(code, x, y, yaw, base_z, intrinsics, rotation, translation):
    """Image polygon (convex hull) of the object standing at (x, y) with closing yaw."""
    o = outline(code)
    c, s = math.cos(yaw), math.sin(yaw)
    xy = o @ np.array([[c, s], [-s, c]]) + (x, y)
    top = np.c_[xy, np.full(len(xy), base_z + CATALOG[code].height)]
    bottom = np.c_[xy, np.full(len(xy), base_z)]
    pix = project(np.vstack((top, bottom)), intrinsics, rotation, translation)
    return cv2.convexHull(pix.astype(np.float32)).reshape(-1, 2)


def dark_mask(colour_bgr, region):
    grey = cv2.cvtColor(colour_bgr, cv2.COLOR_BGR2GRAY)
    dark = ((grey < DARK_LEVEL) & region).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((OPEN_PIXELS, OPEN_PIXELS), np.uint8))
    # fill holes (specular highlights on the black top)
    filled = dark.copy()
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 1, -1)
    return filled.astype(bool)


def workspace_region(shape, intrinsics, rotation, translation, workspace, z):
    corners = np.array([[workspace.x_min, workspace.y_min, z], [workspace.x_max, workspace.y_min, z],
                        [workspace.x_max, workspace.y_max, z], [workspace.x_min, workspace.y_max, z]])
    poly = project(corners, intrinsics, rotation, translation)
    region = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(region, [np.round(poly).astype(np.int32)], 1)
    return region.astype(bool)


class _Fitter:
    """Scores a placed object against a binary dark region (ROI coordinates)."""

    def __init__(self, blob, roi, intrinsics, rotation, translation, base_z, mode='iou'):
        self.blob, self.roi = blob, roi
        self.args = (intrinsics, rotation, translation)
        self.base_z = base_z
        self.area = blob.sum()
        self.canvas = np.zeros(blob.shape, np.uint8)
        self.mode = mode

    def render(self, code, x, y, yaw):
        poly = silhouette(code, x, y, yaw, self.base_z, *self.args) - (self.roi[0], self.roi[1])
        self.canvas[:] = 0
        cv2.fillConvexPoly(self.canvas, np.round(poly * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        return self.canvas.astype(bool)

    def iou(self, code, x, y, yaw):
        pred = self.render(code, x, y, yaw)
        inter = np.logical_and(pred, self.blob).sum()
        if self.mode == 'gain':   # explained dark pixels minus spill, in units of pixels
            return float(2 * inter - pred.sum())
        return inter / (self.area + pred.sum() - inter + 1e-9)

    def fit(self, code, x0, y0, yaws):
        """Coordinate descent on (x, y, yaw) from each starting yaw; best IoU and pose."""
        period = yaw_symmetry(code)
        rotates = period > 0
        best = (-1., x0, y0, 0.)
        for yaw0 in (yaws if rotates else [0.]):
            p = [x0, y0, yaw0]
            score = self.iou(code, *p)
            steps = [.006, .006, math.radians(8)]
            for _ in range(6):
                improved = True
                while improved:
                    improved = False
                    for i in range(3 if rotates else 2):
                        for sign in (1, -1):
                            q = list(p)
                            q[i] += sign * steps[i]
                            s = self.iou(code, *q)
                            if s > score:
                                p, score, improved = q, s, True
                steps = [v / 2 for v in steps]
            if score > best[0]:
                best = (score, *p)
        return best


def detect_dark(colour_bgr, intrinsics, rotation, translation, params=Params(), workspace=None, debug=None,
                codes=None):
    """Estimates for the dark (black PLA) objects in the colour image aligned with the camera pose."""
    from .segmentation import Workspace
    workspace = workspace or Workspace()
    rotation, translation = np.asarray(rotation), np.asarray(translation)
    base_z = params.table_z
    region = workspace_region(colour_bgr.shape, intrinsics, rotation, translation, workspace, base_z)
    mask = dark_mask(colour_bgr, region)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    codes = list(codes or CATALOG)
    estimates, fits = [], []
    h, w = mask.shape
    def fit_all(fitter, pixels, seed=None, yaw_starts=None):
        results = []
        for code in codes:
            item = CATALOG[code]
            mid = back_project(pixels, intrinsics, rotation, translation, base_z + item.height / 2)[:, :2]
            if seed is None:
                x0, y0 = mid.mean(axis=0)
            else:
                x0, y0 = back_project(np.array([seed], float), intrinsics, rotation, translation,
                                      base_z + item.height / 2)[0, :2]
            period = yaw_symmetry(code)
            if not period:
                yaws = [0.]
            elif yaw_starts is not None:
                yaws = [a for a in yaw_starts if a < period]
            else:
                (_, _), (rw, rh), ra = cv2.minAreaRect(mid.astype(np.float32) * 1000)
                closing = math.radians(ra) + (0. if rw < rh else math.pi / 2)
                yaws = [closing, closing + period / 2]
            score, fx, fy, fyaw = fitter.fit(code, x0, y0, yaws)
            results.append((score, code, fx, fy, fyaw))
        results.sort(reverse=True)
        return results

    def make(results, blob, roi, area, score):
        _, code, fx, fy, fyaw = results[0]
        second = results[1] if len(results) > 1 else (0., '', 0., 0., 0.)
        u0, v0, u1, v1 = roi
        e = Estimate(shape=CATALOG[code].shape, box=(u0 - .5, v0 - .5, u1 - .5, v1 - .5))
        e.roi, e.mask, e.num_points = (int(u0), int(v0), int(u1), int(v1)), blob, int(area)
        e.length, e.width, e.height = CATALOG[code].length, CATALOG[code].width, CATALOG[code].height
        error = (1 - score) / .1
        e.code, e.match_error = code, error
        e.grip, e.symmetry = CATALOG[code].grip, yaw_symmetry(code)
        e.yaw = wrap(fyaw, e.symmetry)
        e.center = np.array([fx, fy, base_z + CATALOG[code].height])
        e.ok = error <= params.max_match_error
        if not e.ok:
            e.reason = f'silhouette fits no catalog object well (IoU {score:.2f})'
        e.iou, e.second = float(score), second[1]
        e.second_iou = float(second[0]) if e.second else 0.
        e.ambiguous = bool(e.second) and (results[0][0] - second[0]) < AMBIGUOUS_MARGIN * (
            1 if second[0] <= 1 else max(area, 1))
        if e.ok and e.ambiguous:
            e.reason = f'could also be {second[1]}'
        estimates.append(e)
        fits.append(silhouette(code, fx, fy, fyaw, base_z, intrinsics, rotation, translation))

    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < MIN_AREA:
            continue
        u0, v0 = max(x - MARGIN_PIXELS, 0), max(y - MARGIN_PIXELS, 0)
        u1, v1 = min(x + bw + MARGIN_PIXELS, w), min(y + bh + MARGIN_PIXELS, h)
        blob = labels[v0:v1, u0:u1] == i
        rows, cols = np.nonzero(blob)
        pixels = np.c_[cols + u0, rows + v0].astype(float)
        single = fit_all(_Fitter(blob, (u0, v0), intrinsics, rotation, translation, base_z), pixels)
        if (1 - single[0][0]) / .1 <= params.max_match_error:
            make(single, blob, (u0, v0, u1, v1), area, single[0][0])
            continue
        # Greedy split: touching objects, or an object fused with board squares.
        remaining = blob.copy()
        for _ in range(4):
            if remaining.sum() < MIN_AREA:
                break
            inner = cv2.distanceTransform(remaining.astype(np.uint8), cv2.DIST_L2, 5)
            sv, su = np.unravel_index(np.argmax(inner), inner.shape)
            gain_fitter = _Fitter(remaining, (u0, v0), intrinsics, rotation, translation, base_z, 'gain')
            rows, cols = np.nonzero(remaining)
            pix = np.c_[cols + u0, rows + v0].astype(float)
            results = fit_all(gain_fitter, pix, seed=(su + u0, sv + v0),
                              yaw_starts=[math.radians(a) for a in range(0, 180, 30)])
            gain, code, fx, fy, fyaw = results[0]
            if gain < MIN_AREA * .6:
                break
            pred = gain_fitter.render(code, fx, fy, fyaw)
            # local IoU: the original region near this silhouette only
            near = cv2.dilate(pred.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & blob
            local = (pred & near).sum() / ((pred | near).sum() + 1e-9)
            rescored = [(local if k == 0 else 0., c, a, b, d) for k, (_, c, a, b, d) in enumerate(results)]
            rescored[1:] = [(0., c, a, b, d) for _, c, a, b, d in results[1:]]
            make(rescored, pred & blob, (u0, v0, u1, v1), int((pred & blob).sum()), local)
            estimates[-1].second, estimates[-1].ambiguous = results[1][1], (results[0][0] - results[1][0]) < .05 * results[0][0]
            if estimates[-1].ok and estimates[-1].ambiguous:
                estimates[-1].reason = f'could also be {results[1][1]}'
            estimates[-1].reason = (estimates[-1].reason + ' ' if estimates[-1].reason else '') + '(split region)'
            remaining &= ~pred
    if debug is not None:
        debug.update(dark=mask, region=region, fits=fits)
    return estimates
