"""Object pose and size from aligned depth inside a 2D detection box.

For every shape detection (``box``, ``cylinder`` or ``hex``):

1. Crop the detection box, plus a few pixels of padding, from the depth image
   aligned to the colour image.
2. Back-project the pixels with the camera intrinsics and move them to the
   world frame.
3. Drop the staging surface: keep points more than ``min_height`` above it.
4. Find the top height as the dominant height in the middle of the detection
   box (histogram mode, refined by a median). The middle is mostly the
   target's top face even when a taller neighbour or a side face seen in
   perspective reaches into the box. The band widens with the measured noise.
5. Keep the top-face pixels in that band and, among their connected regions,
   the one that covers the middle of the box. This drops neighbours and side
   faces, which would otherwise inflate the size.
6. Fit the top face. Boxes and hexagonal prisms use the direction of minimum
   width, which is the gripper closing axis (short side / across flats).
   Cylinders use the mean width over several directions.
7. Snap the measured length, width and height to the catalog.

Sticker detections (``label_N`` and so on) are then attached to the object
whose top face contains the sticker centre.
"""
import math
from dataclasses import dataclass, field
from typing import Optional, Tuple
import warnings

import cv2
import numpy as np

from .catalog import CATALOG, SHAPES, match, yaw_symmetry

KERNEL = np.ones((3, 3), np.uint8)


@dataclass
class Params:
    table_z: float = 0.0          # world Z of the staging surface (m)
    min_height: float = 0.010     # lower points belong to the table
    max_height: float = 0.200
    top_band: float = 0.008       # +- band around the top height (m)
    roi_padding: int = 6          # pixels added around each detection box
    inner_fraction: float = 0.5   # central share of the box used to pick the object region
    trim_points: int = 2          # outermost points ignored on each side when measuring extents
    min_points: int = 40
    max_match_error: float = 1.5  # catalog residual above which the estimate is rejected (sim max 0.9)
    min_top_area: float = 0.0012  # minimum depth-segmented top area (m²)
    split_merged_tops: bool = False  # retry oversized, rejected depth regions in the same frame


@dataclass
class Estimate:
    shape: str
    box: Tuple[float, float, float, float]
    ok: bool = False
    reason: str = ''
    code: str = ''
    label: str = ''
    label_score: float = 0.0
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))  # top-face centre, world
    yaw: float = 0.0        # gripper closing direction about +Z (rad)
    length: float = 0.0     # measured top-view size (m), see catalog.py
    width: float = 0.0
    height: float = 0.0
    grip: float = 0.0       # catalog grasp width (m)
    symmetry: float = 0.0   # yaw period (rad); 0 means any yaw
    match_error: float = math.inf
    num_points: int = 0
    roi: Tuple[int, int, int, int] = (0, 0, 0, 0)  # u0, v0, u1, v1 (exclusive)
    mask: Optional[np.ndarray] = None               # top-face pixels inside roi


def wrap(angle, period):
    """Map an angle into [-period/2, period/2). A period of 0 returns 0."""
    if period <= 0:
        return 0.0
    return (angle + period / 2) % period - period / 2


def fuse(frames):
    """Per-pixel median of several depth frames (m). Pixels valid in under half are 0."""
    stack = np.stack(frames).astype(np.float32, copy=False)
    if len(frames) == 5:
        # The normal wrist capture. Avoid a full masked-array nanmedian on
        # 5 x 1080p. Missing values sort before all valid (positive) depths.
        stack[~np.isfinite(stack)] = 0
        stack.sort(axis=0)
        a, b, c, d, _ = stack
        # With 5, 4 or 3 valid depths the median is c, (c+d)/2 or d.
        return np.where(a > 0, c, np.where(b > 0, (c+d)*.5, np.where(c > 0, d, 0.)))
    stack[~(stack > 0)] = np.nan
    count = np.isfinite(stack).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        fused = np.nanmedian(stack, axis=0)
    fused[count < (len(frames) + 1) // 2] = 0
    return np.nan_to_num(fused, nan=0.0)


def _extents(points, angles, trim):
    """Width and middle of the points along each angle, ignoring `trim` points per side.

    A fixed point count (not a percentage) keeps sharp box corners: they hold
    few points, and a percentage trim cuts them off on diagonal directions.
    """
    directions = np.stack((np.cos(angles), np.sin(angles)))
    # At full HD a single top can span thousands of points. Only two order
    # statistics per direction are needed, with the points contiguous.
    projected = np.einsum('ij,jk->ki', points, directions, order='C')
    k = min(int(trim), (len(points) - 1) // 2)
    projected.partition((k, len(points) - 1 - k), axis=1)
    low, high = projected[:, k], projected[:, -1-k]
    return high - low, (high + low) / 2


def _closing_axis(points, trim):
    coarse = np.radians(np.arange(0., 180., 1.))
    widths, _ = _extents(points, coarse, trim)
    best = coarse[int(np.argmin(widths))]
    fine = best + np.radians(np.arange(-1., 1.0001, .05))
    widths, _ = _extents(points, fine, trim)
    return float(fine[int(np.argmin(widths))])


def _top_surface(heights, band, bin_size=.002, iterations=8):
    """Height of the dominant flat surface and a band wide enough for its noise.

    Starts at the histogram mode (unbiased for symmetric noise, unlike a high
    percentile) and refines it with the median of the points inside the band.
    """
    edges = np.arange(heights.min(), heights.max() + 2 * bin_size, bin_size)
    counts = np.convolve(np.histogram(heights, edges)[0], [1, 2, 1], mode='same')
    level = edges[int(np.argmax(counts))] + bin_size / 2
    width = band
    for _ in range(iterations):
        inside = heights[np.abs(heights - level) < width]
        if inside.size == 0:
            break
        new_level = float(np.median(inside))
        spread = 1.4826 * float(np.median(np.abs(inside - new_level)))
        width = min(max(band, 3 * spread), 2.5 * band)
        if abs(new_level - level) < 2e-4:
            level = new_level
            break
        level = new_level
    return level, width


def _largest(mask):
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if count <= 2:
        return mask.astype(bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def _pixel_range(low, high, limit, padding):
    """Pixel index range [start, stop) covered by box edges low..high."""
    start = int(math.floor(low + .5)) - padding
    stop = int(math.ceil(high - .5)) + 1 + padding
    return max(start, 0), min(stop, limit)


def estimate_object(depth, intrinsics, rotation, translation, box, shape, params=Params()):
    """Estimate one object.

    depth: (H, W) metres, aligned to the colour image, 0 where invalid.
    intrinsics: (fx, fy, cx, cy). rotation, translation: camera optical frame in world.
    box: (x_min, y_min, x_max, y_max) pixel edges. shape: 'box', 'cylinder' or 'hex'.
    """
    estimate = Estimate(shape=shape, box=tuple(float(b) for b in box))
    if shape not in SHAPES:
        estimate.reason = f'unknown shape {shape!r}'
        return estimate
    rows, cols = depth.shape
    x0, y0, x1, y1 = box
    u0, u1 = _pixel_range(x0, x1, cols, params.roi_padding)
    v0, v1 = _pixel_range(y0, y1, rows, params.roi_padding)
    estimate.roi = (u0, v0, u1, v1)
    if u1 - u0 < 3 or v1 - v0 < 3:
        estimate.reason = 'detection box too small'
        return estimate

    fx, fy, cx, cy = intrinsics
    z = depth[v0:v1, u0:u1].astype(np.float64)
    u, v = np.meshgrid(np.arange(u0, u1), np.arange(v0, v1))
    camera = np.stack(((u - cx) * z / fx, (v - cy) * z / fy, z), axis=-1)
    world = camera @ np.asarray(rotation).T + np.asarray(translation)
    valid = np.isfinite(z) & (z > 0)
    height = np.where(valid, world[..., 2] - params.table_z, -1.)

    above = valid & (height > params.min_height) & (height < params.max_height)
    margin = (1 - params.inner_fraction) / 2
    iu0, iu1 = _pixel_range(x0 + margin * (x1 - x0), x1 - margin * (x1 - x0), cols, 0)
    iv0, iv1 = _pixel_range(y0 + margin * (y1 - y0), y1 - margin * (y1 - y0), rows, 0)
    inner = np.zeros(above.shape, bool)
    inner[iv0 - v0:iv1 - v0, iu0 - u0:iu1 - u0] = True
    # The centre of the box is mostly the target's top face, even when a taller
    # neighbour or a side face seen in perspective reaches into the box.
    samples = height[inner & above]
    if samples.size < params.min_points:
        samples = height[above]
    if samples.size < params.min_points:
        estimate.reason = 'no depth points above the table'
        return estimate
    top_height, band = _top_surface(samples, params.top_band)
    top = above & (np.abs(height - top_height) < band)
    top = cv2.morphologyEx(top.astype(np.uint8), cv2.MORPH_OPEN, KERNEL)
    count, regions = cv2.connectedComponents(top, connectivity=8)
    votes = np.bincount(regions[inner], minlength=count)
    votes[0] = 0
    if votes.max() == 0:
        top = _largest(top)
    else:
        top = regions == int(np.argmax(votes))
    estimate.num_points = int(top.sum())
    estimate.mask = top
    if estimate.num_points < params.min_points:
        estimate.reason = f'only {estimate.num_points} top-face points'
        return estimate

    estimate.height = float(np.median(height[top]))
    points = world[top][:, :2]
    # Pixel centres span one pixel less than the face; add it back.
    pixel = float(np.median(z[top])) * 2 / (fx + fy)
    estimate.length, estimate.width, yaw, centre = fit_top_face(points, pixel, shape, params.trim_points)
    code, error = match(shape, estimate.length, estimate.width, estimate.height)
    return finish(estimate, code, error, yaw, centre, params)


def fit_top_face(points, pixel, shape, trim, *, box_axis=None):
    """Length, width, closing yaw and centre (x, y) of top-face points in metres."""
    if shape == 'cylinder':
        widths, _ = _extents(points, np.radians(np.arange(0., 180., 15.)), trim)
        diameter = float(widths.mean()) + pixel
        _, centre = _extents(points, np.array([0., math.pi / 2]), trim)
        return diameter, diameter, 0., centre
    # On a near-square, a missing corner can turn the minimum-width
    # direction into a diagonal. Measure both actual spans in the fitted axes.
    yaw = _closing_axis(points, trim) if box_axis is None else box_axis
    widths, mids = _extents(points, np.array([yaw, yaw + math.pi / 2]), trim)
    if box_axis is not None and widths[0] > widths[1]:
        yaw += math.pi / 2
        widths, mids = widths[::-1], np.array([mids[1], -mids[0]])
    width, length = (float(w) + pixel for w in widths)
    closing = np.array([math.cos(yaw), math.sin(yaw)])
    across = np.array([-math.sin(yaw), math.cos(yaw)])
    return length, width, yaw, mids[0] * closing + mids[1] * across


def width_profile(points, pixel, trim):
    """Top-view width of the points along each whole degree from 0 to 179."""
    widths, _ = _extents(points, np.radians(np.arange(180.)), trim)
    return widths + pixel


def finish(estimate, code, error, yaw, centre, params):
    """Fill the catalog fields and the accept decision."""
    estimate.code, estimate.match_error = code, error
    estimate.grip = CATALOG[code].grip
    estimate.symmetry = yaw_symmetry(code)
    estimate.yaw = wrap(yaw, estimate.symmetry)
    estimate.center = np.array([centre[0], centre[1], params.table_z + estimate.height])
    estimate.ok = error <= params.max_match_error
    if not estimate.ok:
        estimate.reason = f'size does not match the catalog (residual {error:.1f})'
    return estimate


def assign_labels(estimates, stickers):
    """Attach stickers to objects. stickers: iterable of (letter, score, box)."""
    def covers(estimate, u, v):
        if estimate.mask is None:
            return False
        iu, iv = int(round(u)) - estimate.roi[0], int(round(v)) - estimate.roi[1]
        rows, cols = estimate.mask.shape
        return 0 <= iv < rows and 0 <= iu < cols and bool(estimate.mask[iv, iu])

    for letter, score, (x0, y0, x1, y1) in stickers:
        u, v = (x0 + x1) / 2, (y0 + y1) / 2
        owners = [e for e in estimates if e.box[0] <= u <= e.box[2] and e.box[1] <= v <= e.box[3]]
        if not owners:
            continue
        owners.sort(key=lambda e: (not covers(e, u, v), (e.box[2] - e.box[0]) * (e.box[3] - e.box[1])))
        owner = owners[0]
        if score > owner.label_score:
            owner.label, owner.label_score = letter, float(score)


def estimate_all(depth, intrinsics, rotation, translation, detections, params=Params()):
    """detections: iterable of (class_id, score, box). Returns a list of Estimate."""
    estimates, stickers = [], []
    for class_id, score, box in detections:
        if class_id.startswith('label_'):
            stickers.append((class_id[len('label_'):], score, box))
        elif class_id in SHAPES:
            estimates.append(estimate_object(depth, intrinsics, rotation, translation, box,
                                             class_id, params))
    assign_labels(estimates, stickers)
    return estimates
