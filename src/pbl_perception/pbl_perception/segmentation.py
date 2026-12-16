"""Find objects on the staging table from depth alone, without YOLO.

Every object is an upright prism, so seen from above it shows a flat top face
that is higher than everything around it. The detector:

1. turns every depth pixel into a world point and keeps the points that are
   above the staging surface and inside the work area,
2. removes steep pixels (side faces and depth edges), so that objects of
   different heights fall apart even where they touch in the image,
3. takes each remaining flat region, finds its dominant height and keeps the
   pixels at that height as a top-face candidate,
4. drops candidates that are too small or lower than their surroundings
   (a strip of side face next to a higher top face),
5. measures the width of the top face in every direction (the width profile)
   and compares it with the 13 catalog shapes rotated through their symmetry.
   This gives the shape and the code together: a box's width swings widely
   with direction, a hexagon's varies by 15 % every 60 degrees, a cylinder's
   stays constant,
6. fits the centre and the gripper closing direction like the YOLO path.

Labels (N/H/F stickers) are not read here; they need the colour image.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .catalog import CATALOG, match_profile
from .geometry import Estimate, Params, _top_surface, finish, fit_top_face, width_profile


@dataclass
class Workspace:
    """Region searched for objects (world, m): the staging table plus 20 mm."""
    x_min: float = .28
    x_max: float = .67
    y_min: float = -.27
    y_max: float = .27


STEEP_STEP = .008     # height change across a 3x3 window that marks an edge (m)
RING_PIXELS = 7       # neighbourhood checked around a candidate top face
GROW_PIXELS = 4       # how far the top face may grow back past the flat seed
NOISE_MARGIN = 4.     # steep threshold relative to the noise measured on the table
STEEP_MAX = .025      # upper limit of the steep threshold (m)
CLEAR_PIXELS = 9      # table pixels this close to an object are not used to measure noise
RING_HIGHER = .35     # reject a candidate when more of its ring than this is higher
                      # (a lower object 5-10 mm from a taller one sees its side face in ~25 % of the ring)


def image_scale(shape):
    """Pixel scale on the aligned wrist grid, relative to the 640x360 profile."""
    rows, cols = shape[:2]
    return max(1., min(cols / 640., rows / 360.))


def kernel_size(size, scale):
    """Scale radii, retaining an odd window centred on the same pixel."""
    return 2 * round((size // 2) * scale) + 1


def world_points(depth, intrinsics, rotation, translation):
    fx, fy, cx, cy = intrinsics
    rows, cols = depth.shape
    # Broadcast the two pixel axes instead of building two full image grids.
    u = (np.arange(cols) - cx) / fx
    v = ((np.arange(rows) - cy) / fy)[:, None]
    world = np.empty((rows, cols, 3), dtype=np.float64)
    for axis, (rx, ry, rz) in enumerate(rotation):
        world[..., axis] = (u * rx + v * ry + rz) * depth + translation[axis]
    return world


def measure_top(top, points, pixel, level, params):
    """Fit a metric top outline. The height is measured from valid depth samples."""
    rows, cols = np.nonzero(top)
    u0, v0, u1, v1 = cols.min(), rows.min(), cols.max() + 1, rows.max() + 1
    estimate = Estimate(shape='', box=(u0 - .5, v0 - .5, u1 - .5, v1 - .5))
    estimate.roi = (int(u0), int(v0), int(u1), int(v1))
    estimate.mask = top[v0:v1, u0:u1]
    estimate.num_points = int(top.sum())
    estimate.height = float(level)
    code, error = match_profile(width_profile(points, pixel, params.trim_points), estimate.height)
    estimate.shape = CATALOG[code].shape
    estimate.length, estimate.width, yaw, centre = fit_top_face(
        points, pixel, estimate.shape, params.trim_points)
    return finish(estimate, code, error, yaw, centre, params)


def _measure_top(top, height, world, depth, fx, fy, params):
    pixel = float(np.median(depth[top])) * 2 / (fx + fy)
    return measure_top(top, world[top][:, :2], pixel, np.median(height[top]), params)


def _split_tops(top, smooth, kernel):
    """Separate two nearby plateaus inside one rejected region, or return no split.

    A 5 mm height difference (e.g. B1 and B2) is below the depth edge
    threshold. Use the smoothed heights to partition the mask only. Each
    individual fit still uses the original depth samples.
    """
    low, high = np.percentile(smooth[top], (25, 75))
    if high - low < .0035:
        return []
    lower = smooth < (low + high) / 2
    pieces = []
    for side in (lower, ~lower):
        mask = cv2.morphologyEx((top & side).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            return []
        pieces.append(labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if sum(p.sum() for p in pieces) < .92 * top.sum():
        return []
    return pieces


def detect_objects(depth, intrinsics, rotation, translation, params=Params(), workspace=Workspace(),
                   debug=None):
    """Return one Estimate per top face found in the depth image (m, aligned to colour).

    debug: a dict to receive the intermediate images (for display): height above
    the table, the pixels above it, the steep pixels and the steep threshold.
    """
    fx, fy, _, _ = intrinsics
    world = world_points(depth, intrinsics, rotation, translation)
    valid = np.isfinite(depth) & (depth > 0)
    height = np.where(valid, world[..., 2] - params.table_z, 0.)
    inside = (valid & (world[..., 0] > workspace.x_min) & (world[..., 0] < workspace.x_max) &
              (world[..., 1] > workspace.y_min) & (world[..., 1] < workspace.y_max))
    above = inside & (height > params.min_height) & (height < params.max_height)

    scale = image_scale(depth.shape)

    def window(size):
        width = kernel_size(size, scale)
        return np.ones((width, width), np.uint8)

    kernel = window(3)
    # Keep the 5x5 float median for local depth noise. Scale the spatial
    # edge, ring and recovery windows on the aligned colour grid.
    smooth = cv2.medianBlur(height.astype(np.float32), 5)
    gradient = cv2.dilate(smooth, kernel) - cv2.erode(smooth, kernel)
    # Noisy depth makes even flat surfaces look a little steep. Measure that on
    # the empty table and stay well above it (black PLA is noisier than the table).
    # Only table pixels whose whole neighbourhood is at table height count: next
    # to an object or the edge of the staging plate they carry that step. On a
    # crowded table those pixels are most of the table, and without this the
    # threshold rose to 0.27 m, nothing counted as steep and neighbouring
    # objects merged into one region.
    level = (inside & (np.abs(smooth) < params.min_height)).astype(np.uint8)
    table = cv2.erode(level, window(CLEAR_PIXELS)).astype(bool)
    noise_step = float(np.percentile(gradient[table], 99)) if table.sum() > 500 * scale**2 else 0.
    threshold = min(max(STEEP_STEP, NOISE_MARGIN * noise_step), STEEP_MAX)
    steep = gradient > threshold
    if debug is not None:
        debug.update(height=smooth, above=above, steep=steep & above, threshold=threshold)
    flat = cv2.morphologyEx((above & ~steep).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    count, regions = cv2.connectedComponents(flat, connectivity=8)
    pixel_area = (np.where(valid, depth, 0) * 2 / (fx + fy)) ** 2
    ring_kernel = window(RING_PIXELS)

    grow_kernel = window(2 * GROW_PIXELS + 1)
    estimates = []
    for index in range(1, count):
        region = regions == index
        if pixel_area[region].sum() < params.min_top_area:
            continue
        level, band = _top_surface(height[region], params.top_band)
        # The steep-pixel removal also shaves the rim off the top face. Use the
        # flat region only as a seed and take back every pixel at the top
        # height next to it.
        near = cv2.dilate(region.astype(np.uint8), grow_kernel).astype(bool)
        top = above & near & (np.abs(height - level) < band)
        top = cv2.morphologyEx(top.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        count_top, parts = cv2.connectedComponents(top, connectivity=8)
        votes = np.bincount(parts[region], minlength=count_top)
        votes[0] = 0
        if votes.max() == 0:
            continue
        top = parts == int(np.argmax(votes))
        if pixel_area[top].sum() < params.min_top_area:
            continue
        ring = cv2.dilate(top.astype(np.uint8), ring_kernel).astype(bool) & ~top & valid
        if ring.any() and np.mean(height[ring] > level + band) > RING_HIGHER:
            continue  # something higher surrounds it: a strip of side face, not a top

        estimate = _measure_top(top, height, world, depth, fx, fy, params)
        # The largest catalogue top is 80 mm long. Never replace an accepted
        # estimate, or promote just one half of a failed split.
        if params.split_merged_tops and not estimate.ok and estimate.length > .095:
            parts = _split_tops(top, smooth, kernel)
            if parts and all(pixel_area[p].sum() >= params.min_top_area for p in parts):
                pair = [_measure_top(p, height, world, depth, fx, fy, params) for p in parts]
                if (CATALOG[pair[1].code].height > CATALOG[pair[0].code].height and
                        all(e.ok and e.match_error < .65 and abs(e.height - CATALOG[e.code].height) < .0025
                            for e in pair)):
                    estimates.extend(pair)
                    continue
        estimates.append(estimate)
    # A top face split into two seeds by noise grows back into one; keep it once.
    estimates.sort(key=lambda e: -e.num_points)
    unique = []
    for estimate in estimates:
        if all(np.linalg.norm(estimate.center[:2] - kept.center[:2]) > .015 for kept in unique):
            unique.append(estimate)
    return unique
