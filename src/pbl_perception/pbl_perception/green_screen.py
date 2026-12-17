"""Upright objects on a green cloth. Colour supplies the outline, depth the height."""
import cv2
import numpy as np

from .catalog import CATALOG, SIDE_TOLERANCE
from .geometry import Params, _top_surface
from .segmentation import Workspace, image_scale, kernel_size, measure_top, world_points
from .silhouette import back_project, project, silhouette, workspace_region


def cloth_mask(colour):
    """Confident cloth pixels only. Preserve dark PLA and narrow edges in CAD clouds."""
    hsv = cv2.cvtColor(colour, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (35, 55, 75), (95, 255, 255)).astype(bool)


def fuse_cloth(masks):
    """Strict majority over the same stationary exposures used for median depth."""
    votes = np.zeros_like(masks[0], dtype=np.uint8)
    for mask in masks:
        votes += mask
    return votes > len(masks)//2


def foreground_mask(colour, height=None):
    # OpenCV hue is 0..179. Keep the value floor low to include shaded cloth.
    hsv = cv2.cvtColor(colour, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 55, 12), (95, 255, 255))
    # Black PLA reflects green light from the cloth. Recover dark surfaces
    # only where depth places them above folds and below the workspace ceiling.
    if height is not None:
        green[(hsv[..., 2] < 75) & (height > .025) & (height < .200)] = 0
    size = kernel_size(7, image_scale(colour.shape))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(255 - green, cv2.MORPH_OPEN, kernel).astype(bool)


def _top_outline(blob, camera, base_z, level):
    """Intersect the silhouette projected on the top and base planes.

    A point on an upright part projects inside its silhouette at both heights.
    This removes the visible side wall without requiring depth at the rim.
    """
    v, u = np.nonzero(blob)
    xyz = back_project(np.column_stack((u, v)), *camera, base_z + level)
    xyz[:, 2] = base_z
    bu, bv = np.rint(project(xyz, *camera)).astype(int).T
    rows, cols = blob.shape
    valid = (bu >= 0) & (bu < cols) & (bv >= 0) & (bv < rows)
    indices = np.flatnonzero(valid)
    keep = indices[blob[bv[indices], bu[indices]]]
    top = np.zeros_like(blob)
    top[v[keep], u[keep]] = True
    return top, xyz[keep, :2], v[keep]


def _row_extremes(points, rows, trim):
    """Keep the samples needed for trimmed widths on the projected top plane.

    Each image row projects onto a straight line on this plane. In any
    direction the first and last trim+1 samples contain its trimmed extremes.
    Keep the full mask for depth support, area and silhouette checks.
    """
    n = int(trim) + 1
    keep = np.ones(len(points), dtype=bool)
    keep[n:-n] = (rows[n:-n] != rows[:-2*n]) | (rows[n:-n] != rows[2*n:])
    return points[keep]


def _check_fit(estimate, blob, camera, base_z):
    """Independently check that the whole region agrees with the measured part."""
    part = CATALOG[estimate.code]
    if (abs(estimate.length - part.length) > SIDE_TOLERANCE or
            abs(estimate.width - part.width) > SIDE_TOLERANCE or
            abs(estimate.height - part.height) > .010):
        return 'measured dimensions outside catalog tolerance'
    if blob[0].any() or blob[-1].any() or blob[:, 0].any() or blob[:, -1].any():
        return 'foreground cut off at image edge'
    poly = silhouette(estimate.code, *estimate.center[:2], estimate.yaw, base_z, *camera)
    model = np.zeros(blob.shape, np.uint8)
    cv2.fillConvexPoly(model, np.rint(poly * 16).astype(np.int32), 1, shift=4)
    overlap = (blob & model).sum() / (blob | model).sum()
    if overlap < .85:
        return f'foreground does not match a single part (IoU {overlap:.4f} below 0.85)'
    return ''


def detect_green(depth, colour, intrinsics, rotation, translation, params=Params(),
                 workspace=Workspace(), debug=None):
    """Measure separate, non-green parts using aligned colour and depth in metres."""
    if colour is None or colour.shape != (*depth.shape, 3):
        raise ValueError('Green screen needs colour aligned with depth at the same resolution')
    camera = intrinsics, np.asarray(rotation), np.asarray(translation)
    region = workspace_region(depth.shape, *camera, workspace, params.table_z)
    world = world_points(depth, *camera)
    valid = np.isfinite(depth) & (depth > 0)
    height = np.where(valid, world[..., 2] - params.table_z, 0.)
    foreground = foreground_mask(colour, height)
    if not region.any() or foreground[region].mean() > .75:
        raise ValueError('Too little green cloth visible in the workspace. Check camera and background')
    inside = ((world[..., 0] > workspace.x_min) & (world[..., 0] < workspace.x_max) &
              (world[..., 1] > workspace.y_min) & (world[..., 1] < workspace.y_max))
    above = foreground & inside & (height > params.min_height) & (height < params.max_height)
    _, labels = cv2.connectedComponents(foreground.astype(np.uint8))
    # Area scales with the aligned grid, including repeated native depth samples.
    min_points = round(params.min_points * image_scale(depth.shape)**2)
    estimates = []
    for index in np.unique(labels[above]):
        blob = labels == index
        samples = height[blob & above]
        if len(samples) < min_points:
            continue
        level, band = _top_surface(samples, params.top_band)
        top, points, rows = _top_outline(blob, camera, params.table_z, level)
        support = top & above & (np.abs(height - level) < min(band, .010))
        count = int(support.sum())
        if count < min_points:
            continue
        pixel = float(np.median(depth[support])) * 2 / sum(intrinsics[:2])
        if len(points) * pixel**2 < params.min_top_area:
            continue
        # A few tabs on the neighbouring pallet can extend into the search ROI.
        x, y = points.mean(axis=0)
        if not (workspace.x_min < x < workspace.x_max and workspace.y_min < y < workspace.y_max):
            continue
        edges = _row_extremes(points, rows, params.trim_points)
        estimate = measure_top(top, edges, pixel, level, params)
        estimate.num_points = count
        if estimate.ok:
            if count < .30 * len(points):
                estimate.reason = 'too few matching depth samples on the top face'
            else:
                estimate.reason = _check_fit(estimate, blob, camera, params.table_z)
            estimate.ok = not estimate.reason
        estimates.append(estimate)
    if debug is not None:
        debug.update(height=height, above=above, foreground=foreground & (region | above),
                     steep=np.zeros_like(above), threshold=0.)
    return estimates
