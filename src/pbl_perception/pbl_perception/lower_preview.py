"""Measured lower walls for display after multiview recognition and obstacle checks.

Use raw depth in a small crop beneath each observed wall. All geometry is in
table-relative mm except the raw camera model, fitted plane and ROS output.
"""
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from . import cad, grasp_obstacles, side_hex
from .segmentation import world_points
from .silhouette import project

MIN_HEIGHT = 5.  # Above both the configured table and the candidate base, mm.
PLANE_GAP = 4.   # Distance above this camera's fitted floor, mm.
WALL_BAND = 2 * cad.VOXEL


def _below_wall(sample, anchors, table_z, min_z):
    """Reproject just the lower band removed by the original height/plane tests."""
    view = sample.view
    rot, offset = sample.alignment
    origin = np.array([0., 0., table_z])
    lo, hi = anchors[:, :2].min(axis=0)-WALL_BAND, anchors[:, :2].max(axis=0)+WALL_BAND
    corners = np.array(list(product((lo[0], hi[0]), (lo[1], hi[1]), (0., anchors[:, 2].max()))))
    world = (corners-offset) @ rot / 1000 + origin
    uv = project(world, view.intrinsics, view.rotation, view.translation)
    size = view.depth.shape[::-1]
    x, y = np.clip(np.floor(uv.min(axis=0)).astype(int), 0, size)
    x1, y1 = np.clip(np.ceil(uv.max(axis=0)).astype(int)+1, 0, size)
    crop = np.s_[y:y1, x:x1]
    depth = view.depth[crop]
    valid = np.isfinite(depth) & (depth > 0)
    if view.cloth.size:
        valid &= ~view.cloth[crop]
    fx, fy, cx, cy = view.intrinsics
    raw = world_points(depth, (fx, fy, cx-x, cy-y), view.rotation, view.translation)[valid]
    plane = sample.floor_plane
    distance = (raw @ plane[:3] + plane[3]) * np.sign(plane[2])
    height = raw[:, 2]-table_z
    missing = ((height <= min_z) | (distance <= cad.FLOOR_CLEARANCE))
    keep = missing & (height > MIN_HEIGHT/1000) & (distance > PLANE_GAP/1000)
    return ((raw[keep]-origin)*1000) @ rot.T + offset


def _wall(part, points, table_z):
    """Keep only side surfaces, including the sloped faces of a lying hexagon."""
    bottom = (part.center[2]-part.height-table_z)*1000
    z = points[:, 2]-bottom
    near = ((z > MIN_HEIGHT) & (z < min(30., part.height*1000-8.)) &
            (np.linalg.norm(points[:, :2]-part.center[:2]*1000, axis=1)
             <= 500*np.hypot(part.length, part.width)+WALL_BAND))
    pts = points[near]
    if not len(pts):
        return pts
    if part.shape == side_hex.SHAPE:
        local = pts.copy()
        local[:, :2] = (pts[:, :2]-part.center[:2]*1000) @ cad.rotation(part.yaw)
        local[:, 2] -= bottom
        mesh_points = side_hex.to_stl(part.code, local)
        distance = cad.model(part.code)[0].compute_distance(mesh_points.astype('f'), nthreads=1).numpy()
    else:
        distance = cad.fragment_surface_distance(part, pts, table_z)
    return pts[distance <= WALL_BAND]


def _connected(points, anchors):
    """Require a continuous patch touching multiple samples of the original wall."""
    if not len(points):
        return points
    close = cKDTree(anchors[:, :2]).query(points[:, :2])[0] <= WALL_BAND
    patch = cad._voxel(points[close])
    if not len(patch):
        return patch
    contact = cKDTree(anchors).query(patch)[0] <= WALL_BAND
    counts = grasp_obstacles._contact_counts(patch, np.ones(len(patch), bool), contact, WALL_BAND)
    return patch[counts >= 3]


def collect(estimates, batch, fixed, debug, table_z, min_z):
    """Build a separate display layer. Never grow the evidence used for decisions."""
    debug.pop('lower_cloud', None)
    debug.pop('lower_view_ids', None)
    parts = [e for e in estimates if e.code in cad.CATALOG and getattr(e, 'cad', None)]
    if 'registration_error' in debug or not parts:
        return
    origin = [0., 0., table_z]
    points = (debug['cloud']-origin)*1000
    patches, ids = [], []
    for sample in [*batch, fixed]:
        if sample is None or sample.alignment is None or sample.floor_plane is None:
            continue
        view_id = 3 if sample is fixed else grasp_obstacles.OBLIQUE_IDS.get(sample.stage)
        if view_id is None:
            continue
        observed = points[debug['view_ids'] == view_id]
        for part in parts:
            anchors = _wall(part, observed, table_z)
            if len(anchors) < 3:
                continue
            raw = _below_wall(sample, anchors, table_z, min_z)
            patch = _connected(_wall(part, raw, table_z), anchors)
            if len(patch):
                patches.append(patch)
                ids.append(np.full(len(patch), view_id, dtype=int))
    if patches:
        debug['lower_cloud'] = np.vstack(patches)/1000 + origin
        debug['lower_view_ids'] = np.concatenate(ids)


def display_cloud(debug):
    """Combine layers only at the ROS display publisher and offline viewer."""
    points, ids = debug['cloud'], debug['view_ids']
    if 'lower_cloud' not in debug:
        return points, ids
    return np.vstack((points, debug['lower_cloud'])), np.r_[ids, debug['lower_view_ids']]
