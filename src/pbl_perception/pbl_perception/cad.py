"""STL matching on synchronised depth views. ROS units outside, mm inside."""
from dataclasses import dataclass, field, replace
from functools import lru_cache
import math
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from . import side_box, side_hex
from .catalog import CATALOG, HEIGHT_TOLERANCE, SIDE_TOLERANCE, yaw_symmetry, RESIDUAL_BOX
from .geometry import Estimate, _top_surface, finish, fit_top_face, fuse, width_profile, wrap
from .segmentation import world_points
from .silhouette import outline, project

VOXEL = 2.0
FLOOR_CLEARANCE = .014  # metres from the fitted support plane
# Recognition tolerance across camera views. Not a mask width, collision
# clearance, ICP residual weight, or permission to discard an obstacle.
VIEW_TOLERANCE_MM = 20.
# Symmetry-adjusted object yaw between independent wrist fits, in degrees.
VIEW_YAW_TOLERANCE_DEG = 10.
MIN_VIEW_OVERLAP = .25
# Point-to-mesh distances, independent of cross-camera registration and contact checks.
STL_TOLERANCE_MM = 10.
MAX_SKEW = .045
MIN_FIT_GAP = .55
MIN_TOP_IOU = .75
MIN_SIDE_TOP_IOU = .60
MIN_TOP_LEAD = .05
_PLANE_LOCK = Lock()


def top_iou_min(shape, reclassified=False):
    """Relax only confirmation of an existing side pose, never a new identity."""
    return MIN_SIDE_TOP_IOU if not reclassified and shape in side_box.POSES else MIN_TOP_IOU


@dataclass
class View:
    depth: np.ndarray
    intrinsics: tuple
    rotation: np.ndarray
    translation: np.ndarray
    cloth: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    scan_floor: bool = False

    @classmethod
    def from_snapshot(cls, data, prefix=''):
        depth = data[prefix+'depth']
        return cls(fuse(depth[-5:]) if depth.ndim == 3 else depth, data[prefix+'intrinsics'],
                   data[prefix+'rotation'], data[prefix+'translation'],
                   data.get(prefix+'cloth', np.empty(0, dtype=bool)),
                   bool(data.get(prefix+'scan_floor', False)))

    def points(self):
        if self.cloth.size and (self.cloth.shape != self.depth.shape or self.cloth.dtype != bool):
            raise ValueError('cloth mask must match aligned depth')
        k, r, t = self.intrinsics, self.rotation, self.translation
        if (self.depth.ndim != 2 or len(k) != 4 or min(k[:2]) <= 0 or
                r.shape != (3, 3) or t.shape != (3,) or not np.isfinite([*k, *t]).all() or
                not np.allclose(r.T @ r, np.eye(3), atol=1.e-5) or np.linalg.det(r) < .999):
            raise ValueError('invalid camera geometry')
        return world_points(self.depth, k, r, t)


@lru_cache(maxsize=None)
def model(code, pose=''):
    """Load the actual team meshes. The STL long axis of rectangular parts is X."""
    if pose in side_box.SHAPES:
        vertices = side_box.from_stl(code, pose, model(code)[1])
        scene = o3d.t.geometry.RaycastingScene(nthreads=1)
        scene.add_triangles(vertices.astype('f'), np.arange(len(vertices), dtype='uint32').reshape(-1, 3))
        return scene, vertices
    path = Path(__file__).resolve().parents[3] / 'stl' / 'objects' / (code + '.stl')
    if not path.is_file():
        from ament_index_python.packages import get_package_share_directory
        path = Path(get_package_share_directory('pbl_perception')) / 'objects' / path.name
    mesh = o3d.io.read_triangle_mesh(str(path))
    part = CATALOG[code]
    if part.shape == 'box':
        mesh.rotate(np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]), center=(0., 0., 0.))
    w, l, h = np.array([part.width, part.length, part.height])*1000
    if (mesh.is_empty() or not np.allclose(mesh.get_min_bound(), [-w/2, -l/2, 0], atol=.1)
            or not np.allclose(mesh.get_max_bound(), [w/2, l/2, h], atol=.1)):
        raise ValueError(f'incorrect mesh or units: {path}')
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene, np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].reshape(-1, 3)


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _cloud(view, params, workspace, debug, floor=None, *, min_z=.028, excluded=None):
    return _voxel(_foreground(view, params, workspace, debug, floor, min_z=min_z, excluded=excluded))


def _foreground(view, params, workspace, debug, floor=None, *, min_z=.028, excluded=None):
    """Table-relative mm before voxelisation. Share projection between height cutoffs."""
    xyz = view.points()
    h = xyz[..., 2] - params.table_z
    valid = (view.depth > 0) & np.isfinite(view.depth)
    inside = (valid & (xyz[..., 0] > workspace.x_min-.045) & (xyz[..., 0] < workspace.x_max+.045)
              & (xyz[..., 1] > workspace.y_min-.045) & (xyz[..., 1] < workspace.y_max+.045))
    if floor is not None:
        # Sample support before suppressing colour. Keep measurements in mm
        # relative to the configured table, independently of any fitted STL.
        sample = np.s_[::4, ::4]
        support = inside[sample] & (np.abs(h[sample]) < .014)
        if view.cloth.size:
            support &= view.cloth[sample]
        floor['points'] = (xyz[sample][support] - [0., 0., params.table_z])*1000
    # A cloth fold is not a new table datum. Fit only near the known supply plane.
    band = xyz[inside & (np.abs(h) < .014)][::32]
    above = inside & (h > min_z) & (h < params.max_height)
    floor_plane = None
    if len(band) >= 200:
        points = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(band))
        # Open3D uses a process-wide RNG. Wrist and mast clouds can run
        # concurrently, so resetting the seed alone does not isolate RANSAC.
        with _PLANE_LOCK:
            o3d.utility.random.seed(0)
            plane, ids = points.segment_plane(distance_threshold=.004, ransac_n=3, num_iterations=60)
        if len(ids) >= len(band)*.45 and abs(plane[2]) > .998:
            floor_plane = plane
            above[above] = np.abs(xyz[above] @ plane[:3] + plane[3]) > FLOOR_CLEARANCE
    if view.cloth.size:
        removed = above & view.cloth
        if excluded is not None:
            blocked = (xyz[removed] - [0., 0., params.table_z])*1000
            excluded.append(_voxel(blocked))
        if debug is not None:
            debug['cloth_pixels'] = int(removed.sum())
        above &= ~view.cloth
    if debug is not None:
        debug.update(height=np.where(valid, h, 0.), above=above, steep=np.zeros_like(above), threshold=0.,
                     floor_plane=floor_plane)
    return (xyz[above] - [0., 0., params.table_z])*1000


def _voxel(data):
    if len(data) < 30:
        return np.empty((0, 3))
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(data)).voxel_down_sample(VOXEL)
    if len(cloud.points) > 30:
        cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=12, std_ratio=2.5)
    return np.asarray(cloud.points).copy()


def _clusters(points):
    # Cluster in the table plane: missing depth along a vertical wall must not
    # split the same object into a top and a detached side. Count each XY cell once.
    cells, ids = np.unique(np.floor(points[:, :2]/VOXEL), axis=0, return_inverse=True)
    if len(cells) < 60:
        return
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.c_[cells*VOXEL, np.zeros(len(cells))]))
    labels = np.asarray(cloud.cluster_dbscan(eps=5., min_points=5))[ids.ravel()]
    for label in np.unique(labels[labels >= 0]):
        mask = labels == label
        if mask.sum() >= 75:
            yield mask


def _rim(xy):
    """Evenly spaced boundary samples of a convex top. Avoid density bias at corners."""
    hull = cv2.convexHull(np.float32(xy)).reshape(-1, 2)
    line = np.vstack([hull, hull[0]])
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    t = np.linspace(0, s[-1], 96, endpoint=False)
    return np.column_stack([np.interp(t, s, col) for col in line.T])


def _align(rim, code, pose=''):
    """Planar ICP, constrained to the table and seeded over the yaw symmetry period."""
    target = _rim(_footprint(code, pose)*1000)
    tree = cKDTree(target)
    origin = rim.mean(axis=0)
    period = math.pi if pose else yaw_symmetry(code)
    best = None
    seeds = np.arange(0., period or .01, math.radians(10))
    if CATALOG[code].shape == 'box':
        # Give the upright and lateral models the same two possible assignments
        # of the observed edges. ICP still refines the angle and translation.
        axis = math.radians(cv2.minAreaRect(np.float32(rim))[2])
        seeds = (axis, axis+math.pi/2)
    for angle in seeds:
        center = origin.copy()
        for _ in range(18):
            dist, i = tree.query((rim-center) @ rotation(angle))
            # Same retained samples as <= linear 90th percentile, including ties.
            rank = 9 * (len(dist)-1) // 10
            keep = dist <= np.partition(dist, rank)[rank]
            a, b = target[i[keep]], rim[keep]
            ma, mb = a.mean(axis=0), b.mean(axis=0)
            h = (a-ma).T @ (b-mb)
            updated = math.atan2(h[0, 1]-h[1, 0], np.trace(h)) if period else 0.
            xy = mb - rotation(updated) @ ma
            done = np.linalg.norm(xy-center) < .02 and abs(updated-angle) < .0005
            angle, center = updated, xy
            if done:
                break
        d = tree.query((rim-center) @ rotation(angle))[0]
        cost = np.mean(np.minimum(d, 10.))
        if best is None or cost < best[0]:
            best = cost, center, angle
    return best


@dataclass
class Fit:
    code: str
    score: float
    xy: np.ndarray
    yaw: float
    median: float
    inliers: float
    per_view: tuple
    slopes: tuple = ()
    pose: str = ''


def _footprint(code, pose):
    return side_box.footprint(code, pose) if pose else outline(code)


def _nominal_height(code, pose):
    return side_box.dimensions(code, pose)[2] if pose else CATALOG[code].height


def inside_part(part, points, table_z):
    """Test raw table-relative mm against the fitted solid, without a proximity halo."""
    pose = side_box.fitted_pose(part)
    xy = (points[:, :2]-1000*part.center[:2]) @ rotation(part.yaw)
    z = points[:, 2]-1000*(part.center[2]-part.height-table_z)
    valid = (z >= 0.) & (z <= min(part.height, _nominal_height(part.code, pose))*1000)
    if part.shape == 'cylinder':
        radius = CATALOG[part.code].width*500
        return valid & (np.sum(xy**2, axis=1) <= radius**2)
    hull = _footprint(part.code, pose)*1000
    edges = np.roll(hull, -1, axis=0)-hull
    normals = np.c_[edges[:, 1], -edges[:, 0]]
    return valid & np.all(xy @ normals.T <= (hull*normals).sum(axis=1), axis=1)



# Diagnostic thresholds in mm, independent of STL recognition/ICP tolerances.
FRAGMENT_SURFACE_MM = 2 * VOXEL
FRAGMENT_SUPPORT_MM = VOXEL


def fragment_surface_distance(part, points, table_z):
    """Unsigned distance to the fitted CAD mesh, not to its XY bounding box."""
    local = points.copy()
    local[:, :2] = (local[:, :2]-1000*part.center[:2]) @ rotation(part.yaw)
    local[:, 2] -= 1000*(part.center[2]-part.height-table_z)
    pose = side_box.fitted_pose(part)
    scene, _ = model(part.code, pose) if pose else model(part.code)
    return scene.compute_distance(local.astype(np.float32), nthreads=1).numpy()


def _cloth_duplicate_masks(points, parts, support, table_z):
    """Classify outside-surface duplicate candidates for offline comparison.

    Match only original foreground samples assigned to the accepted part;
    do not grow the support cloud by adding newly classified fragments.
    No ambiguous owner, unsupported return, or above/below-part point may
    be classified as a near-surface duplicate.
    """
    contained = np.zeros(len(points), dtype=bool)
    candidates = np.zeros(len(points), dtype=bool)
    owners = np.zeros(len(points), dtype=int)
    for part in parts:
        contained |= inside_part(part, points, table_z)
        distance = fragment_surface_distance(part, points, table_z)
        top = 1000*(part.center[2]-table_z)
        bottom = top-1000*part.height
        nearby = np.isfinite(distance) & (distance <= FRAGMENT_SURFACE_MM)
        owners += nearby
        band = nearby & (points[:, 2] >= bottom) & (points[:, 2] <= top)
        tree = support.get(id(part))
        if tree is not None and band.any():
            ids = np.flatnonzero(band)
            gap = tree.query(points[ids], distance_upper_bound=FRAGMENT_SUPPORT_MM)[0]
            candidates[ids] |= np.isfinite(gap)
    return contained, candidates & ~contained & (owners == 1)


def _box_nearest_xy(points, bounds):
    """XY of the closest surface point for an axis-aligned cuboid, in mm."""
    a, b, h = bounds
    x, y, z = points.T
    dx, dy = a-np.abs(x), b-np.abs(y)
    dz = np.minimum(z, h-z)
    # Exterior points clamp to the solid. Interior points project to the
    # closest face, including the horizontal faces which leave XY unchanged.
    on_x = (dx >= 0) & (dx <= dy) & (dx <= dz)
    on_y = (dy >= 0) & (dy < dx) & (dy <= dz)
    return np.column_stack((np.where(on_x, np.copysign(a, x), np.clip(x, -a, a)),
                            np.where(on_y, np.copysign(b, y), np.clip(y, -b, b))))


def _fit(pts, views, rim, code, height, pose=''):
    error, center, angle = _align(rim, code, pose)
    scene, vertices = model(code, pose) if pose else model(code)
    # Refine the planar pose against the STL walls. Keep a rim constraint to
    # prevent one visible side from dragging the centre into an occluded area.
    side = pts[:, 2] < height-10
    wall = pts[side]
    if len(wall) >= 30:
        tree = cKDTree(_rim(_footprint(code, pose)*1000))
        r = rotation(angle)
        # The six unchamfered box STLs have 12 triangles each. Only accelerate
        # the centre iterations. Always score every point against the actual STL.
        bounds = None
        if CATALOG[code].shape == 'box' and len(vertices) == 36:
            lo, hi = vertices.min(axis=0), vertices.max(axis=0)
            if np.all((vertices == lo) | (vertices == hi)):
                bounds = hi
        for _ in range(8):
            local = wall.copy()
            local[:, :2] = (local[:, :2]-center) @ r
            if bounds is not None:
                near = _box_nearest_xy(local, bounds)
            else:
                near = scene.compute_closest_points(local.astype(np.float32), nthreads=4)['points'].numpy()
            residual = (local[:, :2]-near[:, :2]) @ r.T
            d = np.linalg.norm(residual, axis=1)
            weights = 1./(1.+(d/4.)**2)
            delta = np.average(residual, axis=0, weights=weights)
            xy = (rim-center) @ r
            correction = (xy-tree.data[tree.query(xy)[1]]).mean(axis=0) @ r.T
            center = center + .8*delta + .2*correction
            if np.linalg.norm(delta) < .05:
                break
        error = np.mean(np.minimum(tree.query((rim-center) @ r)[0], 10.))
    local = pts.copy()
    local[:, :2] = (local[:, :2]-center) @ rotation(angle)
    distances = scene.compute_distance(local.astype(np.float32), nthreads=4).numpy()
    fit = _score(code, center, angle, error, distances, views, side, height-_nominal_height(code, pose)*1000)
    fit.pose = pose
    return fit


def _score(code, center, angle, error, distances, views, side, height_error):
    # Top area would otherwise drown out a disagreement on the side walls.
    inliers = distances <= STL_TOLERANCE_MM
    per_view = tuple(float(np.mean(inliers[views == i])) for i in np.unique(views))
    loss = np.minimum(distances, 12.)
    surface = np.mean(loss)
    if side.sum() >= 30:
        surface = (surface + np.mean(loss[side]))/2
    score = .50*error + .50*surface + .20*abs(height_error)
    return Fit(code, score, center, angle, float(np.median(distances)),
               float(np.mean(inliers)), per_view)


def _side_fit(pts, views, measured, vertical_top):
    """Test the same STL on its side, independently of the winning upright shape."""
    if len(vertical_top) < 75 or not 42. <= measured <= 79.:
        return None
    # Reject isolated depth spikes before fitting the rectangular top.
    cells = np.unique(np.floor(vertical_top[:, :2]/VOXEL), axis=0)
    density = cKDTree(cells).query_ball_point(cells, 2.1, return_length=True)
    xy = (cells[density >= 6]+.5)*VOXEL
    if len(xy) < 60:
        return None
    best = None
    for code, center, angle, length, flat in side_hex.proposals(xy, measured):
        r = rotation(angle)
        rim = np.abs((_rim(xy)-center) @ r)
        # Distance to the nearest edge of the top rectangle.
        d = rim - [length/2, flat/2]
        error = np.mean(np.linalg.norm(np.maximum(d, 0.), axis=1) + np.maximum(-d.max(axis=1), 0.))
        local = pts.copy()
        local[:, :2] = (local[:, :2]-center) @ r
        mesh_points = side_hex.to_stl(code, local)
        distances = model(code)[0].compute_distance(mesh_points.astype('f'), nthreads=4).numpy()
        fit = _score(code, center, angle, error, distances, views, pts[:, 2] < measured-10,
                     measured-CATALOG[code].width*1000)
        if best is None or fit.score < best.score:
            fit.slopes = side_hex.slope_views(local, views, code)
            best = fit
    return best


def _good_surface(fit, params):
    return (fit.score <= 3.*params.max_match_error and fit.median <= STL_TOLERANCE_MM
            and fit.inliers >= .65 and min(fit.per_view) >= .70)


def _side_estimate(e, fit, upright, pts, views, wrist, params, height, measured):
    """A diagnostic result, never a grasp. Even a single visible flank can veto a box."""
    part = CATALOG[fit.code]
    difference = upright[0].score - fit.score if upright else math.inf
    height_error = abs(measured - 1000*part.width)
    if not any(fit.slopes) and not (height_error <= 6. and _good_surface(fit, params)):
        return None
    if difference < -MIN_FIT_GAP and not any(fit.slopes):
        return None
    e.code, e.shape, e.ok = fit.code, side_hex.SHAPE, False
    e.reason = side_hex.UNCERTAIN
    e.yaw, e.symmetry = wrap(fit.yaw, math.pi), math.pi
    e.center = np.r_[fit.xy/1000, params.table_z+height/1000]
    e.height, e.match_error = measured/1000, fit.score/3.
    # Preserve a full obstacle even if a far corner is occluded.
    local_xy = (pts[:, :2]-fit.xy) @ rotation(e.yaw)
    half = np.max(np.abs(local_xy), axis=0)
    e.length, e.width = np.maximum(half/500, [part.height, part.length])
    e.cad = [fit, *upright]
    top = pts[(views == 0) & (np.abs(pts[:, 2]-height) <= 3.)]
    e.num_points = len(top)
    independent = any(a != b for a in fit.slopes[0] for b in fit.slopes[1])
    dims = np.ptp(local_xy, axis=0)/1000
    if (_project(e, top, wrist, params.table_z) and independent
            and np.all(np.abs(dims-[part.height, part.length]) <= SIDE_TOLERANCE)
            and height_error <= 1000*HEIGHT_TOLERANCE and _good_surface(fit, params)
            and difference >= MIN_FIT_GAP):
        e.reason = side_hex.CONFIRMED
    return e


def _project(e, top, view, table):
    xy = project(top/1000 + [0, 0, table], view.intrinsics, view.rotation, view.translation)
    x, y, w, h = cv2.boundingRect(np.float32(xy))
    rows, cols = view.depth.shape
    if x <= 0 or y <= 0 or x+w >= cols or y+h >= rows:
        return False
    e.box = (x, y, x+w, y+h)
    e.roi = (x, y, x+w, y+h)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.int32(xy)-np.int32([x, y])), 1)
    e.mask = mask.astype(bool)
    return True


def obstacle(pts, params, reason):
    """Keep the entire observed envelope when no reliable part model is available."""
    lo, hi = pts[:, :2].min(axis=0), pts[:, :2].max(axis=0)
    e = Estimate(shape='', box=(0.,)*4, height=float(pts[:, 2].max()/1000),
                 length=float((hi-lo).max()/1000), width=float((hi-lo).min()/1000), reason=reason)
    e.center = np.r_[(lo+hi)/2000, params.table_z+e.height]
    if reason in ('unconfirmed side surface', 'raised green surface'):
        e.fragment_points = pts
    return e
    
def residual_obstacle(points, params, reason):
    """Preserve the measured world-aligned obstacle bounds."""

    e = obstacle(points, params, reason)

    lo = points[:, :2].min(axis=0) - VOXEL
    hi = points[:, :2].max(axis=0) + VOXEL

    e.shape = RESIDUAL_BOX

    # 정렬하지 않고 실제 월드 X, Y 방향 크기를 유지
    e.length = float((hi[0] - lo[0]) / 1000)
    e.width = float((hi[1] - lo[1]) / 1000)

    e.height = float(
        (points[:, 2].max() + VOXEL) / 1000
    )

    e.center = np.r_[
        (lo + hi) / 2000,
        params.table_z + e.height
    ]

    e.yaw = 0.0
    e.num_points = len(points)
    e.fragment_points = points

    return e


def _ambiguous_pose(fits):
    first = fits[0]
    return any(f.code == first.code and f.pose != first.pose and f.score-first.score < MIN_FIT_GAP
               for f in fits[1:])


def _resolve_cylinder_side_box(fits, xy, params):
    """Keep lateral box poses out of the score gap for an already winning cylinder."""
    best = fits[0]
    if CATALOG[best.code].shape == 'cylinder':
        # Cylinders in the supply area always rest on a circular end. Their
        # score gap compares part identities in the standing pose.
        return [f for f in fits if not f.pose]

    # If a different pose won, require circular top evidence before dropping
    # a plausible lateral box. Its side detection still protects box picks.
    contenders = [f for f in fits if f.score-best.score < MIN_FIT_GAP]
    cylinder = next((f for f in contenders if CATALOG[f.code].shape == 'cylinder'), None)
    if (cylinder is None or not any(f.pose in side_box.SHAPES for f in contenders)
            or not _good_surface(cylinder, params)):
        return fits
    # Directional widths expose a box's diagonals, which the mean diameter
    # and point-to-STL inlier fraction alone can hide.
    widths = width_profile(xy, VOXEL, params.trim_points)
    diameter = CATALOG[cylinder.code].width*1000
    if np.ptp(widths) <= 3*VOXEL and np.max(np.abs(widths-diameter)) <= SIDE_TOLERANCE*1000:
        return [f for f in fits if f.pose not in side_box.SHAPES]
    return fits


def _box_obstacle(e, fits, pts, views, top, wrist, params, height, measured):
    """Keep the full measured envelope even for a clipped or uncertain side pose."""
    fit = fits[0]
    nominal = np.array(side_box.dimensions(fit.code, fit.pose))*1000
    xy = (pts[:, :2]-fit.xy) @ rotation(fit.yaw)
    e.code, e.shape, e.cad = fit.code, fit.pose, fits
    e.ok, e.grip, e.reason = False, 0., side_box.UNCERTAIN
    e.yaw, e.symmetry = wrap(fit.yaw, math.pi), math.pi
    e.match_error, e.num_points = fit.score/3., len(top)
    e.length, e.width = np.maximum(2*np.abs(xy).max(axis=0), nominal[:2])/1000
    e.center = np.r_[fit.xy/1000, params.table_z+height/1000]
    e.height = measured/1000
    # A single rectangular face is insufficient. Require the top from the
    # wrist and a wall with depth extent in another view.
    overhead = (views == 0) & (np.abs(pts[:, 2]-height) < 6.)
    wall = (views != 0) & (pts[:, 2] < height-10)
    if _ambiguous_pose(fits):
        e.reason = side_box.AMBIGUOUS
    elif (overhead.sum() >= 75 and wall.sum() >= 50 and np.ptp(pts[wall, 2]) >= 10.
            and _project(e, top, wrist, params.table_z)
            and np.all(np.abs(np.ptp(xy, axis=0)-nominal[:2]) <= SIDE_TOLERANCE*1000)
            and abs(measured-nominal[2]) <= HEIGHT_TOLERANCE*1000
            and _good_surface(fit, params)
            and (len(fits) == 1 or fits[1].score-fit.score >= MIN_FIT_GAP)):
        e.reason = side_box.CONFIRMED
    return e


def _estimate(pts, views, wrist, params, dual, floor=None, *, floor_checks=(), vertical_rim=False):
    wrist_pts = pts[views == 0]
    base = wrist_pts if len(wrist_pts) >= 75 else pts
    level, _ = _top_surface(base[:, 2]/1000, params.top_band)
    height = level*1000
    top = pts[np.abs(pts[:, 2]-height) < 6]
    e = obstacle(pts, params, 'insufficient 3D top support or merged objects')
    # Horizontal H3 and B6 span 120.2 and 125.3 mm diagonally.
    if (len(top) < 80 or e.length > .130 or height < 28 or height > 122
            or (pts[:, 2] > height+12).sum() > max(20, .04*len(pts))):
        return e
    # Use one sample per top cell and ignore isolated spikes at the depth discontinuity.
    contour = wrist_pts[np.abs(wrist_pts[:, 2]-height) < 6] if vertical_rim else top
    cells = np.unique(np.floor(contour[:, :2]/VOXEL), axis=0)
    density = cKDTree(cells).query_ball_point(cells, 2.1, return_length=True)
    xy = (cells[density >= 6]+.5)*VOXEL
    if len(xy)*VOXEL**2 < params.min_top_area*1e6:
        return e
    rim = _rim(xy)
    # Only the STL-local Z coordinate and relative height change. Projection,
    # object positions, bounds, and multi-view checks use the original world Z.
    offset = 0.
    if floor is not None:
        bias, problem, checks = scan_datum(floor, rim.mean(axis=0), floor_checks)
        offset = 0. if problem else bias
        e.floor_info = dict(raw_height_mm=height, floor_mm=bias, offset_mm=offset,
                            reason=problem, checks_mm=checks)
    local = pts - [0., 0., offset] if offset else pts
    measured = height-offset
    fits = sorted((_fit(local, views, rim, code, measured, pose)
                   for code in CATALOG for pose in ('', *side_box.poses(code))
                   if abs(measured-_nominal_height(code, pose)*1000) <= 10), key=lambda f: f.score)
    if fits:
        fits = _resolve_cylinder_side_box(fits, xy, params)
    # Rank distinct parts, not two faces of the same near-cubic part.
    # Retain the winning mesh so the measured surface scores stay meaningful.
    if fits and fits[0].code in side_box.ANY_FACE:
        fits = [fits[0], *(f for f in fits[1:] if f.code != fits[0].code)]
    if -wrist.rotation[2, 2] >= math.cos(math.radians(5)):
        flat = wrist_pts[np.abs(wrist_pts[:, 2]-height) <= 3.]
        side = _side_fit(local, views, measured, flat)
        if side is not None:
            result = _side_estimate(e, side, fits, pts, views, wrist, params, height, measured)
            if result is not None:
                return result
    if fits and fits[0].pose and fits[0].code not in side_box.ANY_FACE:
        return _box_obstacle(e, fits, pts, views, top, wrist, params, height, measured)
    if e.length > .112:  # keep the original merged-object guard for upright grasps
        return e
    if not fits:
        e.reason = 'no catalog height within 10 mm'
        return e
    first = fits[0]
    part = CATALOG[first.code]
    e.height, e.shape, e.num_points = level, part.shape, len(top)
    axis = first.yaw if first.code in side_box.ANY_FACE else None
    e.length, e.width, _, e.rim_center = fit_top_face(
        xy/1000, VOXEL/1000, e.shape, params.trim_points, box_axis=axis)
    finish(e, first.code, first.score/3., first.yaw, first.xy/1000, params)
    if first.pose:
        # The long axis of a 70 x 66 face is needed by the STL renderer.
        e.yaw = wrap(first.yaw, math.pi)
    # finish() has already set the absolute top pose from the observed level.
    e.height = measured/1000
    e.cad = fits
    e.reason = ''
    if not _project(e, top, wrist, params.table_z):
        e.reason = 'outside wrist image or truncated'
    elif (np.abs(wrist_pts[:, 2]-height) < 6).sum() < 75:
        e.reason = 'missing wrist support'
    elif dual and (len(pts)-len(wrist_pts) < 50 or len(first.per_view) != 2):
        e.reason = 'missing fixed view support'
    elif part.shape == 'box' and _ambiguous_pose(fits):
        e.grip, e.reason = 0., side_box.AMBIGUOUS
    elif not _good_surface(first, params):
        e.reason = 'poor 3D surface agreement'
    elif not side_box.size_matches(e.code, e.length, e.width, e.height):
        e.reason = 'measured dimensions outside catalog tolerance'
    elif len(fits) > 1 and fits[1].score - first.score < MIN_FIT_GAP:
        e.reason = 'ambiguous 3D fit'
    e.ok = not e.reason
    return e


def _floor_sample(points, center, *, sectors=8):
    """One local measurement in mm. Oblique views may have occluded sectors."""
    delta = points[:, :2] - center
    radius = np.linalg.norm(delta, axis=1)
    ring = (radius >= 57.) & (radius <= 100.)
    xy, heights = delta[ring], points[ring, 2]
    sector = np.floor(np.arctan2(xy[:, 1], xy[:, 0])*4/np.pi).astype(int) % 8
    # Both cell indices lie in [-25, 25] within the 100 mm ring.
    cells = np.floor(xy/4.).astype(int)
    cell_id = 64*cells[:, 0]+cells[:, 1]
    levels = []
    for i in range(8):
        select = sector == i
        if len(np.unique(cell_id[select])) < 45:
            continue
        levels.append(np.median(heights[select]))
    if len(levels) < sectors:
        return None, 'insufficient local floor coverage'
    bias = float(np.median(levels))
    if not np.isfinite(bias) or np.ptp(levels) > 2.5 or np.mean(np.abs(heights-bias) <= 2.) < .85:
        return bias, 'uneven local floor'
    return bias, ''


def local_floor(points, center):
    """Single-frame and close checks keep the original 5 mm limit."""
    bias, problem = _floor_sample(points, center)
    if bias is not None and abs(bias) > 5.:
        return bias, 'local floor offset exceeds 5 mm'
    return bias, problem


def scan_datum(points, center, checks):
    """Verify the final overhead datum against independent raw green-cloth views.

    No ICP shifts or object dimensions enter this decision. Only the final
    overhead value is subtracted from STL-local Z, never from world coordinates.
    """
    if not checks:
        return (*local_floor(points, center), {})
    bias, problem = _floor_sample(points, center)
    if problem:
        return bias, problem, {}
    samples = {}
    for key, cloud in zip(('start', 'left', 'right'), checks, strict=True):
        value, error = _floor_sample(cloud, center, sectors=8 if key == 'start' else 6)
        if not error:
            samples[key] = value
    if any(abs(v-bias) > (.75 if k == 'start' else 1.5) for k, v in samples.items()):
        return bias, 'inconsistent local floor views', samples
    if abs(bias) > 5.:
        if (abs(bias) > 6.5 or 'start' not in samples or abs(samples['start']) > 6.5
                or not any(k in samples for k in ('left', 'right'))):
            return bias, 'unverified extended floor offset', samples
    return bias, '', samples


def fit_metrics(e):
    if not getattr(e, 'cad', None):
        return {}
    f = e.cad[0]
    return dict(median=float(f.median), inliers=f.inliers, per_view=f.per_view, score=float(f.score),
                pose=getattr(f, 'pose', ''))


def _top_overlap(points, result):
    """Score measured top cells against the competing footprints.

    Count each cell once. Do not fill the observed hull: missing corners and
    holes in the face are evidence against the match. No wall points vote.
    """
    xy = points[np.abs(points[:, 2]-1000*result.height) <= 3., :2]
    if not len(xy):
        return {}
    cells = np.unique(np.floor(xy/VOXEL).astype(int), axis=0)
    # Pad to contain each template, even for a heavily clipped measurement.
    # Only compare footprints whose heights could pass the real close check.
    # In particular C2 has a similar footprint to H2, but is 10 mm taller.
    fits = [f for f in result.cad if abs(_nominal_height(f.code, f.pose)-result.height) <= HEIGHT_TOLERANCE]
    if not fits:
        return {}
    polygons = [_footprint(f.code, f.pose)*1000 @ rotation(f.yaw).T + f.xy for f in fits]
    bounds = np.vstack([cells, np.vstack(polygons)/VOXEL])
    lo, hi = np.floor(bounds.min(0)).astype(int), np.ceil(bounds.max(0)).astype(int)
    observed = np.zeros(hi-lo+1, dtype=bool)
    observed[tuple((cells-lo).T)] = True
    grid = (np.indices(observed.shape).reshape(2, -1).T+lo+.5)*VOXEL
    scores = {}
    for f, polygon in zip(fits, polygons):
        # All template vertices are counterclockwise in the world XY plane.
        edges = np.roll(polygon, -1, axis=0)-polygon
        normals = np.column_stack((-edges[:, 1], edges[:, 0]))
        inside = np.all(grid @ normals.T >= (polygon*normals).sum(axis=1), axis=1)
        template = inside.reshape(observed.shape)
        key = f'{f.code}/{f.pose}' if f.pose else f.code
        scores[key] = float(np.sum(template & observed)/np.sum(template | observed))
    return scores


def _gap(e):
    return float(e.cad[1].score - e.cad[0].score) if len(e.cad) > 1 else None


def _close_estimate(raw, pts, views, wrist, params, floor):
    """Re-fit one centred wrist cluster. Never move the table, TF or neighbours."""
    info = dict(raw_height_mm=raw.height*1000, raw=fit_metrics(raw), raw_reason=raw.reason,
                offset_mm=0., range_mm=float((wrist.translation[2]-raw.center[2])*1000))
    raw.close = info

    def reject(reason):
        raw.ok, raw.reason = False, reason
        return raw

    if not (260. <= info['range_mm'] <= 340. and -wrist.rotation[2, 2] >= math.cos(math.radians(5))):
        return reject('invalid close view distance or tilt')
    if raw.reason not in ('', 'poor 3D surface agreement', 'ambiguous 3D fit'):
        return raw
    bias, problem = local_floor(floor, raw.center[:2]*1000)
    info['floor_mm'] = bias
    if problem:
        return reject(problem)
    if not side_box.size_matches(raw.code, raw.length, raw.width, raw.height-bias/1000):
        return reject('measured dimensions outside catalog tolerance')
    # An offset close to the difference between two catalogue heights can
    # collapse the raw score gap. Only judge the gap after measuring the floor.
    info['raw_gap'] = _gap(raw)
    # Translate both the cluster and its camera for projection. The original
    # depth, mask membership and all STL acceptance thresholds stay intact.
    corrected = pts - [0., 0., bias]
    view = replace(wrist, translation=wrist.translation-[0., 0., bias/1000])
    result = _estimate(corrected, views, view, params, False)
    if (result.shape != raw.shape or result.code != raw.code
            or np.linalg.norm(result.center[:2]-raw.center[:2]) > .002):
        return reject('unstable close fit after floor correction')
    info.update(offset_mm=bias, gap=_gap(result), top_iou=_top_overlap(corrected, result))
    result.close = info
    # Check the refined XY against the trimmed opposite edges independently
    # of the side-wall ICP. The grasp uses the refitted centre, never the scan.
    info['rim_error_mm'] = float(np.linalg.norm(result.rim_center-result.center[:2])*1000)
    if info['rim_error_mm'] > 2.5:
        result.ok, result.reason = False, 'close rim and STL centres disagree'
    if result.ok and info['raw_gap'] is not None and info['raw_gap'] < MIN_FIT_GAP:
        # A newly resolved ambiguity also needs an independently supported
        # top. This can veto a match, never promote a rejected 3D candidate.
        scores = info['top_iou']
        score = scores.get(result.code, 0.)
        other = max((v for k, v in scores.items() if k != result.code), default=0.)
        if score < MIN_TOP_IOU or score-other < MIN_TOP_LEAD:
            result.ok, result.reason = False, 'insufficient close top agreement'
    return result


def cloth_obstacles(excluded, params):
    """A raised green surface still occupies space, even when it cannot be a part."""
    if excluded:
        points = np.vstack(excluded)
        for mask in _clusters(points):
            yield obstacle(points[mask], params, 'raised green surface')


def detect_cad(wrist, params, workspace, front=None, debug=None, *, close=False, min_z=.028,
               floor_samples=None, top_only=False, reference=None,
               merge_near_surface_for_replay=False):
    # This opt-in is for saved single-wrist frames only, not real robot motion.
    if merge_near_surface_for_replay and (close or top_only or front is not None
            or -wrist.rotation[2, 2] < math.cos(math.radians(5))):
        raise ValueError('near-surface comparison requires a single vertical replay view')
    if close and front is not None:
        raise ValueError('local correction requires a wrist-only close view')
    if top_only:
        if not close:
            raise ValueError('top verification requires a close view')
        from .close_top import detect
        return detect(wrist, params, workspace, debug if debug is not None else {}, reference)
    scan = wrist.scan_floor and not close and -wrist.rotation[2, 2] >= math.cos(math.radians(5))
    floor = floor_samples if floor_samples is not None else ({} if close or scan else None)
    excluded = []
    clouds = [_cloud(wrist, params, workspace, debug, floor, min_z=min_z, excluded=excluded)]
    if front is not None:
        clouds.append(_cloud(front, params, workspace, None, excluded=excluded))
    if front is not None and bool(len(clouds[0])) != bool(len(clouds[1])):
        raise ValueError('no matching foreground in both cameras')
    points = np.vstack(clouds)
    views = np.repeat(np.arange(len(clouds)), [len(c) for c in clouds])
    if debug is not None:
        debug['excluded'] = excluded
        debug['view_ids'] = views
        debug['cloud'] = points/1000 + [0, 0, params.table_z]
    estimates = []
    support = {}
    for mask in _clusters(points):
        e = _estimate(points[mask], views[mask], wrist, params, front is not None,
                      floor['points'] if scan else None)
        if (workspace.x_min <= e.center[0] <= workspace.x_max and
                workspace.y_min <= e.center[1] <= workspace.y_max):
            if close:
                # The camera is aimed at the selected top, not at the TCP.
                optical = (e.center-wrist.translation) @ wrist.rotation
                if np.linalg.norm(optical[:2]) <= .020:
                    e = _close_estimate(e, points[mask], views[mask], wrist, params, floor['points'])
                    if debug is not None:
                        debug['cloud'][mask, 2] -= e.close['offset_mm']/1000
            estimates.append(e)
            # Preserve the original foreground cluster of each accepted part.
            # Build support only for ordinary vertical wrist scans.
            if (not close and front is None and e.ok and e.code in CATALOG
                    and -wrist.rotation[2, 2] >= math.cos(math.radians(5))):
                observed = points[mask & (views == 0)]
                if len(observed):
                    on_model = fragment_surface_distance(e, observed, params.table_z)
                    observed = observed[np.isfinite(on_model) & (on_model <= FRAGMENT_SURFACE_MM)]
                    if len(observed):
                        support[id(e)] = cKDTree(observed)
    # Remove duplicate geometry before the single/wide scan becomes a
    # collision scene. A fragment centre alone cannot establish containment.
    parts = [e for e in estimates if e.ok and e.code in CATALOG]
    reports = []
    for frag in cloth_obstacles(excluded, params):
        fragment = frag.fragment_points
        if support:
            contained, near = _cloth_duplicate_masks(fragment, parts, support, params.table_z)
        else:
            contained = np.zeros(len(fragment), dtype=bool)
            for part in parts:
                contained |= inside_part(part, fragment, params.table_z)
            near = np.zeros(len(fragment), dtype=bool)

        # Live calls preserve all external returns. The explicit replay option
        # compares the effect of removing supported near-model duplicates.
        merged = contained | (near if merge_near_surface_for_replay else False)
        remaining = fragment[~merged]
        reports.append(dict(reason=frag.reason, total_points=len(fragment),
                            inside_points=int(contained.sum()),
                            near_surface_candidates=int(near.sum()),
                            excluded_points=int(merged.sum()),
                            remaining_points=len(remaining)))
        # Never discard an unsupported remainder by reapplying cluster size.
        if len(remaining):
            estimates.append(residual_obstacle(remaining, params, frag.reason))
    if debug is not None:
        debug['cloth_fragment_report'] = reports
        debug['cloth_fragment_replay_merge'] = bool(merge_near_surface_for_replay)
    return estimates


def applied_scan_floor(e):
    """Show only corrections used by the scan. Preserve fallback details for replay."""
    info = getattr(e, 'floor_info', None)
    return info if info and not info['reason'] else None


def summary(e):
    if not getattr(e, 'cad', None):
        return ''
    f = e.cad[0]
    second = ''
    if len(e.cad) > 1:
        other = e.cad[1]
        suffix = ' 누움' if other.pose and other.code not in side_box.ANY_FACE else ''
        second = f' / {other.code}{suffix} {other.score:.2f}'
    ratios = '/'.join(f'{v:.2%}' for v in f.per_view)
    detail = ''
    info = applied_scan_floor(e)
    if info:
        detail = (f" · 바닥 {info['offset_mm']:+.2f} mm · 높이 "
                  f"{info['raw_height_mm']:.2f} → {e.height*1000:.2f} mm")
        if info.get('checks_mm'):
            detail += ' · 바닥 재확인 ' + ' / '.join(
                f'{k} {v:+.2f}' for k, v in info['checks_mm'].items()) + ' mm'
    name = f.code
    if getattr(e, 'vertical_rim', False):
        detail += ' · 수직 윤곽 재검증'
    if getattr(e, 'extra', None):
        from .supplement import summary as extra_summary
        detail += ' · ' + extra_summary(e)
    if getattr(e, 'reason', '') == side_box.AMBIGUOUS:
        name += ' 자세 불명'
        detail += ' · 동일 모델 자세 점수 차 0.55 미만 · 파지 보류'
    elif getattr(e, 'shape', '') in side_box.SHAPES:
        name += ' 누움' if e.reason == side_box.CONFIRMED else ' 누움 의심'
        detail += f' · 카탈로그 기준 높이 {_nominal_height(e.code, e.shape)*1000:.0f} mm · 파지 보류'
    elif f.code in side_box.ANY_FACE:
        name += ' 모든 면 허용'
    elif getattr(e, 'shape', '') == 'box':
        name += ' 세움' if e.ok else ' 세움 후보'
    if getattr(e, 'shape', '') == side_hex.SHAPE:
        name += ' 누움' if e.reason == side_hex.CONFIRMED else ' 누움 의심'
        faces = ' / '.join(','.join(map(str, ids)) or '-' for ids in f.slopes)
        detail += f' · 축 {math.degrees(e.yaw):+.1f}° · 양 경사면 시점 {faces} · 파지 보류'
    return (f'{name} {f.score:.2f}{second} | STL median {f.median:.2f} mm, '
            f'within {STL_TOLERANCE_MM:g} mm {f.inliers:.2%}, '
            f'per-view {STL_TOLERANCE_MM:g} mm {ratios}, top {e.num_points}{detail}')


def close_summary(e):
    info = e.close
    if info.get('method') == 'top_iou':
        use = '선택 대상' if info['targeted'] else '정지 미리보기'
        if 'buffer_dz' in info:
            use = f"버퍼 저장 모델 고정 · 높이 차이 {info['buffer_dz']*1000:+.1f} mm"
        aligned = ''
        if info.get('aligned'):
            aligned = (f" (스캔 위치 {info['scan_iou']:.1%}) · 근접 정렬 이동 {info['shift_mm']:.1f} mm"
                       f" · 회전 {info['turn_deg']:+.1f}°")
        key = info.get('identity', e.code)
        scores = info['top_iou']
        if info.get('top_shape') == 'sloped':
            # The scan's box score is diagnostic only on a sloped surface.
            comparisons = [f'{code} {scores[name]:.1%}' for code, part in CATALOG.items()
                           if part.shape == 'hex' and (name := f'{code} 누움') in scores]
            rival = ' · 누움 비교 ' + ' / '.join(comparisons) if comparisons else ''
        else:
            rivals = sorted(((k, v) for k, v in scores.items() if k != key), key=lambda kv: -kv[1])
            rival = f' · 2순위 {rivals[0][0]} {rivals[0][1]:.1%}' if rivals else ''
        changed = info.get('reclassified')
        if changed:
            rival += f" · 판정 변경 {changed['scan']} → {changed['close']}"
        if 'flat_coverage' in info:
            rival += ' · 윗면 깊이 유효율 ' + '/'.join(f'{v:.0%}' for v in info['flat_coverage'])
        if info.get('use_scan_height'):
            rival += f' · {e.code} 누움 스캔 높이 {e.height*1000:.1f} mm 유지'
        elif 'hex_height' in info:
            measured = info['hex_height']
            scan_height = e.height + measured['scan_z'] - measured['top_z']
            rival += f" · {e.code} 누움 높이 재검증 {scan_height*1000:.1f} → {e.height*1000:.1f} mm"
            if 'slope_z' in measured:
                table = measured['top_z'] - e.height
                rival += ' · 양쪽 경사면 ' + ' / '.join(
                    f'{(z-table)*1000:.1f} mm ({n:,}점)'
                    for z, n in zip(measured['slope_z'], measured['slope_points']))
            else:
                rival += f" · 윗면 실측 {measured['points']}점"
        if 'h3_width' in info:
            rival += f" · 닫힘 방향 실측 폭 {e.width*1000:.1f} mm"
        elif e.reason.startswith((f'{e.code} 누움 높이 재검증 실패', f'{e.code} 누움 파지 폭 확인 실패')):
            rival += ' · ' + e.reason
        if info.get('top_flat') is not None:
            rival += f" · 윗면 {'비스듬' if info['top_shape'] == 'sloped' else '평평'} {info['top_flat']:.0%}"
        return (f"근접 윗면 겹침률 {key} {info['top_iou'][key]:.1%}{aligned}{rival} · "
                f"기준 {top_iou_min(e.shape, changed):.0%} · {use} · 대상 내부 중복 {info.get('contained_points', 0)}점 제외")
    if info.get('method') == 'top':
        scores = sorted(info['top_iou'].items(), key=lambda pair: -pair[1])[:2]
        overlap = ' / '.join(f'{code} {value:.1%}' for code, value in scores) or '측정 불가'
        floor = '측정 불가' if info['floor_mm'] is None else f"{info['floor_mm']:+.2f} mm"
        return (f"근접 윗면 겹침률 {overlap} · 촬영 거리 {info['range_mm']:.1f} mm · "
                f"바닥 편차 {floor} · 적용 보정 {info['offset_mm']:+.2f} mm")
    raw = info['raw']
    before = (f", raw STL {raw['median']:.2f} mm, within {STL_TOLERANCE_MM:g} mm {raw['inliers']:.2%}" if raw else '')
    detail = ''
    if info.get('raw_gap') is not None and info.get('gap') is not None:
        detail += f", score gap {info['raw_gap']:.2f} -> {info['gap']:.2f}"
    if info.get('top_iou'):
        detail += ', top IoU ' + ' / '.join(f'{k} {v:.1%}' for k, v in info['top_iou'].items())
    return (f"{e.code or '-'} range {info['range_mm']:.1f} mm, local Z offset {info['offset_mm']:+.2f} mm, "
            f"height {info['raw_height_mm']:.2f} -> {e.height*1000:.2f} mm{before}{detail}")

