"""Upright STL matching on synchronised depth views. ROS units outside, mm inside."""
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .catalog import CATALOG, HEIGHT_TOLERANCE, SIDE_TOLERANCE, yaw_symmetry
from .geometry import Estimate, _top_surface, finish, fit_top_face
from .segmentation import world_points
from .silhouette import outline, project

VOXEL = 2.0
MAX_SKEW = .045
MIN_FIT_GAP = .55
MIN_TOP_IOU = .82
MIN_TOP_LEAD = .05


@dataclass
class View:
    depth: np.ndarray
    intrinsics: tuple
    rotation: np.ndarray
    translation: np.ndarray

    def points(self):
        k, r, t = self.intrinsics, self.rotation, self.translation
        if (self.depth.ndim != 2 or len(k) != 4 or min(k[:2]) <= 0 or
                r.shape != (3, 3) or t.shape != (3,) or not np.isfinite([*k, *t]).all() or
                not np.allclose(r.T @ r, np.eye(3), atol=1.e-5) or np.linalg.det(r) < .999):
            raise ValueError('invalid camera geometry')
        return world_points(self.depth, k, r, t)


@lru_cache(maxsize=None)
def model(code):
    """Load the actual team meshes. The STL long axis of rectangular parts is X."""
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


def _cloud(view, params, workspace, debug, floor=None, *, min_z=.028):
    xyz = view.points()
    h = xyz[..., 2] - params.table_z
    valid = (view.depth > 0) & np.isfinite(view.depth)
    inside = (valid & (xyz[..., 0] > workspace.x_min-.045) & (xyz[..., 0] < workspace.x_max+.045)
              & (xyz[..., 1] > workspace.y_min-.045) & (xyz[..., 1] < workspace.y_max+.045))
    if floor is not None:
        # Independent of the object and its nominal height. Retain a sparse
        # sample of the support for the explicit close-up request only.
        sample = np.s_[::4, ::4]
        support = inside[sample] & (np.abs(h[sample]) < .014)
        floor['points'] = (xyz[sample][support] - [0., 0., params.table_z])*1000
    # A cloth fold is not a new table datum. Fit only near the known supply plane.
    band = xyz[inside & (np.abs(h) < .014)][::32]
    above = inside & (h > min_z) & (h < params.max_height)
    if len(band) >= 200:
        plane, ids = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(band)).segment_plane(
            distance_threshold=.004, ransac_n=3, num_iterations=60)
        if len(ids) >= len(band)*.45 and abs(plane[2]) > .998:
            above[above] = np.abs(xyz[above] @ plane[:3] + plane[3]) > .014
    if debug is not None:
        debug.update(height=np.where(valid, h, 0.), above=above, steep=np.zeros_like(above), threshold=0.)
    data = (xyz[above] - [0., 0., params.table_z])*1000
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


def _align(rim, code):
    """Planar ICP, constrained to the table and seeded over the yaw symmetry period."""
    target = _rim(outline(code)*1000)
    tree = cKDTree(target)
    origin = rim.mean(axis=0)
    period = yaw_symmetry(code)
    best = None
    for angle in np.arange(0., period or .01, math.radians(10)):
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


def _fit(pts, views, rim, code, height):
    error, center, angle = _align(rim, code)
    scene, _ = model(code)
    # Refine the planar pose against the STL walls. Keep a rim constraint to
    # prevent one visible side from dragging the centre into an occluded area.
    side = pts[:, 2] < height-10
    wall = pts[side]
    if len(wall) >= 30:
        tree = cKDTree(_rim(outline(code)*1000))
        r = rotation(angle)
        for _ in range(8):
            local = wall.copy()
            local[:, :2] = (local[:, :2]-center) @ r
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
    # Top area would otherwise drown out a disagreement on the side walls.
    per_view = tuple(float(np.mean(distances[views == i] <= 4.)) for i in np.unique(views))
    loss = np.minimum(distances, 12.)
    surface = np.mean(loss)
    if side.sum() >= 30:
        surface = (surface + np.mean(loss[side]))/2
    score = .50*error + .50*surface + .20*abs(height-CATALOG[code].height*1000)
    return Fit(code, score, center, angle, float(np.median(distances)),
               float(np.mean(distances <= 3.)), per_view)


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
    return e


def _estimate(pts, views, wrist, params, dual):
    wrist_pts = pts[views == 0]
    base = wrist_pts if len(wrist_pts) >= 75 else pts
    level, _ = _top_surface(base[:, 2]/1000, params.top_band)
    height = level*1000
    top = pts[np.abs(pts[:, 2]-height) < 6]
    e = obstacle(pts, params, 'insufficient 3D top support or merged objects')
    if (len(top) < 80 or e.length > .112 or height < 28 or height > 122
            or (pts[:, 2] > height+12).sum() > max(20, .04*len(pts))):
        return e
    # Use one sample per top cell and ignore isolated spikes at the depth discontinuity.
    cells = np.unique(np.floor(top[:, :2]/VOXEL), axis=0)
    density = cKDTree(cells).query_ball_point(cells, 2.1, return_length=True)
    xy = (cells[density >= 6]+.5)*VOXEL
    if len(xy)*VOXEL**2 < params.min_top_area*1e6:
        return e
    rim = _rim(xy)
    fits = sorted((_fit(pts, views, rim, code, height) for code, part in CATALOG.items()
                   if abs(height-part.height*1000) <= 10), key=lambda f: f.score)
    if not fits:
        e.reason = 'no catalog height within 10 mm'
        return e
    first = fits[0]
    part = CATALOG[first.code]
    e.height, e.shape, e.num_points = level, part.shape, len(top)
    e.length, e.width, _, e.rim_center = fit_top_face(xy/1000, VOXEL/1000, e.shape, params.trim_points)
    finish(e, first.code, first.score/3., first.yaw, first.xy/1000, params)
    e.cad = fits
    e.reason = ''
    if not _project(e, top, wrist, params.table_z):
        e.reason = 'outside wrist image or truncated'
    elif (np.abs(wrist_pts[:, 2]-height) < 6).sum() < 75:
        e.reason = 'missing wrist support'
    elif dual and (len(pts)-len(wrist_pts) < 50 or len(first.per_view) != 2):
        e.reason = 'missing fixed view support'
    elif (first.score > 3.*params.max_match_error or first.median > 3. or
          first.inliers < .65 or min(first.per_view) < .70):
        e.reason = 'poor 3D surface agreement'
    elif (abs(e.length-part.length) > SIDE_TOLERANCE or abs(e.width-part.width) > SIDE_TOLERANCE):
        e.reason = 'measured dimensions outside catalog tolerance'
    elif len(fits) > 1 and fits[1].score - first.score < MIN_FIT_GAP:
        e.reason = 'ambiguous 3D fit'
    e.ok = not e.reason
    return e


def local_floor(points, center):
    """Local horizontal datum in mm, independent of point density and STL fit."""
    delta = points[:, :2] - center
    radius = np.linalg.norm(delta, axis=1)
    ring = (radius >= 57.) & (radius <= 100.)
    xy, heights = delta[ring], points[ring, 2]
    sector = np.floor(np.arctan2(xy[:, 1], xy[:, 0])*4/np.pi).astype(int) % 8
    levels = []
    for i in range(8):
        select = sector == i
        # Require area on all sides. A wrinkle or one small, dense patch
        # must not supply the reference height for a whole face.
        if len(np.unique(np.floor(xy[select]/4.), axis=0)) < 45:
            return None, 'insufficient local floor coverage'
        levels.append(np.median(heights[select]))
    bias = float(np.median(levels))
    if not np.isfinite(bias) or abs(bias) > 5.:
        return bias, 'local floor offset exceeds 5 mm'
    if np.ptp(levels) > 2.5 or np.mean(np.abs(heights-bias) <= 2.) < .85:
        return bias, 'uneven local floor'
    return bias, ''


def fit_metrics(e):
    if not getattr(e, 'cad', None):
        return {}
    f = e.cad[0]
    return dict(median=float(f.median), inliers=f.inliers, per_view=f.per_view, score=float(f.score))


def _top_overlap(points, result):
    """Score measured top cells against the competing upright footprints.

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
    fits = [f for f in result.cad if abs(CATALOG[f.code].height-result.height) <= HEIGHT_TOLERANCE]
    if not fits:
        return {}
    polygons = [outline(f.code)*1000 @ rotation(f.yaw).T + f.xy for f in fits]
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
        scores[f.code] = float(np.sum(template & observed)/np.sum(template | observed))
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
    part = CATALOG[raw.code]
    if (abs(raw.length-part.length) > SIDE_TOLERANCE or abs(raw.width-part.width) > SIDE_TOLERANCE):
        return reject('measured dimensions outside catalog tolerance')
    # An offset close to the difference between two catalogue heights can
    # collapse the raw score gap. Only judge the gap after measuring the floor.
    info['raw_gap'] = _gap(raw)
    # Translate both the cluster and its camera for projection. The original
    # depth, mask membership and all STL acceptance thresholds stay intact.
    corrected = pts - [0., 0., bias]
    view = replace(wrist, translation=wrist.translation-[0., 0., bias/1000])
    result = _estimate(corrected, views, view, params, False)
    if result.code != raw.code or np.linalg.norm(result.center[:2]-raw.center[:2]) > .002:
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


def detect_cad(wrist, params, workspace, front=None, debug=None, *, close=False, min_z=.028):
    if close and front is not None:
        raise ValueError('local correction requires a wrist-only close view')
    floor = {} if close else None
    clouds = [_cloud(wrist, params, workspace, debug, floor, min_z=min_z)]
    if front is not None:
        clouds.append(_cloud(front, params, workspace, None))
    if front is not None and bool(len(clouds[0])) != bool(len(clouds[1])):
        raise ValueError('no matching foreground in both cameras')
    points = np.vstack(clouds)
    views = np.repeat(np.arange(len(clouds)), [len(c) for c in clouds])
    if debug is not None:
        debug['view_ids'] = views
        debug['cloud'] = points/1000 + [0, 0, params.table_z]
    estimates = []
    for mask in _clusters(points):
        e = _estimate(points[mask], views[mask], wrist, params, front is not None)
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
    return estimates


def summary(e):
    if not getattr(e, 'cad', None):
        return ''
    f = e.cad[0]
    second = f' / {e.cad[1].code} {e.cad[1].score:.2f}' if len(e.cad) > 1 else ''
    ratios = '/'.join(f'{v:.2%}' for v in f.per_view)
    return (f'{f.code} {f.score:.2f}{second} | STL median {f.median:.2f} mm, '
            f'within 3 mm {f.inliers:.2%}, per-view 4 mm {ratios}, top {e.num_points}')


def close_summary(e):
    info = e.close
    raw = info['raw']
    before = (f", raw STL {raw['median']:.2f} mm, within 3 mm {raw['inliers']:.2%}" if raw else '')
    detail = ''
    if info.get('raw_gap') is not None and info.get('gap') is not None:
        detail += f", score gap {info['raw_gap']:.2f} -> {info['gap']:.2f}"
    if info.get('top_iou'):
        detail += ', top IoU ' + ' / '.join(f'{k} {v:.1%}' for k, v in info['top_iou'].items())
    return (f"{e.code or '-'} range {info['range_mm']:.1f} mm, local Z offset {info['offset_mm']:+.2f} mm, "
            f"height {info['raw_height_mm']:.2f} -> {e.height*1000:.2f} mm{before}{detail}")
