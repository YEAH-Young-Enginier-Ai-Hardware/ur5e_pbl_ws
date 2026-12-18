"""Shared geometric associations for display and compound collision bodies."""
import math

import cv2
import numpy as np

from . import side_box, side_hex
from .cad import rotation
from .catalog import CATALOG
from .geometry import Estimate
from .silhouette import outline


def from_messages(objects):
    estimates = []
    for obj in objects:
        p, q = obj.pose.position, obj.pose.orientation
        estimates.append(Estimate(
            shape=obj.shape, box=(0., 0., 0., 0.), ok=obj.accepted, reason=obj.reason,
            code=obj.code, center=np.array([p.x, p.y, p.z]), yaw=2*math.atan2(q.z, q.w),
            length=obj.length, width=obj.width, height=obj.height, num_points=obj.num_points))
    return estimates


def end_faces(e, *, from_top=False):
    """Two parallel end polygons of the STL in world mm, including lateral poses.

    By default the model stands at the measured top minus the measured height,
    which footprint() and the fragment checks rely on. from_top=True hangs the
    model from the measured top instead (display only), so a part on a cloth
    above the configured table is drawn where its points are.
    """
    xy = outline(e.code)*1000
    ends = []
    for z in (0., CATALOG[e.code].height*1000):
        xyz = np.c_[xy, np.full(len(xy), z)]
        if e.shape == side_hex.SHAPE:
            xyz = side_hex.from_stl(e.code, xyz)
        elif side_box.fitted_pose(e):
            xyz = side_box.from_stl(e.code, side_box.fitted_pose(e), xyz)
        xyz[:, :2] = xyz[:, :2] @ rotation(e.yaw).T + e.center[:2]*1000
        ends.append(xyz)
    height = max(end[:, 2].max() for end in ends)
    base = e.center[2]*1000 - height if from_top else (e.center[2]-e.height)*1000
    for xyz in ends:
        xyz[:, 2] += base
    return ends


FRAGMENT_REASONS = ('unconfirmed side surface', 'raised green surface')
MERGE_DISTANCE_MM = 20.
# A second potential owner still vetoes a merge in the original search area.
OWNER_SEARCH_MM = 30.


def footprint(part):
    """Projected STL hull and vertical limits, in world mm."""
    vertices = np.vstack(end_faces(part))
    return (cv2.convexHull(np.float32(vertices[:, :2])), vertices[:, 2].min(),
            max(vertices[:, 2].max(), part.center[2]*1000))


def touches_footprint(hull, xy):
    """Check actual fragment points against the outline, including rotated parts."""
    lo = hull[:, 0].min(axis=0) - OWNER_SEARCH_MM
    hi = hull[:, 0].max(axis=0) + OWNER_SEARCH_MM
    candidates = xy[np.all((xy >= lo) & (xy <= hi), axis=1)]
    return any(cv2.pointPolygonTest(hull, (float(x), float(y)), True) >= -OWNER_SEARCH_MM
               for x, y in candidates)


def fragment_groups(objects):
    """Only group unambiguous fragments. Preserve all original geometries."""
    parts = {}
    for i, obj in enumerate(objects):
        if obj.code in CATALOG and obj.reason != 'wide scan obstacle':
            parts[i] = footprint(obj)
    groups = {}
    for i, obj in enumerate(objects):
        if obj.code or obj.ok or obj.reason not in FRAGMENT_REASONS:
            continue
        # The XY centre is available both in raw estimates and in ROS messages.
        # Measure from the original hull, never from previously grouped fragments.
        xy = tuple(map(float, obj.center[:2]*1000))
        nearby = [key for key, (hull, _, _) in parts.items()
                  if cv2.pointPolygonTest(hull, xy, True) >= -MERGE_DISTANCE_MM]
        owner = nearby[0] if len(nearby) == 1 else None
        if owner is not None:
            hull, _, top = parts[owner]
            span = np.linalg.norm(np.ptp(hull[:, 0], axis=0))
            if (obj.center[2]*1000 > top+MERGE_DISTANCE_MM
                    or max(obj.length, obj.width)*1000 > span+2*MERGE_DISTANCE_MM):
                owner = None
        groups.setdefault(owner, []).append(i)
    return groups


def obstacle_groups(objects):
    """Keep the compound envelope in the scene when a grasp target is removed."""
    if not any(getattr(obj, 'reason', '') in FRAGMENT_REASONS for obj in objects):
        return {}
    bodies = {}
    for owner, ids in fragment_groups(from_messages(objects)).items():
        if owner is None:
            continue
        if objects[owner].accepted:
            # The target ID is removable. Anchor its envelope to a persistent ID.
            bodies[ids[0]] = ids[1:]
        else:
            bodies[owner] = ids
    return bodies
