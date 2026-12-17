"""Cross-check independent full-frame CAD fits within one wrist sequence.

A 480 mm measurement can replace a clipped or distorted upright fit. No
averaging of poses or changes to the camera transforms. Distances here are
in mm, except for Estimate fields and projection inputs (ROS metres).
"""
from copy import copy
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from . import cad, side_box, side_hex, supplement
from .catalog import CATALOG, HEIGHT_TOLERANCE, yaw_symmetry
from .geometry import wrap
from .silhouette import project
from .wrist_views import NEAR_MIN, NEAR_MAX

CONFLICT = 'conflicting independent wrist detections'
RETRY = (*supplement.CROPPED, 'poor 3D surface agreement',
         'measured dimensions outside catalog tolerance', supplement.DISAGREEMENT)
NEAR = 'overhead480'
H2_WALL_ERROR_MM = 2*cad.VOXEL
H2_WALL_LEAD_MM = .5*cad.VOXEL


def _within_view_limit(mm):
    # Differences of ROS metre coordinates can round slightly above 20 mm.
    return mm <= cad.VIEW_TOLERANCE_MM + 1e-9


def _nearby(e, sample):
    # Associate by position first, never use the nearest same-code part.
    return [o for o in sample.estimates if o.code and
            _within_view_limit(np.linalg.norm(o.center[:2]-e.center[:2])*1000)]


def _errors(a, b):
    xy = np.linalg.norm(a.center[:2]-b.center[:2])*1000
    z = abs(a.center[2]-b.center[2])*1000
    yaw = abs(np.degrees(wrap(a.yaw-b.yaw, yaw_symmetry(a.code))))
    return float(xy), float(z), float(yaw)


def _full_view(e, view):
    rim = cad._footprint(e.code, side_box.fitted_pose(e)) @ cad.rotation(e.yaw).T + e.center[:2]
    if not ((rim >= NEAR_MIN) & (rim <= NEAR_MAX)).all():
        return False
    # Check projection at the measured height, including the 480 mm camera margin.
    uv = project(np.column_stack((rim, np.full(len(rim), e.center[2]))),
                 view.intrinsics, view.rotation, view.translation)
    size = np.array(view.depth.shape[::-1])
    return bool((np.minimum(uv, size-1-uv) >= size*.04).all())


def _top(e, cloud, table):
    delta = cloud - (e.center-[0., 0., table])*1000
    half = 1000*np.abs(cad._footprint(e.code, side_box.fitted_pose(e))).max(axis=0)
    return cloud[(np.abs(delta[:, 2]) < 6.) &
                 (np.abs(delta[:, :2] @ cad.rotation(e.yaw)) <= half+4.).all(axis=1)]


def top_overlaps(top, patch, minimum):
    """Fraction of reference top points with a measured counterpart in this view."""
    if not len(top) or len(patch) < minimum:
        return False
    distances = cKDTree(patch).query(top)[0]
    return np.mean(distances <= cad.VIEW_TOLERANCE_MM) >= cad.MIN_VIEW_OVERLAP


def _corroborated(e, samples, pts, ids, clouds, table):
    # Require current vertical support even though the full rim came from 480.
    # Both side views must see this particular top, not just the scene.
    top = _top(e, clouds[NEAR], table)
    if len(top) < 75:
        return False
    for cloud, minimum in [(samples[0].points, 75), (pts[ids == 0], 75),
                           (pts[ids == 1], 50), (pts[ids == 2], 50)]:
        patch = _top(e, cloud, table)
        if not top_overlaps(top, patch, minimum):
            return False
        support = supplement.surface(e, cloud, table)
        if not support or support['fraction'] < .70:
            return False
    # The published frame is the final vertical shot. Its pixel annotations
    # must describe the visible patch there, never the 480 mm bounding box.
    view = samples[-1].view
    visible = _top(e, pts[ids == 0], table)
    uv = project(visible/1000+[0., 0., table], view.intrinsics, view.rotation, view.translation)
    visible = visible[((uv >= 2) & (uv < np.array(view.depth.shape[::-1])-2)).all(axis=1)]
    return len(visible) >= 75 and cad._project(e, visible, view, table)


def _resolve_h2_yaw(primary, near, samples, pts, ids, clouds, table):
    """Resolve the two overhead poses only when both side walls favor one."""
    view = next(sample.view for sample in samples if sample.stage == NEAR)
    if not _full_view(near, view) or abs(near.height-CATALOG['H2'].height) > HEIGHT_TOLERANCE:
        return None
    poses = primary, near
    # Compare the same wall points against both outlines. The horizontal top
    # can be within the STL tolerance at either yaw and cannot settle the tie.
    bottom = max(o.center[2]-o.height for o in poses)
    top = min(o.center[2] for o in poses)
    z = pts[:, 2]+1000*table
    wall = (z > 1000*bottom+6.) & (z < 1000*top-6.)
    walls = [pts[wall & (ids == j)] for j in (1, 2)]
    if any(len(patch) < 50 or np.ptp(patch[:, 2]) < 3*cad.VOXEL for patch in walls):
        return None
    rim = cad._rim(cad._footprint('H2', '')*1000)
    errors = []
    for pose in poses:
        tree = cKDTree(rim @ cad.rotation(pose.yaw).T + 1000*pose.center[:2])
        errors.append([np.median(tree.query(patch[:, :2])[0]) for patch in walls])
    errors = np.array(errors)
    winner = int(np.argmin(errors.sum(axis=1)))
    if (np.any(errors[winner] > H2_WALL_ERROR_MM)
            or np.any(errors[1-winner]-errors[winner] < H2_WALL_LEAD_MM)):
        return None
    result = copy(poses[winner])
    supplement.verify(result, clouds, table)
    if result.ok and _corroborated(result, samples, pts, ids, clouds, table):
        return result, winner == 1
    return None


def decide(e, samples, pts, ids, clouds, table, *, anchor=425):
    """Only a unique, corroborated upright part can enter the grasp pipeline."""
    if not getattr(e, 'cad', None) or not e.code:
        return e
    info = e.consensus = dict(anchor=anchor, votes=[], note='')
    if e.shape != CATALOG[e.code].shape or e.reason == side_box.AMBIGUOUS:
        info['note'] = '누움 또는 자세 불명 · 파지 보류'
        return e
    matches, partial = {}, {}
    for sample in samples[3:-1]:
        near = _nearby(e, sample)
        if len(near) > 1:
            info['note'] = '같은 위치에 후보 여러 개'
            break
        if not near:
            continue
        other = near[0]
        if (other.reason in (side_box.CONFIRMED, side_hex.CONFIRMED, side_box.AMBIGUOUS)
                or (not e.ok and other.reason in (side_box.UNCERTAIN, side_hex.UNCERTAIN))
                or (other.ok and (other.code != e.code or other.shape != e.shape))):
            info['note'] = '시점 간 형상 불일치'
            break
        if other.ok:
            matches[sample.stage] = other
        elif (e.reason in supplement.CROPPED and sample.stage in ('tilt30', 'tilt45')
              and other.code == e.code and other.shape == e.shape
              and other.reason == 'measured dimensions outside catalog tolerance'
              and getattr(other, 'cad', None) and not cad._ambiguous_pose(other.cad)
              and (len(other.cad) == 1 or other.cad[1].score-other.cad[0].score >= cad.MIN_FIT_GAP)):
            # A foreshortened oblique rim can corroborate position and surface.
            # It may never supply dimensions, yaw or a grasp centre.
            partial[sample.stage] = other
    if matches and not info['note']:
        errors = [_errors(a, b) for a, b in combinations([e, *matches.values()], 2)]
        xy, z, yaw = map(max, zip(*errors))
        if e.code in side_box.ANY_FACE:
            # Check each view against the actual grasp axes. Obliques on
            # opposite sides of those axes can differ by twice their error.
            reference = matches[NEAR] if not e.ok and NEAR in matches else e
            yaw = max(_errors(reference, o)[2] for o in (e, *matches.values()))
        info.update(xy_mm=xy, z_mm=z, yaw_deg=yaw)
        # The primary hex yaw comes from the vertical rim and both walls.
        # An oblique estimate may confirm its identity without supplying yaw.
        check_all = not e.ok or e.shape == 'box'
        if check_all or NEAR in matches:
            checked = yaw if check_all else _errors(e, matches[NEAR])[2]
            info.update(checked_yaw_deg=checked, yaw_limit_deg=cad.VIEW_YAW_TOLERANCE_DEG)
        if not (_within_view_limit(xy) and _within_view_limit(z)):
            info['note'] = '시점 간 중심 또는 높이 불일치'
        elif 'checked_yaw_deg' in info and not info['checked_yaw_deg'] <= cad.VIEW_YAW_TOLERANCE_DEG + 1e-9:
            if e.ok and e.code == 'H2' and NEAR in matches and NEAR in clouds:
                recovery = _resolve_h2_yaw(e, matches[NEAR], samples, pts, ids, clouds, table)
                if recovery is not None:
                    resolved, use_near = recovery
                    if use_near:
                        info['anchor'] = 480
                    info.update(votes=list(matches), note='좌·우 측면으로 H2 회전 재확인')
                    resolved.consensus = info
                    return resolved
            info['note'] = '시점 간 회전 불일치' if check_all else '두 수직 시점 회전 불일치'
    if info['note']:
        if e.ok:
            e.ok, e.reason = False, CONFLICT
        return e
    info['votes'] = list(matches)
    if e.ok or e.reason not in RETRY or NEAR not in clouds:
        return e
    if (cad._ambiguous_pose(e.cad) or
            (len(e.cad) > 1 and e.cad[1].score-e.cad[0].score < cad.MIN_FIT_GAP)):
        info['note'] = '기준 형상 또는 자세 불명'
        return e
    if NEAR not in matches:
        info['note'] = '480 mm와 정면의 독립 판정 부족'
        return e
    # A full vertical view supplies yaw and the unmodified world top centre.
    alt = copy(matches[NEAR])
    view = next(sample.view for sample in samples if sample.stage == NEAR)
    if (not _full_view(alt, view)
            or not abs(alt.height-cad._nominal_height(alt.code, side_box.fitted_pose(alt))) <= HEIGHT_TOLERANCE):
        info['note'] = '480 mm 외곽 또는 높이 불일치'
        return e
    supplement.verify(alt, clouds, table)
    if not {'tilt30', 'tilt45'}.intersection(matches):
        # Recover a cropped view only with a full 480 mm fit and direct
        # support from an independent view of this very part.
        evidence = [name for name, other in partial.items()
                    if all(_within_view_limit(v) for ref in (e, alt) for v in _errors(other, ref)[:2])
                    and alt.extra.get(name) and alt.extra[name]['fraction'] >= .70
                    and alt.extra[name]['delta_mm'] is not None]
        if not evidence:
            info['note'] = '480 mm와 정면의 독립 판정 부족'
            return e
        info['surface_views'] = evidence
    if (not alt.ok or any(not check or check['delta_mm'] is None for check in alt.extra.values())
            or not _corroborated(alt, samples, pts, ids, clouds, table)):
        info['note'] = '480 mm 기준 표면 또는 윗면 지지 부족'
        return e
    info.update(anchor=480, original=e.reason)
    alt.consensus = info
    return alt


def check_unique(estimates):
    """One independent detection must not validate two split clusters."""
    for a, b in combinations([e for e in estimates if e.code], 2):
        if (any(getattr(o, 'consensus', {}).get('anchor') == 480 for o in (a, b))
                and _within_view_limit(np.linalg.norm(a.center[:2]-b.center[:2])*1000)):
            for o in (a, b):
                if o.ok:
                    o.ok, o.reason = False, CONFLICT
                    o.consensus['note'] = '480 mm 후보 중복'
