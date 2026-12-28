"""Short-lived, ordered wrist captures in world coordinates. Geometry in mm.

The final overhead view fixes the frame. Oblique clouds may undergo a
bounded rigid correction for calibration residuals. Never align individual objects,
rotate the table, infer an unseen surface, or write a transform back to TF.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import cad, consensus, grasp_obstacles, lower_preview, side_box, side_hex, supplement
from .silhouette import outline, project
from .wrist_views import (CAPTURE_POSITIONS, DETAIL, DETAIL_MAX, DETAIL_MIN, EXTRA,
                          FOLLOWUPS, POSITION_TOLERANCE, WIDE, WIDE_CAPTURES, aligned)

STAGES = ('start', 'left', 'right', 'finish')
ROUTES = (STAGES, *(('start', 'left', 'right', 'tilt30', *steps, 'finish') for steps in FOLLOWUPS))
MAX_SECONDS = 90.
MIN_SIDE_Z = .016
MIN_VERTICAL_MM = 28.
# Height cutoff (m above the supply plane) of the straight-down wrist views
# only: 585 mm start, finish and single scans, and 480 mm. 0 keeps every
# point above the plane. The fitted floor plane (cad.FLOOR_CLEARANCE) and
# the green mask still apply. MIN_VERTICAL_MM keeps its other roles.
VERTICAL_VIEW_MIN_Z = 0.
FINE_MM = 5.  # Fine alignment diagnostics, scene stability and obstacle evidence.
MIN_VERTICAL_AGREEMENT = .75  # Start vs finish, checked separately in both directions.
MATCH_MM = cad.VIEW_TOLERANCE_MM
MIN_OVERLAP = cad.MIN_VIEW_OVERLAP
MAX_SHIFT = cad.VIEW_TOLERANCE_MM
SIDE_SUPPORT_MM = 2*cad.VOXEL  # Local connectivity after registration, not a camera offset.
MAX_ROTATION_DEG = .75
FRAGMENT_MARGIN = 20.  # mm in XY, also exclude adjacent surfaces from grasping
UNSTABLE = 'unstable vertical fragment'


class RegistrationError(ValueError):
    """All exposures arrived, but they must not be used for grasping."""


@dataclass
class Sample:
    view: cad.View
    points: np.ndarray
    stamps: tuple
    stamp_ns: int
    excluded: list = field(default_factory=list)
    cloth_pixels: int = 0
    floor_points: np.ndarray = None
    stage: str = ''
    estimates: list = field(default_factory=list)
    # Raw table-relative mm -> aligned mm, for projecting residuals back into depth.
    alignment: tuple = None
    floor_plane: np.ndarray = None  # Accepted plane in raw world metres, for display only.

    def scene(self):
        # Colour filtering must not hide a change between the two vertical views.
        return np.vstack([self.points, *self.excluded]) if self.excluded else self.points


def _detail(view):
    return abs(view.translation[2] - DETAIL[2]) <= POSITION_TOLERANCE


def _wide(view):
    return np.linalg.norm(view.translation-WIDE) <= POSITION_TOLERANCE


def validate(stage, sample, history):
    path = tuple(s.stage or STAGES[i] for i, s in enumerate(history)) + (stage,)
    if not any(path == route[:len(path)] for route in ROUTES):
        raise ValueError('다각도 촬영 순서가 바뀌었습니다. 처음부터 다시 촬영하세요.')
    v = sample.view
    # The first exposure selects a complete pose set, including on NPZ replay.
    initial_view = history[0].view if history else v
    if stage in EXTRA:
        preset = EXTRA[stage]
        if (not (_detail(initial_view) or _wide(initial_view))
                or not np.linalg.norm(v.translation-preset.xyz) <= POSITION_TOLERANCE
                or not aligned(preset, v.rotation)):
            raise ValueError(f'{preset.label} · 추가 촬영 광학 중심과 방향을 확인하세요.')
    elif _wide(initial_view):
        if not np.linalg.norm(v.translation-WIDE_CAPTURES[stage]) <= POSITION_TOLERANCE:
            raise ValueError(f'{stage} · 585 mm 다각도 카메라 위치와 TF를 확인하세요.')
    elif _detail(v) or (history and _detail(history[0].view)):
        if ((history and not _detail(history[0].view)) or
                not np.linalg.norm(v.translation - CAPTURE_POSITIONS[stage]) <= POSITION_TOLERANCE):
            raise ValueError(f'{stage} · 425 mm 다각도 카메라 위치와 TF를 확인하세요.')
    # Check the actual optical pose, including which side of the table it is on.
    tilt = np.degrees(np.arccos(np.clip(-v.rotation[2, 2], -1., 1.)))
    sign = {'left': 1., 'right': -1.}.get(stage, 0.)
    if sign:
        if (not abs(tilt-35.) <= 3. or not sign*v.translation[1] > .25
                or not sign*v.rotation[1, 2] < -.40):
            raise ValueError('다각도 측면 카메라 위치와 TF를 확인하세요.')
    elif stage not in EXTRA and not tilt <= 4.:
        raise ValueError('수직 기준 자세가 필요합니다.')
    if (not np.isfinite(sample.stamps).all() or len(set(sample.stamps)) < 3
            or abs(max(sample.stamps)*1e9 - sample.stamp_ns) > 1000):
        raise ValueError('다각도 촬영 시각 오류')
    if not history:
        return
    initial = history[0]
    if (bool(v.cloth.size) != bool(initial.view.cloth.size)
            or v.scan_floor != initial.view.scan_floor):
        raise ValueError('다각도 촬영 중 RGB 또는 높이 보정 설정이 변경됐습니다.')
    if (min(sample.stamps) <= max(history[-1].stamps)
            or sample.stamp_ns-initial.stamp_ns > MAX_SECONDS*1e9):
        raise ValueError('다각도 촬영이 만료되었거나 이전 프레임이 섞였습니다.')
    if (v.depth.shape != initial.view.depth.shape or
            not np.allclose(v.intrinsics, initial.view.intrinsics, rtol=0., atol=.01)):
        raise ValueError('촬영 중 카메라 보정값 또는 해상도가 바뀌었습니다.')
    if stage == 'finish' and (np.linalg.norm(v.translation-initial.view.translation) > MAX_SHIFT/1000 or
                              np.linalg.norm(v.rotation-initial.view.rotation) > .01):
        raise ValueError('처음과 마지막 수직 촬영 위치가 일치하지 않습니다.')


def _in_detail(xy):
    return ((xy >= DETAIL_MIN) & (xy <= DETAIL_MAX)).all(axis=1)


def _core(points, workspace, detail=False):
    # Ignore the context band around the supply for registration only.
    if detail:
        points = points[_in_detail(points[:, :2]/1000)]
    x, y, z = points.T
    return points[(x >= workspace.x_min*1000+20) & (x <= workspace.x_max*1000-20)
                  & (y >= workspace.y_min*1000+20) & (y <= workspace.y_max*1000-20) & (z > MIN_VERTICAL_MM)]


def _cutoff_support(points, view, table_z):
    """A depth crossing the foreground cutoff can still be within 5 mm of the other exposure.

    Sample its actual pixel, without interpolation or hole filling. These
    measurements must never enter the ICP, CAD fitting or control geometry.
    """
    valid = np.zeros(len(points), dtype=bool)
    ids = np.flatnonzero(points[:, 2] <= MIN_VERTICAL_MM + FINE_MM)
    if not len(ids):
        return valid
    xyz = points[ids]/1000 + [0., 0., table_z]
    uv = project(xyz, view.intrinsics, view.rotation, view.translation)
    cols, rows = np.rint(uv).astype(int).T
    h, w = view.depth.shape
    inside = (cols >= 0) & (rows >= 0) & (cols < w) & (rows < h)
    u, v = cols[inside], rows[inside]
    depth = view.depth[v, u]
    fx, fy, cx, cy = view.intrinsics
    rays = np.c_[(u-cx)/fx, (v-cy)/fy, np.ones(len(u))]
    actual = (rays*depth[:, None]) @ view.rotation.T + view.translation
    valid[ids[inside]] = ((depth > 0) & np.isfinite(depth)
                          & (actual[:, 2] <= table_z+MIN_VERTICAL_MM/1000)
                          & (np.linalg.norm(actual-xyz[inside], axis=1) <= FINE_MM/1000))
    return valid


def _unchanged(first, last, params, first_view, last_view):
    """Check both directions. Isolate narrow depth slivers, never count them as support."""
    if min(len(first), len(last)) < 100:
        raise RegistrationError('수직 기준 점이 부족합니다.')
    fragments = []
    overall = local = 1.
    restored = 0
    for source, target, view in ((first, last, last_view), (last, first, first_view)):
        near = cKDTree(target).query(source)[0] <= FINE_MM
        overall = min(overall, near.mean())
        if overall < MIN_VERTICAL_AGREEMENT:
            raise RegistrationError(f'공급 영역 변화 · 수직 전체 일치율 {overall:.1%} < {MIN_VERTICAL_AGREEMENT:.0%}')
        for group in cad._clusters(source):
            ratio = near[group].mean()
            if ratio < .72:
                extra = _cutoff_support(source[group & ~near], view, params.table_z).sum()
                restored += extra
                ratio += extra/group.sum()
            local = min(local, ratio)
            if ratio >= .72:
                continue
            part = source[group]
            # A thin broken wall has far less projected area than even a
            # partial top. Never exempt a broad, sparse or part-sized change.
            span = np.ptp(part[:, :2], axis=0)
            if span.min() > 10. or span.max() > 40. or span.prod() > params.min_top_area*1e6/2:
                x, y = np.median(part[:, :2], axis=0)
                raise RegistrationError(f'공급 영역 변화 · X{x:.0f} Y{y:.0f} mm 부근 '
                                        f'수직 일치율 {ratio:.1%} < 72%')
            fragments.append(part)
    return fragments, (f'수직 일치율 전체 {overall:.1%} (기준 {MIN_VERTICAL_AGREEMENT:.0%}) · 국소 최저 {local:.1%} '
                       f'· 경계 재확인 {restored}점 · 분리한 조각 {len(fragments)}개')


def _near_fragment(points, fragment, margin=FRAGMENT_MARGIN):
    lo, hi = fragment[:, :2].min(axis=0), fragment[:, :2].max(axis=0)
    return ((points[:, :2] >= lo-margin) & (points[:, :2] <= hi+margin)).all(axis=1)


def _register(reference, side, *, max_shift=MAX_SHIFT, stats=None):
    """Trimmed translation-only ICP using overlapping surfaces, anchored to TF."""
    if min(len(reference), len(side)) < 100:
        raise RegistrationError('시점 간 공통 측정점 부족')
    tree = cKDTree(reference)
    shift = np.zeros(3)
    for iteration in range(8):
        current = side + shift
        # Keep the normal 6 mm trimming window on overlapping surfaces.
        distances, ids = tree.query(current, distance_upper_bound=np.nextafter(6., np.inf), workers=4)
        keep = distances <= 6.
        # A distant cloud may have no initial correspondences.
        # Bootstrap once, then require the same fine fit and overlap as usual.
        if iteration == 0 and max_shift > 6. and keep.sum() < max(75, .15*len(side)):
            distances, ids = tree.query(current, distance_upper_bound=np.nextafter(max_shift, np.inf),
                                        workers=4)
            keep = distances <= max_shift
        if keep.sum() < max(75, .15*len(side)):
            raise RegistrationError('시점 간 공통 표면 부족 · 카메라 TF를 확인하세요.')
        residual = reference[ids[keep]] - current[keep]
        step = np.median(residual, axis=0)
        shift += step
        magnitude = np.linalg.norm(shift)
        if magnitude > max_shift:
            raise RegistrationError(f'ICP 보정량 {max_shift:g} mm 초과 (시도 {magnitude:.3f} mm) · '
                                    '카메라 TF를 확인하세요.')
        if np.linalg.norm(step) < .04:
            break
    distance = cKDTree(side+shift).query(
        reference, distance_upper_bound=np.nextafter(MATCH_MM, np.inf), workers=4)[0]
    overlap = np.mean(distance <= MATCH_MM)
    if stats is not None:
        stats.append((float(overlap), float(np.mean(distance <= FINE_MM))))
    if overlap < MIN_OVERLAP:
        raise RegistrationError(f'수직 기준 {MATCH_MM:g} mm 이내 공통 표면 '
                                f'{overlap:.1%} < {MIN_OVERLAP:.0%}')
    return shift


def refine_rotation(reference, source, full, shift, vertical=None, *, max_shift=MAX_SHIFT, sample=None):
    """Refine a whole view about its centroid. Reserve every third point for validation."""
    original = full + shift
    if sample is not None:
        sample.alignment = (np.eye(3), shift)
    pivot = source.mean(axis=0)
    train = np.arange(len(source)) % 3 != 0
    a = source[train][::2] - pivot
    if len(a) < 100 or np.linalg.eigvalsh(np.cov(a.T))[1] < 25**2:
        return original, 0.
    tree = cKDTree(reference)
    rot = np.eye(3)
    for _ in range(5):
        d, idx = tree.query(a @ rot.T + pivot + shift, distance_upper_bound=FINE_MM)
        ok = d < FINE_MM
        if ok.sum() < 75:
            return original, 0.
        b = reference[idx[ok]] - pivot - shift
        u, _, vt = np.linalg.svd((b / (1.+(d[ok, None]/3.)**2)).T @ a[ok])
        if np.linalg.det(u @ vt) < 0:
            return original, 0.
        rot = u @ vt
    angle = np.degrees(Rotation.from_matrix(rot).magnitude())
    aligned = (full-pivot) @ rot.T + pivot + shift
    if angle > MAX_ROTATION_DEG or np.max(np.linalg.norm(aligned-full, axis=1)) > max_shift:
        return original, 0.
    test = source[~train]
    before, after = [tree.query(p, distance_upper_bound=6.)[0].clip(max=6.)
                     for p in (test+shift, (test-pivot) @ rot.T + pivot+shift)]
    if after.mean() + .01 >= before.mean() or (after <= FINE_MM).sum() < (before <= FINE_MM).sum():
        return original, 0.
    bound = max(6., np.nextafter(MATCH_MM, np.inf))
    old, new = [cKDTree(p).query(reference, distance_upper_bound=bound, workers=4)[0]
                for p in (source+shift, (source-pivot) @ rot.T+pivot+shift)]
    if (np.mean(new <= MATCH_MM) < max(MIN_OVERLAP, np.mean(old <= MATCH_MM))
            or np.median(new) > np.median(old)):
        return original, 0.
    if vertical is not None:
        old, new = [cKDTree(p).query(vertical, distance_upper_bound=6., workers=4)[0]
                    for p in (original, aligned)]
        if np.median(new) >= np.median(old) or (new <= FINE_MM).sum() < (old <= FINE_MM).sum():
            return original, 0.
    if sample is not None:
        sample.alignment = (rot, pivot + shift - rot @ pivot)
    return aligned, angle


def supported_clouds(vertical, left, right, debug):
    """Suppress oblique depth tails without translating individual objects.

    A side point needs an overhead surface
    at or above its XY, or a common surface seen by BOTH oblique views. The
    second case preserves rims which the vertical depth image missed.
    """
    sides = (left, right)
    trees = [cKDTree(side) for side in sides]
    shared = [side[(side[:, 2] >= MIN_VERTICAL_MM) &
                   (tree.query(side, distance_upper_bound=SIDE_SUPPORT_MM)[0] <= SIDE_SUPPORT_MM)]
              for side, tree in zip(sides, reversed(trees))]
    support = np.vstack([vertical, *shared])
    xy = cKDTree(support[:, :2])
    heights = np.r_[support[:, 2], -np.inf]
    kept, removed = [vertical], []
    stats = []
    for side, tree in zip(sides, trees):
        _, idx = xy.query(side[:, :2], k=12, distance_upper_bound=SIDE_SUPPORT_MM, workers=4)
        valid = heights[idx].max(axis=1) + SIDE_SUPPORT_MM >= side[:, 2]
        kept.append(side[valid])
        removed.append(side[~valid])
        # Report distances after registration independently of the ICP shift.
        residual = tree.query(vertical, workers=4)[0]
        stats.append((np.median(residual), np.mean(residual <= FINE_MM), (~valid).sum()))
    debug['side_stats'] = np.array(stats)
    return kept, np.vstack(removed)


def reconstruct(samples, params, workspace, debug, *, diagnostic=False, floor=None, preliminary=False):
    """Keep the three primary views separate from independent supplemental evidence."""
    if len(samples) < 4 or (*STAGES[:3], *(s.stage for s in samples[3:-1]), 'finish') not in ROUTES:
        raise ValueError('다각도 촬영 미완료')
    for key in ('registration_error', 'quality', 'shifts', 'side_stats', 'extra_stats',
                'overlap_stats', 'wrist_support_size'):
        debug.pop(key, None)
    start, left, right, *extra, final = samples
    detail = _detail(final.view)
    debug['wide_primary'] = bool(_wide(final.view))
    supplements = {}
    try:
        fragments = []
        if not preliminary:
            fragments, debug['quality'] = _unchanged(
                _core(start.scene(), workspace), _core(final.scene(), workspace), params, start.view, final.view)

        def stable(points):
            for fragment in fragments:
                points = points[~_near_fragment(points, fragment, FRAGMENT_MARGIN+MAX_SHIFT)]
            return points

        # Check scene changes across the whole vertical view above, but only
        # align surfaces inside the field shared by all three cameras.
        reference = stable(_core(final.points, workspace, detail))
        shifts, angles, aligned = [], [], []
        debug['overlap_stats'] = []
        for name, side in (('왼쪽', left), ('오른쪽', right)):
            try:
                src = stable(_core(side.points, workspace, detail))
                shifts.append(_register(reference, src, stats=debug['overlap_stats']))
                cloud, angle = refine_rotation(reference, src, side.points, shifts[-1], final.points,
                                               sample=side)
                aligned.append(cloud)
                angles.append(angle)
            except RegistrationError as exc:
                raise RegistrationError(f'{name} · {exc}') from exc
        debug['shifts'] = np.array(shifts)
        debug['angles'] = np.array(angles)
        for sample in extra:
            name = sample.stage
            try:
                src = stable(_core(sample.points, workspace, detail))
                shift = _register(reference, src, stats=debug['overlap_stats'])
                cloud, angle = refine_rotation(reference, src, sample.points, shift, final.points,
                                               sample=sample)
            except RegistrationError as exc:
                raise RegistrationError(f'{EXTRA[name].label} · {exc}') from exc
            supplements[name] = cloud
            debug.setdefault('extra_stats', []).append(
                f'{EXTRA[name].label} · ICP {np.linalg.norm(shift):.2f} mm · {angle:.2f}°')
    except RegistrationError as exc:
        if not diagnostic:
            raise
        # No partial ICP result, CAD fit or usable detection on a failed check.
        # Display only the original TF coordinates for the operator to inspect.
        debug['registration_error'] = str(exc)
        aligned = [left.points, right.points]
    clouds = (final.points, *aligned)
    if 'registration_error' not in debug:
        clouds, unsupported = supported_clouds(*clouds, debug)
    points = np.vstack(clouds)
    ids = np.repeat(np.arange(3), [len(c) for c in clouds])
    debug.update(cloud=points/1000+[0., 0., params.table_z], view_ids=ids)
    if 'registration_error' in debug:
        for sample in extra:
            _append_cloud(debug, sample.points, EXTRA[sample.stage].cloud_id, params.table_z)
        return []
    estimates = []
    covered = set()
    checks = ()
    if floor is not None and final.view.cloth.size and all(s.floor_points is not None for s in samples[:3]):
        checks = tuple(s.floor_points for s in samples[:3])
    for mask in cad._clusters(points):
        pts, views = points[mask], ids[mask]
        nearby = [i for i, f in enumerate(fragments) if _near_fragment(pts, f).any()]
        if nearby:
            covered.update(nearby)
            envelope = np.vstack([pts, *(fragments[i] for i in nearby)])
            estimates.append(cad.obstacle(envelope, params, UNSTABLE))
            continue
        e = cad._estimate(pts, views, final.view, params, False, floor, floor_checks=checks)
        if supplements and getattr(e, 'cad', None):
            # Retry a stretched rim without the oblique contours. Require the
            # same upright model, a stable centre and all original STL gates.
            if (e.reason in ('poor 3D surface agreement', 'measured dimensions outside catalog tolerance')
                    and not cad._ambiguous_pose(e.cad)):
                top_fit = cad._estimate(pts, views, final.view, params, False, floor,
                                        floor_checks=checks, vertical_rim=True)
                if (top_fit.ok and top_fit.code == e.code and top_fit.shape == e.shape
                        and np.linalg.norm(top_fit.center-e.center) <= cad.VIEW_TOLERANCE_MM/1000):
                    top_fit.vertical_rim = True
                    e = top_fit
            supplement.verify(e, supplements, params.table_z)
        if not (workspace.x_min <= e.center[0] <= workspace.x_max and
                workspace.y_min <= e.center[1] <= workspace.y_max):
            continue
        if e.ok and detail:
            footprint = outline(e.code) @ cad.rotation(e.yaw).T + e.center[:2]
            if not _in_detail(footprint).all():
                e.ok, e.reason = False, 'outside 425 mm scan region'
        if e.ok:
            # Require corroboration at this object, not only elsewhere on the table.
            # Never accept a part seen only before the return to vertical.
            top = np.abs(pts[:, 2] - 1000*(e.center[2]-params.table_z)) < 6.
            overhead = pts[top & (views == 0)]
            if any(not consensus.top_overlaps(overhead, pts[top & (views == j)], 50)
                   for j in (1, 2)):
                e.ok, e.reason = False, 'inconsistent multi-view top'
        if supplements and not preliminary:
            e = consensus.decide(e, samples, pts, views, supplements, params.table_z,
                                 anchor=585 if debug['wide_primary'] else 425)
            supplement.upper_agreement(e, pts, views, params.table_z)
        estimates.append(e)
    if supplements and not preliminary:
        consensus.check_unique(estimates)
    # A fragment may have vanished completely on the return to vertical.
    estimates.extend(cad.obstacle(f, params, UNSTABLE)
                     for i, f in enumerate(fragments) if i not in covered)
    # Preserve which wrist view supplied a disconnected side patch. Only
    # single-view patches can be traced back to the same measured wall.
    split = len(aligned[0])-len(clouds[1])
    for group in cad._clusters(unsupported):
        fragment = cad.obstacle(unsupported[group], params, 'unconfirmed side surface')
        if not group[:split].any():
            fragment.side_view = 2
        elif not group[split:].any():
            fragment.side_view = 1
        estimates.append(fragment)
    estimates.extend(cad.cloth_obstacles([pts for s in samples for pts in s.excluded], params))
    if supplements and not preliminary:
        # Do not let supplemental views bridge adjacent objects. Use the fine
        # correspondence band for obstacle checks even inside the display band.
        tree = cKDTree(points)
        xy = cKDTree(points[:, :2])
        display_only = []
        for i, (name, cloud) in enumerate(supplements.items()):
            dist = tree.query(cloud, distance_upper_bound=np.nextafter(MATCH_MM, np.inf), workers=4)[0]
            shared = dist <= MATCH_MM
            fine = dist < FINE_MM
            _append_cloud(debug, cloud[fine], EXTRA[name].cloud_id, params.table_z)
            display_only.append((cloud[shared & ~fine], EXTRA[name].cloud_id))
            debug['extra_stats'][i] += f' · 공통 {MATCH_MM:g} mm 이내 {shared.sum()}/{len(cloud)}점'
            unknown = cloud[~fine]
            unknown = unknown[xy.query(unknown[:, :2], workers=4)[0] > FINE_MM]
            for group in cad._clusters(unknown):
                estimates.append(cad.obstacle(unknown[group], params, 'unconfirmed side surface'))
        # Wider display matches cannot justify removing obstacles from a grasp path.
        debug['wrist_support_size'] = len(debug['cloud'])
        for patch, view_id in display_only:
            _append_cloud(debug, patch, view_id, params.table_z)
    return estimates


def _append_cloud(debug, points, view_id, table_z):
    debug['cloud'] = np.vstack((debug['cloud'], points/1000+[0., 0., table_z]))
    debug['view_ids'] = np.r_[debug['view_ids'], np.full(len(points), view_id, dtype=int)]


def _front_region(raw, detail):
    region = raw[:, 2] > MIN_VERTICAL_MM
    if detail:
        region &= _in_detail(raw[:, :2]/1000)
    return region


def _front_alignment(reference, raw, aligned, shift, angle, *, calibrated, detail=True):
    """Compare rigid poses on the same samples, before filtering shared points."""
    region = _front_region(raw, detail)
    original = cKDTree(raw[region])
    before = original.query(reference, workers=4)[0]
    after = cKDTree(aligned[region]).query(reference, workers=4)[0]

    # A wider fusion band must not reward a transform that loses close matches.
    def retains_coverage(distances):
        return all((distances <= limit).sum() >= (before <= limit).sum()
                   for limit in (FINE_MM, MATCH_MM))

    if np.median(after) <= np.median(before) and retains_coverage(after):
        return aligned, shift, angle, before, after, 'ICP'

    # Only the display preview may backtrack along the bounded ICP translation.
    best = before
    step = 0.
    if not calibrated and np.mean(before <= MATCH_MM) >= MIN_OVERLAP:
        for fraction in ((1., .75, .5, .25) if angle else (.75, .5, .25)):
            # Translating the query avoids rebuilding the tree for each step.
            trial = original.query(reference - fraction*shift, workers=4)[0]
            if (np.median(trial) < np.median(best)
                    and retains_coverage(trial)
                    and np.minimum(trial, 6.).mean() <= np.minimum(before, 6.).mean()):
                best, step = trial, fraction
    if step:
        delta = step*shift
        return raw+delta, delta, 0., before, best, f'평행이동 {step:.0%}'
    return raw, np.zeros(3), 0., before, before, '초기 위치 유지'


def _refine_front(reference, wrist, raw, aligned, shift, distances, detail):
    """Refine a single translation using both overhead and wrist-supported side surfaces."""
    # The fixed camera sees walls missing in the overhead view. Match these
    # against the registered wrists, keeping the reverse match anchored overhead.
    front = cKDTree(aligned[_front_region(raw, detail)])
    overhead, fixed = reference[::3], front.data[::3]
    delta = np.zeros(3)
    trim = 6.
    for _ in range(8):
        r, j = front.query(overhead - delta, distance_upper_bound=trim)
        f, k = wrist.query(fixed + delta, distance_upper_bound=trim)
        a, b = r < trim, f < trim
        if a.sum() < max(75, .15*len(a)) or b.sum() < max(75, .15*len(b)):
            return None
        # Give the two directions equal weight despite different point densities.
        reverse = overhead[a] - front.data[j[a]] - delta
        forward = wrist.data[k[b]] - fixed[b] - delta
        step = (reverse.mean(axis=0) + forward.mean(axis=0)) / 2
        delta += step
        if np.linalg.norm(step) < .04:
            break
    if np.linalg.norm(delta) < .04:
        return None

    # Score the full, unchanged point sets before any overlap filtering.
    # Clipping avoids pulling the fit towards the wrist or unseen back walls.
    def wall_error(offset):
        d = wrist.query(front.data + offset, distance_upper_bound=np.nextafter(MATCH_MM, np.inf),
                        workers=4)[0]
        return np.minimum(d, trim).mean(), (d <= MATCH_MM).sum()

    baseline, support = wall_error(0.)
    if support < 100:
        return None
    for fraction in (1., .5, .25):
        offset = fraction * delta
        if (np.linalg.norm(offset) > trim or np.linalg.norm(shift + offset) > MAX_SHIFT
                or np.max(np.linalg.norm(aligned - raw + offset, axis=1)) > MAX_SHIFT):
            continue
        trial = front.query(reference - offset, workers=4)[0]
        if (np.median(trial) < np.median(distances)
                and all((trial <= limit).sum() >= (distances <= limit).sum() for limit in (FINE_MM, MATCH_MM))
                and np.minimum(trial, trim).mean() <= np.minimum(distances, trim).mean()):
            error, support = wall_error(offset)
            if error <= baseline and support >= 100:
                return offset, trial
    return None


def fuse_front(front, params, workspace, debug, estimates, *, calibrated=False, raw=None, floor_plane=None):
    """Add a fourth view without moving the wrist anchor or promoting rejected candidates."""
    if 'registration_error' in debug:
        debug['front_status'] = '고정 촬영 완료 · 손목 정합 보류로 고정 정합 생략'
        return
    origin = [0., 0., params.table_z]
    points = (debug['cloud']-origin)*1000
    detail = not debug.get('wide_primary', False)
    reference = _core(points[debug['view_ids'] == 0], workspace, detail)
    if raw is None:
        front_debug = {}
        raw = cad._cloud(front, params, workspace, front_debug, min_z=MIN_SIDE_Z)
        floor_plane = front_debug.get('floor_plane')
    sample = Sample(front, raw, (), 0, stage='front', floor_plane=floor_plane)
    # Keep unmatched observations on a separate diagnostic channel. On failure
    # they stay in the input pose, without applying a rejected transform.
    debug['front_unshared'] = raw/1000 + origin
    source = _core(raw, workspace, detail)
    try:
        shift = _register(reference, source)
        aligned, angle = refine_rotation(reference, source, raw, shift, sample=sample)
    except RegistrationError as exc:
        debug['front_status'] = f'고정 제외 · {exc} · 손목 정합 유지'
        return
    aligned, shift, angle, before, after, method = _front_alignment(
        reference, raw, aligned, shift, angle, calibrated=calibrated, detail=detail)
    overlap = np.mean(after <= MATCH_MM)
    if overlap < MIN_OVERLAP:
        debug['front_status'] = (f'고정 제외 · 수직 기준 {MATCH_MM:g} mm 이내 공통 표면 '
                                 f'{overlap:.1%} < {MIN_OVERLAP:.0%} · 손목 정합 유지')
        return
    if not angle:  # Preview may have backed off to a smaller translation or the original TF.
        sample.alignment = (np.eye(3), shift)
    wrist = cKDTree(points[debug['view_ids'] < 3])
    refinement = _refine_front(reference, wrist, raw, aligned, shift, after, detail)
    if refinement is not None:
        offset, after = refinement
        aligned, shift = aligned + offset, shift + offset
        rotation, translation = sample.alignment
        sample.alignment = (rotation, translation + offset)
        overlap = np.mean(after <= MATCH_MM)
        method = '양방향 ICP'
    # A fixed camera can also see the moving wrist. Only fuse surfaces
    # independently supported by the three aligned wrist views.
    near = wrist.query(aligned, distance_upper_bound=np.nextafter(MATCH_MM, np.inf), workers=4)[0]
    shared_mask = near <= MATCH_MM
    shared = aligned[shared_mask]
    if len(shared) < 100:
        debug['front_status'] = '고정 제외 · 공통 표면 부족 · 손목 정합 유지'
        return
    _append_cloud(debug, shared, 3, params.table_z)
    debug['front_unshared'] = aligned[~shared_mask]/1000 + origin
    debug['front_shift'] = shift
    metrics = []
    for number, e in enumerate(estimates, 1):
        if not getattr(e, 'cad', None):
            continue
        result = supplement.surface(e, shared, params.table_z)
        if result is None:
            continue
        fraction = result['fraction']
        code = e.code
        if e.reason == side_box.AMBIGUOUS:
            code += ' 자세 불명'
        elif e.shape in side_box.SHAPES or e.shape == side_hex.SHAPE:
            code += ' 누움' if e.reason in (side_box.CONFIRMED, side_hex.CONFIRMED) else ' 누움 의심'
        metrics.append(f'{number:02d} {code} {fraction:.0%}')
        if calibrated and e.reason == side_hex.CONFIRMED and fraction < .70:
            e.reason = side_hex.UNCERTAIN
        if calibrated and e.reason == side_box.CONFIRMED and fraction < .70:
            e.reason = side_box.UNCERTAIN
        if calibrated and e.ok and fraction < .70:
            e.ok, e.reason = False, 'inconsistent fixed surface'
    mode = '실측 보정' if calibrated else '위치 보정 미리보기 · 파지 판정은 손목 기준'
    debug['front_status'] = (f'고정 융합 {len(shared)}/{len(raw)}점 · {method} · 보정 {np.linalg.norm(shift):.2f} mm '
                             f'{angle:.2f}° (한도 {MAX_SHIFT:g} mm) · 중앙값 {np.median(before):.2f} → {np.median(after):.2f} mm '
                             f'· 수직 기준 {MATCH_MM:g} mm 이내 {np.mean(before <= MATCH_MM):.1%} → '
                             f'{overlap:.1%} (하한 {MIN_OVERLAP:.0%}) '
                             f'· {FINE_MM:g} mm 이내 {np.mean(before <= FINE_MM):.1%} → {np.mean(after <= FINE_MM):.1%} '
                             f'· {mode} · STL {cad.STL_TOLERANCE_MM:g} mm 이내 '
                             + ' / '.join(metrics))
    return sample


class Sequence:
    def __init__(self):
        self.samples = []
        self.pending = ()

    def clear(self):
        self.samples.clear()
        self.pending = ()

    def capture(self, stage, view, stamps, stamp_ns, params, workspace, debug, *,
                diagnostic=False, replay=False):
        if stage == 'start':
            self.clear()
        sample = Sample(view, None, tuple(stamps), stamp_ns, stage=stage)
        try:
            validate(stage, sample, self.samples)
            if self.pending:
                if self.pending[0] != stage:
                    raise ValueError('추가 촬영 순서가 바뀌었습니다. 처음부터 다시 촬영하세요.')
                self.pending = self.pending[1:]
            if stage in EXTRA:
                # Estimate independently in world coordinates while stationary.
                # Keep the lower side wall band only for ICP and verification.
                floor = {} if stage == 'overhead480' and view.scan_floor else None
                raw = cad._foreground(view, params, workspace, debug, floor, excluded=sample.excluded,
                                      min_z=VERTICAL_VIEW_MIN_Z if stage == 'overhead480' else MIN_SIDE_Z)
                sample.floor_plane = debug.get('floor_plane')
                sample.points = cad._voxel(raw)
                parts = sample.points if stage == 'overhead480' else cad._voxel(raw[raw[:, 2] > MIN_VERTICAL_MM])
                for mask in cad._clusters(parts):
                    single = cad._estimate(parts[mask], np.zeros(mask.sum(), dtype=int), view,
                                           params, False, floor['points'] if floor else None)
                    if single.code:
                        sample.estimates.append(single)
                sample.cloth_pixels = debug.get('cloth_pixels', 0)
                self.samples.append(sample)
                if stage == 'tilt30' and not replay:
                    # Preliminary evidence selects viewpoints only. Never publish
                    # it as a detection or use it instead of the final vertical.
                    anchor = self.samples[0]
                    preview = {}
                    objects = reconstruct([*self.samples, anchor], params, workspace, preview,
                                          preliminary=True, diagnostic=True, floor=anchor.floor_points)
                    debug['followups'] = supplement.followups(objects, detail=_detail(anchor.view))
                    self.pending = (*debug['followups'], 'finish')
                debug.update(cloud=sample.points/1000+[0., 0., params.table_z],
                             view_ids=np.full(len(sample.points), EXTRA[stage].cloud_id, dtype=int))
                return [], list(self.samples)
            if stage == 'finish':
                floor = {} if view.scan_floor else None
                sample.points = cad._cloud(view, params, workspace, debug, floor, min_z=VERTICAL_VIEW_MIN_Z,
                                           excluded=sample.excluded)
                sample.cloth_pixels = debug.get('cloth_pixels', 0)
                batch = [*self.samples, sample]
                result = reconstruct(batch, params, workspace, debug, diagnostic=diagnostic,
                                     floor=floor['points'] if floor is not None else None)
                self.clear()
                return result, batch
            floor = {} if view.scan_floor and view.cloth.size else None
            result = cad.detect_cad(view, params, workspace, debug=debug, floor_samples=floor,
                                    min_z=VERTICAL_VIEW_MIN_Z if stage == 'start' else MIN_SIDE_Z)
            sample.floor_plane = debug.get('floor_plane')
            if floor is not None:
                sample.floor_points = floor['points']
            sample.points = (debug['cloud'] - [0., 0., params.table_z])*1000
            sample.excluded = debug['excluded']
            sample.cloth_pixels = debug.get('cloth_pixels', 0)
            # A sparse first view cannot pass _unchanged. Fail before any
            # side motion, even if a background cluster is visible at the edge.
            if stage == 'start' and len(_core(sample.points, workspace, _detail(view))) < 100:
                raise ValueError('수직 기준 점이 부족합니다. 다각도 이동을 시작하지 않습니다.')
            self.samples.append(sample)
            return result, list(self.samples)
        except Exception:
            self.clear()
            raise


def replay_views(data, params, workspace, debug, *, diagnostic=False):
    """Use exactly the recorded views, including legacy four-burst scenes."""
    sequence = Sequence()
    route = tuple(data.get('stages', STAGES))
    if route not in ROUTES or len(route) != len(data['history_ns']):
        raise ValueError('저장된 다각도 촬영 순서 오류')
    for stage, stamp in zip(route, data['history_ns'], strict=True):
        prefix = '' if stage == 'finish' else stage+'_'
        view = cad.View.from_snapshot(data, prefix)
        result, batch = sequence.capture(stage, view, data[prefix+'stamps'], int(stamp),
                                         params, workspace, debug, diagnostic=diagnostic, replay=True)
    fixed = None
    if 'front_depth' in data:
        front = cad.View.from_snapshot(data, 'front_')
        fixed = fuse_front(front, params, workspace, debug, result,
                           calibrated=bool(data.get('front_validated', False)))
    # Compare automatic inspection records with the same obstacle list as the live service.
    separate = grasp_obstacles.separate if 'scan_result' in data else grasp_obstacles.separate_for_replay
    result = separate(result, batch, debug, params.table_z)
    lower_preview.collect(result, batch, fixed, debug, params.table_z, MIN_SIDE_Z)
    return result
