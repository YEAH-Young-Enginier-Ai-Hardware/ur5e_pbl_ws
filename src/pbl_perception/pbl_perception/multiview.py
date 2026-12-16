"""Short-lived, ordered wrist captures in world coordinates. Geometry in mm.

The final overhead view fixes the frame. Oblique clouds may undergo a
bounded rigid correction for calibration residuals. Never align individual objects,
rotate the table, infer an unseen surface, or write a transform back to TF.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import cad
from .silhouette import outline, project
from .wrist_views import CAPTURE_POSITIONS, DETAIL, DETAIL_MAX, DETAIL_MIN, POSITION_TOLERANCE

STAGES = ('start', 'left', 'right', 'finish')
MAX_SECONDS = 90.
MIN_SIDE_Z = .016
MIN_VERTICAL_MM = 28.
MATCH_MM = 5.
MAX_SHIFT = 4.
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


def _detail(view):
    return abs(view.translation[2] - DETAIL[2]) <= POSITION_TOLERANCE


def validate(stage, sample, history):
    i = STAGES.index(stage)
    if len(history) != i:
        raise ValueError('다각도 촬영 순서가 바뀌었습니다. 처음부터 다시 촬영하세요.')
    v = sample.view
    # Legacy wide captures remain replayable. Never mix the two pose sets.
    if _detail(v) or (history and _detail(history[0].view)):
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
    elif not tilt <= 4.:
        raise ValueError('수직 기준 자세가 필요합니다.')
    if (not np.isfinite(sample.stamps).all() or len(set(sample.stamps)) < 3
            or abs(max(sample.stamps)*1e9 - sample.stamp_ns) > 1000):
        raise ValueError('다각도 촬영 시각 오류')
    if not history:
        return
    initial = history[0]
    if (min(sample.stamps) <= max(history[-1].stamps)
            or sample.stamp_ns-initial.stamp_ns > MAX_SECONDS*1e9):
        raise ValueError('다각도 촬영이 만료되었거나 이전 프레임이 섞였습니다.')
    if (v.depth.shape != initial.view.depth.shape or
            not np.allclose(v.intrinsics, initial.view.intrinsics, rtol=0., atol=.01)):
        raise ValueError('촬영 중 카메라 보정값 또는 해상도가 바뀌었습니다.')
    if stage == 'finish' and (np.linalg.norm(v.translation-initial.view.translation) > .004 or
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
    ids = np.flatnonzero(points[:, 2] <= MIN_VERTICAL_MM + MATCH_MM)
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
                          & (np.linalg.norm(actual-xyz[inside], axis=1) <= MATCH_MM/1000))
    return valid


def _unchanged(first, last, params, first_view, last_view):
    """Check both directions. Isolate narrow depth slivers, never count them as support."""
    if min(len(first), len(last)) < 100:
        raise RegistrationError('수직 기준 점이 부족합니다.')
    fragments = []
    overall = local = 1.
    restored = 0
    for source, target, view in ((first, last, last_view), (last, first, first_view)):
        near = cKDTree(target).query(source)[0] <= MATCH_MM
        overall = min(overall, near.mean())
        if overall < .80:
            raise RegistrationError(f'공급 영역 변화 · 수직 전체 일치율 {overall:.1%} < 80%')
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
    return fragments, (f'수직 일치율 전체 {overall:.1%} · 국소 최저 {local:.1%} '
                       f'· 경계 재확인 {restored}점 · 분리한 조각 {len(fragments)}개')


def _near_fragment(points, fragment, margin=FRAGMENT_MARGIN):
    lo, hi = fragment[:, :2].min(axis=0), fragment[:, :2].max(axis=0)
    return ((points[:, :2] >= lo-margin) & (points[:, :2] <= hi+margin)).all(axis=1)


def _register(reference, side):
    """Trimmed translation-only ICP using overlapping surfaces, anchored to TF."""
    if min(len(reference), len(side)) < 100:
        raise RegistrationError('시점 간 공통 측정점 부족')
    tree = cKDTree(reference)
    shift = np.zeros(3)
    for _ in range(8):
        current = side + shift
        # Samples beyond 6 mm are discarded below. Keep the inclusive boundary.
        distances, ids = tree.query(current, distance_upper_bound=np.nextafter(6., np.inf), workers=4)
        keep = distances <= 6.
        if keep.sum() < max(75, .15*len(side)):
            raise RegistrationError('시점 간 공통 표면 부족 · 카메라 TF를 확인하세요.')
        residual = reference[ids[keep]] - current[keep]
        step = np.median(residual, axis=0)
        shift += step
        if np.linalg.norm(shift) > MAX_SHIFT:
            raise RegistrationError('ICP 보정량 4 mm 초과 · 카메라 TF를 확인하세요.')
        if np.linalg.norm(step) < .04:
            break
    distance = cKDTree(side+shift).query(reference, distance_upper_bound=5.01, workers=4)[0]
    if np.mean(distance <= 5.) < .45:
        raise RegistrationError(f'수직·측면 공통 표면 {np.mean(distance <= 5.):.1%} < 45%')
    return shift


def refine_rotation(reference, source, full, shift, vertical=None):
    """Refine a whole view about its centroid. Reserve every third point for validation."""
    original = full + shift
    pivot = source.mean(axis=0)
    train = np.arange(len(source)) % 3 != 0
    a = source[train][::2] - pivot
    if len(a) < 100 or np.linalg.eigvalsh(np.cov(a.T))[1] < 25**2:
        return original, 0.
    tree = cKDTree(reference)
    rot = np.eye(3)
    for _ in range(5):
        d, idx = tree.query(a @ rot.T + pivot + shift, distance_upper_bound=5.)
        ok = d < 5.
        if ok.sum() < 75:
            return original, 0.
        b = reference[idx[ok]] - pivot - shift
        u, _, vt = np.linalg.svd((b / (1.+(d[ok, None]/3.)**2)).T @ a[ok])
        if np.linalg.det(u @ vt) < 0:
            return original, 0.
        rot = u @ vt
    angle = np.degrees(Rotation.from_matrix(rot).magnitude())
    aligned = (full-pivot) @ rot.T + pivot + shift
    if angle > .75 or np.max(np.linalg.norm(aligned-full, axis=1)) > MAX_SHIFT:
        return original, 0.
    test = source[~train]
    before, after = [tree.query(p, distance_upper_bound=6.)[0].clip(max=6.)
                     for p in (test+shift, (test-pivot) @ rot.T + pivot+shift)]
    if after.mean() + .01 >= before.mean() or (after <= 5).sum() < (before <= 5).sum():
        return original, 0.
    old, new = [cKDTree(p).query(reference, distance_upper_bound=6., workers=4)[0]
                for p in (source+shift, (source-pivot) @ rot.T+pivot+shift)]
    if (np.mean(new <= 5.) < max(.45, np.mean(old <= 5.)) or np.median(new) > np.median(old)):
        return original, 0.
    if vertical is not None:
        old, new = [cKDTree(p).query(vertical, distance_upper_bound=6., workers=4)[0]
                    for p in (original, aligned)]
        if np.median(new) >= np.median(old) or (new <= 5.).sum() < (old <= 5.).sum():
            return original, 0.
    return aligned, angle


def supported_clouds(vertical, left, right, debug):
    """Suppress oblique depth tails without translating individual objects.

    Upright parts have vertical walls. A side point needs an overhead surface
    at or above its XY, or a common surface seen by BOTH oblique views. The
    second case preserves rims which the vertical depth image missed.
    """
    sides = (left, right)
    trees = [cKDTree(side) for side in sides]
    shared = [side[(side[:, 2] >= MIN_VERTICAL_MM) &
                   (tree.query(side, distance_upper_bound=MAX_SHIFT)[0] <= MAX_SHIFT)]
              for side, tree in zip(sides, reversed(trees))]
    support = np.vstack([vertical, *shared])
    xy = cKDTree(support[:, :2])
    heights = np.r_[support[:, 2], -np.inf]
    kept, removed = [vertical], []
    stats = []
    for side, tree in zip(sides, trees):
        _, idx = xy.query(side[:, :2], k=12, distance_upper_bound=MAX_SHIFT, workers=4)
        valid = heights[idx].max(axis=1) + MAX_SHIFT >= side[:, 2]
        kept.append(side[valid])
        removed.append(side[~valid])
        # Report distances after registration independently of the ICP shift.
        residual = tree.query(vertical, workers=4)[0]
        stats.append((np.median(residual), np.mean(residual <= MATCH_MM), (~valid).sum()))
    debug['side_stats'] = np.array(stats)
    return kept, np.vstack(removed)


def reconstruct(samples, params, workspace, debug, *, diagnostic=False):
    """Fit all three viewpoints together. The first exposure is a change check."""
    if len(samples) != 4:
        raise ValueError('다각도 촬영 미완료')
    for key in ('registration_error', 'quality', 'shifts', 'side_stats'):
        debug.pop(key, None)
    start, left, right, final = samples
    detail = _detail(final.view)
    anchor = _core(final.points, workspace)
    try:
        fragments, quality = _unchanged(_core(start.points, workspace), anchor, params, start.view, final.view)
        debug['quality'] = quality

        def stable(points):
            for fragment in fragments:
                points = points[~_near_fragment(points, fragment, FRAGMENT_MARGIN+MAX_SHIFT)]
            return points

        # Check scene changes across the whole vertical view above, but only
        # align surfaces inside the field shared by all three cameras.
        reference = stable(_core(final.points, workspace, detail))
        shifts, angles, aligned = [], [], []
        for name, side in (('왼쪽', left), ('오른쪽', right)):
            try:
                src = stable(_core(side.points, workspace, detail))
                shifts.append(_register(reference, src))
                cloud, angle = refine_rotation(reference, src, side.points, shifts[-1], final.points)
                aligned.append(cloud)
                angles.append(angle)
            except RegistrationError as exc:
                raise RegistrationError(f'{name} · {exc}') from exc
        debug['shifts'] = np.array(shifts)
        debug['angles'] = np.array(angles)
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
        return []
    estimates = []
    covered = set()
    for mask in cad._clusters(points):
        pts, views = points[mask], ids[mask]
        nearby = [i for i, f in enumerate(fragments) if _near_fragment(pts, f).any()]
        if nearby:
            covered.update(nearby)
            envelope = np.vstack([pts, *(fragments[i] for i in nearby)])
            estimates.append(cad.obstacle(envelope, params, UNSTABLE))
            continue
        e = cad._estimate(pts, views, final.view, params, False)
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
            top = np.abs(pts[:, 2] - 1000*e.height) < 6.
            overhead = pts[top & (views == 0)]
            if any(np.sum(top & (views == j)) < 50 or
                   np.mean(cKDTree(pts[top & (views == j)]).query(overhead)[0] <= 5.) < .45
                   for j in (1, 2)):
                e.ok, e.reason = False, 'inconsistent multi-view top'
        estimates.append(e)
    # A fragment may have vanished completely on the return to vertical.
    estimates.extend(cad.obstacle(f, params, UNSTABLE)
                     for i, f in enumerate(fragments) if i not in covered)
    # Never promote unsupported measurements to grasp candidates. Keep
    # coherent side-only components as conservative MoveIt obstacles.
    for group in cad._clusters(unsupported):
        estimates.append(cad.obstacle(unsupported[group], params, 'unconfirmed side surface'))
    return estimates


def fuse_front(front, params, workspace, debug, estimates, *, calibrated=False, raw=None):
    """Add a fourth view without moving the wrist anchor or promoting rejected candidates."""
    if 'registration_error' in debug:
        return
    origin = [0., 0., params.table_z]
    points = (debug['cloud']-origin)*1000
    reference = _core(points[debug['view_ids'] == 0], workspace, True)
    if raw is None:
        raw = cad._cloud(front, params, workspace, {}, min_z=MIN_SIDE_Z)
    source = _core(raw, workspace, True)
    try:
        shift = _register(reference, source)
        aligned, angle = refine_rotation(reference, source, raw, shift)
    except RegistrationError as exc:
        debug['front_status'] = f'고정 제외 · {exc} · 손목 3시점 유지'
        return
    # Compare the same vertical samples against the same fixed-camera points.
    # Retain the initial pose if ICP loses coverage or increases median error.
    region = _in_detail(raw[:, :2]/1000) & (raw[:, 2] > MIN_VERTICAL_MM)
    before, after = [cKDTree(x[region]).query(reference, workers=4)[0] for x in (raw, aligned)]
    if np.median(after) > np.median(before) or (after <= MATCH_MM).sum() < (before <= MATCH_MM).sum():
        aligned, angle, shift, after = raw, 0., np.zeros(3), before
    if np.mean(after <= MATCH_MM) < .45:
        debug['front_status'] = '고정 제외 · 공통 영역 일치율 부족 · 손목 3시점 유지'
        return
    # A fixed camera can also see the moving wrist. Only fuse surfaces
    # independently supported by the three aligned wrist views.
    near = cKDTree(points).query(aligned, distance_upper_bound=MATCH_MM, workers=4)[0]
    shared = aligned[np.isfinite(near)]
    if len(shared) < 100:
        debug['front_status'] = '고정 제외 · 공통 표면 부족 · 손목 3시점 유지'
        return
    debug['cloud'] = np.vstack((debug['cloud'], shared/1000+origin))
    debug['view_ids'] = np.r_[debug['view_ids'], np.full(len(shared), 3, dtype=int)]
    debug['front_shift'] = shift
    metrics = []
    for e in estimates:
        if not getattr(e, 'cad', None):
            continue
        local = shared.copy()
        local[:, :2] = (local[:, :2]-1000*e.center[:2]) @ cad.rotation(e.yaw)
        half = np.abs(outline(e.code)).max(axis=0)*1000
        local = local[(np.abs(local[:, :2]) <= half+5.).all(axis=1)]
        if len(local) < 75:
            continue
        dist = cad.model(e.code)[0].compute_distance(local.astype('f'), nthreads=4).numpy()
        fraction = np.mean(dist <= 4.)
        metrics.append(f'{e.code} {fraction:.0%}')
        if calibrated and e.ok and fraction < .70:
            e.ok, e.reason = False, 'inconsistent fixed surface'
    mode = '실측 보정' if calibrated else '위치 보정 미리보기 · 파지 판정은 손목 기준'
    debug['front_status'] = (f'고정 융합 {len(shared)}/{len(raw)}점 · 보정 {np.linalg.norm(shift):.2f} mm '
                             f'{angle:.2f}° · 중앙값 {np.median(before):.2f} → {np.median(after):.2f} mm '
                             f'· 5 mm 이내 {np.mean(after <= MATCH_MM):.1%} · {mode} · STL 4 mm 이내 '
                             + ' / '.join(metrics))


class Sequence:
    def __init__(self):
        self.samples = []

    def clear(self):
        self.samples.clear()

    def capture(self, stage, view, stamps, stamp_ns, params, workspace, debug, *, diagnostic=False):
        if stage == 'start':
            self.clear()
        sample = Sample(view, None, tuple(stamps), stamp_ns)
        try:
            validate(stage, sample, self.samples)
            if stage == 'finish':
                sample.points = cad._cloud(view, params, workspace, debug, min_z=MIN_VERTICAL_MM/1000)
                batch = [*self.samples, sample]
                result = reconstruct(batch, params, workspace, debug, diagnostic=diagnostic)
                self.clear()
                return result, batch
            result = cad.detect_cad(view, params, workspace, debug=debug,
                                    min_z=MIN_VERTICAL_MM/1000 if stage == 'start' else MIN_SIDE_Z)
            sample.points = (debug['cloud'] - [0., 0., params.table_z])*1000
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
    """Re-run the same validation and fitting on a saved four-burst scene."""
    sequence = Sequence()
    for stage, stamp in zip(STAGES, data['history_ns'], strict=True):
        prefix = '' if stage == 'finish' else stage+'_'
        view = cad.View(*(data[prefix+k] for k in ('depth', 'intrinsics', 'rotation', 'translation')))
        result, _ = sequence.capture(stage, view, data[prefix+'stamps'], int(stamp),
                                     params, workspace, debug, diagnostic=diagnostic)
    if 'front_depth' in data and 'registration_error' not in debug:
        front = cad.View(*(data['front_'+k] for k in ('depth', 'intrinsics', 'rotation', 'translation')))
        fuse_front(front, params, workspace, debug, result, calibrated=bool(data.get('front_validated', False)))
    return result
