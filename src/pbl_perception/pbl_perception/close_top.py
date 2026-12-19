"""Verify a scan target in the wrist RGB image, independently of depth clearance."""
from copy import copy
from functools import lru_cache
import math
from types import SimpleNamespace

import cv2
import numpy as np

from . import cad, side_box, side_hex
from .catalog import CATALOG, HEIGHT_TOLERANCE, RESIDUAL_BOX, yaw_symmetry
from .geometry import Estimate
from .grasp_obstacles import collision_columns
from .silhouette import back_project, outline, project


def scan_reference(target):
    """Copy the approved world pose into the request's immutable image reference.

    A box accepted on a side face (the real task's posed grasp) carries its
    pose; its yaw is then the closing direction across the posed top face.
    """
    p, q = target.pose.position, target.pose.orientation
    posed = target.code in CATALOG and (
        (target.shape in side_box.SHAPES and CATALOG[target.code].shape == 'box')
        or (target.shape == side_box.HEX_SIDE and CATALOG[target.code].shape == 'hex'))
    if (not target.accepted or target.code not in CATALOG
            or (target.shape != CATALOG[target.code].shape and not posed)
            or not np.isfinite([p.x, p.y, p.z, q.z, q.w, target.length, target.width, target.height]).all()
            or abs(math.hypot(q.z, q.w)-1.) > 1.e-5):
        raise ValueError('근접 대조에는 스캔에서 통과한 세운 물체가 필요합니다.')
    return dict(code=target.code, center=[p.x, p.y, p.z], yaw=2*math.atan2(q.z, q.w),
                length=target.length, width=target.width, height=target.height,
                pose=target.shape if posed else '',
                buffer=getattr(target, 'reason', '') == 'buffer_repick')


def _outline(reference):
    """Top outline at yaw 0, +X = closing. A posed box shows its posed top face."""
    if reference.get('pose'):
        part = side_box.posed(reference['code'], reference['pose'])
        hx, hy = part.width/2, part.length/2
        return np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    return outline(reference['code'])


def _part(reference):
    pose = reference.get('pose')
    return side_box.posed(reference['code'], pose) if pose else CATALOG[reference['code']]


def _symmetry(reference):
    part = _part(reference)
    if reference.get('pose'):
        return math.pi/2 if math.isclose(part.length, part.width) else math.pi
    return yaw_symmetry(reference['code'])


# The outline search keeps the scan's top Z. A reclassified lying H3
# subsequently needs independent depth evidence at the same XY and yaw.
MAX_SHIFT = .010
MAX_TURN = math.radians(10.)
# Coarse search over the whole bound, then a fine search around the best.
_STEPS = ((.002, math.radians(2.)), (.0005, math.radians(.5)))
# Another shape than the scan's: any yaw, coarser (identity, then a 1 mm, 1 deg pose).
_FULL_STEPS = ((.004, math.radians(6.)), (.001, math.radians(1.)))
SEARCH_PIXELS = 160
# Share of the silhouette within this of its top height. A flat top (upright
# part, box on a side face) is mostly at its top; a hexagonal prism lying on a
# flat face shows its top flat (half its width) between two downward slopes.
FLAT_BAND = .004
SLOPED_BELOW = .75
# Only for matching supply silhouettes. The buffer depth check and the
# original 3D fit still use the catalog's tighter height tolerance.
CANDIDATE_HEIGHT_TOLERANCE = .010
# A reclassified H3 needs support along its whole top flat.
H3_SECTIONS = 3
H3_MIN_SECTION_POINTS = 50
H3_HEIGHT_TOLERANCE = .010


@lru_cache(maxsize=None)
def _prism_corners(code):
    """Both end faces in the horizontal prism frame, relative to its top."""
    part = CATALOG[code]
    ends = np.array([(x, y, z) for z in (0., part.height) for x, y in outline(code)])
    return side_hex.from_stl(code, ends*1000)/1000 - [0., 0., part.width]


def _vertices(reference, dx=0., dy=0., turn=0.):
    x, y, z = reference['center']
    if reference.get('pose') == side_box.HEX_SIDE:
        # The widest ridges sit halfway down. Projecting them at the top
        # exaggerates their width and can swap H1 with H2 rotated by 90°.
        yaw = side_box.axis_yaw(reference['code'], side_box.HEX_SIDE, reference['yaw'] + turn)
        corners = _prism_corners(reference['code']).copy()
        corners[:, :2] = corners[:, :2] @ cad.rotation(yaw).T
        return corners + [x+dx, y+dy, z]
    xy = _outline(reference) @ cad.rotation(reference['yaw']+turn).T + [x+dx, y+dy]
    return np.c_[xy, np.full(len(xy), z)]


def _pixels(reference, camera, shape, dx=0., dy=0., turn=0.):
    """Template polygon in pixels, or None if it is behind the camera or leaves the image."""
    vertices = _vertices(reference, dx, dy, turn)
    if np.any(((vertices-camera[2]) @ camera[1])[:, 2] <= 0):
        return None
    uv = project(vertices, *camera)
    if not np.isfinite(uv).all() or np.any(uv < 0) or np.any(uv >= np.array(shape[::-1])-1):
        return None
    if reference.get('pose') == side_box.HEX_SIDE:
        return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)
    return uv


def _fill(uv, shape):
    model = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(model, np.rint(uv*16).astype(np.int32), 1, shift=4)
    return model.astype(bool)


def _template(reference, camera, shape):
    """Project the selected top at the given pose. Never rescale it to the new image."""
    vertices = _vertices(reference)
    if np.any(((vertices-camera[2]) @ camera[1])[:, 2] <= 0):
        raise ValueError('스캔 대상이 손목 카메라 앞에 없습니다.')
    uv = _pixels(reference, camera, shape)
    if uv is None:
        raise ValueError('스캔 대상 윗면이 카메라 화면에서 잘렸습니다.')
    return _fill(uv, shape)


def _align(reference, face, camera, *, full_turn=False):
    """Best overlap of the catalog top with one silhouette near the reference pose.

    Returns (IoU, dx, dy, turn). Size, code and top Z stay those of the scan.
    Ties prefer the smaller move. Every IoU is exact: the crop holds the whole
    silhouette and every candidate template, which are skipped otherwise.
    full_turn searches every yaw of the template's symmetry period, for a
    candidate whose shape differs from the scan's (its scan yaw means nothing).
    """
    shape = face.shape
    rows, cols = np.nonzero(face)
    if not len(rows):
        return 0., 0., 0., 0.
    base = _pixels(reference, camera, shape)
    if base is None:
        return 0., 0., 0., 0.
    radius = float(np.max(np.linalg.norm(_outline(reference), axis=1)))
    distance = float(np.linalg.norm(np.asarray(reference['center'])-camera[2]))
    sweep = radius if full_turn else radius*MAX_TURN
    margin = int(math.ceil(1.5*max(camera[0][:2])*(MAX_SHIFT+sweep)/distance))+2
    low = np.maximum(np.minimum([cols.min(), rows.min()], base.min(axis=0)).astype(int)-margin, 0)
    high = np.minimum(np.maximum([cols.max(), rows.max()], base.max(axis=0)).astype(int)+margin+1,
                      shape[::-1])
    full = face[low[1]:high[1], low[0]:high[0]]
    turns = _symmetry(reference) > 0
    # Search on a reduced copy (<= SEARCH_PIXELS a side), then score the
    # chosen pose once at full resolution. Full HD wrist frames are too large
    # to render every candidate pose within the detection time limit.
    factor = min(1., SEARCH_PIXELS/max(full.shape))
    size = (max(1, round(full.shape[1]*factor)), max(1, round(full.shape[0]*factor)))
    small = cv2.resize(full.astype(np.uint8)*255, size, interpolation=cv2.INTER_AREA) >= 128 \
        if factor < 1. else full

    def score(dx, dy, turn, crop=small, scale=factor):
        uv = _pixels(reference, camera, shape, dx, dy, turn)
        if uv is None:
            return -1.
        uv = (uv-low)*scale
        if np.any(uv < 0) or np.any(uv >= np.array(crop.shape[::-1])-1):
            return -1.
        model = _fill(uv, crop.shape)
        both = int(np.count_nonzero(model & crop))
        return both / (int(np.count_nonzero(model))+int(np.count_nonzero(crop))-both)

    best = (score(0., 0., 0.), 0., 0., 0.)
    for i, (step, angle) in enumerate(_FULL_STEPS if full_turn else _STEPS):
        if i == 0:
            shifts = np.arange(-MAX_SHIFT, MAX_SHIFT+1e-9, step)
            xs, ys = shifts, shifts
            angles = np.arange(-MAX_TURN, MAX_TURN+1e-9, angle) if turns else [0.]
            if full_turn and turns:
                period = _symmetry(reference)
                angles = np.arange(-period/2, period/2, angle)
        else:
            offsets = np.arange(-3, 4)
            xs, ys = best[1]+offsets*step, best[2]+offsets*step
            angles = best[3]+offsets*angle if turns else [0.]
        for turn in angles:
            if abs(turn) > MAX_TURN+1e-9 and not full_turn:
                continue
            for dx in xs:
                for dy in ys:
                    if math.hypot(dx, dy) > MAX_SHIFT+1e-9:
                        continue
                    value = score(dx, dy, turn)
                    candidate = (value, float(dx), float(dy), float(turn))
                    key = (value, -math.hypot(dx, dy), -abs(turn))
                    if key > (best[0], -math.hypot(best[1], best[2]), -abs(best[3])):
                        best = candidate
    exact = score(*best[1:], crop=full, scale=1.)
    return (max(exact, 0.), *best[1:])


def top_flatness(wrist, face):
    """Fraction of the silhouette's valid depth at its top height, or None."""
    if not face.any():
        return None
    xyz = wrist.points()
    valid = face & np.isfinite(wrist.depth) & (wrist.depth > 0)
    heights = xyz[valid][:, 2]
    if len(heights) < 50:
        return None
    top = np.percentile(heights, 95)
    return float(np.mean(np.abs(heights-top) <= FLAT_BAND))


def identity(reference):
    """Key of a top hypothesis: the code, plus ' 누움' for a box on a side face."""
    pose = reference.get('pose')
    return f"{reference['code']} 누움" if pose else reference['code']


def _candidates(reference, *, sloped=False):
    """Other top outlines to compare against the same wrist silhouette."""
    if sloped:
        # The scan can underestimate the ridge height or call a prism a
        # box. Include every lying prism, even for an upright scan of H1–H3.
        return [dict(reference, code=code, pose=side_box.HEX_SIDE)
                for code, part in CATALOG.items() if part.shape == 'hex'
                and not (code == reference['code'] and reference.get('pose') == side_box.HEX_SIDE)]

    height, out = reference['height'], []
    tolerance = CANDIDATE_HEIGHT_TOLERANCE + 1e-9  # include the exact 10 mm boundary
    for code, part in CATALOG.items():
        if code == reference['code']:
            # Another pose of the same part is no rival identity (B3 upright
            # 72 x 58 x 55 and B3 on its 72 x 55 face, 58 tall, look alike).
            # The scan's 3D fit decides the pose.
            continue
        if abs(part.height-height) <= tolerance:
            out.append(dict(reference, code=code, pose=''))
        poses = (side_box.poses(code) if part.shape == 'box' and code not in side_box.ANY_FACE
                 else (side_box.HEX_SIDE,) if part.shape == 'hex' else ())
        for pose in poses:
            if abs(side_box.posed(code, pose).height-height) <= tolerance:
                out.append(dict(reference, code=code, pose=pose))
    return out


def _preview(labels, camera):
    """No scan target for the stationary UI button. Estimate only a display template."""
    intrinsics, rotation, translation = camera
    u, v = np.rint(intrinsics[2:]).astype(int)
    number = labels[v, u]
    if not number:
        raise ValueError('화면 중심에 윗면이 보이지 않습니다.')
    rows, cols = np.nonzero(labels == number)
    if not rows.min() or not cols.min() or rows.max() == labels.shape[0]-1 or cols.max() == labels.shape[1]-1:
        raise ValueError('화면 중심 물체의 윗면이 잘렸습니다.')
    # The stationary button has no metric reference. Use the configured
    # nominal 300 mm working distance only for rendering this preview.
    z = float(translation[2]-.30)
    xy = back_project(np.c_[cols, rows], *camera, z)[:, :2]
    rim = cad._rim(xy*1000)
    best = None
    for code, part in CATALOG.items():
        _, centre, yaw = cad._align(rim, code)
        ref = dict(code=code, center=[*centre/1000, z], yaw=yaw, length=part.length,
                   width=part.width, height=part.height)
        template = _template(ref, camera, labels.shape)
        face = labels == number
        score = np.count_nonzero(template & face) / np.count_nonzero(template | face)
        if best is None or score > best[0]:
            best = score, ref
    return best[1]


def _verify_rgb(wrist, reference):
    """Compare the entire connected RGB silhouette with the projected face in pixels."""
    if wrist.cloth.shape != wrist.depth.shape or wrist.cloth.dtype != bool:
        raise ValueError('근접 윗면 확인에 동기화된 RGB 초록 천 마스크가 필요합니다. green_screen:=true')
    camera = wrist.intrinsics, wrist.rotation, wrist.translation
    foreground = (~wrist.cloth).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    count, labels = cv2.connectedComponents(clean)
    targeted = reference is not None
    if not targeted:
        reference = _preview(labels, camera)
    model = _template(reference, camera, labels.shape)
    # Count the complete silhouette, including spill outside the template.
    # The background label and disconnected fragments never vote together.
    # The scan pose only selects the silhouette. Alignment cannot switch it.
    hits = np.bincount(labels[model], minlength=count)
    hits[0] = 0
    number = int(np.argmax(hits))
    face = (labels == number) if number else np.zeros_like(model)
    initial = int(hits[number]) / int(np.count_nonzero(model | face))
    reference_at_scan = reference
    score, dx, dy, turn = _align(reference, face, camera)
    if score > initial:
        x, y, z = reference['center']
        reference = dict(reference, center=[x+dx, y+dy, z], yaw=reference['yaw']+turn)
        model = _template(reference, camera, labels.shape)
    else:
        score, dx, dy, turn = initial, 0., 0., 0.
    # Determine the surface type before filtering candidates by scan height.
    flat = top_flatness(wrist, face)
    sloped = flat is not None and flat < SLOPED_BELOW
    scan = reference_at_scan
    scan_key = identity(scan)
    scores, poses = {scan_key: float(score)}, {scan_key: (reference, dx, dy, turn)}
    lying_hex = {scan_key: scan.get('pose') == side_box.HEX_SIDE}
    for candidate in _candidates(scan, sloped=sloped):
        key = identity(candidate)
        if key == scan_key:
            continue
        value, cdx, cdy, cturn = _align(candidate, face, camera, full_turn=True)
        x, y, z = scan['center']
        scores[key] = float(value)
        poses[key] = (dict(candidate, center=[x+cdx, y+cdy, z], yaw=candidate['yaw']+cturn), cdx, cdy, cturn)
        lying_hex[key] = candidate.get('pose') == side_box.HEX_SIDE
    # The outline of a lying hexagon equals a box top (H1 70 x 60, B3 72 x 58).
    # Depth separates them: compare only the tops the flatness allows.
    # Keep insertion order so exact ties favour the scan, then catalog order.
    # A small lead is enough, but the winning outline must still meet the IoU floor.
    eligible = [k for k in scores if flat is None or lying_hex[k] == sloped] or list(scores)
    best = max(eligible, key=scores.get)
    reclassified = None
    if best != scan_key and scores[best] >= cad.MIN_TOP_IOU:
        reclassified = dict(scan=scan_key, close=best)
        reference, dx, dy, turn = poses[best]
        score = scores[best]
        model = _template(reference, camera, labels.shape)
        part = _part(reference)
        # The scan measured another shape. Report the catalog size of this one.
        reference = dict(reference, length=part.length, width=part.width)
    key = identity(reference)
    code = reference['code']
    part = _part(reference)
    x, y, w, h = cv2.boundingRect((model | face).astype(np.uint8))
    ok = key == best and score >= cad.MIN_TOP_IOU
    obj = Estimate(reference.get('pose') or part.shape, (x, y, x+w, y+h), ok=ok, code=code,
                   center=np.asarray(reference['center'], float), yaw=float(reference['yaw']), grip=part.grip,
                   height=reference['height'], length=reference['length'], width=reference['width'],
                   symmetry=_symmetry(reference), num_points=int(face.sum()), match_error=1.-score)
    obj.roi, obj.mask = obj.box, face[y:y+h, x:x+w]
    obj.close = dict(method='top_iou', targeted=targeted, top_iou=scores, identity=key, aligned=True,
                     top_flat=flat, top_shape=None if flat is None else ('sloped' if sloped else 'flat'),
                     scan_iou=float(initial), shift_mm=float(math.hypot(dx, dy)*1000),
                     turn_deg=float(math.degrees(turn)), max_shift_mm=MAX_SHIFT*1000,
                     max_turn_deg=math.degrees(MAX_TURN))
    if reclassified:
        obj.close['reclassified'] = reclassified
    if score < cad.MIN_TOP_IOU:
        obj.reason = f'{key} 윗면 겹침률 {score:.1%} · 기준 {cad.MIN_TOP_IOU:.0%} 미만'
        if best != key:
            obj.reason += f' · 최고 {best} {scores[best]:.1%}'
    elif key not in eligible:
        obj.reason = (f'{key} 윗면 겹침률 {score:.1%} · 근접 윗면이 '
                      f"{'비스듬함(누운 육각기둥)' if sloped else '평평함'} · 평탄 비율 {flat:.0%}")
    return obj, face, model


def _verify_h3_height(obj, wrist, xyz, valid, face, model, table_z):
    """Measure the flat in world Z and the two longitudinal ridges at mid-height."""
    camera = wrist.intrinsics, wrist.rotation, wrist.translation
    part = side_box.posed(obj.code, obj.shape)
    # For transverse H3, local X is the closing direction. The flat spans
    # half the full width. Stay inside its edges and away from both end caps.
    half = .15 * part.width
    ends = np.linspace(-.4 * part.length, .4 * part.length, H3_SECTIONS + 1)
    usable = valid & face & model & np.isfinite(xyz[..., 2])
    samples = []

    def reject(reason):
        obj.ok, obj.reason = False, 'H3 누움 높이 재검증 실패 · ' + reason
        return model

    for lo, hi in zip(ends[:-1], ends[1:]):
        xy = np.array([[-half, lo], [half, lo], [half, hi], [-half, hi]])
        corners = np.c_[xy @ cad.rotation(obj.yaw).T, np.zeros(4)] + obj.center
        strip = _fill(project(corners, *camera), face.shape)
        z = xyz[usable & strip, 2]
        if len(z) < max(H3_MIN_SECTION_POINTS, .5 * strip.sum()):
            return reject('윗면 중앙 깊이 실측점 부족')
        samples.append(z)

    # Do not select depths by their proximity to the catalog. A wrong object
    # or a tilted surface must not produce a plausible top from a few pixels.
    top = float(np.median(np.concatenate(samples)))
    if any(np.mean(np.abs(z - top) <= FLAT_BAND) < .5 for z in samples):
        return reject('윗면 세 구간의 깊이 불일치')
    height = top - table_z
    if not abs(height - part.height) <= H3_HEIGHT_TOLERANCE:
        return reject(f'근접 실측 {height*1000:.1f} mm · 기준 {part.height*1000:.1f} '
                      f'±{H3_HEIGHT_TOLERANCE*1000:g} mm')

    # Keep the same silhouette and alignment. Check its overlap again at
    # the measured Z before publishing either the new pose or its dimensions.
    center = np.array([*obj.center[:2], top])
    ref = dict(code=obj.code, pose=obj.shape, center=center, yaw=obj.yaw)
    pixels = _pixels(ref, camera, face.shape)
    if pixels is None:
        return reject('근접 높이에서 물체 외곽이 화면을 벗어남')
    corrected = _fill(pixels, face.shape)
    overlap = float(np.count_nonzero(face & corrected) / np.count_nonzero(face | corrected))
    if overlap < cad.MIN_TOP_IOU:
        return reject(f'근접 높이에서 겹침률 {overlap:.1%} · 기준 {cad.MIN_TOP_IOU:.0%} 미만')
    # The outer edges are halfway down the prism. Measure the whole connected
    # silhouette, never clipped to the CAD mask, in the closing frame.
    v, u = np.nonzero(face)
    ridge_z = top - height / 2
    xy = back_project(np.c_[u, v], *camera, ridge_z)[:, :2]
    across, along = ((xy - center[:2]) @ cad.rotation(obj.yaw)).T
    spans, offsets = [], []
    for lo, hi in zip(ends[:-1], ends[1:]):
        section = across[(along >= lo) & (along < hi)]
        if len(section) < H3_MIN_SECTION_POINTS:
            return reject('양쪽 능선 실측점 부족')
        left, right = np.percentile(section, [.5, 99.5])
        if left >= 0 or right <= 0:
            return reject('닫힘 축 양쪽 윤곽 부족')
        spans.append(float(right - left))
        offsets.append(float(abs(right + left) / 2))
    if max(spans) - min(spans) > .004 or abs(max(spans) - part.grip) > .006:
        return reject(f'닫힘 방향 실측 폭 불일치 {min(spans)*1000:.1f}~{max(spans)*1000:.1f} mm')
    obj.close['h3_width'] = dict(sections=spans, offset=max(offsets))
    obj.width = max(spans)
    obj.close['h3_height'] = dict(scan_z=float(obj.center[2]), top_z=top, points=sum(map(len, samples)))
    obj.close['top_iou'][obj.close['identity']] = overlap
    obj.center, obj.height, obj.match_error = center, height, 1. - overlap
    x, y, w, h = cv2.boundingRect((corrected | face).astype(np.uint8))
    obj.box = obj.roi = (x, y, x+w, y+h)
    obj.mask = face[y:y+h, x:x+w]
    return corrected


def _clearance(xyz, valid, cloth, face, model, obj, params, workspace, debug):
    """Keep actual depth obstacles separate from the RGB verdict and the scan pose."""
    height = xyz[..., 2] - params.table_z
    inside = (valid & (xyz[..., 0] > workspace.x_min-.045) & (xyz[..., 0] < workspace.x_max+.045)
              & (xyz[..., 1] > workspace.y_min-.045) & (xyz[..., 1] < workspace.y_max+.045))
    elevated = inside & (height > .028) & (height < params.max_height)
    debug.update(cloth_pixels=int((elevated & cloth).sum()), height=np.where(valid, height, 0.),
                 above=elevated & ~cloth, steep=np.zeros_like(valid), threshold=0.)
    # Occupancy is checked below the selected scan pose. An unavailable
    # depth frame must never be reported to the planner as an empty path.
    if not np.any(valid & model):
        obj.close['clearance_error'] = '근접 장애물 확인용 깊이 영상이 없습니다.'
    targeted = obj.ok and obj.close['targeted'] and 'clearance_error' not in obj.close
    obj.close['contained_points'] = 0
    for pixels, reason in ((elevated & ~cloth, '근접 주변 장애물'),
                           (elevated & cloth, 'raised green surface')):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(pixels.astype(np.uint8))
        for i in range(1, count):
            x, y, w, h, size = stats[i]
            if size < params.min_points:
                continue
            roi = np.s_[y:y+h, x:x+w]
            keep = labels[roi] == i
            patch = xyz[roi][keep]
            if (face[roi] & keep).any():
                # Only remove occupied pixels belonging to the scan target.
                # Keep attached protrusions and any separate neighbours.
                within = model[roi][keep] | face[roi][keep]
                patch = patch[~within | (patch[:, 2] > obj.center[2]+.012)]
                if len(patch) < params.min_points:
                    continue
            points = (patch - [0., 0., params.table_z])*1000
            if targeted or (obj.ok and reason == 'raised green surface'):
                # The selected solid already occupies these voxels. A rejected
                # or untargeted RGB template cannot claim a nearby object.
                solid = obj
                if obj.shape == side_box.HEX_SIDE:
                    # inside_part() has no lying-hexagon solid: the target's own
                    # face pixels are already excluded above.
                    solid = None
                elif obj.shape in side_box.SHAPES:
                    # inside_part() uses the side-box frame, not the closing yaw.
                    solid = copy(obj)
                    solid.yaw = side_box.axis_yaw(obj.code, obj.shape, obj.yaw)
                inside_target = (cad.inside_part(solid, points, params.table_z) if solid is not None
                                 else np.zeros(len(points), dtype=bool))
                obj.close['contained_points'] += int(inside_target.sum())
                points = points[~inside_target]
                if not len(points):
                    continue
            if targeted:
                # A curved edge can wrap around the target. One bounding box
                # across the arc fills the empty space between its ends. Tile
                # only nearby patches and preserve the full padding per point.
                low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
                center = obj.center[:2]*1000
                radius = np.hypot(obj.length, obj.width)*500 + 2*cad.VOXEL
                if np.linalg.norm(center-np.clip(center, low, high)) <= radius:
                    yield from collision_columns(points, reason, params.table_z)
                    continue
            other = cad.obstacle(points, params, reason)
            # Use actual world-aligned bounds, including for fragments close
            # to the target centre. A residual cell cannot be skipped as self.
            other.shape = RESIDUAL_BOX
            other.num_points = len(points)
            other.length, other.width = (np.ptp(points[:, :2], axis=0)+2*cad.VOXEL)/1000
            other.height += cad.VOXEL/1000
            other.center[2] += cad.VOXEL/1000
            yield other


def detect(
    wrist, params, workspace, debug,
    reference=None,
    *,
    include_residual_collision=True
):
    xyz = wrist.points()
    valid = np.isfinite(wrist.depth) & (wrist.depth > 0)
    buffer = reference and reference.get('buffer')
    if buffer:
        # The buffer does not have a green background. Isolate the raised
        # silhouette using fresh depth, independently of the saved footprint.
        x, y, top = reference['center']
        workspace = SimpleNamespace(x_min=x-.12, x_max=x+.12, y_min=y-.12, y_max=y+.12)
        wrist = copy(wrist)
        wrist.cloth = ~(valid & (xyz[..., 2] > params.table_z + .020))
    obj, face, model = _verify_rgb(wrist, reference)
    if reference and not buffer and obj.ok and side_box.transverse_hex(obj.code, obj.shape):
        model = _verify_h3_height(obj, wrist, xyz, valid, face, model, params.table_z)
    if buffer:
        samples = xyz[valid & face & model, 2]
        if samples.size < max(50, int(model.sum() * .6)):
            raise ValueError('버퍼 윗면 깊이 실측점 부족')
        delta = float(np.percentile(samples, 75) - top)
        if abs(delta) > HEIGHT_TOLERANCE or not np.isfinite(delta):
            raise ValueError('버퍼 실측 윗면과 저장 높이 불일치')
        obj.close['buffer_dz'] = delta

    neighbours = list(
        _clearance(
            xyz, valid, wrist.cloth, face, model,
            obj, params, workspace, debug
        )
    )

    # 잔여 장애물 분석 결과 기록
    debug['residual_collision_count'] = len(neighbours)
    debug['residual_collision_points'] = sum(
        e.num_points for e in neighbours
    )

    # 기존 RGB 윗면 시각화 유지
    v, u = np.nonzero(face)

    display = back_project(
        np.c_[u[::4], v[::4]],
        wrist.intrinsics,
        wrist.rotation,
        wrist.translation,
        obj.center[2]
    )

    debug.update(
        cloud=display,
        view_ids=np.zeros(len(display), int)
    )

    if buffer:
        return [obj, *neighbours]

    # 오프라인 진단 결과에서만 잔여 장애물 제외
    if not include_residual_collision:
        return [obj]

    return [obj]
