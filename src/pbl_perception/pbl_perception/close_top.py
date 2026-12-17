"""Verify a scan target in the wrist RGB image, independently of depth clearance."""
import math

import cv2
import numpy as np

from . import cad
from .catalog import CATALOG, RESIDUAL_BOX, yaw_symmetry
from .geometry import Estimate
from .grasp_obstacles import collision_columns
from .silhouette import back_project, outline, project


def scan_reference(target):
    """Copy the approved world pose into the request's immutable image reference."""
    p, q = target.pose.position, target.pose.orientation
    if (not target.accepted or target.code not in CATALOG or target.shape != CATALOG[target.code].shape
            or not np.isfinite([p.x, p.y, p.z, q.z, q.w, target.length, target.width, target.height]).all()
            or abs(math.hypot(q.z, q.w)-1.) > 1.e-5):
        raise ValueError('근접 대조에는 스캔에서 통과한 세운 물체가 필요합니다.')
    return dict(code=target.code, center=[p.x, p.y, p.z], yaw=2*math.atan2(q.z, q.w),
                length=target.length, width=target.width, height=target.height)


def _template(reference, camera, shape):
    """Project the selected top at the original pose. Do not fit or rescale it to the new image."""
    x, y, z = reference['center']
    xy = outline(reference['code']) @ cad.rotation(reference['yaw']).T + [x, y]
    vertices = np.c_[xy, np.full(len(xy), z)]
    if np.any(((vertices-camera[2]) @ camera[1])[:, 2] <= 0):
        raise ValueError('스캔 대상이 손목 카메라 앞에 없습니다.')
    uv = project(vertices, *camera)
    if (not np.isfinite(uv).all() or np.any(uv < 0) or np.any(uv >= np.array(shape[::-1])-1)):
        raise ValueError('스캔 대상 윗면이 카메라 화면에서 잘렸습니다.')
    model = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(model, np.rint(uv*16).astype(np.int32), 1, shift=4)
    return model.astype(bool)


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
    hits = np.bincount(labels[model], minlength=count)
    hits[0] = 0
    number = int(np.argmax(hits))
    face = (labels == number) if number else np.zeros_like(model)
    score = int(hits[number]) / int(np.count_nonzero(model | face))
    code = reference['code']
    part = CATALOG[code]
    x, y, w, h = cv2.boundingRect((model | face).astype(np.uint8))
    obj = Estimate(part.shape, (x, y, x+w, y+h), ok=score >= cad.MIN_TOP_IOU, code=code,
                   center=np.asarray(reference['center']), yaw=reference['yaw'], grip=part.grip,
                   height=reference['height'], length=reference['length'], width=reference['width'],
                   symmetry=yaw_symmetry(code), num_points=int(face.sum()), match_error=1.-score)
    obj.roi, obj.mask = obj.box, face[y:y+h, x:x+w]
    obj.close = dict(method='top_iou', targeted=targeted, top_iou={code: score})
    if not obj.ok:
        obj.reason = f'{code} 윗면 겹침률 {score:.1%} · 기준 {cad.MIN_TOP_IOU:.0%} 미만'
    return obj, face, model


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
                inside_target = cad.inside_part(obj, points, params.table_z)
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
    obj, face, model = _verify_rgb(wrist, reference)

    xyz = wrist.points()
    valid = np.isfinite(wrist.depth) & (wrist.depth > 0)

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

    # 오프라인 진단 결과에서만 잔여 장애물 제외
    if not include_residual_collision:
        return [obj]

    return [obj]
