"""Per-view surface checks for a candidate pose from either vertical view."""
import numpy as np

from . import cad, side_box, side_hex
from .wrist_views import DETAIL_MAX, DETAIL_MIN, EXTRA

DISAGREEMENT = 'inconsistent supplementary surface'
MISSING = 'missing 30 degree top support'
UPPER_MIN = .80
CROPPED = ('outside wrist image or truncated', 'outside 425 mm scan region')
UNCERTAIN = (side_box.AMBIGUOUS, side_box.UNCERTAIN, side_hex.UNCERTAIN,
             'ambiguous 3D fit', 'poor 3D surface agreement', 'inconsistent multi-view top',
             'measured dimensions outside catalog tolerance', DISAGREEMENT, MISSING)


def followups(estimates, *, detail=True):
    """Choose at most one of each extra exposure, ignoring cloth and tail obstacles."""
    oblique = edge = False
    for e in estimates:
        edge |= e.reason in CROPPED
        oblique |= e.reason in UNCERTAIN
        if (e.reason in ('poor 3D surface agreement', 'measured dimensions outside catalog tolerance',
                         DISAGREEMENT) and e.code and e.shape == cad.CATALOG[e.code].shape):
            edge = True
        # A poor surface can mask the separate common-region rejection.
        if (detail and e.reason in UNCERTAIN and getattr(e, 'cad', None)
                and e.shape != side_hex.SHAPE):
            pose = side_box.fitted_pose(e)
            rim = cad._footprint(e.code, pose) @ cad.rotation(e.yaw).T + e.center[:2]
            edge |= bool(np.any((rim < DETAIL_MIN) | (rim > DETAIL_MAX)))
        if (e.reason == 'insufficient 3D top support or merged objects'
                and .035 <= e.width <= e.length <= .130 and e.height >= .028):
            oblique = True
    return tuple(key for key, take in (('tilt45', oblique), ('overhead480', edge)) if take)


def surface(e, points, table_z):
    """STL distance on the full local crop, before filtering points for display.

    Input is in table-relative mm. The central patch measures Z independently
    of the STL height. Ignore the walls when comparing flat tops.
    """
    local = points.copy()
    local[:, :2] = (local[:, :2]-1000*e.center[:2]) @ cad.rotation(e.yaw)
    local[:, 2] -= 1000*(e.center[2]-e.height-table_z)
    pose = side_box.fitted_pose(e)
    if e.shape == side_hex.SHAPE:
        local = side_hex.to_stl(e.code, local)
    half = np.abs(cad._footprint(e.code, pose)).max(axis=0)*1000
    local = local[(np.abs(local[:, :2]) <= half+5.).all(axis=1)]
    if e.shape == side_hex.SHAPE:
        local = local[(local[:, 2] >= -5.) & (local[:, 2] <= cad.CATALOG[e.code].height*1000+5.)]
    if len(local) < 75:
        return None
    scene, _ = cad.model(e.code, pose) if pose else cad.model(e.code)
    distances = scene.compute_distance(local.astype('f'), nthreads=4).numpy()
    delta = None
    if e.shape != side_hex.SHAPE:
        interior = local[np.linalg.norm(local[:, :2], axis=1) < .72*min(half)]
        if len(interior) >= 50:
            delta = float(np.median(interior[:, 2])-1000*e.height)
    return dict(points=len(local), fraction=float(np.mean(distances <= cad.STL_TOLERANCE_MM)), delta_mm=delta)


def upper_agreement(e, points, ids, table_z):
    """Score the observed upper 75% of the nominal height, including protrusions.

    The input is the complete primary cluster. Do not select points by CAD
    distance or include supplementary points pre-filtered for display.
    """
    if not getattr(e, 'consensus', None) or e.shape == side_hex.SHAPE:
        return
    pose = side_box.fitted_pose(e)
    height = cad._nominal_height(e.code, pose)*1000
    z = points[:, 2]-1000*(e.center[2]-e.height-table_z)
    upper = z >= .25*height
    if (any(np.count_nonzero(upper & (ids == j)) < n for j, n in enumerate((75, 50, 50)))
            or np.count_nonzero(upper & (z < height-10.) & (ids != 0)) < 50):
        return  # An isolated top face is not evidence of wall agreement.
    xy = (points[upper, :2]-1000*e.center[:2]) @ cad.rotation(e.yaw)
    scene, _ = cad.model(e.code, pose) if pose else cad.model(e.code)
    distances = scene.compute_distance(np.c_[xy, z[upper]].astype('f'), nthreads=4).numpy()
    fraction = float(np.mean(distances <= cad.STL_TOLERANCE_MM))
    e.consensus.update(upper_fraction=fraction, upper_pass=fraction >= UPPER_MIN)
    # The recognition percentage alone cannot justify removing an obstacle.
    e.consensus['upper_echo_support'] = bool(np.mean(distances <= 2*cad.VOXEL) >= UPPER_MIN)


def verify(e, clouds, table_z):
    """Missing 30° support or a well-observed contradiction blocks an upright pick."""
    e.extra = {}
    for name, cloud in clouds.items():
        result = surface(e, cloud, table_z)
        e.extra[name] = result
        if not result or result['delta_mm'] is None:
            if name == 'tilt30' and e.ok:
                e.ok, e.reason = False, MISSING
        if result and (result['fraction'] < .70 or
                       (result['delta_mm'] is not None and abs(result['delta_mm']) > cad.VIEW_TOLERANCE_MM)):
            if e.ok:
                e.ok, e.reason = False, DISAGREEMENT
            elif e.reason == side_box.CONFIRMED:
                e.reason = side_box.UNCERTAIN
            elif e.reason == side_hex.CONFIRMED:
                e.reason = side_hex.UNCERTAIN


def vote_summary(info):
    text = f"{info['anchor']} mm 기준"
    if info['votes']:
        text += ' · 독립 통과 ' + ', '.join(EXTRA[k].label for k in info['votes'])
    if info.get('surface_views'):
        text += ' · 위치·표면 확인 ' + ', '.join(EXTRA[k].label for k in info['surface_views'])
    if 'xy_mm' in info:
        text += f" · 최대 차이 XY {info['xy_mm']:.1f} / Z {info['z_mm']:.1f} mm"
    if 'checked_yaw_deg' in info:
        text += f" · 회전 차이 {info['checked_yaw_deg']:.2f}° (한도 {info['yaw_limit_deg']:g}°)"
    if 'upper_fraction' in info:
        text += (f" · 상부 75% STL {cad.STL_TOLERANCE_MM:g} mm 이내 "
                 f"{info['upper_fraction']:.1%} (기준 {UPPER_MIN:.0%})")
    if info['note']:
        text += ' · ' + info['note']
    return text


def summary(e):
    parts = []
    if getattr(e, 'consensus', None):
        parts.append(vote_summary(e.consensus))
    for name, result in getattr(e, 'extra', {}).items():
        value = '표본 부족'
        if result:
            value = f"{cad.STL_TOLERANCE_MM:g} mm 이내 {result['fraction']:.1%}"
            if result['delta_mm'] is not None:
                value += f" · 윗면 ΔZ {result['delta_mm']:+.2f} mm"
        parts.append(EXTRA[name].label+' '+value)
    return ' / '.join(parts)
