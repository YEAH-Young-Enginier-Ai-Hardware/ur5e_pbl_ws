"""Separate duplicate surface measurements from obstacles after a complete wrist scan.

All point arrays here are table-relative mm. The estimator's part codes, poses
and acceptance decisions are read-only. No associations survive the exposure.
"""
import cv2
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import cad, side_box
from .catalog import CATALOG, RESIDUAL_BOX
from .fragments import FRAGMENT_REASONS as FRAGMENTS, MERGE_DISTANCE_MM, footprint, touches_footprint
from .geometry import Estimate
from .wrist_views import EXTRA


# One physical limit for both types of fragment. Do not scale voxel support,
# the top-echo height window or the collision columns with this limit.
SURFACE = SIDE_BAND = MERGE_DISTANCE_MM
CORE = 2*cad.VOXEL
LINK = 1.25 * cad.VOXEL
OBLIQUE_IDS = {'left': 1, 'right': 2,
               **{name: preset.cloud_id for name, preset in EXTRA.items() if preset.tilt}}


def _depth_patch(points, view, table_z):
    """Return indices with a full 3x3 neighbourhood, depths and expected range in mm."""
    world = points/1000 + (0., 0., table_z)
    cam = (world-view.translation) @ view.rotation
    fx, fy, cx, cy = view.intrinsics
    h, w = view.depth.shape
    front = np.flatnonzero(cam[:, 2] > 0.)
    xy = cam[front, :2]/cam[front, 2, None] * (fx, fy) + (cx, cy)
    u, v = np.rint(xy).astype(int).T
    valid = (u > 0) & (u < w-1) & (v > 0) & (v < h-1)
    i, u, v = front[valid], u[valid], v[valid]
    patch = view.depth[v[:, None, None]+np.arange(-1, 2)[:, None],
                       u[:, None, None]+np.arange(-1, 2)]
    return i, patch*1000, cam[i, 2]*1000


def _depth_votes(points, samples, table_z, *, per_view=False):
    """Count unobstructed rays and repeat hits. A gap or occlusion is not free space."""
    free = np.zeros((len(samples)-1, len(points)), dtype=bool)
    hits = np.zeros_like(free)
    # The two vertical bursts share a viewpoint. Only count the final one.
    for row, sample in enumerate(samples[1:]):
        i, patch, z = _depth_patch(points, sample.view, table_z)
        hits[row, i] = np.abs(patch[:, 1, 1]-z) <= cad.VOXEL
        free[row, i] = (np.isfinite(patch) & (patch > z[:, None, None]+6.)).all(axis=(1, 2))
    return (free, hits) if per_view else (free.sum(axis=0), hits.sum(axis=0))


def _model_distances(part, points, table_z):
    local = points.copy()
    local[:, :2] = (local[:, :2]-part.center[:2]*1000) @ cad.rotation(part.yaw)
    local[:, 2] -= (part.center[2]-part.height-table_z)*1000
    pose = side_box.fitted_pose(part)
    mesh, _ = cad.model(part.code, pose) if pose else cad.model(part.code)
    distance = mesh.compute_distance(local.astype('f'), nthreads=1).numpy()
    return distance, cad.inside_part(part, points, table_z)


def _contact_counts(points, band, anchors, link):
    """Count direct contacts with the observed wall in each 3D component."""
    counts = np.zeros(len(points), dtype=int)
    if not band.any():
        return counts
    tree = cKDTree(points[band])
    links = tree.sparse_distance_matrix(tree, link, output_type='coo_matrix')
    count, labels = connected_components(links, directed=False)
    contacts = np.bincount(labels[anchors[band]], minlength=count)
    counts[band] = contacts[labels]
    return counts


def _side_continuation(points, distance, hits, side, bottom, top, *, verified=None):
    """Trace an oblique depth patch back into the measured wall of the same view.

    A fragment may be split from the wall solely by missing *overhead*
    depth. Use short 3D links, never the XY clustering that proposed the
    fragment. Do not grow through unsupported protrusions or across air.
    """
    mask = np.zeros(len(points), dtype=bool)
    if side is None or not 75 <= len(points) <= 4096:
        return mask
    near = side.query(points)[0]
    # Multiple views seeing a protrusion must agree with the supported
    # wall to within one voxel. Allow half a voxel of boundary quantisation.
    on_wall = (distance <= CORE) | ((near <= cad.VOXEL) & (distance <= CORE+cad.VOXEL/2))
    if verified is not None:
        on_wall |= verified
    band = ((distance <= SIDE_BAND) & (near <= SIDE_BAND) & (points[:, 2] >= bottom)
            & (points[:, 2] <= top) & ((hits < 2) | on_wall))
    if verified is None:
        # Without independent confirmation only bridge the immediate seam.
        band &= distance <= CORE + LINK
    # Multiple seam contacts at different heights rule out a lone bridge.
    seam = band & (distance <= CORE) & (near <= LINK)
    if seam.mean() < .20 or np.ptp(points[seam, 2]) < 5*cad.VOXEL:
        return mask
    contacts = _contact_counts(points, band, seam, LINK)
    # Keep the original immediate seam. Further extension requires multiple
    # contacts in that same component.
    return ((contacts > 0) & (distance <= CORE + LINK)) | (contacts >= 3)


def _supported_hits(points, samples, trees, hits, radius):
    """Number of distinct tilted hits with registered on-model support."""
    votes = np.zeros(len(points), dtype=int)
    for i, sample in enumerate(samples[1:]):
        tree = trees.get(OBLIQUE_IDS.get(sample.stage))
        if tree is not None:
            votes += hits[i] & (tree.query(points)[0] <= radius)
    return votes


def _floor_visible(points, samples, free, bottom, table_z):
    """Check that a clear ray actually ends on the supporting cloth."""
    visible = np.zeros(len(points), dtype=bool)
    for i, sample in enumerate(samples[1:]):
        view = sample.view
        ids = np.flatnonzero(free[i])
        if not len(ids) or not view.cloth.size:
            continue
        # free already requires the entire 3x3 depth patch to lie behind
        # the point. Check the colour and the world Z of its central pixel.
        world = points[ids]/1000 + (0., 0., table_z)
        cam = (world-view.translation) @ view.rotation
        fx, fy, cx, cy = view.intrinsics
        u, v = np.rint(cam[:, :2]/cam[:, 2, None]*(fx, fy)+(cx, cy)).astype(int).T
        ray = np.c_[(u-cx)/fx, (v-cy)/fy, np.ones(len(ids))]
        z = view.translation[2] + view.depth[v, u]*(ray @ view.rotation[2])
        visible[ids] |= view.cloth[v, u] & (np.abs((z-table_z)*1000-bottom) < 14.)
    return visible


def _surface_extension(points, distance, merged, samples, trees, rays, returns, bottom, top, table_z):
    """Only extend a verified surface, never an entire XY group or a chain."""
    result = np.zeros(len(points), dtype=bool)
    height_ok = (points[:, 2] >= bottom) & (points[:, 2] <= top)
    candidates = (~merged & height_ok & (distance <= SURFACE)
                  & rays.any(axis=0) & returns.any(axis=0))
    if not candidates.any() or len(points) > 4096:
        return result
    # Require a substantial core of observed duplicates, then compare every
    # return to that original core. Never use newly assigned points as seeds.
    near = trees['all'].query(points)[0]
    anchors = merged & height_ok & (distance <= CORE) & (near <= CORE)
    if anchors.sum() < 3 or anchors.mean() < .25:
        return result
    band = height_ok & (distance <= SURFACE) & (near <= SURFACE)
    # Do not let a separate object within the 20 mm search area supply
    # another valid component simply because it was clustered in XY.
    connected = _contact_counts(points, band, anchors, 2*LINK) >= 3
    ids = np.flatnonzero(candidates & connected)
    if not len(ids):
        return result
    gap = cKDTree(points[anchors]).query(points[ids], k=3)[0][:, -1]
    ids = ids[gap <= SURFACE]
    if not len(ids):
        return result
    hits = returns[:, ids]
    confirmed = _supported_hits(points[ids], samples, trees, hits, SURFACE) >= 2
    # A repeated, unsupported protrusion is not an edge echo. A single
    # green depth return needs an independent view of the floor behind it.
    single = hits.sum(axis=0) == 1
    if single.any():
        confirmed[single] = _floor_visible(points[ids[single]], samples,
                                           rays[:, ids[single]], bottom, table_z)
    result[ids] = confirmed
    return result


def _rim_duplicates(points, distance, merged, samples, trees, free, hits, top, height):
    """Resolve a quantization seam only against *already* merged surface points.

    Each return needs two different tilted depth hits backed by registered
    on-model foreground in those same views. Two other views, including an
    overhead view, must see through it. Do not grow the seam transitively.
    """
    result = np.zeros(len(points), dtype=bool)
    vertical = [i for i, s in enumerate(samples[1:]) if s.stage in ('finish', 'overhead480')]
    upper = (points[:, 2] >= top-.75*height) & (points[:, 2] <= top)
    edge = (~merged & upper & (distance > CORE) & (distance <= CORE+cad.VOXEL/2)
            & (free.sum(axis=0) >= 2) & free[vertical].any(axis=0) & (hits.sum(axis=0) >= 2))
    if not edge.any():
        return result
    anchors = points[merged & upper & (distance <= CORE)]
    anchors = anchors[trees['all'].query(anchors)[0] <= CORE]
    if not len(anchors):
        return result
    ids = np.flatnonzero(edge)
    ids = ids[cKDTree(anchors).query(points[ids])[0] <= cad.VOXEL/2]
    result[ids] = _supported_hits(points[ids], samples, trees, hits[:, ids], CORE) >= 2
    # A nearby unsupported return can be the tip of a distinct protrusion.
    # Retain the contact patch too, without turning it into another anchor.
    unknown = points[~(merged | result)]
    if len(unknown) and result.any():
        result[result] = cKDTree(unknown).query(points[result])[0] > CORE
    return result


def _residual(points, part, samples, table_z, trees, side=None, *, green=False):
    distance, inside = _model_distances(part, points, table_z)
    if not np.isfinite(distance).all():
        return points
    if inside.all():
        return points[:0]
    top = (part.center[2]-table_z)*1000
    bottom = top-part.height*1000
    # Expand the search for edge streaks, not the CAD tolerance of the part.
    # Require direct evidence at each point. Never propagate a merge along
    # a chain of fragments or absorb a repeatable protrusion by proximity.
    rays, returns = _depth_votes(points, samples, table_z, per_view=True)
    free, hits = rays.sum(axis=0), returns.sum(axis=0)
    through = ((free >= 2) & (hits < 2) & (distance <= MERGE_DISTANCE_MM)
               & (points[:, 2] >= bottom) & (points[:, 2] <= top+2*CORE))
    proof = getattr(part, 'consensus', {})
    votes = set(proof.get('votes', ())).intersection(s.stage for s in samples[3:-1])
    confirmed = len(votes) >= 2 and proof.get('upper_echo_support') and proof.get('upper_pass')
    ordinary = np.mean(inside | (distance <= SURFACE)) >= .65 and np.median(distance) <= CORE
    lateral = (side is not None and np.mean(distance <= SIDE_BAND) >= .70
               and np.median(distance) <= CORE+cad.VOXEL)
    near = trees['all'].query(points, distance_upper_bound=3*CORE)[0]
    # Evidence of contact with an observed surface or of an unsupported
    # depth streak is necessary. A parallel strip merely inside the search
    # band can be a real neighbour.
    anchor = (inside | (distance <= cad.VOXEL)) & (near <= CORE)
    if not ordinary or (np.mean(anchor) < .25 and np.mean(through) < .65):
        if lateral:
            verified = None
            if confirmed:
                verified = ((free >= 2) &
                            (_supported_hits(points, samples, trees, returns, SIDE_BAND) >= 2))
            linked = _side_continuation(points, distance, hits, side, bottom, top,
                                        verified=verified)
            if linked.any():
                return points[~(inside | linked | through)]
        # Detached depth streaks can be further than the surface fit band.
        # Keep every unsupported return, including single-point remnants.
        covered = inside | (through & (np.mean(through) >= .65))
        if green and confirmed and ordinary:
            # Even a mixed patch may contain direct re-observations of
            # the supported surface. Never expand this subset by proximity.
            covered |= anchor & (points[:, 2] >= bottom) & (points[:, 2] <= top)
        return points[~covered]
    duplicate = inside | (distance <= CORE)
    # Keep a repeatable protrusion outside the supported rim, even when
    # connected to a large patch of duplicate surface samples.
    duplicate[(~inside) & (distance > cad.VOXEL) & (near > CORE) & (hits >= 2)] = False
    rim = ((distance <= CORE+cad.VOXEL) & (near <= 2*CORE)
           & (points[:, 2] <= top+CORE) & ((free >= 1) | (near <= CORE)))
    # One hop from measured duplicates only. A rim seen through from one
    # other viewpoint must also touch this fragment and the wrist surface.
    edge = np.flatnonzero(~duplicate & (hits < 2) & (distance <= 2*CORE)
                          & (points[:, 2] >= bottom) & (points[:, 2] <= top+2*CORE)
                          & np.isfinite(near))
    if len(edge) and duplicate.any():
        gap = cKDTree(points[duplicate]).query(points[edge])[0]
        rim[edge] |= ((gap <= 3*cad.VOXEL) & (free[edge] >= 1)) | (
            (gap <= cad.VOXEL) & (near[edge] <= CORE+cad.VOXEL)
            & (distance[edge] <= CORE+cad.VOXEL/2) & (points[edge, 2] <= top))
    merged = duplicate | through | (rim & (hits < 2))
    if proof.get('upper_pass') and proof.get('upper_echo_support'):
        merged |= _rim_duplicates(points, distance, merged, samples, trees, rays, returns,
                                  top, part.height*1000)
    if green and confirmed:
        merged |= _surface_extension(points, distance, merged, samples, trees, rays, returns,
                                     bottom, top, table_z)
    return points[~merged]


def _filter_top_echo(points, part, samples, table_z, foreground):
    """Reject only a compact green depth echo contradicted by independent rays."""
    top = (part.center[2]-table_z)*1000
    above = points[:, 2] > top
    patch = points[above]
    if (not 1 <= len(patch) <= 6 or np.ptp(patch, axis=0).max() > 3*cad.VOXEL
            or np.any(patch[:, 2] <= top+2*CORE) or np.any(patch[:, 2] > top+3*CORE)
            or np.any(foreground.query(patch)[0] > CORE)):
        return points
    hull = footprint(part)[0]
    if any(cv2.pointPolygonTest(hull, tuple(p[:2]), True) < cad.VOXEL for p in patch):
        return points
    free, hits = _depth_votes(patch, samples, table_z, per_view=True)
    overhead = np.array([s.stage in ('finish', 'overhead480') for s in samples[1:]])
    if (hits.any(axis=1).sum() != 1 or not hits.any(axis=0).all()
            or not free[overhead].any(axis=0).all() or np.any(free[~overhead].sum(axis=0) < 2)):
        return points
    return points[~above]


def _noise_mask(points, part, samples, table_z, foreground, observations, *, green):
    """Reject single-view returns contradicted by both overhead and oblique depth.

    Require a known source and test each point separately. A free ray must
    survive both the original TF and the measured rigid correction. A hit
    in either projection, including the first vertical burst, vetoes removal.
    """
    remove = np.zeros(len(points), dtype=bool)
    if any(getattr(s, 'points', None) is None for s in samples):
        return remove
    top = (part.center[2]-table_z)*1000
    distance, _ = _model_distances(part, points, table_z)
    ids = np.flatnonzero((distance <= MERGE_DISTANCE_MM)
                         & (foreground.query(points)[0] <= MERGE_DISTANCE_MM)
                         & (points[:, 2] >= top-part.height*1000)
                         & (points[:, 2] <= top+MERGE_DISTANCE_MM))
    if not len(ids):
        return remove
    pts = points[ids]
    source = np.zeros((len(samples), len(pts)), dtype=bool)
    support = np.zeros_like(source)
    clear = np.zeros_like(source)
    for row, sample in enumerate(samples):
        # Side fragments are in registered coordinates. Green mask returns
        # retain their original coordinates, possibly from several views.
        alignment = getattr(sample, 'alignment', None)
        if alignment is None:
            if sample.stage not in ('start', 'finish'):
                return remove
            projections = [pts]
        else:
            rot, offset = alignment
            projections = [pts, (pts-offset) @ rot]
        if row not in observations:
            # Sample.scene() stores foreground first, followed by green returns.
            observations[row] = cKDTree(sample.scene())
        clear[row] = True
        for which, projected in enumerate(projections):
            i, patch, z = _depth_patch(projected, sample.view, table_z)
            diff = patch-z[:, None, None]
            gap, index = observations[row].query(projected, distance_upper_bound=cad.VOXEL)
            support[row] |= np.isfinite(gap)
            support[row, i] |= (np.abs(diff) <= cad.VOXEL).any(axis=(1, 2))
            through = np.zeros(len(pts), dtype=bool)
            through[i] = (np.isfinite(diff) & (diff > 6.)).all(axis=(1, 2))
            clear[row] &= through
            if (green and which == 0) or (not green and which == 1):
                # Match the generating voxel, even for mixed-view components.
                same = (gap[i] < 1.e-6) & ((index[i] >= len(sample.points)) == green)
                source[row, i] = same & (np.abs(diff[:, 1, 1]) <= cad.VOXEL)
        # A large correction at the source makes the two positions ambiguous.
        source[row] &= np.linalg.norm(projections[-1]-pts, axis=1) <= CORE
    overhead = [i for i, s in enumerate(samples) if s.stage in ('finish', 'overhead480')]
    tilted = [i for i, s in enumerate(samples) if s.stage in OBLIQUE_IDS]
    remove[ids] = (source.any(axis=0) & (support.sum(axis=0) == 1)
                   & clear[overhead].any(axis=0) & clear[tilted].any(axis=0))
    return remove


def collision_columns(points, reason, table_z):
    """Keep even isolated residuals. Do not reapply the original cluster size cutoff."""
    step = 2*cad.VOXEL
    while True:
        cells, indices = np.unique(np.floor(points[:, :2]/step), axis=0, return_inverse=True)
        if len(cells) <= 64:
            break
        # Bound MoveIt scene size using only unassigned points. Falling
        # back to the original fragment would reinsert the entire target.
        step *= 2
    for index in range(len(cells)):
        patch = points[indices.ravel() == index]
        lo = patch[:, :2].min(axis=0)-cad.VOXEL
        hi = patch[:, :2].max(axis=0)+cad.VOXEL
        height = (patch[:, 2].max()+cad.VOXEL)/1000
        # An axis-aligned, non-pickable column. Length is world X, width Y.
        yield Estimate(shape=RESIDUAL_BOX, box=(0.,)*4, reason=reason, height=height,
                       length=(hi[0]-lo[0])/1000, width=(hi[1]-lo[1])/1000,
                       center=np.r_[(lo+hi)/2000, table_z+height], num_points=len(patch))


def separate(estimates, samples, debug, table_z):
    """Run after the fixed-camera veto, identically in the live node and NPZ replay."""
    debug.pop('obstacle_report', None)
    debug.pop('noise_report', None)
    stages = [s.stage for s in samples]
    if ('registration_error' in debug or len(samples) < 5 or not debug.get('quality')
            or stages[:3] != ['start', 'left', 'right'] or stages[-1] != 'finish'
            or len(set(stages)) != len(stages) or 'cloud' not in debug or 'view_ids' not in debug):
        return estimates
    parts = [(e, footprint(e)[0]) for e in estimates if e.code in CATALOG]
    trees, observations = {}, {}
    result, reports, noise = [], [], []
    for obstacle in estimates:
        pts = getattr(obstacle, 'fragment_points', None)
        if (pts is None or obstacle.code or obstacle.ok or obstacle.reason not in FRAGMENTS
                or not len(pts) or not np.isfinite(pts).all()):
            result.append(obstacle)
            continue
        # Include rejected or lying parts in the ambiguity test, never as owners.
        owners = [e for e, hull in parts if touches_footprint(hull, pts[:, :2])]
        if len(owners) != 1:
            result.append(obstacle)
            continue
        part = owners[0]
        proof = getattr(part, 'consensus', {})
        if (not part.ok or part.shape != CATALOG[part.code].shape or not getattr(part, 'cad', None)
                or proof.get('note') or not set(stages[3:-1]).intersection(proof.get('votes', ()))):
            result.append(obstacle)
            continue
        key = id(part)
        if key not in trees:
            # Only the registered wrist foreground can supply rim support.
            end = debug.get('wrist_support_size')
            cloud = (debug['cloud'][:end] - [0., 0., table_z])*1000
            view_ids = debug['view_ids'][:end]
            region = (view_ids != 3) & (np.linalg.norm(
                cloud[:, :2]-1000*part.center[:2], axis=1) <= 500*np.hypot(part.width, part.length)+CORE)
            nearby, ids = cloud[region], view_ids[region]
            if len(nearby):
                d, _ = _model_distances(part, nearby, table_z)
                nearby, ids = nearby[d <= CORE], ids[d <= CORE]
            trees[key] = {i: cKDTree(nearby[ids == i]) for i in OBLIQUE_IDS.values() if np.any(ids == i)}
            if len(nearby):
                trees[key]['all'] = cKDTree(nearby)
        if 'all' not in trees[key]:
            result.append(obstacle)
            continue
        view = getattr(obstacle, 'side_view', None)
        side = trees[key].get(view) if view in (1, 2) and obstacle.reason == FRAGMENTS[0] else None
        green = obstacle.reason == 'raised green surface'
        remaining = _residual(pts, part, samples, table_z, trees[key], side, green=green)
        merged = len(pts)-len(remaining)
        echoes = 0
        label = {1: '왼쪽 측면', 2: '오른쪽 측면'}.get(view, '초록 경계' if green else '측면')
        if len(remaining) and proof.get('upper_pass') and proof.get('upper_echo_support'):
            before = len(remaining)
            if green and merged:
                remaining = _filter_top_echo(remaining, part, samples, table_z, trees[key]['all'])
                echoes = before-len(remaining)
            if len(remaining):
                discard = _noise_mask(remaining, part, samples, table_z, trees[key]['all'],
                                      observations, green=green)
                remaining = remaining[~discard]
            noise.append(f'{part.code} {label} {before}점 중 {before-len(remaining)}점 제외, '
                         f'{len(remaining)}점 유지')
        columns = []
        echo_note = f'상부 단일 시점 노이즈 {echoes}점, ' if echoes else ''
        status = (f'잔여 {len(remaining)}점 → 충돌 {len(columns)}칸' if columns
                  else '전체 제외 · 별도 충돌 없음')
        reports.append(f'{part.code} {label} {merged}점 병합 제외, '
                       f'{echo_note}{status}')
    if noise:
        debug['noise_report'] = '잔여 노이즈 검사 · ' + ' / '.join(noise)
    if reports:
        debug['obstacle_report'] = f'파지 주변 정리 · 표면·측면 {MERGE_DISTANCE_MM:g} mm 이내 · ' + ' / '.join(reports)
    return result

def separate_for_replay(estimates, samples, debug, table_z):
    result = separate(estimates, samples, debug, table_z)

    filtered = [
        e for e in result
        if not (
            not e.code
            and not e.ok
            and (
                e.reason in FRAGMENTS
                or e.shape == RESIDUAL_BOX
            )
        )
    ]

    debug['excluded_residual_count'] = (
        len(result) - len(filtered)
    )

    return filtered
