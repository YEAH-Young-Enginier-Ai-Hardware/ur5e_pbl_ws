"""Post-registration obstacle handling. No camera or robot required."""
from types import SimpleNamespace

import numpy as np
import pytest

from pbl_perception import cad, grasp_obstacles as go, multiview as mv
from pbl_perception.catalog import RESIDUAL_BOX
from pbl_perception.geometry import Estimate, Params


P = Params(table_z=-.015)


@pytest.fixture
def scene():
    part = Estimate('cylinder', (0.,)*4, ok=True, code='C3', center=np.array([.610, 0., .095]),
                    length=.072, width=.072, height=.110)
    part.cad = [object()]
    part.consensus = dict(votes=['tilt30'], note='')
    angle = np.linspace(-.5, .5, 101)
    pts = np.c_[610+36*np.cos(angle), 36*np.sin(angle), np.linspace(40, 100, len(angle))]
    debug = dict(quality='stable', cloud=pts/1000+[0., 0., P.table_z], view_ids=np.zeros(len(pts)))
    samples = []
    for stage in ('start', 'left', 'right', 'tilt30', 'finish'):
        view = cad.View(np.zeros((128, 128)), (200., 200., 64., 64.),
                        np.diag([1., -1., -1.]), np.array([.61, 0., .5]))
        samples.append(SimpleNamespace(stage=stage, view=view))
    return part, pts, debug, samples


@pytest.fixture
def mixed_noise(scene):
    part, _, debug, inputs = scene
    part.consensus.update(upper_pass=True, upper_echo_support=True)
    samples = [mv.Sample(s.view, np.empty((0, 3)), (), 0, stage=s.stage) for s in inputs]
    for s in samples[1:-1]:
        s.alignment = (np.eye(3), np.zeros(3))
    # Same component, different evidence. Right sees both returns. Left
    # and finish see through the first one. Left confirms the second one.
    patch = np.array([[656., 0., 70.], [656., 18., 70.]])
    samples[2].excluded = [patch]
    samples[2].view.depth[[64, 56], 85] = .445
    samples[1].view.depth[:] = samples[-1].view.depth[:] = .515
    samples[1].view.depth[56, 85] = .445
    return part, patch, debug, samples


@pytest.mark.parametrize('green', [True, False])
def test_noise_is_pointwise_even_when_no_surface_points_merged(mixed_noise, green):
    part, patch, debug, samples = mixed_noise
    if not green:
        samples[2].excluded = []
        samples[2].points = patch - [1., 0., 0.]
        samples[2].alignment = (np.eye(3), np.array([1., 0., 0.]))
        samples[2].view.depth[[64, 56], 84] = .445
    fragment = cad.obstacle(patch, P, go.FRAGMENTS[int(green)])
    result = go.separate([part, fragment], samples, debug, P.table_z)
    assert len(result) == 2 and result[0] is part
    cell = result[1]
    assert cell.shape == RESIDUAL_BOX and cell.num_points == 1
    np.testing.assert_allclose(cell.center, [.656, .018, .057])
    assert '2점 중 1점 제외, 1점 유지' in debug['noise_report']
    assert '0점 병합' in debug['obstacle_report']
    np.testing.assert_array_equal(fragment.fragment_points, patch)
    # Do not carry the previous decision into an incomplete scan.
    assert go.separate([part, fragment], samples[:-1], debug, P.table_z)[1] is fragment
    assert 'noise_report' not in debug


@pytest.mark.parametrize('case', ['repeat_start', 'neighbour', 'hole', 'occluded', 'no_side',
                                  'no_source', 'no_alignment', 'large_shift', 'corrected_hit',
                                  'outside', 'uncertain_owner', 'near_voxel', 'no_source_depth'])
def test_noise_filter_preserves_unproven_returns(mixed_noise, case):
    part, patch, debug, samples = mixed_noise
    if case == 'repeat_start':
        samples[0].view.depth[64, 85] = .445
    elif case == 'neighbour':
        samples[3].view.depth[63, 86] = .445
    elif case == 'hole':
        samples[-1].view.depth[65, 86] = np.nan
    elif case == 'occluded':
        samples[-1].view.depth[64, 85] = .430
    elif case == 'no_side':
        samples[1].view.depth[64, 85] = 0.
    elif case == 'no_source':
        samples[2].excluded = []
    elif case == 'no_alignment':
        samples[1].alignment = None
    elif case == 'large_shift':
        samples[2].alignment = (np.eye(3), np.array([5., 0., 0.]))
    elif case == 'corrected_hit':
        samples[1].alignment = (np.eye(3), np.array([10., 0., 0.]))
        samples[1].view.depth[64, 80] = .445
    elif case == 'outside':
        patch[0, 0] = 668.
        samples[2].view.depth[64, 90] = .445
    elif case == 'uncertain_owner':
        part.consensus['upper_echo_support'] = False
    elif case == 'near_voxel':
        samples[3].points = patch[:1] + [0., 1., 0.]
    elif case == 'no_source_depth':
        samples[2].view.depth[64, 85] = 0.
    fragment = cad.obstacle(patch, P, go.FRAGMENTS[1])
    assert go.separate([part, fragment], samples, debug, P.table_z)[1] is fragment


@pytest.mark.parametrize('case', ['verified', 'no_vertical', 'repeat', 'no_side', 'outside', 'too_high',
                                  'no_upper', 'other_surface', 'missing', 'wide_only'])
def test_sparse_echo_needs_independent_clear_views_and_supported_owner(scene, case):
    part, pts, debug, samples = scene
    part.consensus['upper_pass'] = case != 'no_upper'
    part.consensus['upper_echo_support'] = case != 'wide_only'
    part.height, part.center[2] = .107, .092
    echo = np.array([[610., 0., 116.]])
    if case == 'outside':
        echo[0, 0] += 37.
    if case == 'too_high':
        echo[0, 2] += 4.
    # An observed top at 113 mm within 4 mm of the STL. Only the tilted
    # view returns the higher point, with three clear views through it.
    debug['cloud'] = np.vstack([debug['cloud'], echo/1000+[0., 0., P.table_z-.003]])
    debug['view_ids'] = np.r_[debug['view_ids'], 0]
    for sample in samples[1:]:
        sample.view.depth[:] = .408
    samples[3].view.depth[:] = .399
    if case == 'no_vertical':
        samples[-1].view.depth[:] = 0.
    if case == 'repeat':
        samples[2].view.depth[:] = .399
    if case == 'no_side':
        samples[1].view.depth[:] = np.nan
    if case == 'missing':
        samples[3].view.depth[:] = 0.
    reason = 'unconfirmed side surface' if case == 'other_surface' else 'raised green surface'
    obstacle = cad.obstacle(np.vstack([pts, echo]), P, reason)
    result = go.separate([part, obstacle], samples, debug, P.table_z)
    assert (len(result) == 1) == (case == 'verified')
    if case == 'verified':
        assert '단일 시점 노이즈 1점' in debug['obstacle_report']


@pytest.mark.parametrize('reason', go.FRAGMENTS)
def test_duplicate_only_does_not_change_part(scene, reason):
    part, pts, debug, samples = scene
    result = go.separate([part, cad.obstacle(pts, P, reason)], samples, debug, P.table_z)
    assert len(result) == 1 and result[0] is part and part.ok
    assert 'C3' in debug['obstacle_report']


@pytest.mark.parametrize('reason', go.FRAGMENTS)
def test_contained_fragment_is_removed_even_far_from_the_rim(scene, reason):
    part, _, debug, samples = scene
    pts = np.array([[610., 0., 50.], [620., -3., 90.]])
    result = go.separate([part, cad.obstacle(pts, P, reason)], samples, debug, P.table_z)
    assert result == [part]
    assert '전체 제외' in debug['obstacle_report']
    outside = [[655., 0., 50.], [610., 0., 126.]]
    mixed = cad.obstacle(np.vstack((pts, outside)), P, reason)
    result = go.separate([part, mixed], samples, debug, P.table_z)
    assert sorted(o.num_points for o in result[1:]) == [1, 1]
    assert all(o.shape == RESIDUAL_BOX for o in result[1:])


def test_many_residual_cells_keep_only_outside_points(scene):
    part, _, debug, samples = scene
    x, y = np.meshgrid(np.arange(650., 700., 4.), np.arange(-20., 20., 4.))
    outside = np.c_[x.ravel(), y.ravel(), np.full(x.size, 60.)]
    mixed = cad.obstacle(np.vstack(([610., 0., 80.], outside)), P, go.FRAGMENTS[1])
    cells = go.separate([part, mixed], samples, debug, P.table_z)[1:]
    assert 1 < len(cells) <= 64 and sum(cell.num_points for cell in cells) == len(outside)
    assert all(cell.shape == RESIDUAL_BOX and cell.center[0] > .64 for cell in cells)


@pytest.mark.parametrize('problem', ['rejected', 'side', 'no_vote', 'conflict', 'two_parts',
                                     'incomplete', 'unstable', 'no_support', 'display_only', 'other_fragment'])
def test_no_confident_unique_owner_keeps_original_obstacle(scene, problem):
    part, pts, debug, samples = scene
    parts = [part]
    reason = go.FRAGMENTS[0]
    if problem == 'rejected':
        part.ok = False
    elif problem == 'side':
        part.shape = 'hex_side'
    elif problem == 'no_vote':
        part.consensus['votes'] = []
    elif problem == 'conflict':
        part.consensus['note'] = 'conflicting observations'
    elif problem == 'two_parts':
        parts.append(Estimate('box', (0.,)*4, code='B4', center=np.array([.69, 0., .055]),
                              length=.066, width=.066))
    elif problem == 'incomplete':
        samples.pop()
    elif problem == 'unstable':
        debug['registration_error'] = 'scene change'
    elif problem == 'no_support':
        debug['view_ids'][:] = 3
    elif problem == 'display_only':
        debug['view_ids'][:] = 4
        debug['wrist_support_size'] = 0
    else:
        reason = 'unstable fragment'
    obstacle = cad.obstacle(pts, P, reason)
    assert go.separate(parts+[obstacle], samples, debug, P.table_z)[-1] is obstacle


def test_parallel_strip_and_isolated_point_survive(scene):
    part, pts, debug, samples = scene
    strip = cad.obstacle(pts+[3., 0., 0.], P, go.FRAGMENTS[1])
    mixed = cad.obstacle(np.vstack([pts, [659., 0., 35.]]), P, go.FRAGMENTS[1])
    _, original, cell = go.separate([part, strip, mixed], samples, debug, P.table_z)
    assert original is strip
    assert cell.shape == RESIDUAL_BOX and not cell.ok and not cell.code
    assert cell.num_points == 1 and cell.height == pytest.approx(.037)
    assert (cell.length, cell.width) == pytest.approx((.004, .004))
    assert cell.center == pytest.approx((.659, 0., .022))


def test_edge_tail_requires_two_clear_views_and_no_repeated_hit(scene):
    part, pts, debug, samples = scene
    mixed = cad.obstacle(np.vstack([pts, [654., 0., 35.]]), P, go.FRAGMENTS[0])

    def residual():
        return go.separate([part, mixed], samples, debug, P.table_z)[1:]

    assert len(residual()) == 1  # no valid depth
    for sample in (samples[0], samples[-1]):
        sample.view.depth[:] = .515
    assert len(residual()) == 1  # start and finish share the same viewpoint
    samples[1].view.depth[:] = .515
    assert not residual()
    for sample in samples[2:4]:
        sample.view.depth[:] = .480
    assert len(residual()) == 1


def side_patch(pts):
    # Three strips of a continuous side wall. Only the innermost strip
    # touches the same-view foreground. Median STL distance exceeds 4 mm.
    radial = (pts-[610., 0., 0.])/36
    radial[:, 2] = 0.
    return np.vstack([pts+radial*d for d in (2.3, 4.3, 6.2)])


@pytest.mark.parametrize('view', [1, 2])
def test_overhead_cutoff_can_rejoin_same_view_wall(scene, view):
    part, pts, debug, samples = scene
    debug['view_ids'][:] = view
    fragment = cad.obstacle(side_patch(pts), P, go.FRAGMENTS[0])
    fragment.side_view = view
    result = go.separate([part, fragment], samples, debug, P.table_z)
    assert len(result) == 1 and result[0] is part
    assert '303점 병합' in debug['obstacle_report']


@pytest.mark.parametrize('kind', ['other_view', 'mixed', 'gap', 'cloth', 'short_contact'])
def test_side_relaxation_requires_same_contiguous_surface(scene, kind):
    part, pts, debug, samples = scene
    debug['view_ids'][:] = 2 if kind == 'other_view' else 1
    patch = side_patch(pts)
    if kind == 'gap':
        patch = patch[101:]
    if kind == 'short_contact':
        patch[:, 2] = 70.
        debug['cloud'][:, 2] = .070+P.table_z
    fragment = cad.obstacle(patch, P, go.FRAGMENTS[int(kind == 'cloth')])
    if kind != 'mixed':
        fragment.side_view = 1
    result = go.separate([part, fragment], samples, debug, P.table_z)
    assert result[-1] is fragment


def test_gap_above_and_beyond_wall_remain_obstacles(scene):
    part, pts, debug, samples = scene
    debug['view_ids'][:] = 1
    # Within the band but disconnected, outside the band, above the top.
    patch = np.vstack([side_patch(pts), [651., 0., 18.], [654., 0., 70.], [646., 0., 114.]])
    fragment = cad.obstacle(patch, P, go.FRAGMENTS[0])
    fragment.side_view = 1
    result = go.separate([part, fragment], samples, debug, P.table_z)
    assert sum(o.num_points for o in result[1:]) == 3
    assert all(o.shape == RESIDUAL_BOX and not o.ok for o in result[1:])


def test_repeated_protrusion_cannot_be_absorbed_by_connected_patch(scene):
    _, pts, _, _ = scene
    patch = side_patch(pts)
    hits = np.zeros(len(patch), dtype=int)
    hits[-len(pts):] = 2
    distances = np.repeat([2.3, 4.3, 6.2], len(pts))
    mask = go._side_continuation(patch, distances, hits, go.cKDTree(pts), 0., 110.)
    assert mask[:2*len(pts)].all() and not mask[2*len(pts):].any()


@pytest.mark.parametrize('case', [
    'verified', 'no_anchor', 'one_support', 'wrong_views', 'missing_depth',
    'missing_vertical', 'low', 'chain', 'wide_match_only', 'protrusion', 'separate',
])
def test_only_subvoxel_seam_with_independent_depth_evidence_is_merged(scene, case):
    part, pts, debug, samples = scene
    part.consensus.update(upper_pass=True, upper_echo_support=case != 'wide_match_only')
    z = 15. if case == 'low' else 90.
    # A rim return 0.4 mm outside the surface band touches an already
    # merged sample. Left and right views both see the same wall here.
    patch = [[650.4, 0., z]]
    if case != 'no_anchor':
        patch.append([649.6, 0., z])
    if case == 'chain':
        patch.append([650.9, 0., z])  # no direct link to the anchor
    if case == 'protrusion':
        patch.append([653., 0., z])
    if case == 'separate':
        patch.append([665., 0., z])
    support = np.array([[648., 0., z]]*2)/1000+[0., 0., P.table_z]
    debug['cloud'] = np.vstack([debug['cloud'], support])
    ids = {'one_support': [1, 1], 'wrong_views': [3, 4]}.get(case, [1, 2])
    debug['view_ids'] = np.r_[debug['view_ids'], ids]
    for s in samples[1:3]:
        s.view.depth[:] = .515-z/1000
    samples[3].view.depth[:] = .515
    samples[4].view.depth[:] = .515
    if case == 'missing_depth':
        samples[3].view.depth[:] = np.nan
    if case == 'missing_vertical':
        samples[4].view.depth[:] = 0.
    obstacle = cad.obstacle(np.vstack([pts, patch]), P, go.FRAGMENTS[1])
    first, *cells = go.separate([part, obstacle], samples, debug, P.table_z)
    assert first is part and part.ok
    if case == 'verified':
        assert not cells and '전체 제외' in debug['obstacle_report']
    else:
        expected = 2 if case in ('protrusion', 'chain') else 1
        assert sum(cell.num_points for cell in cells) == expected
        assert all(cell.shape == RESIDUAL_BOX and not cell.ok for cell in cells)
        assert f'잔여 {expected}점' in debug['obstacle_report']
        if case == 'separate':
            assert cells[0].center[0] == pytest.approx(.665)


def test_side_merge_has_a_hard_20_mm_limit_and_needs_wall_contacts(scene):
    _, pts, _, _ = scene
    assert go.SIDE_BAND == go.SURFACE == 20.
    # A continuous side patch, a detached point, and a sample beyond the limit.
    strip = np.c_[646.+np.arange(2., 21., 2.), np.zeros(10), np.full(10, 70.)]
    patch = np.vstack([pts, strip, [666.1, 0., 70.], [658., 0., 50.]])
    distance = np.r_[np.zeros(len(pts)), np.arange(2., 21., 2.), 20.1, 12.]
    hits = np.ones(len(patch), dtype=int)
    supported = np.ones(len(patch), dtype=bool)
    merged = go._side_continuation(patch, distance, hits, go.cKDTree(pts), 0., 110.,
                                   verified=supported)
    assert merged[:-2].all() and not merged[-2:].any()
    # A gap cannot be bridged by the wider matching tolerance.
    shorter = go._side_continuation(patch, distance, hits, go.cKDTree(pts), 0., 110.)
    assert not shorter[-3]


def test_existing_short_seam_keeps_original_join_without_growing_a_long_branch(scene):
    _, pts, _, _ = scene
    # A detached component of the same patch has only one contact with
    # measured foreground. Only the first link off that contact is supported.
    sample = np.array([646., -5., 25.])
    patch = np.vstack([pts, sample, sample+[2., 0., 0.], sample+[4., 0., 0.]])
    side = go.cKDTree(np.vstack([pts, sample]))
    merged = go._side_continuation(
        patch, np.r_[np.zeros(len(pts)), 2.5, 4.5, 6.7], np.ones(len(patch)), side,
        0., 110., verified=np.zeros(len(patch), dtype=bool))
    assert merged[-3:].tolist() == [True, True, False]


@pytest.mark.parametrize('case', ['verified', 'detached', 'no_cloth', 'wrong_height',
                                  'no_free_ray', 'other_part', 'one_vote', 'repeated'])
def test_extended_surface_needs_confirmation_and_keeps_other_returns(scene, case):
    from copy import deepcopy
    part, pts, debug, samples = scene
    samples.insert(-1, deepcopy(samples[-1]))
    samples[-2].stage = 'tilt45'
    part.consensus.update(upper_pass=True, upper_echo_support=True)
    if case != 'one_vote':
        part.consensus['votes'].append('tilt45')
    # The last point lies 12 mm outside the nominal wall. The final
    # vertical image observes the supporting cloth behind this return.
    z = 70.
    samples[1].view.depth[:] = .515-z/1000
    if case == 'repeated':
        samples[2].view.depth[:] = .515-z/1000
    view = samples[-1].view
    view.depth[:] = {'wrong_height': .49, 'no_free_ray': 0.}.get(case, .515)
    view.cloth = np.full_like(view.depth, case != 'no_cloth', dtype=bool)
    patch = [[658., 0., z]]
    if case != 'detached':
        patch.extend([[650., 0., z], [654., 0., z]])
    if case == 'other_part':
        # Second footprint falls outside the displayed 20 mm group but in
        # the 30 mm ambiguity guard. It still prevents ownership.
        other = deepcopy(part)
        other.center[0] = .720
    fragment = cad.obstacle(np.vstack([pts, patch]), P, go.FRAGMENTS[1])
    owners = [part, other] if case == 'other_part' else [part]
    result = go.separate([*owners, fragment], samples, debug, P.table_z)
    if case == 'verified':
        assert len(result) == 1 and result[0] is part
        assert '20 mm' in debug['obstacle_report'] and '전체 제외' in debug['obstacle_report']
    elif case == 'other_part':
        assert result[-1] is fragment
    else:
        assert any(o.shape == RESIDUAL_BOX and o.center[0] == pytest.approx(.658)
                   for o in result)
