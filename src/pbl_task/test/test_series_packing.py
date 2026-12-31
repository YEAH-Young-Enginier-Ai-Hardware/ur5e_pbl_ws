"""Single-pallet geometry at the compact spacing and support boundaries."""
from dataclasses import replace

import pytest

from pbl_perception import side_box
from pbl_perception.catalog import CATALOG
from pbl_task import ba_tip, gripper, series_packing as sp, vertical_packing as vp
from pbl_task.packing import Item, Pallet, Placement


def deck():
    board = Pallet(.19, .49, .30, .50, top=.025, fingers=ba_tip, carry_support=sp.MIN_CARRY)
    board.MARGIN, board.GAP = .006, .010
    return board


def square(width, height=.04, label='N'):
    return Item('box', label, width, width, height, gripper.OPEN_ANGLE, .021)


def site(board, width, x=.34, y=.40, closing='y'):
    r = width/2
    return Placement(x, y, closing, board.top, 1, 1., (x-r, y-r, x+r, y+r))


@pytest.mark.parametrize('centered', [False, True])
def test_balance_real_height_before_footprint_and_keep_alternates(centered):
    board = deck()
    board.centered_60 = centered
    board.add('low', 'H', site(board, .064, x=.25), .04)
    board.add('exact', 'H', site(board, .060, x=.43), .09)
    item = square(.060)
    low = sp.choose(board, item)
    assert low.on == ['low']
    other = sp.choose(board, item, skip=[(.25, .4, c) for c in ('x', 'y')])
    assert other.on == ['exact']
    assert sp.choose(board, item, preferred=other) == other
    board.add('second', 'N', low, .04)
    # Two short parts are still lower than one 90 mm part.
    third = sp.choose(board, item)
    assert third.on == ['second']
    board.add('third', 'N', third, .04)
    assert sp.choose(board, item).on == ['exact']


def test_centered_60_exact_boundary_for_supply_and_buffer_without_changing_carry():
    board = deck()
    board.add('base', 'H', site(board, .060), .040)
    item = replace(square(.050), along_other=.100)
    assert sp.choose(board, item) is None
    board.centered_60 = True
    area, spot = sp.route(board, item, lambda area: None, 5)
    assert area == 'pallet' and spot.layer == 2 and spot.on == ['base']
    assert (spot.x, spot.y, spot.support) == pytest.approx((.34, .40, .60))
    assert sp.next_buffer(board, [item], 5, final=True) == (item, spot)
    assert sp.choose(board, replace(item, along_other=.101)) is None
    assert not sp._fits(board, item, replace(spot, x=spot.x+.001))
    assert sp.choose(board, replace(item, label='F')) is None
    board.add('cap', 'N', spot, item.height)
    assert sp.choose(board, square(.04), upper=True) is None
    board.centered_60 = False
    assert sp.choose(board, square(.04), upper=True) is None


def test_centered_60_favours_normal_support_when_both_centres_fit():
    board = deck()
    board.centered_60 = True
    board.add('narrow', 'H', site(board, .048, x=.25), .04)
    board.add('wide', 'H', site(board, .080, x=.43), .04)
    item = square(.06)
    assert sp.choose(board, item).on == ['wide']
    skip = [(.43, .4, closing) for closing in ('x', 'y')]
    assert sp.choose(board, item, skip).support == pytest.approx(.64)


def test_centered_60_keeps_shift_clearance_and_label_checks():
    board = deck()
    board.centered_60 = True
    board.add('base', 'H', site(board, .060), .040)
    # Exactly 60% at centre, less than 60% after a 3 mm shift along Y.
    assert sp.choose(board, replace(square(.060), along_other=.100)) is None
    assert sp.choose(board, square(.075)).support == pytest.approx(.64)
    assert sp.choose(board, square(.050, label='H'), upper=True) is None
    assert sp.choose(board, square(.050, label='?'), upper=True) is None
    board.add('neighbour', 'F', site(board, .040, x=.403), .090)
    assert sp.choose(board, square(.075)) is None


def test_centered_60_uses_small_part_instead_of_reserving_broad_top():
    board = deck()
    board.add('base', 'H', site(board, .080), .040)
    item = square(.05)
    assert sp.route(board, item, lambda area: True, 5)[0] == 'N'
    board.centered_60 = True
    assert sp.route(board, item, lambda area: True, 5)[0] == 'pallet'
    board.centered_60 = False
    assert sp.route(board, item, lambda area: True, 5)[0] == 'N'


def test_two_rows_of_four_exact_fit_without_rounding_edges_to_cells():
    board = deck()
    # 2 x 5 mm margin + 4 x 67.25 mm footprint + 3 x 7 mm gap = 300 mm
    item = square(.06725, label='H')
    for k in range(8):
        target = sp.choose(board, item)
        assert target and target.layer == 1
        assert vp.descent_gap(board, item, target) >= .007 - 1e-8
        assert min(target.box[0]-board.x_min, board.x_max-target.box[2],
                   target.box[1]-board.y_min, board.y_max-target.box[3]) >= .005 - 1e-8
        board.add(f'box#{k}', 'H', target, item.height)
    assert not board.check()
    assert sp.choose(board, item) is None
    assert (board.MARGIN, board.GAP) == (.006, .010)


def test_adjacent_boxes_still_need_open_fingers_and_seven_mm():
    board = deck()
    part = square(.060)
    board.add('base', 'H', site(board, .060), .040)
    assert not sp._fits(board, part, site(board, .060, x=.4069))
    assert sp._fits(board, part, site(board, .060, x=.407))
    assert not sp._fits(board, part, site(board, .060, x=.407, closing='x'))


def test_low_top_can_use_verified_82_percent_support_but_tall_top_cannot():
    board = deck()
    board.add('bottom', 'H', site(board, .060), .040)
    middle = sp.choose(board, square(.066), upper=True)
    assert middle.support == pytest.approx((60/66)**2)
    board.add('middle', 'N', middle, .040)
    assert sp.choose(board, square(.050), upper=True).layer == 3
    assert sp.choose(board, square(.050, .060), upper=True) is None
    # Recheck actual contact even if an old grid record overestimated the fraction.
    middle.support = .98
    assert sp.choose(board, square(.050, .060), upper=True) is None


@pytest.mark.parametrize('base, incoming', [('F', 'N'), ('?', 'F'), ('N', '?'), ('H', 'H')])
def test_compact_search_keeps_label_rules(base, incoming):
    board = deck()
    board.add('bottom', base, site(board, .080), .040)
    assert sp.choose(board, square(.050, label=incoming), upper=True) is None


def test_overhang_cannot_project_onto_a_lower_fragile_part():
    board = deck()
    board.add('support', 'H', site(board, .076), .100)
    item = Item('box', 'N', .050, .092, .04, gripper.OPEN_ANGLE, .021)
    target = sp.choose(board, item, upper=True)
    assert target.box[0] == pytest.approx(.294) and target.support > .82
    # The F is 60 mm below the contact plane, but underneath 1 mm of the overhang.
    board.add('fragile', 'F', site(board, .070, x=.260), .040)
    assert not sp._fits(board, item, target)
    other = sp.choose(board, item, upper=True, preferred=target)
    assert other is None or other.box[0] >= .295


def test_unstable_or_inadequate_contact_is_rejected():
    board = deck()
    board.add('C1#1', 'H', site(board, .050), .080, 'cylinder')
    assert sp.choose(board, replace(square(.050, .080), shape='cylinder'), upper=True) is None
    assert sp.choose(board, square(.070), upper=True) is None


def test_revalidate_an_interior_grid_destination_after_buffer_planning():
    board = deck()
    item = square(.060, label='H')
    centre = vp.near(board, item, .34, .40)
    assert centre and sp.choose(board, item) != centre
    assert sp.choose(board, item, preferred=centre) == centre
    board.add('blocker', 'F', centre, .040)
    assert sp.choose(board, item, preferred=centre).box != centre.box


@pytest.mark.parametrize('missing', ['H', 'N'])
def test_fragile_requires_both_pallet_counts_even_for_final_or_preferred_moves(missing):
    board = deck()
    labels = 'H'*(5 - (missing == 'H')) + 'N'*(12 - (missing == 'N'))
    for i, label in enumerate(labels):
        item = square(.050, label=label)
        board.add(f'base#{i}', label, sp.choose(board, item), item.height)
    fragile = replace(square(.050, label='F'), name='fragile')
    last = replace(square(.050, label=missing), name='last')
    spot = sp.choose(board, last)
    assert not sp.fragile_ready(board)
    assert sp.choose(board, fragile, preferred=spot) is None
    assert sp.route(board, fragile, lambda area: spot, 5) == ('F', spot)
    assert sp.route(board, fragile, lambda area: spot if area == 'N' else None, 5) == ('N', spot)
    assert sp.route(board, fragile, lambda area: None, 5) == (None, None)
    for final in (False, True):
        assert sp.next_buffer(board, [fragile], 5, final=final) is None
        assert sp.next_buffer(board, [fragile, last], 5, final=final)[0] == last
    assert not sp.fragile_ready(board)
    board.add(last.name, missing, spot, last.height)
    assert sp.fragile_ready(board)
    assert sp.route(board, fragile, lambda area: spot, 5)[0] == 'pallet'
    assert sp.next_buffer(board, [fragile], 5)[0] == fragile


def test_early_normal_uses_temporary_space_or_waits_even_during_final_drain():
    board = deck()
    normal = square(.060)
    floor = vp.near(board, normal, .34, .40)
    assert floor and sp.choose(board, normal, preferred=floor) is None
    assert sp.route(board, normal, lambda area: floor, 5) == ('N', floor)
    assert sp.route(board, normal, lambda area: floor if area == 'F' else None, 5) == ('F', floor)
    assert sp.route(board, normal, lambda area: None, 5) == (None, None)
    assert sp.next_buffer(board, [normal], 5, final=True) is None


def test_normal_floor_requires_five_actual_heavy_bases_including_buffer_transfers():
    board = deck()
    heavy = square(.050, label='H')
    for i in range(4):
        board.add(f'B1#{i}', 'H', sp.choose(board, heavy), heavy.height)
    # A previously recorded normal hexagon does not count towards H.
    board.add('H1#4', 'N', sp.choose(board, heavy), heavy.height)
    assert sp.heavy_on_deck(board) == 4
    normal = replace(square(.072), name='large')
    assert sp.choose(board, normal) is None
    assert sp.next_buffer(board, [normal], 5, final=True) is None
    item, spot = sp.next_buffer(board, [normal, heavy], 5, final=True)
    assert item == heavy and spot.layer == 1
    assert sp.heavy_on_deck(board) == 4 and sp.choose(board, normal, preferred=spot) is None
    board.add(item.name, item.label, spot, item.height)
    assert sp.heavy_on_deck(board) == 5
    assert sp.next_buffer(board, [normal], 5, final=True)[1].layer == 1
    assert sp.choose(board, normal, upper=True) is None
    assert sp.choose(board, square(.050)).layer == 2


def test_normal_cannot_fall_back_to_floor_when_descent_to_only_support_is_blocked():
    board = deck()
    board.add('base', 'H', site(board, .060), .040)
    part = square(.060)
    spot = sp.choose(board, part)
    assert spot.layer == 2
    skip = [(spot.x, spot.y, closing) for closing in ('x', 'y')]
    assert sp.choose(board, part, skip, preferred=spot) is None


def heavy_deck(count=5):
    board = deck()
    heavy = square(.065, label='H')
    for i in range(count):
        board.add(f'base#{i}', 'H', sp.choose(board, heavy), heavy.height)
    return board


def test_lower_support_only_for_low_caps_after_five_heavies():
    item = square(.072)
    assert sp.choose(heavy_deck(4), item, upper=True) is None
    board = deck()
    for i, (x, y) in enumerate([(.34, .40), (.23, .34), (.23, .46), (.45, .34), (.45, .46)]):
        board.add(f'base#{i}', 'H', site(board, .065, x, y), .04)
    target = sp.choose(board, item, upper=True)
    assert target.support == pytest.approx((65/72)**2)
    assert not vp.verified_support(board, item, target)
    assert sp.choose(board, square(.073), upper=True) is None
    assert sp.choose(board, square(.072, .09), upper=True) is None
    assert sp.choose(board, square(.072, label='F'), upper=True) is None
    board.add('cap', 'N', target, item.height)
    assert board.no_stack[board.footprint(target, item.shape)[:2]].any()


def test_lower_support_still_checks_shift_and_rejects_a_second_layer_on_it():
    board = deck()
    board.add('base', 'H', site(board, .065), .04)
    item = square(.065)

    def offset(dx):
        return replace(site(board, .065, x=.34+dx, y=.402),
                       layer=2, on=['base'], base=board.top+.04)

    cap = offset(.0095)
    assert not vp.verified_support(board, item, cap)
    assert sp._fits(board, item, cap, fallback=True)
    assert cap.support > .82
    assert not sp._fits(board, item, offset(.010), fallback=True)
    board.add('cap', 'N', cap, item.height)
    assert sp.choose(board, square(.050), upper=True) is None


def test_one_broad_normal_base_after_fifth_heavy_even_when_upper_available():
    board = heavy_deck(4)
    normal = square(.060)
    assert sp.choose(board, normal).layer == 2
    board.add('fifth', 'H', sp.choose(board, square(.065, label='H')), .040)
    upper = sp.choose(board, normal, upper=True)
    assert upper.layer == 2
    area, spot = sp.route(board, normal, lambda area: pytest.fail('unexpected buffer'), 5)
    assert area == 'pallet' and spot.layer == 1
    assert sp.normal_base_pending(board)
    assert sp.choose(board, normal, preferred=upper).layer == 1
    alternate = sp.choose(board, normal, [(spot.x, spot.y, spot.closing)], preferred=spot)
    assert alternate != spot and alternate.layer == 1
    board.add('first', 'N', spot, normal.height)
    restored = deck()
    for p in board.placed:
        restored.add(p.name, p.label, p.placement, p.height, p.shape)
    assert not sp.normal_base_pending(restored)
    assert sp.choose(restored, normal).layer > 1
    assert sp.next_buffer(restored, [normal], 5, final=True)[1].layer > 1


@pytest.mark.parametrize('final', [False, True])
def test_buffer_prefers_usable_base_over_large_tall_normal(final):
    board = heavy_deck()
    broad = replace(square(.060, .060), name='broad')
    tall = replace(square(.065, .090), name='tall')
    assert sp.choose(board, tall).layer == 2
    item, target = sp.next_buffer(board, [tall, broad], 5, final=final)
    assert item == broad and target.layer == 1
    assert sp.choose(board, item, preferred=target) == target
    assert sp.normal_base_pending(board)


def test_normal_base_size_and_lying_hex_exclusion():
    assert sp._base_candidate(square(.055, .055))
    assert not sp._base_candidate(square(.054, .04))
    assert not sp._base_candidate(square(.060, .061))
    assert not sp._base_candidate(square(.080, .065))
    assert not sp._base_candidate(replace(square(.060), name='H1#3'))
    assert not sp._base_candidate(square(.060, label='?'))
    board = heavy_deck()
    board.add('narrow', 'N', sp.choose(board, square(.045, label='H')), .040)
    assert sp.normal_base_pending(board)
    assert sp.choose(board, square(.060)).layer == 1


def test_full_deck_uses_upper_and_keeps_base_preference_pending():
    board = heavy_deck(8)
    assert sp.choose(board, square(.060, label='H')) is None
    assert sp.choose(board, square(.060)).layer == 2
    assert sp.normal_base_pending(board)


def test_save_large_top_for_a_later_item_if_temporary_space_is_available():
    board = deck()
    board.add('base', 'H', site(board, .080), .040)
    small = square(.050)
    temporary = site(board, .050)
    assert sp.route(board, small, lambda area: temporary, 5) == ('N', temporary)
    assert sp.next_buffer(board, [small], 5) is None
    move = sp.next_buffer(board, [small], 5, final=True)
    assert move[1].on == ['base']
    area, spot = sp.route(board, small, lambda area: None, 5)
    assert area == 'pallet' and spot.on == ['base']
    assert sp.route(board, square(.075), lambda area: temporary, 5)[0] == 'pallet'


def prism_deck(code, axis, label='H'):
    board = deck()
    part = side_box.posed(code, side_box.HEX_SIDE)
    w, d = (part.width, part.length) if axis == 'x' else (part.length, part.width)
    spot = Placement(.34, .40, axis, board.top, 1, 1.,
                     (.34-w/2, .40-d/2, .34+w/2, .40+d/2))
    board.add(f'{code}#1', label, spot, part.height, part.shape)
    return board


@pytest.mark.parametrize('axis', ['x', 'y'])
@pytest.mark.parametrize('code,top,expected', [
    ('H1', 'C1', None), ('H2', 'C1', .826), ('H3', 'B2', .949), ('H3', 'C4', None)])
def test_lying_hex_contact_uses_only_the_flat_and_keeps_the_collision_box(axis, code, top, expected):
    board = prism_deck(code, axis)
    base, = board.placed
    original = base.placement.box
    part = CATALOG[top]
    item = Item(top+'#2', 'N', part.width, part.length, part.height, gripper.OPEN_ANGLE, .021, part.shape)
    target = sp.choose(board, item, upper=True)
    assert base.placement.box == original
    if expected is None:
        assert target is None
        return
    assert target.on == [base.name] and target.layer == 2
    assert target.support == pytest.approx(expected, abs=.001)
    assert sp.route(board, item, lambda area: None, 5) == ('pallet', target)
    assert sp.next_buffer(board, [item], 5) == (item, target)
    if code == 'H3':
        # A 7 mm lateral error puts too much of the base over the slope.
        dx, dy = (.007, 0.) if axis == 'x' else (0., .007)
        moved = replace(target, x=target.x+dx, y=target.y+dy,
                        box=tuple(v+d for v, d in zip(target.box, (dx, dy, dx, dy))))
        assert not vp.supported(board, item, moved)


@pytest.mark.parametrize('code', ['H1', 'H2', 'H3'])
def test_matching_lying_prisms_use_both_contact_faces(code):
    board = prism_deck(code, 'x', 'N')
    part = side_box.posed(code, side_box.HEX_SIDE)
    item = Item(code+'#2', 'N', part.width, part.length, part.height, gripper.OPEN_ANGLE, .021)
    target = sp.choose(board, item, upper=True)
    assert target.support == pytest.approx(1., abs=1e-5)
    for label in ('F', '?'):
        assert sp.choose(prism_deck(code, 'x', label), item, upper=True) is None
    board.placed[0].height += .005
    assert not vp.supported(board, item, target)


def test_buffer_search_preserves_the_only_support_for_two_transfers():
    board = deck()
    board.slender_base = 1.5
    for i in range(8):
        base = square(.065, .100 if i < 7 else .060, 'H' if i < 5 else 'N')
        board.add(f'base#{i}', base.label, sp.choose(board, base), base.height)
    short = replace(square(.060), name='short')
    tall = replace(square(.061, .100), name='tall')
    assert sp.choose(board, tall).layer == 2
    item, spot = sp.next_buffer(board, [tall, short], 5)
    assert item == short
    board.add(item.name, item.label, spot, item.height)
    assert sp.next_buffer(board, [tall], 5)[1].layer == 3


def test_buffered_fragile_part_reserves_an_inset_base_only_after_heavy():
    from dataclasses import asdict
    board = deck()
    board.centered_60 = True
    entry = dict(name='H3#3', area='F', label='F', height=.069, shape='box',
                 placement=asdict(site(board, .090)))
    sp.update_cap(board, [entry])
    normal = square(.06)
    assert sp.choose(board, normal, heavy=1) is None
    board.add('heavy', 'H', site(board, .060, x=.235, y=.335), .060)
    base = sp.choose(board, normal, heavy=1)
    assert base.layer == 1 and base.x == pytest.approx(.34)
    assert base.y == pytest.approx(.45)
    board.add('normal', 'N', base, .04)
    assert sp.choose(board, normal, heavy=1).on == ['heavy']
    sp.update_cap(board, [])
    assert sp.choose(board, normal, heavy=1).on == ['normal']


def test_reserve_upper_contact_for_buffered_cap_without_blocking_last_site():
    board = deck()
    board.centered_60 = True
    board.add('base', 'H', site(board, .080, x=.25), .04)
    deck_part = board.placed[0]
    upper = square(.080)
    spot = sp.exact_site(board, upper, 0., 0., 'x', deck_part)
    board.add('wide', 'N', spot, upper.height)
    board.add('other', 'H', site(board, .050, x=.43), .11)
    small = square(.045)
    preferred = sp.choose(board, small, upper=True)
    assert preferred.on == ['wide']
    board.buffered_cap = replace(square(.085, label='F'), name='large')
    assert sp.choose(board, small, upper=True).on == ['other']
    assert sp.choose(board, small, upper=True, preferred=preferred).on == ['wide']
    board.remove('other')
    preferred = sp.choose(board, small, upper=True)
    assert preferred.on == ['wide']


@pytest.mark.parametrize('x, y', [(.30515, .45986), (.3069502, .4598), (.25346, .37513)])
def test_lying_hex_exact_sixty_percent_is_translation_invariant(x, y):
    board = deck()
    board.centered_60 = True
    part = CATALOG['H1']
    item = Item('H1#14', 'F', part.height, part.length, part.width, 0., .022, 'box')
    for length, accepted in ((.042, True), (.04199, False)):
        board.clear()
        base = replace(site(board, length, x, y), box=(x-.0225, y-length/2, x+.0225, y+length/2))
        board.add('B2#20', 'N', base, .080)
        q = sp.exact_site(board, item, x, y, 'y', board.placed[0])
        assert (q is not None) == accepted
        if accepted:
            assert q.support == pytest.approx(.60)


def test_pending_scan_guards_height_and_layer_and_restores_final_capacity():
    board = deck()
    board.centered_60 = True
    sp.start_series(board, 20)
    assert board.scan_pending
    board.add('base', 'H', site(board, .066), .095)
    for name in ('a', 'b', 'c'):
        board.add(name, 'N', sp.choose(board, square(.060)), .040)
    assert sp.choose(board, square(.055)) is None
    assert sp.needs_scan_guard(4, .320) and not sp.needs_scan_guard(4, .319)
    assert sp.needs_scan_guard(5, .300)
    sp.start_series(board, 22)
    assert sp.choose(board, square(.055)).layer == 5
    board.centered_60 = False
    sp.start_series(board, 18)
    assert board.scan_pending is None


def competition_deck():
    board = deck()
    board.centered_60 = True
    sp.start_series(board, 0)
    for i, size in enumerate((.070, .070, .064, .072, .072)):
        h = square(size, height=.110 if size == .072 else .070, label='H')
        spot = sp.choose(board, h)
        assert spot and spot.layer == 1
        board.add(f'base{i}', 'H', spot, h.height, 'box' if size == .070 else 'cylinder')
    return board


def large_caps():
    h3 = side_box.posed('H3', side_box.HEX_SIDE)
    c4 = CATALOG['C4']
    return (Item('C4#9', 'F', c4.width, c4.length, c4.height, gripper.OPEN_ANGLE, .021, 'cylinder'),
            Item('H3#8', 'F', h3.width, h3.length, h3.height, gripper.OPEN_ANGLE, .023, 'box'))


@pytest.mark.parametrize('reverse', [False, True])
def test_c4_and_lying_h3_share_the_deck_in_either_order(reverse):
    board = competition_deck()
    # Both normal parts and both caps must coexist, including open-jaw clearance.
    for it, x in ((replace(square(.064, .060), name='C2#6', shape='cylinder'), .235),
                  (replace(square(.055, .072), name='B3#7', along_other=.058), .388)):
        pos = sp.choose(board, it)
        assert pos.layer == 2 and pos.x == pytest.approx(x)
        board.add(it.name, it.label, pos, it.height, it.shape)
    caps = large_caps()
    assert all(sp.choose(board, cap) is None for cap in caps)
    sp.start_series(board, 22)
    options = sp._options(board, caps, 5, 2, False)
    assert len(options) == 2 and len(board.placed) == 7
    for cap in caps[::-1] if reverse else caps:
        pos = sp.choose(board, cap, normal=2)
        assert pos.on == (['C2#6'] if cap.shape == 'cylinder' else ['B3#7'])
        assert pos.support >= .60 and vp.descent_gap(board, cap, pos) >= sp.GAP - 1e-8
        board.add(cap.name, cap.label, pos, cap.height, cap.shape)
    assert not board.check()


def test_competition_reserves_both_columns_for_caps_before_they_arrive():
    board = competition_deck()
    small = replace(square(.052), name='small')
    spot = sp.choose(board, small, upper=True)
    assert spot.on[0] in ('base0', 'base1', 'base2')
    # Removing the other bases leaves both reserved columns usable as fallbacks.
    for i in range(3):
        board.remove(f'base{i}')
    assert sp.choose(board, small, upper=True).on[0] in ('base3', 'base4')


def test_pending_scan_reserves_weak_contact_until_final_drain():
    board = competition_deck()
    candidate = replace(site(board, .060), layer=2, support=.65)
    assert sp.should_wait(board, square(.060), candidate)
    sp.start_series(board, 22)
    assert not sp.should_wait(board, square(.060), candidate)


def test_cap_pair_reverses_area_order_when_c4_has_only_one_support():
    board = deck()
    board.centered_60 = True
    sp.start_series(board, 22)
    board.add('left', 'H', site(board, .0545, .250, .455), .070)
    board.add('right', 'H', site(board, .070, .388, .455), .070)
    for i, x in enumerate((.240, .340, .440)):
        board.add(f'front{i}', 'H', site(board, .050, x, .350), .045)
    c4, h3 = large_caps()
    targets = dict(heavy=5, normal=0)
    # H3 has the larger envelope, but its flat face also fits the small top.
    assert h3.area > c4.area
    assert sp.choose(board, h3, **targets).on == ['right']
    options = sp._options(board, (h3, c4), reserve=False, **targets)
    assert [it.name for it, _ in options] == [c4.name, h3.name]
    assert options[0][1].on == ['right']
    trial = sp._after(board, *options[0])
    assert sp.choose(trial, h3, **targets).on == ['left']
    assert len(board.placed) == 5
