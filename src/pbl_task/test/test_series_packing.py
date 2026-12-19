"""Single-pallet geometry at the compact spacing and support boundaries."""
from dataclasses import replace

import pytest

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
