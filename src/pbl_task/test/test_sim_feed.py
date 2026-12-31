"""Planning-only transfer tests without hardware or a ROS graph."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject
from pbl_task import gripper, pick_demo as pd, real_vertical as rv, sim_feed


def test_restore_dec19_snapshot():
    entries = json.loads((Path(__file__).parents[1]/'scenarios/dec19.json').read_text())['placed']
    assert {int(e['name'].split('#')[1]) for e in entries} == set(range(1, 23))
    assert {e['name'] for e in entries if e.get('area')} == {'B2#10', 'C1#12', 'B2#15', 'C1#18', 'C2#22'}
    for e in entries:
        assert sim_feed.supply(e, .6, .1).height == pytest.approx(e['height'])


def test_replay_corrects_only_confirmed_buffer_labels():
    source = Path(__file__).parents[1]/'scenarios/dec19.json'
    raw = source.read_bytes()
    expected = json.loads(raw)
    assert sim_feed.replay_snapshot(source, 'resume', 'recorded') == expected
    assert sim_feed.replay_snapshot(source, 'full', 'auto') == expected
    for e in expected['placed']:
        if e['name'] in ('C1#18', 'C2#22'):
            assert e['label'] == 'H'
            e['label'] = 'N'
    for mode in ('resume', 'baseline'):
        assert sim_feed.replay_snapshot(source, mode, 'auto') == expected
        assert sim_feed.replay_snapshot(source, mode, 'corrected') == expected
    assert source.read_bytes() == raw


def test_reject_correction_outside_buffer(tmp_path):
    source = tmp_path/'dec19.json'
    source.write_text(json.dumps({'placed': [{'name': 'C1#18', 'label': 'H'}]}))
    (tmp_path/'dec19_labels.json').write_text('{"C1#18": "N"}')
    with pytest.raises(ValueError, match='C1#18'):
        sim_feed.replay_snapshot(source, 'resume', 'auto')


def test_sim_never_sends_controller_or_execution_goals():
    node = sim_feed.SimFeed.__new__(sim_feed.SimFeed)
    node.move, node.execute, node.hand = Mock(), Mock(), Mock()
    for client in (node.move, node.hand):
        with pytest.raises(RuntimeError):
            node.run_action(client, NS(planning_options=NS(plan_only=False)), 1., 'test')
        client.send_goal_async.assert_not_called()
    node.execute.send_goal_async.assert_not_called()


def test_playback_waits_for_feedback_without_replacing_endpoint(monkeypatch):
    node = sim_feed.SimFeed.__new__(sim_feed.SimFeed)
    node.q = [.02]*6
    node.arm = Mock(side_effect=[[0.]*6, [.02]*6])
    spin = Mock()
    monkeypatch.setattr(sim_feed.rclpy, 'spin_once', spin)
    node.wait_for_endpoint('return')
    spin.assert_called_once()
    assert node.q == [.02]*6


def test_playback_rejects_stale_feedback(monkeypatch):
    node = sim_feed.SimFeed.__new__(sim_feed.SimFeed)
    node.q = [.02]*6
    node.arm = Mock(return_value=[0.]*6)
    monkeypatch.setattr(sim_feed, 'time', NS(monotonic=Mock(side_effect=[0., 1.1])))
    with pytest.raises(pd.Failure, match='virtual joint feedback'):
        node.wait_for_endpoint('return')


def test_payload_request_leaves_arm_joint_list_unchanged():
    node = rv.RealVertical.__new__(rv.RealVertical)
    node.slow = .08
    node.cartesian = Mock()
    node.wait = Mock(return_value=NS(error_code=NS(val=pd.SUCCESS), fraction=.41))
    joints = list(pd.ARM_JOINTS)
    body = AttachedCollisionObject(link_name=pd.TCP)
    with pytest.raises(pd.PathRejected, match='41%'):
        node.plan_straight(Pose(), True, 'carry', start=[0.]*6, payload=(body, .5))
    state = node.cartesian.call_async.call_args.args[0].start_state
    assert state.is_diff and state.attached_collision_objects == [body]
    assert list(state.joint_state.name) == joints + [gripper.JOINT]
    assert list(state.joint_state.position) == [0.]*6 + [.5]
    assert pd.ARM_JOINTS == joints and len(joints) == 6


def test_vertical_rejected_then_inward_rise_and_full_descent():
    node = rv.RealVertical.__new__(rv.RealVertical)
    node.mode, node.carry_speed = 'load', .08
    node.status = Mock()
    node.carry_height = Mock(return_value=.388)
    node.solve_ik, node.seed_towards = Mock(return_value=[1.]*6), Mock()
    node.check_arm_path = Mock()
    node.execute_straight = Mock()
    trajectory = NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=[1.]*6)])
    solution = NS(joint_trajectory=trajectory)
    node.plan_straight = Mock(side_effect=[pd.PathRejected('41%'), pd.PathRejected('41%'),
                                           solution, solution, solution])
    payload = (AttachedCollisionObject(), .45)
    here = pd.tool_pose(.753, .068, .16, 0.)
    preview = (here, [0.]*6, payload)
    target = NS(x=.382, y=.337, base=.025, closing='y')
    grasp = NS(tcp_z=.0202, open_angle=.186)
    path, release, above = node.transfer_plan(grasp, target, preview=preview)
    assert path is solution
    vertical, _, diagonal, descent, retreat = node.plan_straight.call_args_list
    assert vertical.kwargs['via'][0].position.x == .753
    via = diagonal.kwargs['via'][0]
    assert via.position.x < .68 and via.position.y < .068
    assert via.position.z == above.position.z == .388
    assert via.orientation == here.orientation
    assert descent.args[0] == release
    assert descent.kwargs['start'] == [1.]*6
    assert all(c.args[1] and c.kwargs['payload'] is payload for c in node.plan_straight.call_args_list[:-1])
    # The empty hand goes back up at the widest accepted stroke, from the end of the descent.
    assert retreat.args[:2] == (above, True) and 'payload' not in retreat.kwargs
    assert retreat.kwargs['start'] == [1.]*6
    assert gripper.gap_for_angle(retreat.kwargs['open_angle']) == pytest.approx(.0815)
    node.execute_straight.assert_not_called()
    node.plan_straight.side_effect = pd.Failure('service timeout')
    with pytest.raises(pd.Failure, match='service timeout'):
        node.transfer_plan(grasp, target, preview=preview)
    assert node.plan_straight.call_count == 6


@pytest.mark.parametrize('held', [False, True])
def test_neighbour_in_the_way_of_the_opening_jaws_blocks_the_site(held):
    # Virtual cell: B2 in buffer N, open jaws 1.4 mm inside B4 on the pallet.
    node = rv.RealVertical.__new__(rv.RealVertical)
    node.mode, node.carry_speed = 'load', .08
    node.status, node.check_arm_path, node.seed_towards = Mock(), Mock(), Mock()
    node.arm = Mock(return_value=[0.]*6)
    node.carry_height = Mock(return_value=.25)
    node.solve_ik = Mock(return_value=[1.]*6)
    solution = NS(joint_trajectory=NS(joint_names=pd.ARM_JOINTS, points=[NS(positions=[1.]*6)]))

    def plan(pose, avoid, what, *args, **kwargs):
        if what == 'preview retreat':
            assert kwargs['open_angle'] == 0.      # never beyond the full stroke
            raise pd.PathRejected('preview retreat: straight path only 0% feasible')
        return solution
    node.plan_straight = Mock(side_effect=plan)
    here = pd.tool_pose(.6, -.1, .16, 0.)
    preview = None if held else (here, [0.]*6, (AttachedCollisionObject(), .45))
    from unittest.mock import patch
    with patch('pbl_task.vertical_preview.tcp_pose', return_value=here), \
            pytest.raises(pd.BlockedDescent, match='preview retreat'):
        node.transfer_plan(NS(tcp_z=.0245, open_angle=0.), NS(x=.116, y=.44, base=-.015, closing='x'),
                           preview=preview)
    assert [c.args[2] for c in node.plan_straight.call_args_list].count('preview retreat') == 2


def test_no_diagonal_when_already_high_or_too_near_base():
    near = pd.tool_pose(.25, 0., .21, 0.)
    assert len(list(rv.carry_routes(near, .41))) == 1
    assert list(rv.carry_routes(near, .21))[0][1] == []


def test_front_only_label_checks_buffer_after_blocked_deck_and_reuses_only_for_this_grasp():
    node = rv.RealVertical.__new__(rv.RealVertical)
    node.using_series_packing = node.use_buffers = True
    node.buffer_source = None
    grasp = NS(obj=NS(code='B1', pose=Pose()), above_joints=[0.]*6, yaw=0.)
    deck = NS(x=.32, y=.44, base=.025, closing='x')
    buffer = NS(x=.1, y=.35, base=-.015, closing='y')
    node.item = Mock()
    node.destination_option = Mock(return_value=('pallet', deck))
    node.placement = Mock(return_value=None)
    node.spot = Mock(return_value=buffer)
    node.carry_height = Mock(return_value=.30)
    node.solve_ik = Mock(return_value=[0.]*6)
    node.expected_gap = Mock(return_value=.05)
    node._check_strokes = node.status = Mock()
    node.delivery_labels = Mock(return_value=['?', 'H'])
    node.transfer_plan = Mock(side_effect=[pd.BlockedDescent('blocked'), None, pd.BlockedDescent('blocked')])
    from unittest.mock import patch
    with patch.object(rv, 'attachment', return_value=AttachedCollisionObject()):
        node.preview_delivery(grasp)
    assert node.destination_for(grasp, '?') == node.destination_for(grasp, 'H') == 'N'
    assert node.destination_for(NS(), 'H') == 'pallet'
    assert node.destination_for(grasp, 'F') == 'pallet'
    assert node.transfer_plan.call_count == 3


def test_dec28_uses_only_recorded_buffer_labels():
    source = Path(__file__).parents[1]/'scenarios/dec28.json'
    data = json.loads(source.read_text())
    for mode in ('baseline', 'resume'):
        assert sim_feed.replay_snapshot(source, mode, 'auto') == data
        with pytest.raises(ValueError, match='dec28'):
            sim_feed.replay_snapshot(source, mode, 'corrected')
    with pytest.raises(ValueError, match='dec28'):
        sim_feed.replay_snapshot(source, 'full', 'auto')


def test_virtual_offsets_are_paired_and_preserve_contacts():
    source = Path(__file__).parents[1]/'scenarios/dec28.json'
    saved = json.loads(source.read_text())
    assert sim_feed.offset_snapshot(saved, 1, 0, 0) == saved
    shifted = sim_feed.offset_snapshot(saved, 1, 3, 3)
    assert shifted == sim_feed.offset_snapshot(saved, 1, 3, 3)
    assert shifted != sim_feed.offset_snapshot(saved, 2, 3, 3)
    offsets = {}
    for before, after, buffer in zip(saved['placed'], shifted['placed'],
                                     sim_feed.offset_snapshot(saved, 1, 0, 3)['placed'], strict=True):
        assert buffer == (after if before.get('area') else before)
        p, q = before['placement'], after['placement']
        dx, dy = q['x']-p['x'], q['y']-p['y']
        assert 0 < max(abs(dx), abs(dy)) <= .003
        assert q['box'] == pytest.approx([v+d for v, d in zip(p['box'], (dx, dy, dx, dy))])
        offsets[before['name']] = (dx, dy)
        if p['on']:
            assert offsets[p['on'][0]] == pytest.approx((dx, dy))
    assert saved == json.loads(source.read_text())
    for bad in (-.1, 3.01, float('nan')):
        with pytest.raises(ValueError):
            sim_feed.offset_snapshot(saved, 1, bad, 0)


def test_competition_only_shuffles_supply_preserving_all_shapes_and_views():
    from collections import Counter
    from copy import deepcopy
    records = json.loads((Path(__file__).parents[1]/'scenarios/dec28.json').read_text())['placed']
    original = deepcopy(records)
    orders = set()
    for seed in range(1, 101):
        order = sim_feed.competition_order(records, seed)
        assert order == sim_feed.competition_order(list(reversed(records)), seed)
        assert Counter(e['label'] for e in order) == {'H': 5, 'N': 12, 'F': 5}
        assert {(e['name'], e['stl_pose'], e['label_view']) for e in order} == {
            (e['name'], e['stl_pose'], e['label_view']) for e in records}
        orders.add(tuple(e['name'] for e in order))
    assert len(orders) == 100 and records == original
    with pytest.raises(ValueError, match='inventory'):
        sim_feed.competition_order(records[:-1], 1)


@pytest.mark.parametrize('code', ['H1', 'H3'])
def test_competition_lying_prism_passes_real_close_checks(code):
    node = sim_feed.SimFeed.__new__(sim_feed.SimFeed)
    node.restoring = False
    obj = sim_feed.supply(dict(name=code+'#1', stl_pose='hex_side'), .57, -.13)
    assert rv.lying_box(obj)
    rv.pose_lying_box(obj)
    seen = node.capture_at_rest(target=obj)
    assert rv.close_match(obj, seen, node.close_entries, .02) == (0, '')
    if code == 'H3':
        node.close_entries[0]['close']['h3_width']['sections'][0] += .01
        assert '근접 폭 확인 실패' in rv.close_match(obj, seen, node.close_entries, .02)[1]


@pytest.mark.parametrize('label, areas', [('N', ['N', 'F']), ('F', ['F', 'N'])])
def test_series_retries_known_buffer_destinations_after_pallet_path_failure(label, areas):
    node = rv.RealVertical.__new__(rv.RealVertical)
    node.using_series_packing = node.use_buffers = True
    node.pallet = NS(scan_pending=True)
    node.buffer_source = None
    node.item = Mock()
    node.destination_option = Mock(return_value=('pallet', NS(x=.32, y=.44, closing='x')))
    node.placement = Mock(return_value=None)
    node.spot = Mock(return_value=NS())
    choices = list(node.delivery_candidates(NS(), label))
    assert [area for area, _, _ in choices] == ['pallet', *areas]
    assert all(not skips for _, _, skips in choices)
    node.buffer_source = {'name': 'N1'}
    assert not list(node.delivery_candidates(NS(), label))


def test_buffer_audit_rejects_reused_previews_and_motion_during_deferral(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'tools'))
    from competition_eval import buffer_paths

    begin = '[SIM] 버퍼 재검증 · B2#8 (N) → 팔레트 1층 후보\n'
    preview = '[SIM] B2#8 버퍼 배치 후 스캔 복귀 사전 검증 통과\n'
    hold = '[SIM] B2#8 버퍼 이송 보류 · 경로 없음 · 다른 버퍼 물체 우선 검토\n'
    assert list(buffer_paths(12, begin + hold)) == [(12, 'B2#8', 'deferred', 0, 0, 0, 0, '경로 없음')]
    with pytest.raises(ValueError, match='after descent'):
        list(buffer_paths(12, begin + '[SIM] descend\n' + hold))
    with pytest.raises(ValueError, match='복귀 사전 검증'):
        list(buffer_paths(12, begin + preview + '[SIM] B2 다른 방향 검토 2/2\n'
                          '[SIM] B2#8 버퍼 이송 완료 · 팔레트 14개\n'))


@pytest.mark.parametrize('first,options', [(1, []), (101, ['--first-seed', '101'])])
def test_competition_audit_keeps_original_seed_numbers(tmp_path, monkeypatch, first, options):
    import csv
    import sys
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'tools'))
    import competition_eval

    order = ' '.join(f'B1#{i}:{label}' for i, label in enumerate('H'*5 + 'N'*12 + 'F'*5, 1))
    for seed in (first, first+1):
        (tmp_path / f'{seed}.log').write_text(
            f'[SIM] competition seed={seed} {order}\n[SIM] full · 팔레트 0개 · 버퍼 0개\n')
    out = tmp_path / 'results.csv'
    monkeypatch.setattr(sys, 'argv', ['competition_eval', str(tmp_path), *options,
                                     '--trials', '2', '--output', str(out)])
    competition_eval.main()
    with out.open() as f:
        assert [int(r['seed']) for r in csv.DictReader(f)] == [first, first+1]
