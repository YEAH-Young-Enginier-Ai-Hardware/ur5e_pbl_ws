from queue import Queue
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from pbl_task import feed_panel as panel
from pbl_task.real_feed import RealFeed


def test_panel_forwards_deferred_parts_after_wrist_destination_veto():
    with patch.object(panel.real_vertical, 'main') as main:
        panel.worker('standard', 'yolo', Queue(), Queue())
    cls = main.call_args.args[0]
    node = cls.__new__(cls)
    node.report_scene = Mock()
    with patch.object(panel, 'report_detections'), patch.object(
            RealFeed, 'select_part', return_value=None) as select:
        node.select_part([], deferred=[(.6, .1)])
    select.assert_called_once_with([], preview=False, deferred=[(.6, .1)])


def test_panel_displays_only_fixed_preview_matching_the_current_scan():
    import numpy as np
    from pbl_interfaces.msg import DetectedObjectArray
    from std_msgs.msg import Header
    from pbl_perception.cad_runtime import cloud_message
    from pbl_perception.cad_viewer import FIXED_ONLY_ID
    header = Header(frame_id='world')
    header.stamp.sec = 82
    def cloud(hdr, x, view):
        return cloud_message(hdr, np.array([[x, 0., .05]]), np.array([view]))
    node = SimpleNamespace(detected_frame=DetectedObjectArray(header=header), tf=Mock(),
                           detection_report='3D cad_wrist\n3D 고정 제외 · 공통 표면 부족',
                           clouds=[cloud(header, .65, 0)], fixed_previews=[
                               cloud(header, .66, 3), cloud(Header(frame_id='world'), .79, 3)])
    scene, *_ = panel.scene_event(node, tilt=0.)
    assert scene[2].tolist() == [0, FIXED_ONLY_ID]
    np.testing.assert_allclose(scene[1][:, 0], [650., 660.])


def test_panel_one_click_per_cycle_no_queued_restart():
    queue = Queue()
    node = Mock(saved=[{'name': 'C3'}])
    node.pallet.check.return_value = False
    actions = iter(('check', 'load', 'quit'))
    def event(kind, text):
        if kind == 'ready':
            queue.put((next(actions), time.monotonic()))
    def step(*, preview):
        if not preview:
            queue.put(('load', time.monotonic()))
        return True
    node.feed_step.side_effect = step
    with patch.object(panel.rclpy, 'ok', return_value=True), patch.object(panel.rclpy, 'spin_once'):
        assert panel.operate(node, queue, event)
    assert [c.kwargs['preview'] for c in node.feed_step.call_args_list] == [True, False]


def test_panel_preview_with_execution_available_never_moves():
    n = Mock(enabled=True, detector=False)
    n.select_part.return_value = SimpleNamespace()
    assert RealFeed.feed_step(n, preview=True)
    n.cycle.assert_not_called()
    n.go_to_scan.assert_not_called()


def test_panel_load_click_queues_one_cycle():
    p = panel.Panel.__new__(panel.Panel)
    p.viewer = SimpleNamespace(busy=False)
    p.commands = Queue()
    p.ready = True
    p.can_load = True
    p.state = p.update_buttons = Mock()
    p.submit('load')
    p.submit('load')
    assert p.commands.qsize() == 1


def test_comparison_capture_blocks_scan_and_load():
    p = panel.Panel.__new__(panel.Panel)
    p.viewer = SimpleNamespace(busy=True)
    p.commands = Queue()
    p.ready = p.can_load = True
    for action in ('check', 'load', 'scan_30', 'scan_45'):
        p.submit(action)
    assert p.commands.empty()


def test_viewer_default_integration_and_offline_isolation():
    from pbl_perception import cad_viewer
    with patch.object(panel, 'main') as integrated, patch.object(cad_viewer.tk, 'Tk'), \
            patch.object(cad_viewer, 'Viewer') as readonly:
        with patch('sys.argv', ['cad_viewer']):
            cad_viewer.main()
        integrated.assert_called_once()
        assert integrated.call_args.kwargs['speed'] == 'standard'
        assert not integrated.call_args.kwargs.get('connect')
        for args in (['--view-only'], ['--snapshot', 'saved.npz']):
            with patch('sys.argv', ['cad_viewer', *args]):
                cad_viewer.main()
        assert readonly.call_count == 2 and integrated.call_count == 1


def test_scan_click_does_not_queue_another_move():
    p = panel.Panel.__new__(panel.Panel)
    p.viewer = SimpleNamespace(busy=False)
    p.commands, p.state, p.update_buttons = Queue(), Mock(), Mock()
    p.ready, p.can_load = True, False
    p.submit('load')
    assert p.commands.empty()
    p.submit('scan_45')
    p.submit('vertical_compact')
    assert p.commands.qsize() == 1 and p.commands.get_nowait()[0] == 'scan_45'


def test_oblique_scan_then_stationary_check_and_manual_return():
    queue, messages = Queue(), []
    node = Mock(saved=[], detection_report='3D cad_wrist')
    node.pallet.check.return_value = False
    node.at_scan.side_effect = [True, False, False, True]
    node.at_near_scan.return_value = False
    node.scan_step.side_effect = [([], 30.), ([], 1.3)]
    actions = iter(('scan_30', 'check', 'vertical_compact', 'quit'))

    def event(kind, text):
        messages.append((kind, text))
        if kind in ('ready', 'observe'):
            queue.put((next(actions), time.monotonic()))

    with patch.object(panel.rclpy, 'ok', return_value=True), patch.object(panel.rclpy, 'spin_once'), \
            patch.object(panel.wrist_scan, 'detect_at_rest', return_value=([], 30.)) as stationary:
        assert panel.operate(node, queue, event)
    assert [c.args[0] for c in node.scan_step.call_args_list] == ['scan_30', 'vertical_compact']
    assert [k for k, _ in messages if k != 'log'] == ['ready', 'observe', 'observe', 'ready']
    assert any('30.0°' in text and '0/0' in text for _, text in messages)
    stationary.assert_called_once_with(node)
    node.feed_step.assert_not_called()


def test_terminal_panel_launch_selects_speed_without_terminal_gate():
    from pbl_task import real_feed
    for speed in ('standard', 'fast'):
        with patch('sys.argv', ['real_feed', '--panel', '--speed', speed]), \
                patch.object(panel, 'main') as show, patch.object(real_feed.real_vertical, 'main') as run:
            real_feed.main()
            show.assert_called_once_with(speed=speed, inspection='yolo', connect=True)
            run.assert_not_called()
    with (
        patch('sys.argv', ['real_feed', '--panel', '--inspection', 'photo']),
        patch.object(panel, 'main') as show,
    ):
        real_feed.main()
        show.assert_called_once_with(speed='standard', inspection='photo', connect=True)


def test_panel_auto_connect_only_starts_connection():
    with patch('tkinter.Tk') as tk, patch.object(panel, 'Panel') as factory:
        panel.main(speed='standard', connect=True)
        factory.return_value.speed.set.assert_called_once_with('standard')
        factory.return_value.inspection.set.assert_called_once_with('yolo')
        tk.return_value.after_idle.assert_called_once_with(factory.return_value.start)
        factory.return_value.submit.assert_not_called()


def test_panel_save_uses_only_snapshot_service():
    queue = Queue()
    node = Mock(saved=[])
    node.pallet.check.return_value = False
    node.wait.return_value = SimpleNamespace(success=True, message='saved')
    actions = iter(('save', 'quit'))
    def event(kind, text):
        if kind == 'ready':
            queue.put((next(actions), time.monotonic()))
    with patch.object(panel.rclpy, 'ok', return_value=True), patch.object(panel.rclpy, 'spin_once'):
        assert panel.operate(node, queue, event)
    node.feed_step.assert_not_called()
    node.create_client.assert_called_once_with(panel.Trigger, '/pbl/perception/save_cad')
    node.destroy_client.assert_called_once()


def test_stationary_close_only_observes_current_pose():
    from contextlib import nullcontext
    from unittest.mock import sentinel

    queue, events = Queue(), []
    node = Mock(saved=[], close_entries=[], detection_report='3D cad_wrist')
    node.at_scan.return_value = node.pallet.check.return_value = False
    node.at_near_scan.return_value = False
    node.close_detector.return_value = nullcontext(sentinel.client)
    actions = iter(('close_check', 'quit'))

    def event(kind, item):
        events.append((kind, item))
        if kind == 'observe':
            queue.put((next(actions), time.monotonic()))

    with patch.object(panel.rclpy, 'ok', return_value=True), patch.object(panel.rclpy, 'spin_once'), \
            patch.object(panel, 'scene_event', return_value=('scene', 1, 1.4, 'cad_wrist')), \
            patch.object(panel.wrist_scan, 'detect_at_rest', return_value=([], 1.4)) as stationary:
        assert panel.operate(node, queue, event)
    stationary.assert_called_once_with(node, close_client=sentinel.client)
    assert ('scene', ('scene', 1, 1.4, 'cad_wrist', [])) in events
    for method in (node.move_for_close, node.feed_step, node.scan_step, node.cycle):
        method.assert_not_called()


def test_multiview_commands_are_distinct_and_never_queued():
    q, events = Queue(), []
    n = Mock(saved=[], detection_report='3D cad_wrist', registration_error='')
    n.pallet.check.return_value = False
    n.at_scan.return_value = n.deck_available.return_value = True
    work = iter(('multi', 'multi_load', 'reset', 'quit'))
    n.multiview.return_value = []
    n.feed_step.return_value = False

    def event(kind, text):
        events.append((kind, text))
        if kind == 'ready':
            q.put((next(work), time.monotonic()))

    with patch.object(panel.rclpy, 'ok', return_value=True), patch.object(panel.rclpy, 'spin_once'), \
            patch.object(panel.wrist_scan, 'reset_views') as reset:
        assert panel.operate(n, q, event)
    n.multiview.assert_called_once()
    n.feed_step.assert_called_once_with(multiview=True)
    reset.assert_called_once_with(n)
    assert any(k == 'clear' for k, text in events)
    assert any('파지 없음' in text for k, text in events)
    n.pick.assert_not_called()


def test_registration_hold_returns_to_idle_with_no_automatic_retry():
    q, events = Queue(), []
    n = Mock(saved=[], detection_report='3D cad_wrist\n3D 정합 보류 · 공급 영역 변화',
             registration_error='공급 영역 변화')
    n.pallet.check.return_value = False
    n.multiview.return_value = []
    n.feed_step.return_value = False
    work = iter(('multi', 'multi_load', 'quit'))

    def event(kind, text):
        events.append((kind, text))
        if kind == 'ready':
            q.put((next(work), time.monotonic()))

    with patch.object(panel.rclpy, 'ok', return_value=True), patch.object(panel.rclpy, 'spin_once'):
        assert panel.operate(n, q, event)
    n.multiview.assert_called_once()
    n.feed_step.assert_called_once_with(multiview=True)
    n.pick.assert_not_called()
    assert n.report_scene.call_count == 2
    assert any('적재 취소' in text for _, text in events)
    assert not any('복원 완료' in text for _, text in events)


def test_multiview_clicks_require_an_upright_idle_panel():
    p = panel.Panel.__new__(panel.Panel)
    p.viewer = SimpleNamespace(busy=False)
    p.commands, p.state, p.update_buttons = Queue(), Mock(), Mock()
    p.ready = True
    p.can_load = p.upright = False
    for action in ('multi', 'multi_load'):
        p.submit(action)
    assert p.commands.empty()
    p.can_load = p.upright = True
    p.submit('multi')
    p.submit('multi_load')
    assert p.commands.qsize() == 1 and p.commands.get_nowait()[0] == 'multi'


def test_pallet_reset_confirmation_is_opt_in_and_can_be_cancelled():
    p = panel.Panel.__new__(panel.Panel)
    p.viewer = SimpleNamespace(busy=False)
    p.ready = True
    p.root, p.state, p.update_buttons = Mock(), Mock(), Mock()
    p.commands = Queue()
    with patch('tkinter.messagebox.askyesno', side_effect=[False, True]) as confirm:
        p.confirm_pallet_reset()
        assert p.commands.empty()
        p.confirm_pallet_reset()
        p.confirm_pallet_reset()
    assert confirm.call_count == 2
    assert confirm.call_args.kwargs['default'] == 'no'
    assert p.commands.get_nowait()[0] == 'pallet_reset'
    assert p.commands.empty()


def test_pallet_reset_is_available_when_full_and_requests_no_motion():
    q, events = Queue(), []
    n = Mock(saved=[{'scene_id': 'pallet_C1_1'}])
    n.pallet.check.return_value = False
    n.deck_available.side_effect = [False, True]
    n.series_available.return_value = False
    n.batch_available.return_value = False
    n.clear_pallet_records.side_effect = lambda _: n.saved.clear()
    actions = iter(('pallet_reset', 'quit'))

    def event(kind, text):
        events.append((kind, text))
        if kind in ('full', 'ready'):
            q.put((next(actions), time.monotonic()))

    with patch.object(panel.rclpy, 'ok', return_value=True), patch.object(panel.rclpy, 'spin_once'):
        assert panel.operate(n, q, event)
    n.clear_pallet_records.assert_called_once()
    n.feed_step.assert_not_called()
    n.scan_step.assert_not_called()
    assert ('ready', '팔레트 0개 · 다음 1번째') in events


@pytest.mark.parametrize('closed, status', [(True, '충돌 검사 제외'), (False, '충돌 검사에 유지')])
def test_panel_summarises_fragments_but_keeps_other_obstacles_and_raw_data(closed, status):
    def part(reason):
        return SimpleNamespace(accepted=False, reason=reason, shape='', code='',
                               length=.037, width=.012, height=.04)
    objects = [part('raised green surface'), part('unconfirmed side surface'),
               part('unstable vertical fragment')]
    messages = []
    panel.report_detections(SimpleNamespace(closed_world=closed), objects, lambda _, text: messages.append(text))
    assert len(messages) == 2
    assert '불안정' in messages[0] and '조각 2개' in messages[1] and status in messages[1]
    assert len(objects) == 3 and not any(o.accepted for o in objects)


def series_node():
    n = Mock(saved=[], registration_error='')
    n.at_scan.return_value = n.deck_available.return_value = True
    n.pallet.check.return_value = []
    return n


def run_actions(n, actions, queue=None):
    queue = queue or Queue()
    events = []
    actions = iter(actions)

    def event(kind, text):
        events.append((kind, text))
        if kind in ('ready', 'refill', 'full', 'batch_only', 'complete', 'pending', 'series_only',
                    'center_only', 'refill_center'):
            queue.put((next(actions), time.monotonic()))

    with patch.object(panel.rclpy, 'ok', return_value=True), patch.object(
            panel.rclpy, 'spin_once', side_effect=[None]*20):
        assert panel.operate(n, queue, event)
    return events


def test_centered_60_applies_only_to_the_confirmed_round_and_resets_after_errors():
    n = series_node()
    modes = []

    def batch(count, progress):
        assert n.series_active
        modes.append(n.pallet.centered_60)
        n.saved.extend([{} for _ in range(count)])
        return count

    n.feed_batch.side_effect = batch
    run_actions(n, ['series_center', 'series_next', 'series_center', 'series_end', 'quit'])
    assert modes == [True, False, True]
    assert not n.series_active and not n.pallet.centered_60
    n.feed_batch.side_effect = panel.Failure('motion failure')
    with pytest.raises(panel.Failure, match='motion failure'):
        run_actions(n, ['series_center'])
    assert not n.series_active and not n.pallet.centered_60


def test_centered_only_keeps_regular_command_locked():
    n = series_node()
    n.deck_available.return_value = n.batch_available.return_value = False
    n.series_available.side_effect = lambda centered_60=False: centered_60
    n.feed_batch.return_value = 0
    events = run_actions(n, ['series_center', 'series_end', 'quit'])
    assert [kind for kind, _ in events if kind != 'log'] == ['center_only', 'refill_center', 'center_only']
    with pytest.raises(panel.Failure):
        run_actions(n, ['series_start'])
    n.feed_batch.assert_called_once()


def test_centered_60_buffer_only_never_starts_supply_after_22():
    n = series_node()
    n.saved = [{} for _ in range(21)] + [dict(area='N')]

    def drain(progress):
        assert n.series_active and n.pallet.centered_60
        n.pallet.scan_pending = False
        n.saved[-1].clear()

    n.finish_buffers.side_effect = drain
    run_actions(n, ['drain_center', 'quit'])
    assert not n.series_active and not n.pallet.centered_60
    assert n.pallet.scan_pending is None
    n.feed_batch.assert_not_called()
    with pytest.raises(panel.Failure):
        run_actions(n, ['series_center'])


def test_series_requires_new_confirmation_for_each_four_and_keeps_records():
    n, queue = series_node(), Queue()

    def batch(count, progress):
        assert count == 4
        queue.put(('series_next', time.monotonic()))   # pressed during motion
        n.saved.extend([{}, {'area': 'F'}, {'area': 'N'}, {}])
        return count

    n.feed_batch.side_effect = batch
    events = run_actions(n, ['series_start', 'series_next', 'series_end', 'quit'], queue)
    waits = [data for kind, data in events if kind == 'refill']
    assert [data[:3] for data in waits] == [(2, 4, False), (3, 4, False)]
    assert '4개 공급 대기' in waits[-1][-1]
    assert n.feed_batch.call_count == 2
    assert any('이번 작업 8개' in line and '팔레트 4개 · F 버퍼 2개 · N 버퍼 2개' in line
               for kind, line in events if kind == 'log')
    n.clear_pallet_records.assert_not_called()
    n.scan_step.assert_not_called()


def test_series_zero_and_partial_results_retry_only_outstanding_count():
    n = series_node()
    outcomes = iter([0, 2, 2])

    def batch(count, progress):
        done = next(outcomes)
        n.saved.extend({} for _ in range(done))
        return done

    n.feed_batch.side_effect = batch
    events = run_actions(n, ['series_start', 'series_next', 'series_next', 'series_end', 'quit'])
    assert [c.args[0] for c in n.feed_batch.call_args_list] == [4, 4, 2]
    assert [text[:3] for k, text in events if k == 'refill'] == [
        (1, 4, True), (1, 2, True), (2, 4, False)]


def test_series_no_pallet_floor_still_runs_with_buffer_then_stops_when_full():
    n = series_node()
    n.deck_available.return_value = False
    n.series_available.return_value = False
    n.batch_available.side_effect = [True, False]
    n.feed_batch.return_value = 0
    events = run_actions(n, ['series_start', 'quit'])
    assert [k for k, _ in events if k != 'log'] == ['batch_only', 'full']
    n.feed_batch.assert_called_once()


@pytest.mark.parametrize('command', ['pallet_reset', 'series_start', 'multi_batch', 'load', 'scan_30'])
def test_series_disallows_other_motion_and_reset_during_refill(command):
    n = series_node()
    n.feed_batch.return_value = 0
    with pytest.raises(panel.Failure, match='입력이 만료'):
        run_actions(n, ['series_start', command])
    n.feed_batch.assert_called_once()
    n.clear_pallet_records.assert_not_called()
    n.feed_step.assert_not_called()
    n.scan_step.assert_not_called()


def test_series_never_offers_refill_after_fault_or_record_mismatch():
    n = series_node()
    n.feed_batch.return_value = 4
    with pytest.raises(panel.Failure, match='수량'):
        run_actions(n, ['series_start'])
    n.feed_batch.side_effect = panel.Failure('motion stopped')
    with pytest.raises(panel.Failure, match='motion stopped'):
        run_actions(n, ['series_start'])
    n.go_to_scan.assert_not_called()


@pytest.mark.parametrize('existing,counts', [
    (0, [4, 4, 4, 4, 4, 2]), (1, [3, 4, 4, 4, 4, 2]), (18, [2, 2]), (21, [1])])
def test_series_stops_at_22_including_buffer_and_restored_parts(existing, counts):
    n = series_node()
    records = [dict(label=k, area='F' if k == 'F' else None) for k in 'NHNF'*5+'NN']
    n.saved = records[:existing]

    def batch(count, progress):
        n.saved.extend(records[len(n.saved):len(n.saved)+count])
        return count

    n.feed_batch.side_effect = batch
    events = run_actions(n, ['series_start'] + ['series_next']*(len(counts)-1) + ['quit'])
    assert [c.args[0] for c in n.feed_batch.call_args_list] == counts
    assert [e[1] for k, e in events if k == 'refill'] == counts[1:]
    assert events[-1][0] == 'pending'
    assert panel.label_totals(n.saved) == '공급 22/22   H 5/5   F 5/5   N 12/12   ? 0'
    with pytest.raises(panel.Failure, match='목표 수량'):
        run_actions(n, ['series_start'])
    assert n.feed_batch.call_count == len(counts)


def test_series_does_not_adjust_uncertain_labels_to_match_targets():
    n = series_node()
    n.saved = [dict(label='H') for _ in range(21)]

    def batch(count, progress):
        n.saved.append(dict(label='?', area='N'))
        return 1

    n.feed_batch.side_effect = batch
    events = run_actions(n, ['series_start', 'quit'])
    assert any('라벨 목표 수량 초과' in e for k, e in events if k == 'log')
    assert panel.label_totals(n.saved) == '공급 22/22   H 21/5   F 0/5   N 0/12   ? 1'


def test_series_done_requires_all_22_on_the_pallet_and_no_new_supply_after_22():
    n = series_node()
    n.saved = [dict(label='N') for _ in range(21)] + [dict(label='F', area='F')]

    def drain(progress):
        assert n.series_active
        n.saved[-1].pop('area')

    n.finish_buffers.side_effect = drain
    events = run_actions(n, ['drain', 'quit'])
    assert [kind for kind, _ in events if kind != 'log'] == ['pending', 'complete']
    n.feed_batch.assert_not_called()
    assert not n.series_active
    with pytest.raises(panel.Failure, match='버퍼 이송'):
        run_actions(n, ['drain'])


def test_series_available_above_two_layers():
    n = series_node()
    n.deck_available.return_value = n.batch_available.return_value = False
    n.series_available.return_value = True
    n.feed_batch.return_value = 0
    events = run_actions(n, ['series_start', 'series_end', 'quit'])
    assert [kind for kind, _ in events if kind != 'log'] == ['series_only', 'refill', 'series_only']
    assert not n.series_active


def test_side_hex_too_wide_is_reported_separately_from_pallet_capacity():
    part = SimpleNamespace(code='H3', shape='hex_side', width=.090, grasp_width=.090)
    log = []
    with patch.object(panel.real_vertical, 'collision_supply', return_value=[]):
        panel.report_grasp_skip(SimpleNamespace(closed_world=True), part,
                                'insufficient clearance at the 89 mm B_A tip opening',
                                [part], lambda k, msg: log.append(msg))
    message, = log
    assert all(word in message for word in ('누운 육각기둥', '개구 부족', '90.0 mm', '89.0 mm'))
    assert '세운 자세의 파지 폭 79.7 mm' in message and '재촬영' in message
    assert '빈자리' not in message


def test_competition_panel_selects_live_worker_without_auto_load():
    from pbl_task import real_feed_competition as improved
    with patch('sys.argv', ['real_feed_competition', '--panel']), patch.object(panel, 'main') as show:
        improved.main()
        show.assert_called_once_with(speed='standard', inspection='yolo', connect=True,
                                     feed_type=improved.CompetitionFeed)
    with patch.object(panel.real_vertical, 'main') as run:
        panel.worker('standard', 'yolo', Queue(), Queue(), feed_type=improved.CompetitionFeed)
        kind, args = run.call_args.args
        assert issubclass(kind, improved.CompetitionFeed)
        assert kind.COMPETITION_POLICY and kind.SERIES_PANEL
        assert 'cell_layout:=vertical_x340' in args
        assert not any('pallet_state:=' in arg for arg in args)
    with patch('sys.argv', ['real_feed_competition']), patch.object(panel, 'main') as show:
        improved.main()
        assert not show.call_args.kwargs['connect']


def test_competition_series_default_includes_next_round_and_buffer_retry():
    n = series_node()
    n.COMPETITION_POLICY = True
    n.saved = [{} for _ in range(16)]
    n.deck_available.return_value = n.batch_available.return_value = False
    n.series_available.side_effect = lambda centered_60=False: centered_60

    def load(count, progress):
        assert n.series_active and n.pallet.centered_60
        n.saved.extend([dict(area='N') for _ in range(count)])
        return count

    def drain(progress):
        assert n.series_active and n.pallet.centered_60
        for entry in n.saved:
            entry.clear()

    n.feed_batch.side_effect = load
    n.finish_buffers.side_effect = drain
    run_actions(n, ['series_start', 'series_next', 'drain', 'quit'])
    assert [c.args[0] for c in n.feed_batch.call_args_list] == [4, 2]
    n.finish_buffers.assert_called_once()
    assert not n.series_active and not n.pallet.centered_60
