from queue import Queue
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from pbl_task import feed_panel as panel
from pbl_task.real_feed import RealFeed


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
