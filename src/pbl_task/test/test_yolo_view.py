"""Offline camera preview tests. No real ROS node, subscriptions or motion."""
from collections import deque
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from rclpy.clock import ClockType
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import Header

from pbl_task import front_yolo as fy, live_camera, yolo_view
from pbl_task.yolo_view import render


def colour(second=1, encoding='bgr8'):
    header = Header(stamp=Time(seconds=second).to_msg(), frame_id='optical')
    row = bytes([12, 50, 95])*160 + bytes(4)  # padded ROS rows
    return Image(header=header, height=90, width=160, encoding=encoding, step=len(row), data=row*90)


@pytest.mark.parametrize('encoding,rgb', [('rgb8', (12, 50, 95)), ('bgr8', (95, 50, 12))])
def test_preview_preserves_aspect_colour_and_original_pixels(encoding, rgb):
    image = colour(encoding=encoding)
    raw = bytes(image.data)
    box = dict(code='F', score=.91, xyxy=[40, 40, 80, 80])
    result = render(fy.PreviewFrame(image, (box,)), 320, 300)
    assert render(fy.PreviewFrame(image), 160, 90).getpixel((10, 10)) == rgb
    assert result.size == (320, 180)
    assert result.getpixel((0, 0)) == rgb
    assert result.getpixel((80, 120)) == (255, 165, 0)
    assert bytes(image.data) == raw


def test_live_reader_keeps_independent_latest_frames_in_its_own_context(monkeypatch):
    context, executor, node = Mock(), Mock(), Mock()
    monkeypatch.setattr(live_camera, 'Thread', Mock())
    monkeypatch.setattr(live_camera, 'Context', lambda: context)
    monkeypatch.setattr(live_camera, 'SingleThreadedExecutor', Mock(return_value=executor))
    monkeypatch.setattr(live_camera.rclpy, 'create_node', Mock(return_value=node))
    reader = live_camera.LiveCamera()
    both = reader.select(fy.FRONT, fy.WRIST)
    assert both[fy.FRONT] is not both[fy.WRIST]

    def spin(timeout_sec):
        subscriptions = node.create_subscription.call_args_list
        if executor.spin_once.call_count == 1:
            subscriptions[0].args[2](colour(1))
            subscriptions[1].args[2](colour(2))
            assert reader.select(fy.WRIST)[fy.WRIST] is both[fy.WRIST]
        elif executor.spin_once.call_count == 2:
            node.destroy_subscription.assert_called_once()
            new = reader.select(fy.FRONT, fy.WRIST)
            assert new[fy.FRONT] is not both[fy.FRONT]
            assert new[fy.WRIST] is both[fy.WRIST]
        else:
            subscriptions[1].args[2](colour(3))
            subscriptions[2].args[2](colour(5))
            # A callback from the removed subscription cannot overwrite either slot.
            subscriptions[0].args[2](colour(4))
            reader.close()

    executor.spin_once.side_effect = spin
    reader._listen()
    assert live_camera.rclpy.create_node.call_args.kwargs['context'] is context
    assert [c.args[1] for c in node.create_subscription.call_args_list] == [
        '/front_camera/camera/color/image_raw', '/camera/camera/color/image_raw', '/front_camera/camera/color/image_raw']
    node.destroy_subscription.assert_called_once()
    latest = reader.select(fy.FRONT, fy.WRIST)
    assert [msg.header.stamp.sec for _, msg in latest[fy.FRONT]] == [5]
    assert [msg.header.stamp.sec for _, msg in latest[fy.WRIST]] == [3]
    assert both[fy.FRONT][0][1].header.stamp.sec == 4
    executor.shutdown.assert_called_once()
    node.destroy_node.assert_called_once()
    context.try_shutdown.assert_called_once()


@pytest.mark.parametrize('source', [fy.WRIST, fy.FRONT])
def test_yolo_ignores_delayed_samples_from_before_the_cutoff(source):
    camera = fy.CameraFrames(Mock(), source)
    camera.start(Time(seconds=10, clock_type=ClockType.ROS_TIME))
    for c, d, i in [(9, 11, 11), (11, 10, 11), (11, 11, 9), (11, 11, 11)]:
        camera.on_pair(colour(c), colour(d), NS(header=colour(i).header, width=160, height=90, k=[1.]*9))
        assert len(camera.frames) == int(min(c, d, i) > 10)
    camera.stop()


def test_capture_and_vote_share_frames_without_backlogging_the_ui(monkeypatch):
    node = Mock()
    pose = NS(rotation=NS(x=0., y=0., z=0., w=1.), translation=NS(x=0., y=0., z=0.))
    node.tf.lookup_transform.return_value = NS(transform=pose)
    camera = fy.CameraFrames(node, fy.WRIST)
    events = []
    camera.on_preview = events.append
    camera.start(Time(seconds=0, clock_type=ClockType.ROS_TIME))
    name, stream = events.pop()
    assert name == fy.WRIST and node.create_subscription.call_count == 3
    for second in range(1, 7):
        msg = colour(second)
        info = NS(width=msg.width, height=msg.height, header=msg.header, k=[1.]*9)
        camera.on_pair(msg, msg, info)
    assert len(stream) == 1 and stream[0].colour is msg and len(camera.frames) == 6

    yolo = fy.FrontYolo.__new__(fy.FrontYolo)
    yolo.node, yolo.cameras = node, {'wrist': camera}
    yolo.images, yolo.publish, yolo.detector = {'wrist': Mock()}, Mock(), Mock()
    box = dict(code='N', score=.84, xyxy=[40, 40, 80, 80])
    yolo.detector.detect.side_effect = [[box]]*5 + [[]]
    monkeypatch.setattr(fy, 'held_detections', lambda boxes, *a, **kw: boxes)
    monkeypatch.setattr(fy, 'depth_metres', lambda d: None)
    progress = []
    node.pause.side_effect = lambda _: progress.append(stream[0])
    assert yolo._decide('wrist', lambda _: None, '근접 윗면 YOLO · C3') == 'N'
    assert len(progress) == 6 and progress[-1].colour is msg and not progress[-1].boxes
    assert len(stream) == 1 and stream[0].result == 'N' and stream[0].boxes == (box,)
    # The final image must be the fifth exposure, not the sixth with a stale box.
    assert stream[0].colour.header.stamp.sec == 5
    assert yolo.images['wrist'].publish.call_args.args[0].header == stream[0].colour.header
    camera.stop()
    assert stream[0].result == 'N'

    camera.start(Time(seconds=8, clock_type=ClockType.ROS_TIME))
    _, new = events.pop()
    assert new is not stream and not new
    monkeypatch.setattr(fy, 'WAIT', 0.)
    assert yolo._decide('wrist', lambda _: None, '근접 윗면 YOLO · C3') == '?'
    assert new[0].colour is None and '프레임 부족' in new[0].status


@pytest.fixture
def preview_panel(monkeypatch):
    import tkinter as tk
    from pbl_task.feed_panel import Panel

    monkeypatch.setattr(live_camera, 'Thread', Mock())
    live = live_camera.LiveCamera()
    monkeypatch.setattr(yolo_view, 'LiveCamera', lambda: live)
    clock = Mock(return_value=10.)
    monkeypatch.setattr(yolo_view, 'time', NS(monotonic=clock))
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('Tk display required (run under xvfb-run)')
    try:
        panel = Panel(root)
        root.update_idletasks()
        yield panel, clock
        assert panel.commands.empty() and panel.thread is None
    finally:
        root.destroy()
    live._thread.join.assert_called_once()


def test_panel_dual_live_views_drop_and_recover_independently(preview_panel):
    panel, clock = preview_panel
    view = panel.camera
    assert view.selected == yolo_view.BOTH and view.card.winfo_ismapped() and not view.photos
    front, wrist = view.live_frames[fy.FRONT], view.live_frames[fy.WRIST]
    front.append((clock(), colour(1)))
    view.refresh()
    assert set(view.photos) == {fy.FRONT} and '연결 대기' in view.detail['text']
    wrist.append((clock(), colour(2)))
    view.refresh()
    assert '실시간' in view.result['text'] and set(view.photos) == {fy.FRONT, fy.WRIST}
    assert view.frames[fy.FRONT].colour.header.stamp.sec == 1
    assert view.frames[fy.WRIST].colour.header.stamp.sec == 2
    view.toggle.invoke()
    panel.root.update_idletasks()
    assert view.large and view.card.winfo_width() == panel.viewer.canvas.winfo_width()
    assert len(view.photos) == 2
    clock.return_value += yolo_view.STALE_SECONDS + .1
    wrist.append((clock(), colour(3)))
    view.refresh()
    assert set(view.photos) == {fy.WRIST} and '끊김' in view.title['text']
    broken = colour(4)
    broken.encoding = 'unsupported'
    front.append((clock(), broken))
    view.refresh()
    assert set(view.photos) == {fy.WRIST} and '오류' in view.title['text']
    wrist.append((clock(), broken))
    view.refresh()
    assert not view.photos and '영상 오류' == view.result['text']
    front.append((clock(), colour(5)))
    wrist.append((clock(), colour(6)))
    view.refresh()
    assert len(view.photos) == 2 and '실시간' in view.result['text']
    view.toggle.invoke()
    panel.root.geometry('1240x660')
    panel.root.update_idletasks()
    assert not view.large and len(view.photos) == 2 and panel.viewer.list.winfo_ismapped()


@pytest.mark.parametrize('inspected,other', [(fy.FRONT, fy.WRIST), (fy.WRIST, fy.FRONT)])
def test_panel_inspection_leaves_other_camera_live(preview_panel, inspected, other):
    panel, clock = preview_panel
    view = panel.camera
    for slot in view.live_frames.values():
        slot.append((clock(), colour(1)))
    stream = deque([fy.PreviewFrame(colour(2), status='판독 중')], maxlen=1)
    panel.events.put(('yolo', (inspected, stream)))
    panel.poll()
    assert view.selected == yolo_view.BOTH and view.inspection_slot == inspected
    assert len(view.photos) == 2 and '판독 중' in view.result['text']
    stream.append(fy.PreviewFrame(colour(3), status='5장 판독', result='H'))
    view.live_frames[other].append((clock(), colour(4)))
    view.refresh()
    assert 'H 확정' == view.result['text'] and len(view.photos) == 2
    assert view.frames[other].colour.header.stamp.sec == 4
    clock.return_value += yolo_view.RESULT_SECONDS + .1
    for slot in view.live_frames.values():
        slot.append((clock(), colour(5)))
    view.refresh()
    assert view.inspection_slot is None and '실시간' in view.result['text']
    assert len(view.photos) == 2 and view.frames[inspected].colour.header.stamp.sec == 5
    view.tabs[yolo_view.YOLO].invoke()
    assert 'H 확정' == view.result['text'] and set(view.photos) == {yolo_view.YOLO}
    panel.events.put(('clear', '초기화'))
    panel.poll()
    assert view.selected == yolo_view.BOTH and len(view.photos) == 2
    assert view.tabs[yolo_view.YOLO]['state'] == 'disabled'


def test_panel_switches_camera_and_clears_old_result(preview_panel):
    panel, clock = preview_panel
    view = panel.camera
    front_slot = view.live_frames[fy.FRONT]
    view.tabs[fy.WRIST].invoke()
    assert set(view.live_frames) == {fy.WRIST}
    front_slot.append((clock(), colour(2)))
    view.refresh()
    assert not view.photos
    slot = view.live_frames[fy.WRIST]
    slot.append((clock(), colour(3)))
    view.refresh()
    assert view.photos and '손목' in view.title['text']
    clock.return_value += yolo_view.STALE_SECONDS + .1
    view.refresh()
    assert not view.photos and '끊김' in view.result['text']
    slot.append((clock(), colour(4)))
    view.refresh()
    assert view.photos and '실시간' in view.result['text']

    wrist = deque([fy.PreviewFrame(colour())], maxlen=1)
    panel.events.put(('yolo', (fy.WRIST, wrist)))
    panel.poll()
    panel.root.update_idletasks()
    assert '손목' in view.title['text'] and view.photos
    view.toggle.invoke()
    panel.root.update_idletasks()
    assert view.large and view.card.winfo_width() == panel.viewer.canvas.winfo_width()
    front = deque(maxlen=1)
    panel.events.put(('yolo', (fy.FRONT, front)))
    panel.poll()
    assert '정면' in view.title['text'] and not view.photos
    front.append(fy.PreviewFrame(colour(2), status='5장 판독', result='H'))
    panel.poll()
    assert 'H 확정' == view.result['text'] and view.photos
    # Resume the chosen live source without carrying boxes over to it.
    clock.return_value += yolo_view.RESULT_SECONDS + .1
    slot.append((clock(), colour(5)))
    view.refresh()
    assert view.large and view.selected == fy.WRIST and '실시간' in view.result['text']
    frame = view.frames[fy.WRIST]
    assert not frame.boxes and frame.colour.header.stamp.sec == 5
    view.tabs[yolo_view.YOLO].invoke()
    assert 'H 확정' == view.result['text'] and '정면' in view.title['text']
    view.toggle.invoke()
    panel.root.update_idletasks()
    assert not view.large and view.card.winfo_ismapped()
    slot.append((clock(), colour(6)))
    panel.events.put(('clear', '초기화'))
    panel.poll()
    assert view.card.winfo_ismapped() and view.photos and view.selected == fy.WRIST
    assert view.tabs[yolo_view.YOLO]['state'] == 'disabled'
    view.tabs[yolo_view.BOTH].invoke()
    assert set(view.photos) == {fy.WRIST}
    assert view.live_frames[fy.FRONT] is not front_slot


def test_pallet_preview_commit_reset_and_camera_coexistence(preview_panel):
    panel, _ = preview_panel
    view = panel.pallet
    bounds = (.19, .49, .30, .50)
    entry = dict(name='C4#1', height=.045, label='N', stl_pose='cylinder',
                 placement=dict(x=.24, y=.35, base=.025, layer=1, box=[.2, .31, .28, .39]))

    def send(kind, data):
        panel.events.put((kind, data))
        panel.poll()
        panel.root.update_idletasks()

    def texts():
        c = view.canvas
        return [c.itemcget(i, 'text') for i in c.find_all() if c.type(i) == 'text']

    send('pallet', (bounds, .025, ()))
    send('placement', entry)
    assert '0개 적재' in view.count['text'] and '배치 후보   C4#1' in texts()
    assert 'C4' in texts() and view.photo
    send('placement', dict(entry, area='F'))
    assert 'C4' not in texts() and 'F 버퍼   ·   라벨 N' in texts()
    send('pallet', (bounds, .025, (entry, dict(entry, area='F', name='C4#2'))))
    assert view.pending is None and view.count['text'] == '1개 적재  ·  버퍼 1'
    assert texts().count('C4') == 1
    view.filter.invoke()
    view.filter.invoke()
    assert view.layer == 2 and 'C4' not in texts()
    view.expand.invoke()
    panel.root.update_idletasks()
    assert view.large and view.card.winfo_height() == panel.viewer.canvas.winfo_height()
    view.fold.invoke()
    panel.root.update_idletasks()
    assert view.folded and not view.large and panel.camera.card.winfo_ismapped()
    view.fold.invoke()
    send('placement', entry)
    send('clear', '스캔 초기화')
    assert view.pending is None and 'C4' in texts()
    send('pallet', (bounds, .025, ()))
    assert '빈 팔레트' in texts() and 'C4' not in texts()


def test_series_panel_never_starts_the_next_round_from_an_event(preview_panel):
    panel, _ = preview_panel
    panel.thread = Mock()

    def show(kind, event):
        panel.events.put((kind, event))
        panel.poll()
        panel.root.update_idletasks()

    try:
        show('pallet', ((.19, .49, .30, .50), .025, ()))
        show('ready', '작업 대기')
        assert panel.series['text'] == '전체 적재 시작'
        panel.series.invoke()
        panel.series.invoke()
        assert panel.commands.get_nowait()[0] == 'series_start' and panel.commands.empty()
        show('refill', (1, 2, True, '잔여 2개'))
        assert '2개 재시도' in panel.series['text']
        assert str(panel.pallet_reset['state']) == str(panel.load['state']) == 'disabled'
        assert panel.commands.empty()
        panel.series.invoke()
        assert panel.commands.get_nowait()[0] == 'series_next'
        show('refill', (2, 4, False, '4개 공급 대기'))
        assert '공급 완료' in panel.series['text'] and '2차' in panel.series['text']
        assert panel.commands.empty()
        panel.multi_batch.invoke()
        assert panel.commands.get_nowait()[0] == 'series_end'
        show('batch_only', '2층 가능')
        assert str(panel.series['state']) == 'normal' and str(panel.load['state']) == 'disabled'
        show('full', '만재')
        assert str(panel.series['state']) == 'disabled'
    finally:
        panel.thread = None


def test_centered_button_is_a_separate_single_command(preview_panel):
    panel, _ = preview_panel
    panel.thread = Mock()
    try:
        for state, event, command in [
                ('observe', '수직 필요', None),
                ('ready', '작업 대기', 'series_center'),
                ('refill', (2, 4, False, '공급 대기'), 'series_center'),
                ('refill_center', (2, 2, True, '재시도'), 'series_center'),
                ('center_only', '중앙만 가능', 'series_center'),
                ('pending', '버퍼 대기', 'drain_center'),
                ('complete', '완료', None)]:
            panel.events.put((state, event))
            panel.poll()
            panel.root.update_idletasks()
            assert panel.centered.winfo_ismapped() and '60%' in panel.centered['text']
            if state in ('refill_center', 'center_only'):
                assert str(panel.series['state']) == 'disabled'
            assert panel.commands.empty()
            panel.centered.invoke()
            panel.centered.invoke()
            if command:
                assert panel.commands.get_nowait()[0] == command
            assert panel.commands.empty()
    finally:
        panel.thread = None


def test_panel_buffer_retry_at_22_and_upper_layer_filter(preview_panel):
    panel, _ = preview_panel
    panel.thread = Mock()
    try:
        entries = [dict(name=f'B1#{i+1}', label='N', height=.04, stl_pose='box',
                        placement=dict(x=.23+.08*(i//8), y=.35,
                                       box=[.20, .32, .27, .365], base=.025+.04*(i%8),
                                       layer=1+i%8)) for i in range(22)]
        entries[-1]['area'] = 'N'
        panel.events.put(('pallet', ((.19, .49, .30, .50), .025, entries)))
        panel.events.put(('pending', '팔레트 21/22 · 버퍼 1개 남음'))
        panel.poll()
        assert '재시도' in panel.series['text'] and str(panel.multi_batch['state']) == 'disabled'
        assert panel.commands.empty()
        for layer in (*range(1, 9), 0):
            panel.pallet.filter.invoke()
            assert panel.pallet.layer == layer
            if layer == 8:
                canvas = panel.pallet.canvas
                assert '● 8층 2개' in [canvas.itemcget(i, 'text') for i in canvas.find_all()
                                     if canvas.type(i) == 'text']
        panel.series.invoke()
        assert panel.commands.get_nowait()[0] == 'drain'
    finally:
        panel.thread = None
