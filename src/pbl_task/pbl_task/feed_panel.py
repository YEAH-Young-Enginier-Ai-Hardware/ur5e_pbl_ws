"""Operator panel for one wrist observation or one front90 cycle per click."""
from collections import deque
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import time
from types import SimpleNamespace

import rclpy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_srvs.srv import Trigger
from tf2_ros import TransformException

from . import real_vertical, wrist_scan
from .labels import rotation_matrix
from .real_feed import Failure, RealFeed, task_args

SCAN_LABELS = {view: f'{angle}°' if angle else '수직' for view, angle in wrist_scan.VIEWS.items()}
SCAN_LABELS.update({name: f'{p[2]*1000:.0f} mm' for name, p in wrist_scan.NEAR_VIEWS.items()})


def scene_event(node, tilt=None):
    """Pair the task's published candidates with the exact cloud used for this scan."""
    from pbl_perception.cad_viewer import attach_metrics, task_scene, wrist_tilt

    result = node.detected_frame
    stamp = Time.from_msg(result.header.stamp)
    detector = next((line[3:] for line in node.detection_report.splitlines()
                     if line.startswith('3D cad_')), '')
    cloud = None
    if detector:
        # The two topics may arrive in either order. Don't trigger another camera capture.
        deadline = time.monotonic() + .45
        while True:
            cloud = next((c for c in reversed(node.clouds) if c.header == result.header), None)
            if cloud is not None or time.monotonic() >= deadline:
                break
            node.pause(.03)
    scene = task_scene(result, cloud)
    if getattr(node, 'capture_history', None) and node.capture_history[0] == 'finish':
        detector = '다각도 3D · 425 mm · 수직과 양쪽 35°'
        if '3D 고정 융합' in node.detection_report:
            detector += ' + 고정'
        elif '3D 고정 제외' in node.detection_report:
            detector += ' · 고정 제외'
        if getattr(node, 'registration_error', ''):
            detector = '정합 보류 · 원본 점군 · 파지 차단'
            warning = '정합 보류 · '+node.registration_error
            scene = (*scene[:3], warning+(' · '+scene[3] if scene[3] else ''))
        attach_metrics(scene[0], node.close_entries)
    try:
        pose = node.tf.lookup_transform('world', wrist_scan.WRIST_CAMERA, stamp).transform
        for obj in scene[0]:
            obj.range_mm = (pose.translation.z-obj.center[2])*1000
        if tilt is None:
            tilt = wrist_tilt(rotation_matrix(pose.rotation))
    except TransformException:
        pass
    return scene, stamp.nanoseconds, tilt, detector or '인식 결과'


def report_detections(node, objects, report):
    for line in getattr(node, 'detection_report', '').splitlines():
        if line.startswith('3D '):
            report('log', line.replace('STL median', 'STL 거리 중앙값').replace(
                'within 3 mm', '3 mm 이내').replace('top ', '윗면 점 '))
    for obj in objects:
        status = '인식' if obj.accepted else '제외 ' + obj.reason
        if obj.reason == 'wide scan obstacle':
            status = '585 mm에서 확인 · 장애물로 유지'
        report('log', f'{obj.code or obj.shape}  {obj.length*1000:.0f} × '
               f'{obj.width*1000:.0f} × {obj.height*1000:.0f} mm   {status}')


def operate(node, commands, report):
    """Wait with an empty gripper. Only the upright view allows loading."""
    while rclpy.ok():
        node.require_empty()
        if node.pallet.check():
            raise Failure('팔레트 기록을 확인하세요.')
        upright = node.at_scan()
        can_load = upright and node.deck_available()
        while not commands.empty():
            commands.get_nowait()
        if can_load:
            report('ready', f'팔레트 {len(node.saved)}개 · 다음 {len(node.saved)+1}번째')
        elif upright:
            report('full', '1층이 가득 찼습니다. 인식만 가능합니다.')
        elif node.at_near_scan():
            report('near', '근거리 관찰 중 · 다른 촬영과 적재 전 수직 스캔으로 복귀하세요.')
        else:
            report('observe', '적재하려면 수직 스캔을 선택하세요.')
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.05)
            try:
                action, stamp = commands.get_nowait()
                break
            except Empty:
                pass
        else:
            return False
        if action == 'quit':
            return True
        if action not in ('check', 'close_check', 'load', 'save', 'save_multi', 'reset', 'multi', 'multi_load',
                          *SCAN_LABELS) or not 0 <= time.monotonic() - stamp <= 2:
            raise Failure('입력이 만료됐습니다. 다시 연결하세요.')
        if action in ('load', 'multi_load') and not can_load:
            raise Failure('수직 스캔 자세와 팔레트 빈자리를 확인하세요.')
        if action == 'reset':
            wrist_scan.reset_views(node)
            report('clear', '촬영 데이터 초기화 완료 · 팔레트 기록 유지')
            continue
        if action == 'multi':
            if not upright:
                raise Failure('수직 스캔에서 다각도 촬영을 시작하세요.')
            objects = node.multiview()
            node.report_scene()
            report_detections(node, objects, report)
            if getattr(node, 'registration_error', ''):
                report('log', '정합 보류 · 425 mm 유지 · 다각도 저장으로 확인하세요.')
            else:
                report('log', f'다각도 복원 완료 · {sum(o.accepted for o in objects)}/{len(objects)}개 통과 · 파지 없음')
            continue
        if action == 'close_check':
            with node.close_detector() as client:
                objects, tilt = wrist_scan.detect_at_rest(node, close_client=client)
            report('scene', (*scene_event(node, tilt), node.close_entries))
            report_detections(node, objects, report)
            report('log', '근접 확인 완료 · 이동 및 파지 없음')
            continue
        if action in SCAN_LABELS or (action == 'check' and not can_load):
            if action == 'check':
                objects, tilt = wrist_scan.detect_at_rest(node)
            else:
                objects, tilt = node.scan_step(action)
            node.report_scene(tilt)
            report_detections(node, objects, report)
            if action in wrist_scan.NEAR_VIEWS:
                report('log', f'근거리 관찰 · 카메라 월드 Z {SCAN_LABELS[action]} · 복귀는 수직 스캔')
            report('log', f'손목 {tilt:.1f}° · 인식 {sum(o.accepted for o in objects)}/{len(objects)}개'
                   ' · 현재 자세 유지')
            continue
        if action in ('save', 'save_multi'):
            suffix = 'multiview/save' if action == 'save_multi' else 'save_cad'
            client = node.create_client(Trigger, '/pbl/perception/'+suffix)
            try:
                if client.wait_for_service(timeout_sec=.5):
                    result = node.wait(client.call_async(Trigger.Request()), 5., 'save CAD snapshot')
                    report('log', ('3D 저장 완료 ' if result.success else '3D 저장 실패 ') + result.message)
                else:
                    report('log', '3D 모드에서만 저장할 수 있습니다.')
            finally:
                node.destroy_client(client)
            continue
        preview = action == 'check'
        found = (node.feed_step(multiview=True) if action == 'multi_load'
                 else node.feed_step(preview=preview))
        if action == 'multi_load' and getattr(node, 'registration_error', ''):
            node.report_scene()
            report_detections(node, [], report)
            report('log', '정합 보류 · 적재 취소 · 다각도 저장 가능')
        elif not found:
            report('log', '파지 가능한 물체가 없습니다. 위치와 검출 결과를 확인하세요.')
        elif preview:
            report('log', '정지 인식 확인 완료 · 실제 적재 시 다시 스캔합니다.')
        else:
            report('log', f'{node.saved[-1]["name"]} 적재 및 스캔 복귀 완료')
    return False


def worker(speed, commands, events):
    def report(kind, text):
        events.put((kind, text))

    class PanelFeed(RealFeed):
        def __init__(self):
            super().__init__()
            self.clouds = deque(maxlen=3)
            self.create_subscription(PointCloud2, '/pbl/perception/cloud', lambda msg: self.clouds.append(msg), 3)

        def report_scene(self, tilt=None):
            report('scene', scene_event(self, tilt))

        def report_delayed(self, objects, message):
            scene, stamp, tilt, _ = scene_event(self)
            report('scene', (scene, stamp, tilt, '다각도 425 mm · 시간 초과 · 표시 전용 · 파지 차단'))
            report_detections(self, objects, report)
            report('log', message + ' · 다각도 저장 가능 · 자동 복귀 없음')

        def report_close(self, seen, index, problem):
            report('log', '근접 재검증 · ' + (problem or '통과'))
            report_detections(self, seen, report)
            report('close', (*scene_event(self), self.close_entries, self.source_index, index, problem))

        def run_feed(self):
            return operate(self, commands, report)

        def select_part(self, objects):
            self.report_scene()
            report_detections(self, objects, report)
            grasp = super().select_part(objects)
            if grasp:
                report('log', f'선택한 물체  {grasp.obj.code}')
            return grasp

        def run_action(self, client, goal, timeout, what):
            report('log', what)
            return super().run_action(client, goal, timeout, what)

    # real_vertical.main owns the shared task lock and handles shutdown.
    options = SimpleNamespace(speed=speed, execute=True, detector=False)
    try:
        real_vertical.main(PanelFeed, task_args(options), on_error=lambda text: report('log', text))
    except SystemExit as exc:
        report('log', f'작업 중단 ({exc.code}). 현장 상태와 위 메시지를 확인하세요.')
    except Exception as exc:
        report('log', str(exc))
    finally:
        report('done', '연결 종료 · 다시 시작하려면 연결을 누르세요.')


class Panel:
    def __init__(self, root, *, preview=Path('data/analysis/front_preview.json')):
        import tkinter as tk
        from tkinter import ttk
        from tkinter.scrolledtext import ScrolledText

        from pbl_perception.cad_viewer import BAD, CYAN, DIM, INK, NAVY, PANEL, Viewer, label

        self.root = root
        self.viewer = Viewer(root, SimpleNamespace(snapshot=None, preview=preview), operator=True)
        self.viewer.on_change = self.comparison_changed
        root.protocol('WM_DELETE_WINDOW', self.close)
        frame = tk.Frame(self.viewer.sidebar, bg=PANEL)
        frame.pack(fill='both', expand=True, padx=15, pady=14)
        self.speed = tk.StringVar(value='standard')
        self.safe = tk.BooleanVar()
        self.state = tk.StringVar(value='연결 전 · 실물 작업 대기')
        self.events = Queue()
        self.commands = Queue()
        self.thread = None
        self.ready = self.closing = self.can_load = self.upright = self.near = False

        style = ttk.Style(root)
        style.theme_use('clam')
        tile, muted = '#263D55', '#8296AC'
        font = ('Noto Sans CJK KR', 10)
        for name, bg, fg in [('Task', tile, INK), ('Move', '#224E62', CYAN), ('Load', CYAN, NAVY)]:
            key = name + '.TButton'
            style.configure(key, font=(*font, 'bold'), anchor='center', borderwidth=0, relief='flat',
                            padding=(5, 7), background=bg, foreground=fg)
            style.map(key, foreground=[('disabled', muted), ('active', INK)],
                      background=[('disabled', '#203349'), ('active', '#346481')])
        for key in ('TRadiobutton', 'TCheckbutton'):
            style.configure(key, font=font, foreground=INK, background=PANEL,
                            indicatorbackground=tile, indicatorforeground=CYAN)
            style.map(key, foreground=[('disabled', DIM)], background=[('active', PANEL)],
                      indicatorbackground=[('selected', CYAN), ('!selected', tile)],
                      indicatorforeground=[('selected', NAVY)])

        def row(top=6):
            line = tk.Frame(frame, bg=PANEL)
            line.pack(fill='x', pady=(top, 0))
            return line

        def control(parent, title, cmd, style='Task'):
            return ttk.Button(parent, text=title, command=cmd, style=style+'.TButton', width=1)

        line = row(0)
        label(line, '실물 작업', 16, bold=True).pack(side='left')
        self.connect = control(line, '로봇 연결', self.start)
        self.connect.pack(side='right', ipadx=38)
        self.indicator = label(frame, '', 10, CYAN, True, textvariable=self.state, wraplength=309)
        self.indicator.pack(fill='x', pady=(8, 6))
        label(frame, '관절  /  운반  /  정면 검사 속도 배율', 9, DIM).pack(anchor='w')
        line = row(2)
        self.modes = []
        for name, title in [('standard', '기본 10 / 8 / 5%'), ('fast', '고속 15 / 10 / 8%')]:
            radio = ttk.Radiobutton(line, text=title, variable=self.speed, value=name)
            radio.pack(side='left', expand=True)
            self.modes.append(radio)
        label(frame, '이동 없이 현재 자세에서 확인', 9, DIM).pack(anchor='w', pady=(7, 0))
        line = row(2)
        self.preview = control(line, '정지 인식', lambda: self.submit('check'))
        self.preview.pack(side='left', fill='x', expand=True, padx=(0, 5))
        self.close_check = control(line, '근접 확인', lambda: self.submit('close_check'))
        self.close_check.pack(side='left', fill='x', expand=True, padx=(0, 5))
        self.save = control(line, '작업 3D 저장', lambda: self.submit('save'))
        self.save.pack(side='left', fill='x', expand=True)
        label(frame, '실물 이동 전 확인', 11, INK, True).pack(anchor='w', pady=(12, 3))
        self.confirm = ttk.Checkbutton(frame, variable=self.safe, command=self.update_buttons,
            text='팔레트 기록 · 후방 공간 · 배선 여유 확인\n전원 퇴장 · 접근 차단 · 즉시 정지 감독 확보')
        self.confirm.pack(anchor='w')
        label(frame, '손목 스캔  ·  카메라 월드 Z 또는 각도  ·  최대 10%', 9, DIM).pack(anchor='w', pady=(10, 0))
        line = row(4)
        self.scans = []
        for view, title in SCAN_LABELS.items():
            home = view == 'vertical_compact'
            button = control(line, '수직 스캔' if home else title, lambda v=view: self.submit(v), 'Move')
            button.pack(side='left', fill='x', expand=True, padx=(0, 2),
                        ipadx=10 if home else (8 if view in wrist_scan.NEAR_VIEWS else 0))
            self.scans.append(button)
        label(frame, '425 mm 좌우 35°  ·  최대 8%  ·  수직에서 시작', 9, DIM).pack(anchor='w', pady=(7, 0))
        line = row(3)
        self.multi = control(line, '다각도 3D 스캔만', lambda: self.submit('multi'), 'Move')
        self.multi.pack(side='left', fill='x', expand=True, padx=(0, 4), ipadx=14)
        self.save_multi = control(line, '다각도 저장', lambda: self.submit('save_multi'))
        self.save_multi.pack(side='left', fill='x', expand=True, padx=(0, 4))
        self.reset = control(line, '스캔 초기화', lambda: self.submit('reset'))
        self.reset.pack(side='left', fill='x', expand=True)
        label(frame, '실물 1개 적재  ·  새로 촬영 후 90° 검사', 10, INK, True).pack(anchor='w', pady=(8, 0))
        line = row(3)
        self.load = control(line, '수직 촬영 + 적재', lambda: self.submit('load'), 'Load')
        self.load.pack(side='left', fill='x', expand=True, padx=(0, 4))
        self.multi_load = control(line, '다각도 촬영 + 적재', lambda: self.submit('multi_load'), 'Load')
        self.multi_load.pack(side='left', fill='x', expand=True)
        label(frame, '작업 기록', 11, INK, True).pack(anchor='w', pady=(10, 4))
        label(frame, '보충 전 현장 안전 정지 절차를 따르세요.\n이 창은 비상 정지 장치가 아닙니다.', 9, BAD,
              justify='left').pack(side='bottom', anchor='w', pady=(9, 0))
        self.log = ScrolledText(frame, width=30, height=4, state='disabled', wrap='word',
                                bg=NAVY, fg=INK, relief='flat', highlightthickness=0, font=font,
                                padx=9, pady=7, spacing3=4)
        self.log.pack(fill='both', expand=True)
        self.update_buttons()
        root.after(80, self.poll)

    def comparison_changed(self):
        self.safe.set(False)
        self.update_buttons()

    def update_buttons(self):
        idle = self.thread is None
        ready = self.ready and not self.viewer.busy
        self.viewer.take.config(state='normal' if not self.viewer.busy and (self.ready or idle) else 'disabled')
        self.connect.configure(text='로봇 연결' if idle else '연결 종료',
                               state='normal' if ready or (idle and not self.viewer.busy) else 'disabled')
        for widget in self.modes:
            widget.configure(state='normal' if idle else 'disabled')
        for widget in (self.confirm, self.preview, self.close_check, self.save, self.save_multi, self.reset):
            widget.configure(state='normal' if ready else 'disabled')
        permitted = ready and self.safe.get()
        for view, button in zip(SCAN_LABELS, self.scans):
            allowed = (permitted and (view not in wrist_scan.NEAR_VIEWS or self.upright)
                       and (not self.near or view == 'vertical_compact'))
            button.configure(state='normal' if allowed else 'disabled')
        self.multi.configure(state='normal' if permitted and self.upright else 'disabled')
        for button in (self.load, self.multi_load):
            button.configure(state='normal' if permitted and self.can_load else 'disabled')

    def start(self):
        if self.viewer.busy:
            return
        if self.thread:
            if self.ready:
                self.disconnect()
            return
        self.commands = Queue()
        self.state.set('로봇과 팔레트 상태 확인 중')
        self.thread = Thread(target=worker, args=(self.speed.get(), self.commands, self.events))
        self.update_buttons()
        self.thread.start()

    def submit(self, action):
        if not self.ready or self.viewer.busy or (action in ('load', 'multi', 'multi_load', *SCAN_LABELS) and not self.safe.get()):
            return
        if action in ('multi', *wrist_scan.NEAR_VIEWS) and not self.upright:
            return
        if action in ('load', 'multi_load') and not self.can_load:
            return
        self.ready = False
        self.safe.set(False)
        if action in SCAN_LABELS:
            self.state.set(f'{SCAN_LABELS[action]} 이동 및 인식 중 · 접근 금지')
        else:
            self.state.set({'load': '실물 작업 진행 중 · 접근 금지', 'check': '정지 인식 중',
                            'close_check': '근접 바닥 및 표면 확인 중 · 이동 없음',
                            'reset': '스캔 초기화 중',
                            'multi': '다각도 촬영 이동 중 · 접근 금지',
                            'multi_load': '다각도 촬영과 실물 적재 중 · 접근 금지',
                            'save_multi': '최근 다각도 원본 저장 중',
                            'save': '직전 3D 데이터 저장 중'}[action])
        self.update_buttons()
        self.commands.put((action, time.monotonic()))

    def disconnect(self):
        self.safe.set(False)
        self.ready = False
        self.state.set('작업 연결 종료 중')
        self.update_buttons()
        self.commands.put(('quit', time.monotonic()))

    def close(self):
        if not self.thread:
            self.root.destroy()
        elif self.ready:
            self.closing = True
            self.disconnect()
        else:
            self.events.put(('log', '작업 중에는 창을 닫을 수 없습니다. 긴급 시 현장 정지 장치를 사용하세요.'))

    def poll(self):
        while not self.events.empty():
            kind, text = self.events.get_nowait()
            if kind == 'clear':
                self.viewer.clear_task()
            if kind == 'scene':
                self.viewer.show_task(*text)
                continue
            if kind == 'close':
                self.viewer.show_close(*text)
                continue
            if kind in ('ready', 'observe', 'near', 'full', 'done'):
                if kind == 'done':
                    self.thread.join()
                    self.thread = None
                    if self.closing:
                        self.root.destroy()
                        return
                self.safe.set(False)
                self.ready = kind in ('ready', 'observe', 'near', 'full')
                self.near = kind == 'near'
                self.can_load = kind == 'ready'
                self.upright = kind in ('ready', 'full')
                self.state.set(text)
                self.update_buttons()
            self.log.configure(state='normal')
            self.log.insert('end', text + '\n')
            self.log.see('end')
            self.log.configure(state='disabled')
        self.root.after(80, self.poll)


def main(*, speed='standard', connect=False, preview=Path('data/analysis/front_preview.json')):
    import tkinter as tk
    root = tk.Tk()
    panel = Panel(root, preview=preview)
    panel.speed.set(speed)
    if connect:
        root.after_idle(panel.start)
    else:
        root.after(100, panel.viewer.refresh)
    root.mainloop()
