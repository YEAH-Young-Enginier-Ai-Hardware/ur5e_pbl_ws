"""Live RGB and sticker inspection in one camera card. Only the Tk thread draws."""
from datetime import datetime
import time
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

from pbl_perception.cad_viewer import AMBER, CYAN, DIM, INK, NAVY, OK, PANEL, button, label
from pbl_perception.debug_view import draw_yolo

from .front_yolo import FRONT, WRIST, PreviewFrame
from .live_camera import LiveCamera
from .pallet_stl import LABELS, label_key

STALE_SECONDS = 2.
RESULT_SECONDS = 3.
YOLO = 'yolo'
BOTH = 'both'
CAMERAS = {FRONT: '정면', WRIST: '손목'}


def render(frame, width, height):
    """Fit the full RGB image and annotate a separate buffer at display resolution."""
    colour = frame.colour
    if (colour.encoding not in ('rgb8', 'bgr8') or min(colour.width, colour.height) <= 0
            or colour.step < colour.width * 3):
        raise ValueError('Invalid colour image')
    scale = min(width / colour.width, height / colour.height)
    size = (max(1, round(colour.width * scale)), max(1, round(colour.height * scale)))
    # Resize before converting channels so live HD frames never need a full-size copy.
    pixels = np.ndarray((colour.height, colour.width, 3), np.uint8, buffer=colour.data,
                        strides=(colour.step, 3, 1))
    image = cv2.resize(pixels, size, interpolation=cv2.INTER_LINEAR)
    if frame.boxes:
        if colour.encoding == 'rgb8':
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        draw_yolo(image, [(b['code'], b['score'], b['xyxy'], b.get('drop', '')) for b in frame.boxes], scale)
    if frame.boxes or colour.encoding == 'bgr8':
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image)


class YoloView:
    """Show both cameras or one selected view, optionally enlarged over the cloud."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.stream = self.inspection = self.return_at = None
        self.selected = self.live_source = self.inspection_slot = None
        self.frames, self.photos, self.last_received = {}, {}, {}
        self.live_error = ''
        self.large = False
        self.cell_slot = None
        self.card = tk.Frame(viewer.body.master, bg=PANEL)
        bar = tk.Frame(self.card, bg=PANEL)
        bar.pack(fill='x', padx=9, pady=5)
        self.tabs = {}
        for source, name in ((BOTH, '동시'), *CAMERAS.items(), (YOLO, 'YOLO')):
            tab = button(bar, name, lambda s=source: self.select(s))
            tab.configure(padx=6, pady=2)
            tab.pack(side='left', padx=(0, 3))
            self.tabs[source] = tab
        self.tabs[YOLO].configure(state='disabled')
        self.toggle = button(bar, '확대', self.toggle_size)
        self.toggle.configure(bg='#263D55', padx=10, pady=2)
        self.toggle.pack(side='right')
        self.result = label(bar, '', 10, INK, True)
        self.result.pack(side='right', padx=7)
        footer = tk.Frame(self.card, bg=PANEL)
        footer.pack(side='bottom', fill='x', padx=9, pady=5)
        self.title = label(footer, '', 9, INK, True)
        self.title.pack(side='left')
        self.detail = label(footer, '', 9, DIM)
        self.detail.pack(side='right')
        self.canvas = tk.Canvas(self.card, bg=NAVY, highlightthickness=0, height=207, cursor='hand2')
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Button-1>', lambda _: self.toggle_size())
        self.canvas.bind('<Configure>', self.draw)
        viewer.body.bind('<Configure>', self.resize, add='+')
        self.live = LiveCamera()
        self.card.bind('<Destroy>', lambda _: self.live.close())
        self.compact()
        self.select(BOTH)

    def start(self, namespace, stream):
        """In dual view, keep the other camera live throughout the inspection."""
        self.inspection_source, self.stream, self.inspection = namespace, stream, None
        self.tabs[YOLO].configure(state='normal')
        if self.selected == BOTH and namespace in CAMERAS:
            self.inspection_slot, self.return_at = namespace, None
            self.draw()
        else:
            self.select(YOLO)

    def select(self, source):
        self.selected, self.return_at = source, None
        self.inspection_slot = YOLO if source == YOLO else None
        for key, tab in self.tabs.items():
            tab.configure(bg='#21536A' if source == key else PANEL, fg=CYAN if source == key else INK)
        if source != YOLO and self.live_source != source:
            self.live_source = source
            sources = tuple(CAMERAS) if source == BOTH else (source,)
            self.live_frames = self.live.select(*sources)
            for key in CAMERAS.keys() - self.live_frames.keys():
                self.frames.pop(key, None)
                self.last_received.pop(key, None)
        self.resize()
        if source != YOLO:
            self.refresh_live(time.monotonic())
        self.draw()

    def resize(self, event=None):
        if not self.large and self.cell_slot is None:
            # Leave room for the candidate list at the minimum panel height.
            height = event.height if event else self.viewer.body.winfo_height()
            desired = 418 if self.selected == BOTH else 207
            self.canvas.configure(height=min(desired, max(110, height - 250)))

    def compact(self):
        self.card.place_forget()
        self.large = False
        if self.cell_slot is None:
            self.resize()
            self.card.pack(in_=self.viewer.count.master, before=self.viewer.count, fill='x', pady=(0, 10))
        else:
            self.card.pack(in_=self.cell_slot, fill='both', expand=True)
        self.card.lift()
        self.toggle.configure(text='확대')

    def dock(self, slot=None):
        """Move the card without restarting subscriptions or consuming another YOLO frame."""
        self.card.pack_forget()
        self.cell_slot = slot
        self.compact()

    def toggle_size(self):
        if self.large:
            self.compact()
        else:
            self.card.pack_forget()
            target = self.cell_slot.master if self.cell_slot is not None else self.viewer.canvas
            self.card.place(in_=target, relwidth=1, relheight=1)
            self.card.lift()
            self.toggle.configure(text='축소' if self.cell_slot is not None else '3D 보기')
            self.large = True

    def clear(self):
        """Clear only inspection evidence on a new scene or task disconnect."""
        self.stream = self.inspection = self.return_at = None
        self.tabs[YOLO].configure(state='disabled')
        if self.inspection_slot is not None:
            self.select(self.live_source)

    def refresh(self):
        now = time.monotonic()
        changed = False
        if self.stream:
            self.inspection = self.stream.popleft()
            if self.inspection_slot is not None:
                changed = True
                if self.inspection.result:
                    self.return_at = now + RESULT_SECONDS
        if self.return_at is not None and now >= self.return_at:
            self.select(self.live_source)
            return
        if self.selected != YOLO:
            changed |= self.refresh_live(now)
        if changed:
            self.draw()

    def refresh_live(self, now):
        changed = self.live.error != self.live_error
        self.live_error = self.live.error
        for source, slot in self.live_frames.items():
            if slot:
                self.last_received[source], colour = slot.popleft()
                self.frames[source] = PreviewFrame(colour)
                changed = True
            if source in self.frames and (self.live_error or now - self.last_received[source] > STALE_SECONDS):
                del self.frames[source]
                changed = True
        return changed

    def show_live(self, states):
        if self.live_error:
            status = '연결 재시도'
        elif len(self.photos) == len(states):
            status = '● 실시간'
        elif self.photos:
            status = '1/2 수신'
        elif self.frames:
            status = '영상 오류'
        else:
            status = '수신 끊김' if self.last_received else '연결 대기'
        self.result.configure(text=status, fg=OK if len(self.photos) == len(states) else AMBER)
        if self.live_source == BOTH:
            for source, widget in ((FRONT, self.title), (WRIST, self.detail)):
                widget.configure(text=f'{CAMERAS[source]}  {states[source]}', fg=INK if source in self.photos else AMBER)
        else:
            source = self.live_source
            detail = source + '/color/image_raw'
            if self.photos:
                colour = self.frames[source].colour
                detail = f'{states[source]}  ·  {colour.width} × {colour.height}'
            self.title.configure(text=CAMERAS[source] + ' 카메라', fg=INK)
            self.detail.configure(text=detail, fg=DIM)

    def show_inspection(self):
        frame = self.inspection
        self.title.configure(text='손목 윗면' if self.inspection_source == WRIST else '고정 정면', fg=INK)
        self.detail.configure(fg=DIM)
        if frame is None:
            self.result.configure(text='촬영 중', fg=CYAN)
            self.detail.configure(text='카메라 영상 대기 중')
            return
        if frame.result:
            key = label_key(frame.result)
            name, colour = LABELS[key]
            self.result.configure(text=f'{key} {name}', fg=colour)
            detail = '판정 영상  ·  ' + frame.status if frame.colour is not None else frame.status
        else:
            self.result.configure(text=frame.status or '촬영 중', fg=CYAN)
            detail = f'검출 {len(frame.boxes)}개' if frame.status else '카메라 입력'
        stamp = frame.colour.header.stamp if frame.colour is not None else None
        clock = datetime.fromtimestamp(stamp.sec).strftime('%H:%M:%S') if stamp else ''
        self.detail.configure(text=f'{clock}  ·  {detail}' if clock else detail)

    def draw(self, event=None):
        self.canvas.delete('all')
        self.photos.clear()
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(w, h) < 8:
            return
        if self.selected == BOTH:
            # Split along the axis that gives two 16:9 feeds the most space.
            if w * 9 > h * 16:
                half = (w - 4) // 2
                tiles = ((FRONT, 0, 0, half, h), (WRIST, w - half, 0, half, h))
            else:
                half = (h - 4) // 2
                tiles = ((FRONT, 0, 0, w, half), (WRIST, 0, h - half, w, half))
        else:
            tiles = ((self.selected, 0, 0, w, h),)
        states = {key: self.draw_tile(key, x, y, tw, th) for key, x, y, tw, th in tiles}
        if self.inspection_slot is not None:
            self.show_inspection()
        else:
            self.show_live(states)

    def draw_tile(self, key, x, y, w, h):
        inspecting = key == self.inspection_slot
        frame = self.inspection if inspecting else self.frames.get(key)
        cx, cy = x + w/2, y + h/2
        if self.selected == BOTH:
            self.canvas.create_rectangle(x, y, x+w, y+h, fill='#111E30', outline='')
        if frame is None or frame.colour is None:
            if inspecting:
                status = '영상 대기 중' if frame is None else '수신 영상 없음'
            else:
                status = '수신 끊김' if key in self.last_received else '연결 대기'
            message = (CAMERAS[key] + '  ·  ' if self.selected == BOTH else '') + status
            if not inspecting and self.live_error and self.selected != BOTH:
                message = self.live_error
            self.canvas.create_text(cx, cy, fill=DIM, text=message, width=max(w - 24, 1), justify='center')
            return status
        try:
            photo = ImageTk.PhotoImage(render(frame, w, h), master=self.canvas)
        except (ValueError, TypeError, KeyError, cv2.error, tk.TclError):
            self.canvas.create_text(cx, cy, fill=AMBER, text='영상 표시 실패')
            return '영상 오류'
        self.photos[key] = photo
        self.canvas.create_image(cx, cy, image=photo)
        if self.selected == BOTH:
            name = CAMERAS[key] + (' · YOLO' if inspecting else '')
            left, top = cx - photo.width()/2 + 6, cy - photo.height()/2 + 6
            tag = self.canvas.create_text(left+6, top+2, text=name, anchor='nw', fill=CYAN if inspecting else INK,
                                          font=('Noto Sans CJK KR', 9, 'bold'))
            _, _, right, bottom = self.canvas.bbox(tag)
            bg = self.canvas.create_rectangle(left, top, right+5, bottom+2, fill=NAVY, outline='')
            self.canvas.tag_lower(bg, tag)
        return datetime.fromtimestamp(frame.colour.header.stamp.sec).strftime('%H:%M:%S')
