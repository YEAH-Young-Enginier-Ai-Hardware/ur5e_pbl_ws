"""Read-only pallet display. World coordinates come from the placement planner."""
import json
import math
from pathlib import Path
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

from pbl_perception import cad, side_box, side_hex
from pbl_perception.cad_viewer import AMBER, CYAN, DIM, INK, NAVY, PANEL, button, label
from pbl_perception.catalog import CATALOG

LAYER_COLOURS = ((96, 226, 181), (99, 192, 255), (185, 156, 255), (255, 143, 174),
                 (239, 225, 106), (91, 226, 232), (209, 241, 152), (255, 163, 130))


def layer_colour(layer):
    return LAYER_COLOURS[(layer-1) % len(LAYER_COLOURS)]


def mesh(entry):
    """Transform the actual STL into release coordinates in mm, without scaling."""
    code = entry['name'].split('#')[0]
    spot = entry['placement']
    x0, y0, x1, y1 = spot['box']
    extent = np.array([x1-x0, y1-y0])*1000
    pose = entry.get('stl_pose')
    part = CATALOG[code]
    if not pose:
        # Old records stored the packing shape, including lying hexagons as boxes.
        options = side_box.poses(code) if part.shape == 'box' else (
            (side_box.HEX_SIDE,) if part.shape == 'hex' else ())

        def mismatch(key):
            shape = side_box.posed(code, key) if key else part
            dims = np.sort([shape.width, shape.length])*1000
            return abs(shape.height-entry['height'])*1000 + np.linalg.norm(dims-np.sort(extent))

        pose = min(('', *options), key=mismatch)
    vertices = cad.model(code)[1]
    if pose == side_box.HEX_SIDE:
        vertices = side_hex.from_stl(code, vertices)
    elif pose in side_box.SHAPES:
        vertices = side_box.from_stl(code, pose, vertices)
    else:
        vertices = vertices.copy()
    # Placement.box already accounts for closing axis, turned grasps and V tips.
    size = np.ptp(vertices[:, :2], axis=0)
    if np.linalg.norm(size[::-1]-extent) < np.linalg.norm(size-extent):
        vertices[:, :2] = vertices[:, :2] @ [[0, 1], [-1, 0]]
    vertices += np.array([spot['x'], spot['y'], spot['base']])*1000
    return vertices.reshape(-1, 3, 3)


def render(bounds, top, entries, pending, width, height, azimuth, elevation):
    """Orthographic view of convex catalog meshes, with a 50 mm grid on the deck."""
    x0, x1, y0, y1 = np.asarray(bounds)*1000
    z = top*1000
    deck = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    c, s = math.cos(azimuth), math.sin(azimuth)
    a, b = math.cos(elevation), math.sin(elevation)
    basis = np.array([[c, s, 0.], [s*b, -c*b, -a]])
    eye = np.array([s*a, -c*a, b])
    solids = []
    for entry in entries:
        if entry.get('area') in ('F', 'N'):
            continue
        triangles = mesh(entry)
        center = (triangles.min(axis=(0, 1)) + triangles.max(axis=(0, 1)))/2
        solids.append((entry, triangles, center))
    # Supersample triangle edges; fit both the whole board and the highest layer.
    bottom = deck - [0, 0, 11]
    points = np.vstack([deck, bottom, *(t.reshape(-1, 3) for _, t, _ in solids)]) @ basis.T
    lo, hi = points.min(axis=0), points.max(axis=0)
    scale = 2*min((width-32)/(hi[0]-lo[0]), (height-24)/(hi[1]-lo[1]))
    offset = np.array([width, height]) - scale*(lo+hi)/2

    def project(xyz):
        return np.rint(np.asarray(xyz) @ basis.T*scale + offset).astype(np.int32)

    image = np.full((2*height, 2*width, 3), (17, 30, 48), np.uint8)
    hull = cv2.convexHull(project(np.vstack([deck, bottom])))
    cv2.fillConvexPoly(image, hull, (52, 80, 108))
    face = project(deck)
    cv2.fillConvexPoly(image, face, (34, 55, 79))
    for x in np.arange(x0+50, x1, 50):
        cv2.line(image, *project([[x, y0, z], [x, y1, z]]), (53, 79, 102), 2)
    for y in np.arange(y0+50, y1, 50):
        cv2.line(image, *project([[x0, y, z], [x1, y, z]]), (53, 79, 102), 2)
    cv2.polylines(image, [face], True, (120, 161, 189), 2)
    # Keep labels on visible surfaces, including when layers overlap in top view.
    tags = []
    owners = np.zeros(image.shape[:2], np.int32)
    for entry, triangles, center in sorted(solids, key=lambda row: row[2] @ eye):
        planned = entry is pending
        color = np.array((255, 182, 78) if planned else layer_colour(entry['placement']['layer']))
        u, v, w = triangles.transpose(1, 0, 2)
        normals = np.cross(v-u, w-u)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
        # Some STLs have reversed winding. All parts in this catalog are convex.
        normals[((u-center)*normals).sum(axis=1) < 0] *= -1
        visible = normals @ eye > 1e-7
        lighting = .62 + .43*(normals[visible] @ [-.34, -.42, .84])
        colors = np.clip(lighting[:, None]*color, 0, 255).astype(np.uint8)
        pixels = project(triangles[visible])
        for triangle, shade in zip(pixels, colors.tolist()):
            cv2.fillConvexPoly(image, triangle, shade)
        outline = cv2.convexHull(pixels.reshape(-1, 2))
        cv2.fillConvexPoly(owners, outline, len(tags)+1)
        cv2.polylines(image, [outline], True, (255, 226, 146) if planned else (11, 34, 54),
                      4 if planned else 2)
        anchor = center.copy()
        anchor[2] = triangles[:, :, 2].max()
        tags.append((entry, project(anchor)))
    labels = [(entry, xy/2) for i, (entry, xy) in enumerate(tags, 1)
              if owners[xy[1], xy[0]] == i]
    return Image.fromarray(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)), labels


class PalletView:
    """Dock below the supply view. No ROS clients, motion or packing calls."""

    def __init__(self, viewer, camera):
        self.viewer, self.camera = viewer, camera
        self.entries, self.pending, self.bounds = (), None, None
        self.large = self.folded = False
        self.layer = 0
        self.azimuth, self.elevation = -.38, .91
        self.card = tk.Frame(viewer.body, bg=PANEL)
        bar = tk.Frame(self.card, bg=PANEL)
        bar.pack(fill='x', padx=9, pady=4)
        self.title = label(bar, '팔레트 3D', 11, INK, True)
        self.title.pack(side='left')
        self.count = label(bar, '', 10, CYAN, True)
        self.count.pack(side='left', padx=8)

        def control(text, command):
            widget = button(bar, text, command)
            widget.configure(padx=7, pady=2, bg='#263D55')
            widget.pack(side='right', padx=(4, 0))
            return widget

        self.fold = control('접기', self.toggle_fold)
        self.expand = control('확대', self.toggle_size)
        control('상단', lambda: self.angle(0., math.pi/2))
        control('사선', lambda: self.angle(-.38, .91))
        self.filter = control('전체 층', self.next_layer)
        self.canvas = tk.Canvas(self.card, highlightthickness=0, bg='#111E30', height=192, cursor='fleur')
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', self.draw)
        self.canvas.bind('<Button-1>', self.press)
        self.canvas.bind('<B1-Motion>', self.drag)
        self.canvas.bind('<Double-Button-1>', lambda _: self.toggle_size())
        viewer.body.bind('<Configure>', self.resize, add='+')
        self.dock()
        # The disconnected panel can show the last saved layout before the robot connects.
        path = Path.home() / 'ur5e_pbl_ws/data/real/pallet_state_vertical_x340.json'
        try:
            state = json.loads(path.read_text())
            self.set_board(state['pallet'], state['top'], state['placed'])
        except (OSError, KeyError, TypeError, ValueError):
            self.count.configure(text='연결 대기')

    def set_board(self, bounds, top, entries):
        self.bounds, self.top, self.entries = bounds, top, tuple(entries)
        self.pending = None
        if not self.entries or self.layer > self.highest_layer():
            self.show_layer(0)
        self.draw()

    def preview(self, entry):
        if entry is None and self.pending is None:
            return
        self.pending = entry
        if entry is not None or self.layer > self.highest_layer():
            self.show_layer(0)
        self.draw()

    def show_layer(self, layer):
        self.layer = layer
        self.filter.configure(text=f'{layer}층만' if layer else '전체 층', fg=CYAN if layer else INK)

    def highest_layer(self):
        entries = (*self.entries, self.pending)
        highest = max((e['placement']['layer'] for e in entries if e and not e.get('area')), default=0)
        return max(2, highest)

    def next_layer(self):
        self.show_layer((self.layer+1) % (self.highest_layer()+1))
        self.draw()

    def dock(self):
        self.large = False
        self.card.place_forget()
        self.card.pack(side='bottom', before=self.viewer.canvas, fill='x', pady=(8, 0))
        self.expand.configure(text='확대')
        self.resize()

    def resize(self, event=None):
        if not self.large:
            height = self.viewer.body.winfo_height()
            self.canvas.configure(height=max(126, min(228, int(height*.32))))

    def toggle_fold(self):
        if self.large:
            self.dock()
        self.folded = not self.folded
        if self.folded:
            self.canvas.pack_forget()
        else:
            self.canvas.pack(fill='both', expand=True)
        self.fold.configure(text='펼치기' if self.folded else '접기')

    def toggle_size(self):
        if self.large:
            self.dock()
            return
        if self.folded:
            self.toggle_fold()
        if self.camera.large:
            self.camera.compact()
        self.large = True
        self.card.pack_forget()
        self.card.place(in_=self.viewer.canvas, relwidth=1, relheight=1)
        self.card.lift()
        self.expand.configure(text='축소')

    def angle(self, azimuth, elevation):
        self.azimuth, self.elevation = azimuth, elevation
        self.draw()

    def press(self, event):
        self.start = event.x, event.y, self.azimuth, self.elevation

    def drag(self, event):
        x, y, az, el = self.start
        self.angle(az+(event.x-x)*.009, max(.15, min(math.pi/2, el+(event.y-y)*.009)))

    def draw(self, event=None):
        canvas = self.canvas
        canvas.delete('all')
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if self.bounds is None:
            canvas.create_text(w/2, h/2, text='연결하면 팔레트 적재 기록을 표시합니다', fill=DIM)
            return
        try:
            self.draw_board(w, h)
        except (KeyError, IndexError, TypeError, ValueError, RuntimeError, OSError, cv2.error):
            canvas.delete('all')
            canvas.create_text(w/2, h/2, text='팔레트 표시 실패 · 적재 기록과 STL 확인', fill=AMBER)

    def draw_board(self, w, h):
        placed = [e for e in self.entries if not e.get('area')]
        buffered = len(self.entries)-len(placed)
        self.count.configure(text=f'{len(placed)}개 적재' + (f'  ·  버퍼 {buffered}' if buffered else ''))
        if self.folded or w < 300 or h < 90:
            return
        deck = [e for e in placed if not self.layer or e['placement']['layer'] == self.layer]
        if self.pending and (not self.layer or self.pending['placement']['layer'] == self.layer):
            deck.append(self.pending)
        c = self.canvas
        split = w - (216 if w >= 600 else 174)
        image, tags = render(self.bounds, self.top, deck, self.pending, split, h, self.azimuth, self.elevation)
        self.photo = ImageTk.PhotoImage(image, master=c)
        c.create_image(0, 0, image=self.photo, anchor='nw')

        def text(x, y, value, color=DIM, size=10, bold=False, anchor='w'):
            return c.create_text(x, y, text=value, fill=color, anchor=anchor,
                                 font=('Noto Sans CJK KR', size, 'bold' if bold else 'normal'))

        for entry, (x, y) in tags:
            name = entry['name'] if self.large else entry['name'].split('#')[0]
            tag = text(x, y, name, NAVY, 10 if self.large else 9, True, 'center')
            l, t, r, b = c.bbox(tag)
            bg = c.create_rectangle(l-2, t, r+2, b, outline='',
                                    fill=AMBER if entry is self.pending else '#E2EEF8')
            c.tag_lower(bg, tag)
        c.create_line(split, 12, split, h-12, fill='#2C455D')
        x = split + 14
        # In the docked view keep the selected (or highest) layer in view.
        highest = self.highest_layer()
        rows = max(2, min((highest+1)//2, (h-92)//17))
        first = max(1, (self.layer or highest)-2*rows+1)
        for i, layer in enumerate(range(first, min(first+2*rows, highest+1))):
            count = sum(e['placement']['layer'] == layer for e in placed)
            text(x + (i%2)*80, 12 + (i//2)*17, f'● {layer}층 {count}개',
                 '#%02x%02x%02x' % layer_colour(layer), 9, True)
        offset = (rows-2)*17
        item = self.pending or (self.entries[-1] if self.entries else None)
        if item:
            area, spot = item.get('area'), item['placement']
            destination = f'{area} 버퍼' if area in ('F', 'N') else f"{spot['layer']}층"
            stage = ('이동 예정' if area else '배치 후보') if self.pending else '최근 적재'
            text(x, offset+47, f"{stage}   {item['name']}", AMBER if self.pending else INK, 11, True)
            text(x, offset+71, f"{destination}   ·   라벨 {item['label']}", INK)
            text(x, offset+94, f"X {spot['x']*1000:.0f}   Y {spot['y']*1000:.0f} mm", DIM, 9)
            if h-offset >= 171:
                text(x, offset+115, f"바닥 Z {spot['base']*1000:.0f} mm", DIM, 9)
        else:
            text(x, 54, '빈 팔레트', INK, 11, True)
        if h-offset >= 187:
            text(x, h-40, '드래그로 회전', DIM, 9)
        text(x, h-18, 'STL · 계획 및 저장 좌표', DIM, 9)
