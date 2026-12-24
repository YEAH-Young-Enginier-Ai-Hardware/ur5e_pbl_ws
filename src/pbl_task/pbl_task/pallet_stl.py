"""Read-only pallet and buffer display using the planner's world coordinates."""
from collections import Counter
import json
import math
from pathlib import Path
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageTk

from pbl_cell.cell_layouts import LAYOUTS
from pbl_perception import cad, side_box, side_hex
from pbl_perception.cad_viewer import AMBER, CYAN, DIM, INK, NAVY, PANEL, button, label
from pbl_perception.catalog import CATALOG

LABELS = {'H': ('중량물', '#FFAA59'), 'N': ('일반', '#60BFFF'),
          'F': ('취급주의', '#FF809F'), '?': ('미확인', '#B4C0D0')}
REGIONS = {None: '팔레트', 'F': 'F 버퍼', 'N': 'N 버퍼'}


def label_key(value):
    # A part code like H1 and a buffer name like N do not identify the sticker.
    return value if value in LABELS else '?'


def region(entry):
    area = entry.get('area')
    return area if area in ('F', 'N') else None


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
    vertices = oriented_vertices(code, pose, extent)
    vertices += np.array([spot['x'], spot['y'], spot['base']])*1000
    return vertices.reshape(-1, 3, 3)


def oriented_vertices(code, pose, extent):
    """STL in mm, base at zero, with X/Y matching the requested footprint."""
    vertices = cad.model(code)[1]
    if pose == side_box.HEX_SIDE:
        vertices = side_hex.from_stl(code, vertices)
    elif pose in side_box.SHAPES:
        vertices = side_box.from_stl(code, pose, vertices)
    else:
        vertices = vertices.copy()
    size = np.ptp(vertices[:, :2], axis=0)
    if np.linalg.norm(size[::-1]-extent) < np.linalg.norm(size-extent):
        vertices[:, :2] = vertices[:, :2] @ [[0, 1], [-1, 0]]
    return vertices


def render(bounds, top, entries, pending, width, height, azimuth, elevation, *, area=None):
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
        if region(entry) != area:
            continue
        triangles = mesh(entry)
        center = (triangles.min(axis=(0, 1)) + triangles.max(axis=(0, 1)))/2
        solids.append((entry, triangles, center))
    # Supersample triangle edges; fit both the whole board and the highest layer.
    bottom = deck - [0, 0, 11]
    points = np.vstack([deck, bottom, *(t.reshape(-1, 3) for _, t, _ in solids)]) @ basis.T
    lo, hi = points.min(axis=0), points.max(axis=0)
    scale = 2*min((width-20)/(hi[0]-lo[0]), (height-16)/(hi[1]-lo[1]))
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
        color = np.array(ImageColor.getrgb(LABELS[label_key(entry.get('label'))][1]))
        if planned:
            color = np.array((255, 216, 96))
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
        self.card = tk.Frame(viewer.body.master, bg=PANEL)
        bar = tk.Frame(self.card, bg=PANEL)
        bar.pack(fill='x', padx=9, pady=4)
        self.title = label(bar, '적재 3D', 11, INK, True)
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
        self.canvas.bind('<Motion>', self.hover)
        self.canvas.bind('<Leave>', lambda _: self.detail())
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

    def set_board(self, bounds, top, entries, areas=None, buffer_top=-.015):
        self.bounds, self.top, self.entries = bounds, top, tuple(entries)
        # Offline records are from the vertical_x340 panel. Live events carry overrides.
        self.areas = areas if areas is not None else LAYOUTS['vertical_x340']['buffers']
        self.buffer_top = buffer_top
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
        highest = max((e['placement']['layer'] for e in entries if e and region(e) is None), default=0)
        return max(2, highest)

    def next_layer(self):
        self.show_layer((self.layer+1) % (self.highest_layer()+1))
        self.draw()

    def dock(self):
        self.large = False
        self.card.place_forget()
        self.card.pack(in_=self.viewer.body, side='bottom', before=self.viewer.canvas, fill='x', pady=(8, 0))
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
        self.photos, self.targets = [], {}
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if self.bounds is None:
            canvas.create_text(w/2, h/2, text='연결하면 팔레트 적재 기록을 표시합니다', fill=DIM)
            return
        try:
            self.draw_board(w, h)
        except (KeyError, IndexError, TypeError, ValueError, RuntimeError, OSError, cv2.error):
            canvas.delete('all')
            canvas.create_text(w/2, h/2, text='팔레트 표시 실패 · 적재 기록과 STL 확인', fill=AMBER)

    def text(self, x, y, value, color=INK, size=13, anchor='center', **kw):
        return self.canvas.create_text(x, y, text=value, fill=color, anchor=anchor,
                                       font=('Noto Sans CJK KR', -size, 'bold'), **kw)

    def hover(self, event):
        current = self.canvas.find_withtag('current')
        self.detail(self.targets.get(current[0]) if current else None)

    def detail(self, entry=None):
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        if not c.find_withtag('footer'):
            return
        c.delete('detail')
        item = entry or self.pending or (self.entries[-1] if self.entries else None)
        if item is None:
            self.text(w/2, h-13, '저장된 물체 없음', DIM, tags='detail')
            return
        spot = item['placement']
        key = label_key(item.get('label'))
        name, color = LABELS[key]
        stage = '배치 예정' if item is self.pending else ('선택' if entry else '최근 저장')
        where = f"{REGIONS[region(item)]} {spot['layer']}층"
        coords = '   '.join(f'{axis} {spot[field]*1000:.0f}' for axis, field in
                            (('X', 'x'), ('Y', 'y'), ('바닥 Z', 'base')))
        self.text(10, h-13, f"{stage}   {item['name']}    {key} {name}    ·    {where}",
                  color, 13 if w >= 510 else 12, 'w', tags='detail')
        if w >= 440:
            self.text(w-10, h-13, coords+' mm', DIM, 12, 'e', tags='detail')

    def badges(self, tags, left, top, width):
        # Place short sticker badges on visible tops. Keep hidden IDs in the inventory.
        c = self.canvas
        boxes = []
        for entry, (x, y) in sorted(tags, key=lambda pair: pair[0] is not self.pending):
            key = label_key(entry.get('label'))
            color = LABELS[key][1]
            prefix = '+' if entry is self.pending else ''
            x, y = left+x, top+y
            for suffix in (('  '+entry['name'], '') if self.large else ('',)):
                tag = self.text(x, y, prefix+key+suffix, color, 12 if self.large else 11)
                l, t, r, b = c.bbox(tag)
                dx = max(left+4-l, min(0, left+width-4-r))
                c.move(tag, dx, 0)
                l, t, r, b = c.bbox(tag)
                if any(l-6 < x1 and x0 < r+6 and t < y1 and y0 < b for x0, y0, x1, y1 in boxes):
                    c.delete(tag)
                    continue
                boxes.append((l, t, r, b))
                bg = c.create_rectangle(l-3, t, r+3, b, outline=AMBER if prefix else '', fill=NAVY)
                c.tag_lower(bg, tag)
                self.targets[tag] = self.targets[bg] = entry
                break

    def inventory(self, entries, left, y, width, columns, *, compact=False):
        rows = sorted(entries, key=lambda e: e['placement']['layer'], reverse=True)
        for i, item in enumerate(rows):
            key = label_key(item.get('label'))
            x = left+8+(i % columns)*width/columns
            row = y+11+21*(i//columns)
            layer = '' if compact else f"   {item['placement']['layer']}층"
            tag = self.text(x, row, f"{key}   {item['name']}{layer}", LABELS[key][1], 12, 'w')
            self.targets[tag] = item

    def draw_board(self, w, h):
        groups = {area: [e for e in self.entries if region(e) == area] for area in REGIONS}
        placed = len(groups[None])
        self.count.configure(text=f'{placed}개 적재  ·  버퍼 {len(self.entries)-placed}')
        if self.folded or w < 300 or h < 90:
            return
        c = self.canvas
        counts = Counter(label_key(e.get('label')) for e in self.entries)
        for i, (key, (name, color)) in enumerate(LABELS.items()):
            self.text((i+.5)*w/4, 13, f'{key}  {name}  {counts[key]}', color, 14 if w >= 600 else 12)
        c.create_rectangle(0, 26, w, 49, fill='#1D344B', outline='')
        c.create_rectangle(0, h-26, w, h, fill='#1D344B', outline='', tags='footer')
        if self.layer:
            groups[None] = [e for e in groups[None] if e['placement']['layer'] == self.layer]
        cuts = (0, w//2, w*3//4, w) if self.large else (0, w*4//10, w*7//10, w)
        columns = [max(1, (r-l)//105) for l, r in zip(cuts, cuts[1:])]
        rows = max(math.ceil(len(items)/n) for items, n in zip(groups.values(), columns))
        ledger = 21*rows+8 if self.large and rows else 0
        height = max(32, h-75-ledger)
        for i, (area, items) in enumerate(groups.items()):
            left, width = cuts[i], cuts[i+1]-cuts[i]
            title = REGIONS[area]
            if area is None and self.layer:
                title += f' {self.layer}층'
            preview = self.pending if self.pending and region(self.pending) == area else None
            if preview and area is None and self.layer and preview['placement']['layer'] != self.layer:
                preview = None
            self.text(left+width/2, 37, f'{title}   {len(items)}개' + ('  +1' if preview else ''),
                      AMBER if preview else INK, 13 if width >= 130 else 11)
            bounds, top = (self.areas[area], self.buffer_top) if area else (self.bounds, self.top)
            visible = [*items, preview] if preview else items
            # Use spare horizontal space for buffer identities even in the dock.
            side = 76 if area and not self.large and width >= 180 and 0 < len(items)*21 <= height else 0
            image, tags = render(bounds, top, visible, preview, width-side, height,
                                 self.azimuth, self.elevation, area=area)
            self.photos.append(ImageTk.PhotoImage(image, master=c))
            c.create_image(left, 49, image=self.photos[-1], anchor='nw')
            self.badges(tags, left, 49, width-side)
            if side:
                self.inventory(items, left+width-side, 49+(height-len(items)*21)/2, side, 1, compact=True)
            if ledger:
                self.inventory(items, left, 53+height, width, columns[i])
            if left:
                c.create_line(left, 26, left, h-26, fill='#34516B')
        if ledger:
            c.create_line(0, 49+height, w, 49+height, fill='#34516B')
        self.detail()
