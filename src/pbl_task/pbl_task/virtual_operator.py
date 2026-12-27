"""Operator window of the virtual cell: refill the supply and compare every scan with the truth.

The left view draws the true outlines (white) and the latest /pbl/objects result (cyan
accepted, orange held). The table lists the error of each part in the supply area.
"""
import json
import math
import os
import sys

import numpy as np
import rclpy
from pbl_interfaces.msg import DetectedObjectArray
from pbl_perception import side_box
from pbl_perception.catalog import CATALOG, yaw_symmetry
from std_msgs.msg import String
from std_srvs.srv import Trigger

from .pick_demo import CELL_LAYOUTS

SUPPLY = CELL_LAYOUTS['vertical_x340']['staging']
MATCH = .025   # m
STANDS = {'upright': '세움', 'side_width': '누움', 'side_length': '누움', 'hex_side': '누움'}
SHAPES = {'hex_side': '누움', **dict.fromkeys(side_box.SHAPES, '누움')}


def vertices(code):
    """Corners of a part in its own frame, as virtual_cell.py builds it."""
    part = CATALOG[code]
    if part.shape == 'box':
        ring = [(sx*part.length/2, sy*part.width/2) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    else:
        n = 6 if part.shape == 'hex' else 32
        ring = [(part.length/2*math.cos(2*math.pi*k/n), part.length/2*math.sin(2*math.pi*k/n)) for k in range(n)]
    return np.array([(x, y, z) for z in (-part.height/2, part.height/2) for x, y in ring])


def hull(points):
    points = sorted(map(tuple, np.round(points, 6)))

    def half(sequence):
        out = []
        for p in sequence:
            while len(out) > 1 and ((out[-1][0]-out[-2][0])*(p[1]-out[-2][1])
                                    - (out[-1][1]-out[-2][1])*(p[0]-out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    return half(points) + half(points[::-1])


def true_outline(part):
    rotation = np.array(part['rotation']).reshape(3, 3)
    return hull((vertices(part['code']) @ rotation.T)[:, :2] + [part['x'], part['y']])


def yaw_of(obj):
    yaw = 2*math.atan2(obj.pose.orientation.z, obj.pose.orientation.w)
    # An accepted lying H3 reports the closing direction of the jaws, not its axis.
    if obj.accepted and side_box.transverse_hex(obj.code, obj.shape):
        return side_box.axis_yaw(obj.code, obj.shape, yaw)
    return yaw


def found_outline(obj):
    p, yaw = obj.pose.position, yaw_of(obj)
    if obj.shape == 'box':
        size = (obj.width, obj.length)      # +X is the closing direction
    elif obj.shape in SHAPES:
        size = (obj.length, obj.width)      # +X is the former vertical axis
    else:
        n, phase = (6, math.pi/6) if obj.shape == 'hex' else (32, 0.)
        return [(p.x + obj.length/2*math.cos(yaw+phase+2*math.pi*k/n),
                 p.y + obj.length/2*math.sin(yaw+phase+2*math.pi*k/n)) for k in range(n)]
    c, s = math.cos(yaw), math.sin(yaw)
    return [(p.x + c*u - s*v, p.y + s*u + c*v)
            for u, v in ((a*size[0]/2, b*size[1]/2) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1)))]


def turn_error(part, obj):
    """Yaw error in degrees, or None where the message defines no comparable direction."""
    rotation = np.array(part['rotation']).reshape(3, 3)
    if part['stand'] == 'upright':
        period = yaw_symmetry(part['code'])
        if not period or obj.shape != CATALOG[part['code']].shape:
            return None
        axis = rotation[:2, 1] if obj.shape == 'box' else rotation[:2, :2] @ [math.cos(math.pi/6), .5]
    elif obj.shape in SHAPES:
        period, axis = math.pi, rotation[:2, 2]
    else:
        return None
    error = yaw_of(obj) - math.atan2(axis[1], axis[0])
    return math.degrees((error + period/2) % period - period/2)


def compare(parts, objects):
    """One row per true part, then accepted detections without a part."""
    rows, used = [], set()
    named = [o for o in objects if o.code in CATALOG]
    for part in parts:
        near = sorted((math.hypot(o.pose.position.x-part['x'], o.pose.position.y-part['y']), i)
                      for i, o in enumerate(named))
        row = dict(name=part['name'], stand=part['stand'], found=None)
        if near and near[0][0] <= MATCH:
            obj = named[near[0][1]]
            used.add(near[0][1])
            row.update(found=obj.code, right=obj.code == part['code'], accepted=obj.accepted, reason=obj.reason,
                       xy=1000*near[0][0], top=1000*(obj.pose.position.z-part['top']), turn=turn_error(part, obj))
        rows.append(row)
    return rows, [o for i, o in enumerate(named) if o.accepted and i not in used]


class Window:
    SCALE, EDGE = 900., .05

    def __init__(self, root, node):
        import tkinter as tk
        from tkinter import ttk

        from pbl_perception.cad_viewer import AMBER, BAD, CYAN, DIM, INK, NAVY, OK, PANEL, translate_reason
        self.colours, self.translate = dict(ok=OK, bad=BAD, held=AMBER, found=CYAN, dim=DIM, ink=INK), translate_reason
        self.root, self.node = root, node
        root.title('가상 셀 · 물체 공급과 3D 인식 정답 비교')
        root.configure(bg=PANEL)
        x0, x1, y0, y1 = SUPPLY
        left = tk.Frame(root, bg=PANEL)
        left.pack(side='left', padx=12, pady=12)
        # As in the wrist image: +X up, +Y left.
        self.canvas = tk.Canvas(left, width=(y1-y0+2*self.EDGE)*self.SCALE, height=(x1-x0+2*self.EDGE)*self.SCALE,
                                bg=NAVY, highlightthickness=0)
        self.canvas.pack()
        font = ('Noto Sans CJK KR', 10)
        tk.Label(left, text='흰색 실제 위치   |   하늘색 인식   |   주황색 인식했지만 판정 보류', font=font, fg=DIM,
                 bg=PANEL).pack(anchor='w', pady=(6, 0))
        right = tk.Frame(root, bg=PANEL)
        right.pack(side='left', fill='both', expand=True, padx=(0, 12), pady=12)
        line = tk.Frame(right, bg=PANEL)
        line.pack(fill='x')
        for title, name in (('다음 물체 공급', 'supply'), ('다시 배치', 'shuffle'), ('공급 영역 비우기', 'clear'),
                            ('전체 초기화', 'reset')):
            ttk.Button(line, text=title, command=lambda name=name: self.call(name)).pack(side='left', padx=(0, 6))
        self.status = tk.StringVar(value='가상 하드웨어 연결 중')
        tk.Label(right, textvariable=self.status, font=font, fg=CYAN, bg=PANEL, wraplength=520, justify='left').pack(
            anchor='w', pady=8)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('Treeview', background=NAVY, fieldbackground=NAVY, foreground=INK, font=font, rowheight=26)
        style.configure('Treeview.Heading', font=font)
        columns = (('part', '실제', 90), ('stand', '자세', 50), ('found', '인식', 50), ('xy', '위치 오차', 75),
                   ('top', '윗면 오차', 75), ('turn', '회전 오차', 75), ('state', '판정', 260))
        self.table = ttk.Treeview(right, columns=[c[0] for c in columns], show='headings', height=8)
        for key, title, width in columns:
            self.table.heading(key, text=title)
            self.table.column(key, width=width, anchor='w' if key == 'state' else 'center')
        for tag, colour in (('ok', OK), ('held', AMBER), ('bad', BAD), ('dim', DIM)):
            self.table.tag_configure(tag, foreground=colour)
        self.table.pack(fill='both', expand=True)
        self.summary = tk.StringVar()
        tk.Label(right, textvariable=self.summary, font=font, fg=INK, bg=PANEL, justify='left', wraplength=640).pack(
            anchor='w', pady=(8, 0))
        self.truth, self.scan, self.pending, self.dirty = None, None, None, False
        self.clients = {name: node.create_client(Trigger, '/virtual_cell/'+name)
                        for name in ('supply', 'shuffle', 'clear', 'reset')}
        node.create_subscription(String, '/virtual_cell/truth', self.on_truth, 2)
        node.create_subscription(DetectedObjectArray, '/pbl/objects', self.on_objects, 5)
        root.after(50, self.spin)

    def call(self, name):
        client = self.clients[name]
        if self.pending is None and client.service_is_ready():
            self.pending = client.call_async(Trigger.Request())
            self.scan, self.dirty = None, True

    def on_truth(self, msg):
        self.truth = json.loads(msg.data)
        self.dirty = True

    def on_objects(self, msg):
        # Keep the truth of the scan: the part is picked up before the next one.
        if self.truth is None:
            return
        parts = [p for p in self.truth['parts'] if p['name'] in self.truth['supply']]
        rows, extra = compare(parts, msg.objects)
        self.scan = (parts, list(msg.objects), rows, extra)
        self.dirty = True
        for r in rows:
            if r['found']:
                turn = '' if r['turn'] is None else f", yaw {r['turn']:+.1f} deg"
                self.node.get_logger().info(f"{r['name']} ({r['stand']}) -> {r['found']} "
                                            f"{'accepted' if r['accepted'] else 'held: ' + r['reason']}, "
                                            f"XY {r['xy']:.1f} mm, top {r['top']:+.1f} mm{turn}")
            else:
                self.node.get_logger().info(f"{r['name']} ({r['stand']}) -> not detected")
        for o in extra:
            self.node.get_logger().warning(f'false detection {o.code} at ({o.pose.position.x:.3f}, {o.pose.position.y:.3f})')

    def pixel(self, x, y):
        return (SUPPLY[3]+self.EDGE-y)*self.SCALE, (SUPPLY[1]+self.EDGE-x)*self.SCALE

    def draw(self):
        c, colours = self.canvas, self.colours
        c.delete('all')
        c.create_rectangle(*self.pixel(SUPPLY[0], SUPPLY[3]), *self.pixel(SUPPLY[1], SUPPLY[2]), outline=colours['dim'])
        if self.truth is None:
            return
        now = [p for p in self.truth['parts'] if p['name'] in self.truth['supply']]
        parts, objects, rows, extra = self.scan or (now, [], [], [])
        for p in parts:
            c.create_polygon(*[v for q in true_outline(p) for v in self.pixel(*q)], outline='white', fill='', width=2)
            c.create_text(*self.pixel(p['x'], p['y']), text=p['code'], fill='white', font=('Noto Sans CJK KR', 11, 'bold'))
        for o in objects:
            if o.code in CATALOG:
                c.create_polygon(*[v for q in found_outline(o) for v in self.pixel(*q)], fill='', width=2,
                                 dash=(5, 3), outline=colours['found' if o.accepted else 'held'])
        self.table.delete(*self.table.get_children())
        names = {p['name'] for p in now}
        for r in rows:
            gone = '' if r['name'] in names else ' · 집어 감'
            if not r['found']:
                self.table.insert('', 'end', tags=('bad',), values=(
                    r['name'], STANDS[r['stand']], '-', '', '', '', '검출 없음'+gone))
                continue
            state = ('통과' if r['accepted'] else '보류 · '+self.translate(r['reason'])) if r['right'] else '코드 다름'
            self.table.insert('', 'end', tags=('bad' if not r['right'] else 'ok' if r['accepted'] else 'held',), values=(
                r['name'], STANDS[r['stand']], r['found'], f"{r['xy']:.1f} mm", f"{r['top']:+.1f} mm",
                '-' if r['turn'] is None else f"{r['turn']:+.1f}°", state+gone))
        if not rows:
            for p in now:
                self.table.insert('', 'end', tags=('dim',), values=(p['name'], STANDS[p['stand']], '', '', '', '', '스캔 전'))
        good = [r for r in rows if r['found'] and r['right']]
        self.summary.set('' if not rows else
                         f'마지막 스캔 · {len(rows)}개 중 {len(good)}개 식별 · 통과 {sum(r["accepted"] for r in good)}개'
                         f' · 허위 검출 {len(extra)}개'
                         + (f' · 위치 오차 최대 {max(r["xy"] for r in good):.1f} mm' if good else ''))
        if self.pending is None:
            self.status.set(f'공급 영역 {len(now)}개 · 대기 {self.truth["waiting"]}개 · '
                            f'팔레트와 버퍼 {len(self.truth["parts"])-len(now)}개')

    def spin(self):
        if not rclpy.ok():
            self.root.destroy()
            return
        for _ in range(5):
            rclpy.spin_once(self.node, timeout_sec=0.)
        if self.pending is not None and self.pending.done():
            result, self.pending = self.pending.result(), None
            self.dirty = False
            self.draw()
            self.status.set(result.message)
        if self.dirty:
            self.dirty = False
            self.draw()
        self.root.after(50, self.spin)


def main():
    import tkinter as tk
    if not os.getenv('PBL_VIRTUAL_CELL'):
        sys.exit('virtual_operator is started by virtual_cell.launch.py')
    rclpy.init()
    node = rclpy.create_node('virtual_operator')
    root = tk.Tk()
    Window(root, node)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
