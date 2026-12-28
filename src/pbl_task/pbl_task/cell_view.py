"""One-way operator display. Only the Tk thread owns the renderer and its socket."""
import json
import logging
import math
import socket
import subprocess
import sys
import time
import tkinter as tk

import numpy as np

from pbl_cell.cell_layouts import LAYOUTS
from pbl_perception import side_box
from pbl_perception.cad_viewer import NAVY, PANEL, button, label
from pbl_perception.catalog import CATALOG
from pbl_perception.fragments import end_faces

from . import gripper
from .pallet_stl import LABELS, label_key, mesh, oriented_vertices, region

LOG = logging.getLogger(__name__)
VISION_WIDTH = 368


def route_points(trajectory, names):
    """Bound the display copy. Keep raw joint order and both endpoints."""
    if not trajectory or not trajectory.points or not all(n in trajectory.joint_names for n in names):
        return []
    indices = [trajectory.joint_names.index(n) for n in names]
    pts = trajectory.points
    step = max(1, math.ceil((len(pts)-1)/47))
    return [[float(p.positions[i]) for i in indices] for p in [*pts[:-1:step], pts[-1]]]


def body_shape(body):
    primitive, pose = body.primitives[0], body.primitive_poses[0]
    p, q = pose.position, pose.orientation
    return dict(box=primitive.type == primitive.BOX, dims=list(primitive.dimensions),
                pos=[p.x, p.y, p.z], quat=[q.x, q.y, q.z, q.w])


def held_visual(body, target):
    """Render the final grasp in the TCP frame without changing its collision body."""
    code = target.get('code')
    if code not in CATALOG:
        return body
    pose = target['stl_pose']
    part = CATALOG[code]
    # Attachment boxes already follow the actual closing axis, including regrips.
    # Upright hexagons close across corners but have a cylindrical collision body.
    extent = body['dims'][1:] if body['box'] else [part.length, part.width]
    x, y, z = (oriented_vertices(code, pose, np.asarray(extent)*1000)*.001).T
    # Inverse of pick_demo.down(0): approach, closing, transverse.
    xyz = np.column_stack((body['dims'][0]/2 - z, x, -y)) + body['pos']
    return dict(title=code + (' 누움' if pose in side_box.POSES else ''),
                xyz=xyz.round(6).ravel().tolist())


def packed(entry):
    key = label_key(entry.get('label'))
    return dict(title=f"{entry['name']} · {key}", name=entry['name'], on=entry['placement'].get('on', ()),
                label=key, area=region(entry),
                sid=entry.get('scene_id', ''), xyz=(mesh(entry).ravel()*.001).round(6).tolist())


def scanned(e):
    # Same orientation and top-height convention as the CAD comparison view.
    a, b = end_faces(e, from_top=True)
    triangles = []
    for i in range(len(a)):
        j = (i+1) % len(a)
        triangles.extend([a[i], a[j], b[j], a[i], b[j], b[i]])
        if 0 < i < len(a)-1:
            triangles.extend([a[0], a[j], a[i], b[0], b[i], b[j]])
    return dict(title=e.code if e.ok else e.code+' ?', x=e.center[0], y=e.center[1],
                ok=bool(e.ok), xyz=(np.asarray(triangles).ravel()*.001).round(6).tolist())


def cloud_points(points):
    xyz = np.asarray(points).reshape(-1, 3)
    sample = xyz[::max(1, math.ceil(len(xyz)/3000))]
    return (sample[np.isfinite(sample).all(axis=1)]*.001).round(4).ravel().tolist()


class CellView:
    _scan_parts = ()
    _before_lift = ()

    def __init__(self, viewer, pallet, camera):
        self.viewer, self.pallet, self.camera = viewer, pallet, camera
        header = viewer.take.master
        self.button = button(header, '전체 환경 3D', self.toggle)
        self.button.pack(side='left', padx=12)
        # Embed WebKit only in the left pane. RGB and full-resolution scan data
        # stay in the original Tk widgets and never cross the WebGL socket.
        self.workspace = tk.Frame(header.master, bg=NAVY)
        self.card = tk.Frame(self.workspace, bg=NAVY)
        self.card.place(relwidth=1, width=-VISION_WIDTH-10, relheight=1)
        self.video = tk.Frame(self.workspace, bg=PANEL)
        self.recon = tk.Frame(self.workspace, bg=PANEL)
        bar = tk.Frame(self.recon, bg=PANEL)
        bar.pack(fill='x', padx=9, pady=5)
        label(bar, '3D 재구성', 11, bold=True).pack(side='left')
        self.expand = button(bar, '확대', self.toggle_reconstruction)
        for control in (self.expand, button(bar, '상단', lambda: viewer.angle(0., math.pi/2)),
                        button(bar, '사선', lambda: viewer.angle(.49, .88))):
            control.configure(padx=7, pady=2, bg='#263D55')
            control.pack(side='right', padx=(4, 0))
        self.scan = tk.Frame(self.recon, bg=NAVY)
        self.scan.pack(fill='both', expand=True)
        self.message = label(self.card, '3D 모델 불러오는 중…', 12)
        self.message.place(relx=.5, rely=.5, anchor='center')
        self.card.bind('<Destroy>', self.destroy)
        self.card.bind('<Configure>', lambda e: self.set(size=[e.width, e.height]))
        self.child = self.pipe = None
        self.retiring = []
        self.output = b''
        self.state = dict(status='저장 기록 · 표시 전용', target=None, held=None, blockers=[], rejected=None,
                          route=[], approach=[], forecast=[], pose=None, parts=[], points=[], palette=LABELS,
                          placement=None, held_label='?')
        self.dirty = set()
        self.visible = False
        self.pose_stamp = 0

    def set(self, **fields):
        self.state.update(fields)
        self.dirty.update(fields)

    def observe(self, kind, data):
        """Retain only the latest snapshot, even while the WebGL process is off."""
        if kind in ('scene', 'pallet', 'clear', 'done') or (kind == 'placement' and data is None):
            self.set(approach=[], forecast=[], route=[])
        if kind == 'cell':
            # A detach alone doesn't tell us where the part was released.
            target = self.state['target']
            if 'held' in data:
                self.set(approach=[], route=[])
                if not data['held']:
                    self.set(forecast=[], held_label='?')
                elif target:
                    try:
                        data = dict(data, held=held_visual(data['held'], target))
                    except Exception:
                        LOG.exception('Held STL unavailable, displaying collision body')
            if data.get('held') and target and not target['sid']:
                self._before_lift = self.state['parts']
                self.set(parts=[e for e in self.state['parts']
                                if math.hypot(e.center[0]-target['x'], e.center[1]-target['y']) >= .023],
                         points=[], blockers=[])
            self.set(**data)
        elif kind == 'returned':
            # Restore the close-view model only after a successful source return.
            self.set(parts=self._before_lift, target=None, placement=None, route=[],
                     status=f'{data} · 작업대 반환 완료')
        elif kind == 'arm':
            self.pose_stamp, q, gap = data
            angle = gripper.angle_for_gap(gap) if gap is not None else 0.
            self.set(pose=dict(q=q, gap=gap, angle=angle))
        elif kind == 'scene':
            parts, points = data[0][:2]
            self._scan_parts = parts
            self.set(parts=parts, points=points, blockers=[], target=None, rejected=None, route=[], placement=None,
                     status='최근 스캔 · '+data[3])
        elif kind == 'close':
            scene, _, _, _, _, source, index, problem = data
            if not problem and index is not None and 0 <= source < len(self._scan_parts):
                # A return for regrip reuses the original index after attachment
                # removed the part from the displayed supply list.
                parts = list(self._scan_parts)
                refined = scene[0][index]
                parts[source] = refined
                target = self.state['target']
                if target and not target['sid']:
                    self.set(target=dict(target, code=refined.code, stl_pose=refined.shape,
                                         x=refined.center[0], y=refined.center[1]))
                self.set(parts=parts, points=scene[1], status='근접 확인 · '+refined.code)
        elif kind == 'blockers':
            self.set(blockers=self.state['blockers']+data)
        elif kind == 'pallet':
            self.set(placement=None, target=None)
            self.dirty.add('board')
        elif kind == 'placement':
            self.set(placement=data)
        elif kind == 'clear':
            self._scan_parts = ()
            self.set(parts=[], points=[], blockers=[], target=None, rejected=None, route=[], placement=None)
        elif kind == 'done':
            self.set(status='연결 종료 · 마지막 기록', pose=None, held=None, route=[], target=None, placement=None)

    def snapshot(self):
        result = {}
        for k in self.dirty:
            if k == 'board':
                p = self.pallet
                layout = LAYOUTS['vertical_x340']
                result['layout'] = dict(staging=layout['staging'], pallet=p.bounds or layout['pallet'],
                                        buffers=getattr(p, 'areas', layout['buffers']), top=getattr(p, 'top', .025))
                result[k] = [packed(e) for e in p.entries]
            elif k == 'parts':
                result[k] = [scanned(e) for e in self.state[k] if e.code in CATALOG]
            elif k == 'points':
                result[k] = cloud_points(self.state[k])
            elif k == 'placement':
                result[k] = packed(self.state[k]) if self.state[k] else None
            elif k == 'pose' and time.monotonic()-self.pose_stamp > .5:
                result[k] = None
            else:
                result[k] = self.state[k]
        self.dirty.clear()
        return result

    def toggle_reconstruction(self):
        self.layout_reconstruction(not self.expanded)

    def layout_reconstruction(self, expanded):
        self.expanded = expanded
        self.recon.place_forget()
        if expanded:
            self.video.place_forget()
            self.recon.place(relwidth=1, relheight=1)
        else:
            self.video.place(relx=1, anchor='ne', width=VISION_WIDTH, relheight=.57, height=-5)
            self.recon.place(relx=1, rely=.57, y=5, anchor='ne', width=VISION_WIDTH, relheight=.43, height=-5)
        self.expand.configure(text='축소' if expanded else '확대')
        self.recon.lift()
        tk.Misc.lift(self.viewer.canvas)  # Canvas.lift raises drawing items, not the widget.

    def toggle(self):
        if self.visible:
            self.close()
            return
        self.visible = True
        self.button.configure(text='인식 화면으로')
        header = self.button.master
        top = header.winfo_y()+header.winfo_height()+10
        if self.pallet.large:
            self.pallet.dock()
        self.workspace.place(x=15, y=top, relwidth=1, width=-30, relheight=1, height=-top-12)
        self.workspace.lift()
        self.camera.dock(self.video)
        self.viewer.canvas.pack_forget()
        self.viewer.canvas.place(in_=self.scan, relwidth=1, relheight=1)
        self.layout_reconstruction(False)
        self.card.update_idletasks()
        self.message.configure(text='3D 모델 불러오는 중…')
        self.output = b''
        self.dirty.update([*self.state, 'board'])
        try:
            self.pipe, peer = socket.socketpair()
            with peer:
                self.pipe.setblocking(False)
                self.child = subprocess.Popen(
                    [sys.executable, '-m', 'pbl_task.cell_webview', str(peer.fileno()), str(self.card.winfo_id())],
                    pass_fds=[peer.fileno()], stdin=subprocess.DEVNULL)
            self.flush()
        except OSError:
            self.failed()

    def flush(self):
        if not self.child:
            return
        if self.child.poll() is not None:
            self.failed()
            return
        try:
            if not self.output and self.dirty:
                self.output = (json.dumps(self.snapshot(), allow_nan=False, separators=(',', ':'))+'\n').encode()
            if self.output:
                self.output = self.output[self.pipe.send(self.output):]
        except BlockingIOError:
            pass  # Never wait for the renderer from Tk or a robot callback.
        except OSError:
            self.failed()
        except Exception:
            LOG.exception('Ignored invalid cell display snapshot')
            self.dirty.clear()

    def failed(self):
        self.stop()
        self.message.configure(text='3D 화면을 열 수 없습니다. WebKitGTK 및 WebGL을 확인하세요.')

    def stop(self):
        if self.pipe:
            self.pipe.close()
            self.pipe = None
        if self.child:
            # Closing the only sender makes the child exit even if Tk itself crashes.
            from threading import Thread
            self.retiring = [p for p in self.retiring if p.poll() is None]
            self.retiring.append(self.child)
            Thread(target=reap, args=(self.child,), daemon=True).start()
            self.child = None

    def close(self):
        self.stop()
        if not self.visible:
            return
        self.visible = False
        self.workspace.place_forget()
        self.viewer.canvas.place_forget()
        self.viewer.canvas.pack(in_=self.viewer.body, fill='both', expand=True)
        self.camera.dock()
        self.button.configure(text='전체 환경 3D')

    def shutdown(self, done):
        # Keep the X11 parent alive until the embedded WebKit window exits.
        self.card.winfo_toplevel().withdraw()
        self.close()
        deadline = time.monotonic() + 3.5

        def finish():
            if time.monotonic() < deadline and any(p.poll() is None for p in self.retiring):
                self.card.after(50, finish)
            else:
                done()
        finish()

    def destroy(self, event):
        if event.widget is self.card:
            self.stop()


def reap(child):
    try:
        child.wait(timeout=3.)
    except subprocess.TimeoutExpired:
        child.terminate()
        child.wait()
