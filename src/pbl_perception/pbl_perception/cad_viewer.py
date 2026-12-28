"""Wrist and mast 3D viewer with optional operator controls supplied by pbl_task."""
import argparse
import json
from collections import deque
from datetime import datetime
import math
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import time
import tkinter as tk
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageTk

from . import consensus, side_box, side_hex, supplement
from .wrist_views import EXTRA, VIEW_RGB
from .cad import MAX_SKEW, MIN_SIDE_TOP_IOU, MIN_TOP_IOU, STL_TOLERANCE_MM, View, applied_scan_floor, detect_cad, top_iou_min
from .catalog import CATALOG, RESIDUAL_BOX
from .geometry import Estimate, Params, fuse
from .scene_alignment import preview
from .segmentation import Workspace
from .fragments import FRAGMENT_REASONS, end_faces, footprint, fragment_groups, from_messages

TABLE = -.015
REGION = Workspace(.46, .85, -.27, .27)
MODES = ('손목 단독', '두 카메라 · 원래 TF', '두 카메라 · 위치 보정')
TASK = -1
CLOSE = -2
NAVY, PANEL, INK, DIM = '#101927', '#192638', '#EDF4FD', '#A7B9CC'
CYAN, AMBER, OK, BAD = '#51D9FC', '#FFB458', '#62E5B2', '#FF927F'
FIXED_ONLY_ID = len(VIEW_RGB)  # Local to the viewer, never part of the estimator cloud.
BLEND = np.full((1 << (FIXED_ONLY_ID+1), 3), (235, 239, 245), np.uint8)
for _i, _rgb in enumerate((*VIEW_RGB, 0xFFB341)):
    BLEND[1 << _i] = (_rgb >> 16, (_rgb >> 8) & 255, _rgb & 255)


def capture():
    """Acquire five recent pairs at rest. This process only subscribes to sensor data."""
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    import message_filters
    from sensor_msgs.msg import CameraInfo, Image as RosImage
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener
    from .object_node import rotation_matrix, depth_metres
    from .front_calibration import WRIST, FRONT

    # The feed thread owns the default context. A comparison capture must
    # never spin or shut down its controller clients.
    context = Context()
    context.init(args=[])
    node = rclpy.create_node('pbl_cad_viewer', context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    tf = Buffer()
    listener = TransformListener(tf, node)
    syncs, buffers = [], [deque(maxlen=12), deque(maxlen=12)]

    def receive(image, info, i):
        if (image.header.frame_id != (WRIST, FRONT)[i] or image.header.frame_id != info.header.frame_id
                or (image.width, image.height) != (info.width, info.height)):
            return
        buffers[i].append((Time.from_msg(image.header.stamp), image, info))

    try:
        for i, name in enumerate(('camera', 'front_camera')):
            base = f'/{name}/camera/aligned_depth_to_color/'
            subs = [message_filters.Subscriber(node, typ, base+topic, qos_profile=qos_profile_sensor_data)
                    for typ, topic in [(RosImage, 'image_raw'), (CameraInfo, 'camera_info')]]
            sync = message_filters.ApproximateTimeSynchronizer(subs, 8, .02)
            sync.registerCallback(lambda d, k, i=i: receive(d, k, i))
            syncs.append(sync)
        deadline = time.monotonic()+10
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.05)
            if min(map(len, buffers)) < 5:
                continue
            pairs = []
            now = node.get_clock().now()
            for a in buffers[0]:
                b = min(buffers[1], key=lambda f: abs((a[0]-f[0]).nanoseconds))
                if (abs((a[0]-b[0]).nanoseconds) > MAX_SKEW*1e9 or
                        (pairs and b[0] <= pairs[-1][1][0])):
                    continue
                if all(-.05 <= (now-f[0]).nanoseconds*1e-9 <= .9 and
                       tf.can_transform('world', f[1].header.frame_id, f[0]) for f in (a, b)):
                    pairs.append((a, b))
            if len(pairs) < 5:
                continue
            result = []
            for group in zip(*pairs[-5:]):
                poses = [tf.lookup_transform('world', msg.header.frame_id, t).transform for t, msg, _ in group]
                xyz = np.array([[p.translation.x, p.translation.y, p.translation.z] for p in poses])
                rot = np.array([rotation_matrix(p.rotation) for p in poses])
                if (np.max(np.linalg.norm(xyz-xyz[-1], axis=1)) > .002 or
                        np.max(np.linalg.norm(rot-rot[-1], axis=(1, 2))) > .004):
                    raise ValueError('촬영 중 카메라가 움직였습니다. 정지 후 다시 촬영하세요.')
                info = group[-1][2]
                if any((k.width, k.height) != (info.width, info.height) or
                       not np.allclose(k.k, info.k) for _, _, k in group):
                    raise ValueError('카메라 설정이 변경됐습니다. 다시 촬영하세요.')
                depth = fuse([depth_metres(f[1]) for f in group])
                result.append(View(depth, np.array(info.k)[[0, 4, 2, 5]], rot[-1], xyz[-1]))
            return result[0], result[1], pairs[-1][0][0].nanoseconds
        raise ValueError('두 카메라의 깊이 영상과 TF를 확인하세요. 시간 차 45 ms 이내의 5쌍이 필요합니다.')
    finally:
        listener.unregister()
        executor.shutdown()
        node.destroy_node()
        context.try_shutdown()


def read_pair(path):
    with np.load(path, allow_pickle=False) as s:
        front = View.from_snapshot(s, 'front_') if 'front_depth' in s else None
        return View.from_snapshot(s), front, int(s.get('stamp', s.get('stamps', [0])[0]*1e9))


def wrist_tilt(rotation):
    """Degrees between optical +Z and world -Z at capture time."""
    return np.degrees(np.arccos(np.clip(-rotation[2, 2], -1., 1.)))


def analyse(wrist, front, calibration, *, close=False, top_only=False, reference=None):
    views = [None, front] if front is not None else [None]
    note = '기존 TF 기준 · 고정 카메라 보정 파일 없음' if front is not None else '손목 카메라 저장본'
    if front is not None and calibration and calibration.exists():
        try:
            corrected, report = preview(front, calibration)
            views.append(corrected)
            x, y, z = report['shift_mm']
            a, b = report['rms_mm']
            note = (f'고정 카메라 보정량   X {x:+.1f}   Y {y:+.1f}   Z {z:+.1f} mm    |    '
                    f'저장된 검증 장면 RMS   {a:.1f} → {b:.1f} mm')
        except (ValueError, OSError, KeyError) as error:
            note = f'미리보기 보정 미적용 · {error}'
    modes = []
    for other in views:
        debug = {}
        try:
            options = dict(close=True, top_only=top_only, reference=reference) if close else {}
            objects = detect_cad(wrist, Params(table_z=TABLE, min_top_area=.0011), REGION, other, debug, **options)
            modes.append((objects, debug['cloud']*1000, debug['view_ids'], ''))
        except ValueError as error:
            modes.append(([], np.empty((0, 3)), np.empty(0), str(error)))
    return modes, note


def task_scene(objects, cloud):
    """Use the estimator's decisions and its matching cloud, without a second detection."""
    estimates = from_messages(objects.objects)
    # Accepted H3 targets report jaw yaw. The mesh and axis label use prism yaw.
    for e in estimates:
        if e.ok and side_box.transverse_hex(e.code, e.shape):
            e.yaw = side_box.axis_yaw(e.code, e.shape, e.yaw)
    # Layout of cad_runtime.cloud_message. Never draw a cloud from a previous scan.
    if (cloud is None or cloud.header != objects.header or cloud.header.frame_id != 'world'
            or cloud.is_bigendian or cloud.point_step != 16 or cloud.height != 1
            or len(cloud.data) != 16*cloud.width
            or [(f.name, f.offset) for f in cloud.fields] != [('x', 0), ('y', 4), ('z', 8), ('rgb', 12)]):
        return estimates, np.empty((0, 3)), np.empty(0), '같은 시각의 점군 없음 · 판정만 표시합니다.'
    data = np.frombuffer(cloud.data, dtype='<f4').reshape(-1, 4)
    rgb = data.view('<u4')[:, 3]
    ids = np.select([rgb == v for v in VIEW_RGB[1:]], range(1, len(VIEW_RGB)), default=0)
    return estimates, data[:, :3]*1000, ids, ''


def with_front_preview(scene, points_mm):
    objects, cloud, ids, warning = scene
    if points_mm is None or not len(points_mm) or not len(cloud):
        return scene
    return (objects, np.vstack((cloud, points_mm)), np.r_[ids, np.full(len(points_mm), FIXED_ONLY_ID)],
            warning)


def recorded_scene(data):
    """Display the original service result even when the current detector behaves differently."""
    if 'scan_result' not in data:
        raise ValueError('촬영 당시 3D 검사 기록이 없는 파일입니다.')
    result = json.loads(str(data['scan_result']))
    if 'scan_cloud' not in data:
        raise ValueError(result['error'] or '촬영 당시 점군이 없습니다.')
    objects = []
    for row in result['objects']:
        fields = {key: row[key] for key in ('code', 'shape', 'ok', 'reason', 'yaw', 'grip',
                                            'num_points', 'length', 'width', 'height')}
        objects.append(Estimate(box=(0.,)*4, center=np.asarray(row['center']), **fields))
    attach_metrics(objects, result['objects'])
    scene = objects, data['scan_cloud']*1000, data['scan_view_ids'], result['error']
    return with_front_preview(scene, data.get('scan_front_unshared', np.empty((0, 3)))*1000)


def attach_metrics(objects, entries):
    for e, entry in zip(objects, entries):
        if entry['fit']:
            e.cad = [SimpleNamespace(**entry['fit'])]
        if entry.get('close'):
            e.close = entry['close']
        if entry.get('floor'):
            e.floor_info = entry['floor']
        if entry.get('extra'):
            e.extra = entry['extra']
        if entry.get('consensus'):
            e.consensus = entry['consensus']


def close_scene(scan, scene, entries):
    """Overlay the two world-frame wrist clouds without re-aligning their centres."""
    objects, points, ids, error = scene
    attach_metrics(objects, entries)
    if error or scan[3]:
        return objects, points, ids, '한쪽 점군 누락 · 겹쳐 보기를 생략합니다.'
    initial = scan[1][scan[2] == 0]
    close = points[ids == 0]
    return (objects, np.vstack([initial, close]),
            np.repeat([0, 1], [len(initial), len(close)]), '')


def close_detail(scan, obj):
    """Use actual measurements. Do not infer direction from an unsigned STL residual."""
    info = getattr(obj, 'close', {})
    if info.get('method') == 'top_iou':
        mode = '선택한 스캔 대상 · 근접 정렬 자세로 파지' if info['targeted'] else '정지 미리보기 · 파지 없음'
        moved = ''
        if info.get('aligned'):
            moved = (f"    |    스캔 위치 {info['scan_iou']:.1%} → 정렬 이동 {info['shift_mm']:.1f} mm"
                     f" · 회전 {info['turn_deg']:+.1f}°")
        key = info.get('identity', obj.code)
        if info.get('reclassified'):
            moved += f"    |    판정 변경 {info['reclassified']['scan']} → {info['reclassified']['close']}"
        return (f"{key}   윗면 겹침률 {info['top_iou'][key]:.1%}{moved}    |    "
                f"기준 ≥ {top_iou_min(obj.shape, info.get('reclassified')):.0%}    |    {mode}")
    lines = []
    if scan is not None:
        dx, dy, dz = (obj.center-scan.center)*1000
        lines.append(f'{scan.code}   스캔 대비 중심 변화    X {dx:+.1f}    Y {dy:+.1f}    Z {dz:+.1f} mm'
                     f'      |      스캔 높이 {scan.height*1000:.1f} mm')
    if info:
        distance = f"{info['range_mm']:.0f} mm"
        if hasattr(scan, 'range_mm'):
            distance = f'{scan.range_mm:.0f} → ' + distance
        bias = info.get('floor_mm')
        floor = f'{bias:+.2f} mm' if bias is not None else '측정 불가'
        before = info['raw_height_mm']
        lines.append(f'촬영 높이 {distance}     |     바닥 편차 {floor}     |     근접 높이 {before:.2f}'
                     f' → {obj.height*1000:.2f} mm')
        if info.get('top_iou'):
            best = sorted(info['top_iou'].items(), key=lambda entry: -entry[1])[:2]
            shape = '   /   '.join(f'{code} {score:.1%}' for code, score in best)
            gap = ''
            if info.get('raw_gap') is not None and info.get('gap') is not None:
                gap = f"     |     3D 점수 차 {info['raw_gap']:.2f} → {info['gap']:.2f} (기준 ≥ 0.55)"
            lines.append(f'윗면 겹침률   {shape}{gap}')
        if info['raw'] and getattr(obj, 'cad', None):
            raw, fit = info['raw'], obj.cad[0]
            lines.append(f"STL 오차 {raw['median']:.2f} → {fit.median:.2f} mm     |     "
                         f"전체 {STL_TOLERANCE_MM:g} mm 이내 {raw['inliers']:.1%} → {fit.inliers:.1%}     |     "
                         f"시점별 최저 {min(fit.per_view):.1%}")
    return '\n'.join(lines)


def reason(e):
    if getattr(e, 'shape', '') == RESIDUAL_BOX:
        source = {'raised green surface': '초록 경계', '근접 주변 장애물': '근접'}.get(e.reason, '측면')
        return f'{source} 잔여 {e.num_points}점 · 충돌 검사 유지'
    if e.ok:
        if getattr(e, 'close', {}).get('method') in ('top', 'top_iou'):
            return '근접 윗면 일치'
        if getattr(e, 'consensus', {}).get('anchor') == 480:
            if e.consensus.get('surface_views'):
                return '480 mm 외곽 + 정면 표면 확인'
            return '480 mm + 정면 교차 검증 통과'
        return '형상 통과'
    if e.reason == 'poor 3D surface agreement' and getattr(e, 'cad', None):
        f = e.cad[0]
        problems = []
        if f.median > STL_TOLERANCE_MM:
            problems.append(f'중앙값 {STL_TOLERANCE_MM:g} mm 초과')
        if f.inliers < .65:
            problems.append(f'전체 {STL_TOLERANCE_MM:g} mm 비율 미달')
        if min(f.per_view) < .70:
            problems.append(f'시점별 {STL_TOLERANCE_MM:g} mm 비율 미달')
        if f.score > 4.5:
            problems.append('점수 초과')
        return ' · '.join(problems) or '표면 불일치'
    return translate_reason(e.reason)


def translate_reason(text):
    return {consensus.CONFLICT: '시점 간 판정 불일치',
            side_hex.CONFIRMED: '누운 육각기둥 · 양쪽 경사면 확인 · 파지 보류',
            side_hex.UNCERTAIN: '누움 의심 · 다각도 재확인 필요 · 파지 보류',
            side_box.CONFIRMED: '누운 직육면체 · 파지 보류',
            side_box.UNCERTAIN: '직육면체 누움 의심 · 파지 보류',
            side_box.AMBIGUOUS: '자세 불명 · 점수 차 0.55 미만 · 파지 보류',
            'inconsistent multi-view top': '측면과 수직 윗면이 일치하지 않습니다.',
            'outside 425 mm scan region': '425 mm 공통 촬영 영역 밖',
            'inconsistent fixed surface': '고정 카메라와 STL 표면 불일치',
            supplement.DISAGREEMENT: '추가 시점에서 STL 또는 윗면 높이 불일치',
            supplement.MISSING: '정면 30° 윗면 관측 부족',
            'unstable vertical fragment': '수직 촬영 간 깊이 불안정 · 주변 파지 제외',
            'unconfirmed side surface': '측면만 관측 · 장애물로 유지',
            'raised green surface': '높이 있는 초록 영역 · 장애물로 유지',
            'insufficient close top agreement': '근접 윗면 겹침률 또는 후보 간 차이 부족',
            'poor 3D surface agreement': '3D 표면 일치도 부족',
            'insufficient local floor coverage': '주변 바닥을 8방향에서 확인할 수 없습니다.',
            'uneven local floor': '주변 바닥 높이가 고르지 않습니다.',
            'local floor offset exceeds 5 mm': '주변 바닥 편차가 5 mm를 넘습니다.',
            'invalid close view distance or tilt': '근접 촬영 거리 또는 기울기 범위 초과',
            'unstable close fit after floor correction': '바닥 보정 전후 형상 또는 중심 불일치',
            'close rim and STL centres disagree': '윗면 윤곽과 STL 중심 불일치',
            'outside wrist image or truncated': '손목 화면 경계',
            'missing wrist support': '손목 측정점 부족',
            'missing fixed view support': '고정 카메라 측정점 부족',
            'measured dimensions outside catalog tolerance': '치수 허용 범위 초과',
            'insufficient 3D top support or merged objects': '윗면 부족 또는 물체 겹침',
            'no catalog height within 10 mm': '일치하는 높이 없음',
            'ambiguous 3D fit': '1·2순위 차이 부족'}.get(text, text)


def part_pixels(objects, cloud):
    """Display-only XY crop, with the original object indices and cloud untouched."""
    keep = np.zeros(len(cloud), dtype=bool)
    for obj in objects:
        if obj.code not in CATALOG:
            continue
        hull = footprint(obj)[0][:, 0, :]
        xy = cloud[:, :2]
        idx = np.flatnonzero(((xy >= hull.min(axis=0)) & (xy <= hull.max(axis=0))).all(axis=1))
        if not len(idx):
            continue
        # footprint() returns a counter-clockwise convex hull in world XY.
        x, y = xy[idx].T
        inside = np.ones(len(idx), dtype=bool)
        for (a, b), (dx, dy) in zip(hull, np.roll(hull, -1, axis=0)-hull):
            inside &= dx*(y-b) >= dy*(x-a)
        keep[idx[inside]] = True
    return keep


def display_rows(objects, groups, expanded):
    """Keep original IDs even when raw fragments are interleaved with parts."""
    hidden = set() if expanded else {i for ids in groups.values() for i in ids}
    rows = [i for i in range(len(objects)) if i not in hidden]
    if not expanded and None in groups:
        rows.append(None)
    return rows


def label(parent, text, size=11, color=INK, bold=False, **kw):
    return tk.Label(parent, text=text, fg=color, bg=parent['bg'], anchor='w',
                    font=('Noto Sans CJK KR', size, 'bold' if bold else 'normal'), **kw)


def button(parent, text, cmd, primary=False):
    return tk.Button(parent, text=text, command=cmd, bg=CYAN if primary else PANEL,
                     activebackground='#2E546F', activeforeground='white', cursor='hand2',
                     fg=NAVY if primary else INK, relief='flat', borderwidth=0, highlightthickness=0,
                     disabledforeground='#8296AC', padx=12, pady=6,
                     font=('Noto Sans CJK KR', 10, 'bold'))


class Viewer:
    def __init__(self, root, args, *, operator=False):
        self.root, self.args = root, args
        self.queue = Queue()
        self.modes, self.mode, self.selected = [], 2, None
        self.operator = operator
        self.parts_mask = None
        self.current = self.task = self.pair = None
        self.groups, self.rows, self.expanded = {}, [], False
        self.on_change = None
        self.busy = False
        self.az, self.el, self.zoom = .49, .88, 1.
        root.title('UR5e   |   3D 인식과 실물 작업' if operator else 'UR5e   |   3D 물체 인식')
        root.geometry(f'{min(1510, root.winfo_screenwidth()-60)}x{min(866, root.winfo_screenheight()-100)}'
                      if operator else '1200x770')
        root.minsize(1240 if operator else 1040, 660)
        root.configure(bg=NAVY)
        if operator:
            self.sidebar = tk.Frame(root, bg=PANEL, width=346)
            self.sidebar.pack(side='right', fill='y')
            self.sidebar.pack_propagate(False)
            root = tk.Frame(root, bg=NAVY)
            root.pack(fill='both', expand=True)
        header = tk.Frame(root, bg=NAVY)
        header.pack(fill='x', padx=22, pady=(16, 10))
        label(header, '공급 영역   /   3D 인식', 17, bold=True).pack(side='left')
        if not operator:
            label(header, '  보기 전용  ·  로봇 제어 없음', 10, CYAN).pack(side='left', padx=12)
        title = '비교 촬영' if operator else ('파일 다시 읽기' if args.snapshot else '새로 촬영')
        self.take = button(header, title, self.refresh, True)
        self.take.pack(side='right')
        self.stamp = label(header, '', 10, DIM)
        self.stamp.pack(side='right', padx=12)
        toolbar = tk.Frame(root, bg=NAVY)
        toolbar.pack(fill='x', padx=22, pady=6)
        self.tabs = []
        if operator:
            self.task_tab = button(toolbar, '작업 결과', lambda: self.select(TASK))
            self.task_tab.pack(side='left', padx=(0, 6))
            self.task_tab.config(state='disabled')
            self.close_tab = button(toolbar, '근접 비교', lambda: self.select(CLOSE))
            self.close_tab.pack(side='left', padx=(0, 8))
            self.close_tab.config(state='disabled')
        titles = ('손목 비교', '두 카메라', '위치 보정') if operator else MODES
        for i, title in enumerate(titles):
            btn = button(toolbar, title, lambda i=i: self.select(i))
            btn.pack(side='left', padx=(0, 6))
            btn.config(state='disabled')
            self.tabs.append(btn)
        for name, a, e in [('사선', .49, .88), ('상단', 0, np.pi/2), ('측면', 0, 0)]:
            button(toolbar, name, lambda a=a, e=e: self.angle(a, e)).pack(side='right', padx=(4, 0))
        self.fixed_only = False
        self.fixed_button = button(toolbar, '고정만', self.toggle_fixed)
        self.fixed_button.pack(side='right', padx=(4, 0))
        self.fixed_button.config(state='disabled')
        self.fragments_button = button(toolbar, '조각 펼치기', self.toggle_fragments)
        self.fragments_button.pack(side='right', padx=(4, 0))
        self.fragments_button.config(state='disabled')
        if operator:
            self.parts_button = button(toolbar, '물체만', self.toggle_parts)
            self.parts_button.pack(side='right', padx=(4, 0))
            self.parts_button.config(state='disabled')
        self.note = label(root, '비교 촬영은 보기 전용입니다. 실물 스캔은 오른쪽 작업 메뉴에서 시작합니다.'
                          if operator else '', 10, DIM)
        self.note.bind('<Button-1>', self.toggle_note)
        self.note.pack(fill='x', padx=22, pady=(4, 10))
        body = tk.Frame(root, bg=NAVY)
        self.body = body
        self.detail = label(root, '', 10, INK, justify='left', padx=12, pady=6)
        self.detail.config(bg=PANEL)
        body.pack(fill='both', expand=True, padx=22)
        right = tk.Frame(body, bg=NAVY, width=368)
        right.pack(side='right', fill='y', padx=(14, 0))
        right.pack_propagate(False)
        self.count = label(right, '인식 결과', 13, bold=True)
        self.count.pack(fill='x', pady=(0, 8))
        self.list = tk.Canvas(right, highlightthickness=0, bg=NAVY)
        scroll = tk.Scrollbar(right, orient='vertical', command=self.list.yview, width=10,
                              bg=PANEL, activebackground=CYAN, troughcolor=NAVY, highlightthickness=0)
        scroll.pack(side='right', fill='y')
        self.list.configure(yscrollcommand=scroll.set)
        self.list.pack(fill='both', expand=True)
        self.list.bind('<Button-4>', lambda e: self.list.yview_scroll(-1, 'units'))
        self.list.bind('<Button-5>', lambda e: self.list.yview_scroll(1, 'units'))
        self.list.bind('<Button-1>', self.focus_item)
        self.list.bind('<Configure>', self.scroll_to_selection)
        # The operator can dock this same interactive reconstruction in the cell view.
        self.canvas = tk.Canvas(root, highlightthickness=0, bg='#111E30')
        self.canvas.pack(in_=body, fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda e: self.draw())
        self.canvas.bind('<Button-1>', self.press)
        self.canvas.bind('<B1-Motion>', self.drag)
        self.canvas.bind('<Button-4>', lambda e: self.scale(1.15))
        self.canvas.bind('<Button-5>', lambda e: self.scale(1/1.15))
        self.canvas.bind('<Double-Button-1>', lambda e: self.angle(.49, .88))
        self.message = label(root, '', 10, DIM)
        self.message.pack(fill='x', padx=22, pady=(10, 14))
        if not operator:
            root.after(100, self.refresh)

    def refresh(self):
        if self.busy or self.take['state'] == 'disabled':
            return
        self.busy = True
        if self.on_change:
            self.on_change()
        self.take.config(state='disabled')
        self.message.config(text='정지 장면을 읽고 있습니다. 촬영 중에는 이전 결과가 표시됩니다.', fg=DIM)

        def worker():
            try:
                w, f, stamp = read_pair(self.args.snapshot) if self.args.snapshot else capture()
                close = top_only = False
                reference = None
                if self.args.snapshot:
                    with np.load(self.args.snapshot, allow_pickle=False) as s:
                        if getattr(self.args, 'recorded', False):
                            scene = recorded_scene(s)
                            note = '촬영 당시 3D 검사 · ' + (scene[3] or
                                    f'{sum(e.ok for e in scene[0])}/{len(scene[0])}개 인식')
                            self.queue.put(([scene], note, stamp, wrist_tilt(w.rotation)))
                            return
                        if str(s.get('stage', '')) == 'finish':
                            from .multiview import replay_views
                            from .lower_preview import display_cloud
                            debug = {}
                            objects = replay_views(s, Params(table_z=float(s['table_z']), min_top_area=.0011),
                                                   Workspace(*s['workspace']), debug, diagnostic=True)
                            modes, _ = analyse(w, None, None)
                            problem = debug.get('registration_error', '')
                            warning = '정합 보류 · '+problem if problem else ''
                            points, ids = display_cloud(debug)
                            scene = objects, points*1000, ids, warning
                            modes.append(with_front_preview(scene, debug.get('front_unshared', np.empty((0, 3)))*1000))
                            note = ('보정 전 원본 점군 · 수직 / 좌 / 우' if problem
                                    else '저장된 다각도 복원 · 수직 / 좌 / 우')
                            for key in s.get('stages', ()):
                                if key in EXTRA:
                                    note += ' / ' + EXTRA[key].label
                            if 'lower_cloud' in debug:
                                note += f" · 하단 {len(debug['lower_cloud']):,}점 표시 전용"
                            if 'front_status' in debug:
                                note += ' · '+debug['front_status']
                            self.queue.put((modes, note, stamp, wrist_tilt(w.rotation)))
                            return
                        close = getattr(self.args, 'close', None)
                        if close is None:
                            close = bool(s.get('close', False))
                        top_only = close and bool(s.get('top_only', False))
                        if top_only and 'top_reference' in s:
                            reference = json.loads(str(s['top_reference']))
                self.queue.put((*analyse(w, f, self.args.preview, close=close, top_only=top_only,
                                         reference=reference),
                                stamp, wrist_tilt(w.rotation)))
            except Exception as exc:
                self.queue.put(exc)

        Thread(target=worker, daemon=True).start()
        self.root.after(100, self.poll)

    def poll(self):
        try:
            result = self.queue.get_nowait()
        except Empty:
            self.root.after(100, self.poll)
            return
        self.busy = False
        self.take.config(state='normal')
        if self.on_change:
            self.on_change()
        if isinstance(result, Exception):
            self.message.config(text=f'갱신 실패 · 이전 장면 유지   {result}', fg=BAD)
            return
        self.modes, note, stamp, tilt = result
        if getattr(self.args, 'recorded', False):
            self.tabs[0].config(text='촬영 당시')
        elif self.args.snapshot:
            self.tabs[1].config(text='다각도 3D' if any(np.any(m[2] == 2) for m in self.modes) else MODES[1])
        source = '파일 재생' if self.args.snapshot else ('비교 전용' if self.operator else '촬영')
        self.comparison = (note, source, stamp, tilt)
        self.select(min(max(0, self.mode), len(self.modes)-1))

    def clear_task(self):
        self.parts_mask = None
        self.parts_button.config(state='disabled', text='물체만')
        self.current = self.task = self.pair = self.selected = None
        self.groups, self.rows, self.expanded = {}, [], False
        self.fragments_button.config(state='disabled', text='조각 펼치기')
        self.modes = []
        self.mode, self.zoom = TASK, 1.
        self.task_tab.config(text='작업 결과')
        for tab in (self.task_tab, self.close_tab, *self.tabs):
            tab.config(state='disabled', bg=PANEL, fg=INK)
        self.count.config(text='인식 결과')
        self.list.delete('all')
        self.detail.pack_forget()
        self.note.config(text='스캔 초기화 완료 · 새로 촬영하세요.', fg=DIM)
        self.message.config(text='')
        self.stamp.config(text='')
        self.draw()

    def show_task(self, scene, stamp, tilt, detector, entries=None):
        self.pair = None
        self.task = scene
        note = (f'{detector}   ·   작업 시점의 판정입니다. 카드를 누르면 해당 후보가 확대됩니다.'
                if scene[0] else detector)
        if entries is not None:
            attach_metrics(scene[0], entries)
            targets = [e for e in scene[0] if hasattr(e, 'close')]
            status = (reason(targets[0]) if len(targets) == 1 else '화면 중심에서 물체 한 개를 확인할 수 없습니다.')
            note = f'근접 확인   ·   {status}   ·   정지 촬영만 수행했습니다. 스캔 대조와 파지 검증은 적재 시 진행합니다.'
        self.task_info = (note, '작업 결과', stamp, tilt)
        self.select(TASK)

    def show_close(self, scene, stamp, tilt, detector, entries, source, index, problem):
        self.pair = close_scene(self.task, scene, entries)
        self.close_index = index
        target = self.task[0][source]
        self.close_text = close_detail(target, scene[0][index]) if index is not None else ''
        self.close_problem = translate_reason(problem)
        verdict = '근접 재검증 중단 · '+self.close_problem if problem else '근접 재검증 통과'
        self.close_info = (f'{target.code}   ·   {verdict}', '근접 촬영', stamp, tilt)
        self.select(CLOSE)

    def select(self, mode):
        if mode == TASK:
            if self.task is None:
                return
            self.current = self.task
            note, source, stamp, tilt = self.task_info
        elif mode == CLOSE and self.pair is not None:
            self.current = self.pair
            note, source, stamp, tilt = self.close_info
        elif 0 <= mode < len(self.modes):
            self.current = self.modes[mode]
            note, source, stamp, tilt = self.comparison
        else:
            return
        self.full_note = note
        self.short_note = note
        if self.args.snapshot and ' · 고정 융합 ' in note:
            self.short_note = note.split(' · 중앙값 ')[0] + '   ▾ 상세'
        self.note.config(text=self.short_note, cursor='hand2' if self.short_note != note else '',
                         wraplength=0, fg=(BAD if self.close_problem else OK) if mode == CLOSE else DIM)
        clock = datetime.fromtimestamp(stamp/1e9).strftime('%H:%M:%S') if stamp else ''
        angle = f'손목 카메라 기울기 {tilt:.1f}°   ·   ' if tilt is not None else ''
        self.stamp.config(text=f'{angle}{source} {clock}')
        self.mode, self.selected, self.zoom = mode, None, 1.
        self.parts_mask = None
        if self.operator:
            self.parts_button.config(text='물체만', state='normal' if mode in (TASK, CLOSE)
                                     and any(e.code in CATALOG for e in self.current[0]) else 'disabled')
        self.expanded = False
        self.groups = ({} if mode == CLOSE or any(hasattr(e, 'close') for e in self.current[0])
                       else fragment_groups(self.current[0]))
        self.list.yview_moveto(0.)
        detail = ''
        if mode == CLOSE:
            self.selected, detail = self.close_index, self.close_text
        elif self.args.snapshot or mode == TASK:
            for i, obj in enumerate(self.current[0]):
                if hasattr(obj, 'close'):
                    self.selected, detail = i, close_detail(None, obj)
                    break
        if detail:
            self.detail.config(text=detail)
            self.detail.pack(before=self.body, fill='x', padx=22, pady=(0, 10))
        else:
            self.detail.pack_forget()
        if self.operator:
            self.task_tab.config(text='스캔 결과' if self.pair is not None else '작업 결과',
                                 bg='#21536A' if mode == TASK else PANEL, fg=CYAN if mode == TASK else INK,
                                 state='normal' if self.task is not None else 'disabled')
            self.close_tab.config(bg='#21536A' if mode == CLOSE else PANEL, fg=CYAN if mode == CLOSE else INK,
                                  state='normal' if self.pair is not None else 'disabled')
        for i, btn in enumerate(self.tabs):
            btn.config(bg='#21536A' if i == mode else PANEL, fg=CYAN if i == mode else INK,
                       state='normal' if i < len(self.modes) else 'disabled')
        self.cards()
        if self.selected is not None:
            self.zoom = 3.6
            self.scroll_to_selection()
        self.draw()
        error = self.current[3]
        hint = (f'STL 중앙값 ≤ {STL_TOLERANCE_MM:g} mm   ·   {STL_TOLERANCE_MM:g} mm 이내   전체 ≥ 65%   ·   각 시점 ≥ 70%   |   드래그로 회전 · 휠로 확대'
                if detail else '드래그로 회전   ·   휠로 확대   ·   후보 클릭으로 확대 및 해제   ·   '
                '비교 촬영과 화면 회전은 실물 제어에 반영되지 않습니다.')
        if any(getattr(e, 'close', {}).get('method') == 'top_iou' for e in self.current[0]):
            hint = f'윗면 겹침률 · 누움 ≥ {MIN_SIDE_TOP_IOU:.0%} / 세움·재분류 ≥ {MIN_TOP_IOU:.0%}   |   파지 경로와 간섭은 별도 검사'
        self.message.config(text=error or hint, fg=BAD if error else DIM)

    def toggle_parts(self):
        if self.current is None or self.mode not in (TASK, CLOSE):
            return
        if self.parts_mask is not None:
            self.select(self.mode)
            return
        self.parts_mask = part_pixels(*self.current[:2])
        self.parts_button.config(text='원본 보기')
        self.fixed_only = False
        self.expanded = True
        if self.selected is not None and self.current[0][self.selected].code not in CATALOG:
            self.selected, self.zoom = None, 1.
        self.detail.pack_forget()
        self.cards()
        self.list.yview_moveto(0.)
        self.draw()

    def toggle_fragments(self):
        if not self.groups:
            return
        self.expanded = not self.expanded
        self.selected, self.zoom = None, 1.
        self.detail.pack_forget()
        self.cards()
        self.list.yview_moveto(0.)
        self.draw()

    def toggle_note(self, event=None):
        if self.current is None or self.short_note == self.full_note:
            return
        expand = self.note['text'] == self.short_note
        self.note.config(text=self.full_note if expand else self.short_note,
                         wraplength=self.body.winfo_width() if expand else 0, justify='left')

    @property
    def row_height(self):
        return 110 if self.groups and not self.expanded else 123

    def scroll_to_selection(self, event=None):
        height = self.row_height
        total = len(self.rows)*height - (height-82 if self.rows and self.rows[-1] is None else 0)
        self.list.configure(scrollregion=(0, 0, 355, max(total, self.list.winfo_height())))
        if self.selected is not None and self.selected in self.rows:
            y = self.rows.index(self.selected)*height
            top = self.list.canvasy(0)
            if y < top or y+height > top+self.list.winfo_height():
                self.list.yview_moveto(y/total)

    def cards(self):
        c = self.list
        c.delete('all')
        objects = self.current[0]
        self.rows = display_rows(objects, self.groups, self.expanded)
        self.fragments_button.config(state='normal' if self.groups else 'disabled',
                                     text='조각 묶기' if self.expanded else '조각 펼치기')
        lying = sum(e.reason in (side_hex.CONFIRMED, side_box.CONFIRMED) for e in objects)
        note = f'  ·  누움 {lying}개' if lying else ''
        parts = sum(bool(e.code) for e in objects)
        cells = sum(e.shape == RESIDUAL_BOX for e in objects)
        unknown = len(objects)-parts-cells
        other = f'  ·  미분류 {unknown}' if unknown else ''
        if self.groups and not self.expanded:
            attached = sum(objects[j].shape != RESIDUAL_BOX for key, ids in self.groups.items()
                           if key is not None for j in ids)
            other = f'  ·  주변 조각 {attached}  ·  별도 {unknown-attached}'
        if cells:
            other += f'  ·  잔여 {cells}칸'
        self.count.config(text=f'통과 {sum(e.ok for e in objects)} / 후보 {parts}{note}{other}', wraplength=360)
        if getattr(self, 'parts_mask', None) is not None:
            self.rows = [i for i, obj in enumerate(objects) if obj.code in CATALOG]
            self.fragments_button.config(state='disabled')
            self.count.config(text=f'물체만 {len(self.rows)}개 · 미분류 {len(objects)-len(self.rows)}개 숨김')
        for row, i in enumerate(self.rows):
            y = self.row_height*row
            if i is None:
                ids = self.groups[None]
                green = sum(objects[j].reason == 'raised green surface' for j in ids)
                c.create_rectangle(1, y+1, 352, y+78, fill=PANEL, outline=PANEL)
                c.create_text(12, y+18, text=f'○  별도 미분류 {len(ids)}개', fill=AMBER,
                              anchor='w', font=('Noto Sans CJK KR', 10, 'bold'))
                c.create_text(335, y+18, text='펼치기  ›', fill=CYAN, anchor='e')
                c.create_text(12, y+42, text=f'초록 영역 {green}개  ·  측면 {len(ids)-green}개',
                              fill=INK, anchor='w')
                c.create_text(12, y+62, text='물체에 포함되지 않은 조각은 충돌 검사에 남습니다.', fill=DIM,
                              anchor='w', font=('Noto Sans CJK KR', 9))
                continue
            e = objects[i]
            side = e.shape == side_hex.SHAPE or e.shape in side_box.SHAPES or e.reason == side_box.AMBIGUOUS
            color = AMBER if side else OK if e.ok else BAD
            c.create_rectangle(1, y+1, 352, y+self.row_height-7, fill=PANEL,
                               outline=CYAN if i == self.selected else PANEL)
            def line(x, dy, text, fg=INK, size=10, weight='normal'):
                c.create_text(x, y+dy*self.row_height/123, text=text, fill=fg, anchor='w',
                              font=('Noto Sans CJK KR', size, weight))
            pose = ''
            if e.reason == side_box.AMBIGUOUS:
                pose = ' 불명'
            elif e.shape in side_box.SHAPES:
                pose = ' 누움' if e.reason == side_box.CONFIRMED else ' 누움?'
            elif e.shape == 'box' and e.code and getattr(e, 'cad', None):
                pose = ' 모든 면' if e.code in side_box.ANY_FACE else (' 세움' if e.ok else ' 세움?')
            label = '잔여 장애물' if e.shape == RESIDUAL_BOX else e.code or '미분류'
            line(12, 20, f'{i+1:02}  {label}{pose}', INK, 11, 'bold')
            info = applied_scan_floor(e)
            if info:
                line(118, 20, f"바닥 {info['offset_mm']:+.2f} mm", DIM, 9)
            line(272, 20, '보류' if side else '통과' if e.ok else '제외', color, 11, 'bold')
            if getattr(e, 'close', {}).get('method') == 'top_iou':
                line(12, 46, f"윗면 겹침률   {e.close['top_iou'][e.close.get('identity', e.code)]:.1%}", DIM)
                moved = (f"   ·   정렬 {e.close['shift_mm']:.1f} mm {e.close['turn_deg']:+.1f}°"
                         if e.close.get('aligned') else '')
                line(12, 70, f"통과 기준   {top_iou_min(e.shape, e.close.get('reclassified')):.0%} 이상{moved}")
                line(12, 96, reason(e), color, 9)
                continue
            line(12, 46, f'치수   {e.length*1000:.1f} × {e.width*1000:.1f} × {e.height*1000:.1f} mm', DIM)
            if i in self.groups and not self.expanded:
                n_cells = sum(objects[j].shape == RESIDUAL_BOX for j in self.groups[i])
                nearby = f'잔여 {n_cells}칸' if n_cells == len(self.groups[i]) else f'주변 {len(self.groups[i])}개'
                line(263, 46, nearby, CYAN, 9)
            if e.shape == side_hex.SHAPE:
                line(12, 70, f'기둥 축 {math.degrees(e.yaw):+.1f}°   ·   월드 X 기준')
            elif getattr(e, 'cad', None):
                f = e.cad[0]
                upper = getattr(e, 'consensus', {}).get('upper_fraction')
                if upper is None:
                    line(12, 70, f'거리 중앙값 {f.median:.2f} mm   ·   {STL_TOLERANCE_MM:g} mm 내 {f.inliers:.2%}')
                else:
                    line(12, 70, f'STL {STL_TOLERANCE_MM:g} mm 내   전체 {f.inliers:.1%}   ·   상부 {upper:.1%}', size=9)
            else:
                cx, cy, cz = e.center * 1000
                line(12, 70, f'윗면 중심   X {cx:.0f}   Y {cy:.0f}   Z {cz:.0f} mm')
            detail = reason(e)
            if e.shape in side_box.SHAPES and e.reason != side_box.AMBIGUOUS:
                detail += f' · 기준 높이 {side_box.dimensions(e.code, e.shape)[2]*1000:.0f} mm'
            line(12, 96, detail, color, 9)
        self.scroll_to_selection()

    def focus_item(self, event):
        row = int(self.list.canvasy(event.y)//self.row_height)
        if self.current is None or not 0 <= row < len(self.rows):
            return
        i = self.rows[row]
        if i is None:
            self.toggle_fragments()
            self.list.yview_moveto(self.groups[None][0]/len(self.rows))
            return
        self.selected = None if i == self.selected else i
        self.zoom = 1. if self.selected is None else 2.7
        if self.mode != CLOSE:
            details = supplement.summary(self.current[0][i]) if self.selected is not None else ''
            if self.selected is not None and i in self.groups and not self.expanded:
                numbers = ', '.join(f'{j+1:02d}' for j in self.groups[i])
                details = f'주변 [{numbers}]  ·  표시만 묶음  ·  충돌 검사 유지' + ('\n'+details if details else '')
            if details:
                self.detail.config(text=details, wraplength=max(400, self.body.winfo_width()-28))
                self.detail.pack(before=self.body, fill='x', padx=22, pady=(0, 10))
            elif not any(hasattr(e, 'close') for e in self.current[0]):
                self.detail.pack_forget()
        self.cards()
        self.draw()

    def press(self, event):
        self.last = event.x, event.y

    def drag(self, event):
        self.az += (event.x-self.last[0])*.008
        self.el = np.clip(self.el+(event.y-self.last[1])*.007, 0, np.pi/2)
        self.press(event)
        self.draw()

    def scale(self, factor):
        self.zoom = np.clip(self.zoom*factor, .6, 6.)
        self.draw()

    def angle(self, a, e):
        self.az, self.el, self.selected, self.zoom = a, e, None, 1.
        if self.current is not None:
            if self.groups:
                self.detail.pack_forget()
            self.cards()
        self.draw()

    def toggle_fixed(self):
        self.fixed_only = not self.fixed_only
        self.draw()

    def draw(self):
        c = self.canvas
        c.delete('all')
        w, h = c.winfo_width(), c.winfo_height()
        if w < 80 or h < 100:
            return
        available = self.current is not None and self.parts_mask is None and np.isin(self.current[2], (3, FIXED_ONLY_ID)).any()
        if not available:
            self.fixed_only = False
        self.fixed_button.config(state='normal' if available else 'disabled',
                                 text='전체' if self.fixed_only else '고정만')
        if self.current is None:
            c.create_text(w/2, h/2, text='인식 결과를 기다리고 있습니다', fill=DIM, font=('Noto Sans CJK KR', 13))
            return
        objects, cloud, ids, _ = self.current
        visible = np.isin(ids, (3, FIXED_ONLY_ID)) if self.fixed_only else ids != FIXED_ONLY_ID
        if self.parts_mask is not None:
            visible &= self.parts_mask
        cloud, ids = cloud[visible], ids[visible]
        a, b = self.az, self.el
        ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
        basis = np.array([[sa, -ca, 0], [-ca*sb, -sa*sb, -cb]])
        origin = np.array([655., 0., 22.])
        if self.selected is not None:
            origin = objects[self.selected].center*1000 - [0, 0, objects[self.selected].height*500]
        pitch = min((w-56)/680, (h-52)/575)*self.zoom

        def project(p):
            return ((np.asarray(p)-origin) @ basis.T*pitch + [w/2, h*.53]).round().astype(np.int32)

        image = np.full((h, w, 3), [17, 30, 48], np.uint8)
        base = TABLE*1000
        for x in range(480, 835, 50):
            cv2.line(image, *project([[x, -250, base], [x, 250, base]]), (43, 64, 86), 1, cv2.LINE_AA)
        for y in range(-250, 251, 50):
            cv2.line(image, *project([[480, y, base], [830, y, base]]), (43, 64, 86), 1, cv2.LINE_AA)
        corners = project([[480,-250,base], [830,-250,base], [830,250,base], [480,250,base]])
        cv2.polylines(image, [corners], True, (91, 117, 143), 1, cv2.LINE_AA)
        ix, iy = project(cloud).T
        inside = (ix >= 0) & (ix < w-1) & (iy >= 0) & (iy < h-1)
        # Blend coincident pixels so neither stream hides the other.
        channels = np.zeros((h, w), np.uint8)
        for j in np.unique(ids):
            sub = inside & (ids == j)
            layer = np.zeros_like(channels)
            layer[iy[sub], ix[sub]] = 1 << j
            channels |= cv2.dilate(layer, np.ones((2, 2), np.uint8))
        mask = channels != 0
        image[mask] = BLEND[channels[mask]]
        tags = []
        for i, e in enumerate([] if self.fixed_only else objects):
            if e.code in CATALOG:
                # Display: hang the CAD body from the measured top, not from the table.
                bottom, top = map(project, end_faces(e, from_top=True))
                col = (255,180,88) if e.shape in (*side_box.SHAPES, side_hex.SHAPE) else (98,229,178) if e.ok else (255,146,127)
                cv2.polylines(image, [bottom, top], True, col, 1, cv2.LINE_AA)
                for k in range(0, len(top), 6 if len(top)>6 else 1):
                    cv2.line(image, top[k], bottom[k], col, 1, cv2.LINE_AA)
            tags.append(project(e.center*1000+[0,0,24]))
        self.photo = ImageTk.PhotoImage(Image.fromarray(image))
        c.create_image(0, 0, image=self.photo, anchor='nw')
        placed = []
        for i, (x, y) in enumerate(tags):
            e = objects[i]
            if self.selected is not None and i != self.selected:
                continue
            if not (0 <= x < w and 0 <= y < h):
                continue
            if i not in self.rows:
                if self.parts_mask is None and i in self.groups.get(None, ()):
                    cx, cy = project(e.center*1000)
                    c.create_oval(cx-5, cy-5, cx+5, cy+5, outline=AMBER, width=2)
                continue
            color = AMBER if e.shape in (*side_box.SHAPES, side_hex.SHAPE) else OK if e.ok else BAD
            # Separate labels on adjacent fragments, with a leader to the original point.
            px, py = x, y
            x = int(np.clip(x, 35, w-35))
            for shift in (0, -31, 31, -62, 62, -93, 93):
                y = int(np.clip(py+shift, 49, h-46))
                if all(abs(x-xx) > 65 or abs(y-yy) > 28 for xx, yy in placed):
                    break
            placed.append((x, y))
            if (x, y) != (px, py):
                c.create_line(px, py, x, y, fill=color)
            c.create_rectangle(x-31, y-13, x+31, y+13, fill=NAVY, outline=color)
            c.create_text(x, y, text=f'{i+1:02}  {e.code or "?"}', fill=color, font=('Sans', 10, 'bold'))
        names = ('스캔', '근접') if self.mode == CLOSE else ('손목', '고정')
        if self.mode == CLOSE and self.current[3]:
            names = ('근접', '고정')
        legend = [(18, '● '+names[0], CYAN), (100, '● '+names[1], AMBER), (182, '● 겹침', INK)]
        if np.any(ids == 2):
            legend = [(12, '● 수직', CYAN), (77, '● 좌', AMBER), (132, '● 우', '#B19CFF'),
                      (187, '● 겹침', INK)]
        if self.fixed_only:
            legend = [(12, f'● 표시 {np.sum(ids == 3):,}점', '#45E698'),
                      (155, f'● 미융합 {np.sum(ids == FIXED_ONLY_ID):,}점 · 표시 전용', AMBER)]
        elif np.any(ids == 3):
            legend.append((252, '● 고정', '#45E698'))
        for view in EXTRA.values():
            if np.any(ids == view.cloud_id):
                legend.append((legend[-1][0]+65, '● '+view.label.removeprefix('정면 '),
                               f'#{VIEW_RGB[view.cloud_id]:06X}'))
        if w < 690:
            # Fit the view key in the narrow cell pane, including extra wrist views.
            x, y = 9, 14
            for _, txt, col in legend if np.any(ids) else legend[:1]:
                item = c.create_text(x, y, anchor='w', text=txt, fill=col, font=('Noto Sans CJK KR', 9))
                if c.bbox(item)[2] > w-6:
                    x, y = 9, y+18
                    c.coords(item, x, y)
                x = c.bbox(item)[2]+9
            source = '근접 비교' if self.mode == CLOSE else '작업 스캔' if self.mode == TASK else '비교 촬영'
            c.create_text(10, h-14, anchor='w', text=f'{source}  ·  {len(ids):,}점', fill=DIM)
            c.create_text(w-10, h-14, anchor='e', text='드래그 회전 · 휠 확대', fill=DIM)
            return
        for x, txt, col in legend if np.any(ids) else legend[:1]:
            c.create_text(x, 21, anchor='w', text=txt, fill=col, font=('Noto Sans CJK KR', 10))
        c.create_text(w-16, 21, anchor='e', text=f'{len(ids):,} 점    /    격자 50 mm', fill=DIM)
        c.create_text(16, h-18, anchor='w', text='공급 영역   X 480 – 830    Y −250 – 250 mm   ·   경계는 표시만, 넘어도 파지   ·   CAD 상자는 측정 윗면 기준',
                      fill=DIM)
        if self.parts_mask is not None:
            c.create_text(w-12, h-18, anchor='e', text='보기 전용 · 실물 충돌 검사 유지', fill=AMBER)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, help='paired depth NPZ for offline viewing')
    parser.add_argument('--recorded', action='store_true', help='show the original saved 3D inspection without refitting')
    parser.add_argument('--close', action=argparse.BooleanOptionalAction, default=None,
                        help='preview wrist close correction on a saved snapshot')
    parser.add_argument('--preview', type=Path, default=Path('data/analysis/front_preview.json'))
    parser.add_argument('--view-only', action='store_true', help='hide all real robot controls')
    args = parser.parse_args()
    if args.recorded and (not args.snapshot or args.close is not None):
        parser.error('--recorded requires --snapshot and cannot override the capture mode')
    if args.close is not None and not args.snapshot:
        parser.error('--close and --no-close require --snapshot')
    if not args.snapshot and not args.view_only:
        try:
            from pbl_task.feed_panel import main as console
        except ModuleNotFoundError as exc:
            if exc.name not in ('pbl_task', 'pbl_task.feed_panel'):
                raise
        else:
            return console(speed='standard', preview=args.preview)
    root = tk.Tk()
    Viewer(root, args)
    root.mainloop()


if __name__ == '__main__':
    main()
