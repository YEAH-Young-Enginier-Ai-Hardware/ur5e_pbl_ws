"""Driver-free real_feed replay. Only MoveIt plans are requested over ROS."""
import argparse
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
import json
import math
import os
import random
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.time import Time
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray
from pbl_interfaces.msg import DetectedObject
from pbl_perception import side_box, side_hex
from pbl_perception.catalog import CATALOG
from pbl_perception.close_top import HEX_SECTIONS

from . import buffer_transfer, gripper, pick_demo as pd, restack, series_packing, vertical_packing, wrist_scan
from .real_feed import LABEL_TARGETS, task_args
from .real_feed_competition import CompetitionFeed
from .real_pick import WRIST_CAMERA


def competition_order(entries, seed):
    """Fixed synthetic labels on the Dec 28 shapes. Only the supply order varies."""
    labels = {'H': {'C3#1', 'B4#2', 'C3#4', 'C2#10', 'B4#13'},
              'F': {'H3#3', 'B1#8', 'B2#12', 'H1#14', 'C4#17'}}
    order = []
    for e in sorted(entries, key=lambda e: int(e['name'].split('#')[1])):
        label = next((k for k, names in labels.items() if e['name'] in names), 'N')
        order.append(dict(name=e['name'], label=label, stl_pose=e['stl_pose'], label_view=e['label_view']))
    if (len({e['name'] for e in order}) != len(order)
            or Counter(e['label'] for e in order) != LABEL_TARGETS):
        raise ValueError('invalid competition inventory')
    random.Random(seed).shuffle(order)
    return order


def supply(entry, x, y):
    obj = DetectedObject(code=entry['name'].split('#')[0], shape=entry['stl_pose'], accepted=True)
    part = side_box.part_of(obj)
    obj.height, obj.length, obj.width, obj.grasp_width = part.height, part.length, part.width, part.grip
    obj.yaw_symmetry = side_box.symmetry_of(obj)
    if obj.shape in side_box.SHAPES:
        obj.accepted, obj.reason = False, side_box.CONFIRMED
        obj.length, obj.width, obj.height = side_box.dimensions(obj.code, obj.shape)
    elif obj.shape == side_box.HEX_SIDE:
        obj.accepted, obj.reason = False, side_hex.CONFIRMED
        obj.length, obj.width = CATALOG[obj.code].height, CATALOG[obj.code].length
    obj.pose.position.x, obj.pose.position.y, obj.pose.position.z = x, y, pd.TABLE_Z + part.height
    obj.pose.orientation.w = 1.
    return obj


class SimFeed(CompetitionFeed):
    SERIES_PANEL = True
    competition = False
    NODE_NAME = 'pbl_sim_feed'

    def __init__(self, rate):
        super().__init__()
        if self.enabled:
            raise RuntimeError('execution must stay disabled')
        self.rate = rate
        self.planned_seconds = 0.
        self.series_active = True
        self.front_yolo = SimpleNamespace(cameras={})
        self.detection_report = '3D cad_wrist'
        self.staged = {}
        self.active = None
        self.restoring = False
        self.bodies = {}
        self.labels = self.create_publisher(MarkerArray, '/pbl/sim_feed/labels', 5)
        self.create_timer(.25, self.draw_labels)
        self.q = list(self.scan_joints)
        self.angle = 0.
        self.publisher = self.create_publisher(JointState, '/joint_states', 10)
        self.create_timer(.03, self.publish)
        self.publish()

    def apply_objects(self, objects, attached=()):
        """Mirror successful world and TCP updates in RViz, including the held part."""
        super().apply_objects(objects, attached)
        for body in [*objects, *(a.object for a in attached)]:
            if body.operation == body.REMOVE:
                self.bodies.pop(body.id, None)
            else:
                self.bodies[body.id] = body

    def draw_labels(self):
        if not self.labels.get_subscription_count():
            return
        # Show the top of each stack, plus every waiting supply and buffer part.
        entries = getattr(self, 'saved', ())
        covered = {name for e in entries for name in e['placement']['on']}
        markers = [Marker(action=Marker.DELETEALL)]

        palette = {'H': (.97, .54, .13), 'N': (.16, .68, .84), 'F': (.92, .24, .42)}
        colors = {e['scene_id']: palette.get(e['label'], (.63, .65, .72)) for e in entries}
        colors.update(pallet_deck=(.61, .48, .32), buffer_n=(.17, .31, .39),
                      buffer_f=(.40, .20, .28), staging=(.09, .38, .28))
        for body in self.bodies.values():
            for prim, pose in zip(body.primitives, body.primitive_poses):
                m = Marker(id=len(markers), pose=deepcopy(pose))
                m.header.frame_id = body.header.frame_id
                m.frame_locked = body.header.frame_id == pd.TCP
                if prim.type == prim.BOX:
                    m.type = Marker.CUBE
                    m.scale.x, m.scale.y, m.scale.z = prim.dimensions
                else:
                    m.type = Marker.CYLINDER
                    m.scale.z, radius = prim.dimensions
                    m.scale.x = m.scale.y = 2.*radius
                if body.id in ('buffer_n', 'buffer_f', 'staging'):
                    m.pose.position.z += .001  # draw above the coplanar tabletop
                m.color.r, m.color.g, m.color.b = colors.get(body.id, (.92, .93, .95))
                m.color.a = 1.
                markers.append(m)

        def add(text, x, y, z):
            if self.active == (x, y):
                return
            m = Marker(id=len(markers), type=Marker.TEXT_VIEW_FACING, text=text)
            m.header.frame_id = pd.WORLD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, z + .022
            m.pose.orientation.w = 1.
            m.scale.z = .017
            m.color.r = m.color.g = m.color.b = 1.
            m.color.a = 1.
            markers.append(m)

        for e in entries:
            if e['name'] not in covered:
                site = e['placement']
                add(e['name'] + '-' + e['label'], site['x'], site['y'], site['base'] + e['height'])
        for (x, y), (obj, _) in self.staged.items():
            add(obj.code, x, y, obj.pose.position.z)
        self.labels.publish(MarkerArray(markers=markers))

    def publish(self):
        msg = JointState(name=[*pd.ARM_JOINTS, gripper.JOINT], position=[*self.q, self.angle])
        msg.header.stamp = self.get_clock().now().to_msg()
        self.publisher.publish(msg)
        self.opening = gripper.gap_for_angle(self.angle)

    def status(self, line):
        self.get_logger().info('[SIM] ' + line)

    def pause(self, seconds):
        super().pause(max(.04, seconds/self.rate if self.rate else 0.))

    def run_action(self, client, goal, timeout, what):
        if client is self.move and goal.planning_options.plan_only:
            return pd.PickDemo.run_action(self, client, goal, timeout, what)
        if client is not self.execute:
            raise RuntimeError('simulator accepts plan-only requests and local playback only')
        trajectory = goal.trajectory.joint_trajectory
        self.check_arm_path(trajectory, what, self.arm())
        self.status(what)
        indices = [trajectory.joint_names.index(j) for j in pd.ARM_JOINTS]
        start = time.monotonic()
        duration = trajectory.points[-1].time_from_start
        self.planned_seconds += duration.sec + duration.nanosec * 1e-9
        for point in trajectory.points if self.rate else trajectory.points[-1:]:
            if self.rate:
                stamp = point.time_from_start
                target = start + (stamp.sec + stamp.nanosec * 1e-9)/self.rate
                while time.monotonic() < target:
                    rclpy.spin_once(self, timeout_sec=max(0., target-time.monotonic()))
            self.q = [point.positions[i] for i in indices]
            self.publish()
        super().pause(.09 if self.rate else .03)
        # Accelerated playback may leave /joint_states callbacks queued.
        # Acknowledge the actual trajectory endpoint, never snap to the goal.
        self.wait_for_endpoint(what)
        return SimpleNamespace(error_code=SimpleNamespace(val=pd.SUCCESS))

    def wait_for_endpoint(self, what):
        deadline = time.monotonic() + 1.
        while True:
            observed = self.arm()
            if len(observed) == len(self.q) and all(
                    math.isclose(a, b, rel_tol=0., abs_tol=1e-8) for a, b in zip(observed, self.q)):
                return
            if time.monotonic() >= deadline:
                raise pd.Failure(f'{what}: virtual joint feedback did not reach the trajectory endpoint')
            rclpy.spin_once(self, timeout_sec=.02)

    def check_signals(self):
        if not all(math.isfinite(v) for v in self.arm()):
            raise pd.Failure('invalid virtual joints')

    def check_drivers(self):
        self.check_feedback()

    def pick(self, grasp, **kwargs):
        self.active = self.key(grasp.obj)
        self.virtual_gap = self.expected_gap(grasp.obj)
        super().pick(grasp, **kwargs)

    def set_gripper(self, angle, what):
        self.angle = gripper.angle_for_gap(self.virtual_gap) if what == 'grasp' else float(angle)
        self.publish()
        super().pause(.09 if self.rate else .03)

    def settled_opening(self, timeout=2.):
        return self.opening

    def check_held_gap(self, obj, *, initial=False):
        return self.check_gap(self.virtual_gap)

    def front_ready(self, since=None):
        return True

    def close_detector(self, **kwargs):
        return nullcontext()

    def capture_at_rest(self, *, client=None, target=None):
        if target is None:
            return [deepcopy(obj) for obj, _ in self.staged.values()]
        if self.restoring:
            self.restoring = False
            self.status('12/19 B2#10 촬영 중단 지점 · 가상 재촬영으로 계속')
            if self.rate:
                super().pause(2.)
        self.close_entries = [dict(close=dict(method='top_iou', targeted=True, aligned=True,
                                              top_iou={target.code: 1.}, buffer_dz=0.,
                                              shift_mm=0., turn_deg=0., scan_iou=1.))]
        if side_box.transverse_hex(target.code, target.shape):
            # Perfect, centred virtual contour. Keep the actual width and opening checks.
            self.close_entries[0]['close']['h3_width'] = dict(
                sections=[target.width] * HEX_SECTIONS, offset=0.)
        self.detected_frame = SimpleNamespace(objects=[deepcopy(target)])
        return self.detected_frame.objects

    def multiview(self):
        objects = self.capture_at_rest()
        self.sync_supply(objects)
        for view in ('wrist_left35', 'vertical_compact', 'wrist_right35', 'vertical_compact',
                     'scan_30', 'scan_45', 'scan_30', 'vertical_compact'):
            self.require_empty()
            joints = wrist_scan.target_joints(view)
            self.scan_leg = self.arm(), joints
            try:
                with wrist_scan.scan_clearance(self):
                    self.move_to(joints, view, scaling=min(self.speed, .08))
            finally:
                self.scan_leg = None
        return objects

    @staticmethod
    def key(obj):
        return obj.pose.position.x, obj.pose.position.y

    def observe_close(self, grasp):
        seen = super().observe_close(grasp)
        entry = self.staged[self.key(grasp.obj)][1]
        if entry['label_view'] == 'top':
            self.top_label = entry['label']
        return seen

    def heavy_quota_full(self):
        # Historical replay preserves the original, possibly excessive H votes.
        return self.competition and super().heavy_quota_full()

    def look_at_held(self, grasp):
        return self.staged[self.key(grasp.obj)][1]['label']

    def deliver(self, grasp, label=None, *, from_buffer=None):
        if self.competition and label and not from_buffer:
            entry = self.staged[self.key(grasp.obj)][1]
            if (entry['label'], entry['name'].split('#')[0]) != (label, grasp.obj.code):
                raise pd.Failure('가상 물체 라벨 또는 형상 불일치')
        super().deliver(grasp, label, from_buffer=from_buffer)
        if self.competition and label:
            last = self.saved[-1]
            if not from_buffer:
                self.processed.append(dict(entry, name=last['name']))
            if not last.get('area'):
                floor = last['placement']['layer'] == 1
                if ((label == 'H' and not floor) or
                        (label == 'N' and floor and series_packing.heavy_on_deck(self.pallet) != LABEL_TARGETS['H']) or
                        (label == 'F' and not series_packing.fragile_ready(self.pallet))):
                    raise pd.Failure('대회 적재 순서 위반')
        self.active = None
        if label and not from_buffer:
            del self.staged[self.key(grasp.obj)]

    def replay(self, mode, records, scenario='dec19'):
        self.competition = scenario == 'competition'
        self.processed = []
        for service in (self.scene, self.ik, self.cartesian, self.validity):
            if not service.wait_for_service(timeout_sec=20.):
                raise pd.Failure(f'MoveIt unavailable: {service.srv_name}')
        if not self.move.wait_for_server(timeout_sec=15.):
            raise pd.Failure('no MoveGroup')
        super().pause(.8)
        # MoveGroup can announce its services before the first static TF arrives.
        deadline = time.monotonic() + 5.
        while not (self.tf.can_transform('ag95_ag95_base_link', pd.TCP, Time())
                   and self.tf.can_transform(pd.TCP, WRIST_CAMERA, Time())):
            if time.monotonic() >= deadline:
                raise pd.Failure('virtual gripper or wrist camera TF unavailable after 5 s')
            rclpy.spin_once(self, timeout_sec=.05)
        self.check_layout()
        # Fixed boxes from real_scene are single, axis-aligned world primitives.
        request = pd.GetPlanningScene.Request()
        request.components.components = pd.PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        scene = self.wait(self.scene.call_async(request), 5., 'cell geometry').scene
        for body in scene.world.collision_objects:
            if body.id in ('pallet_deck', 'buffer_n', 'buffer_f', 'staging'):
                pos = body.primitive_poses[0].position
                pos.x += body.pose.position.x
                pos.y += body.pose.position.y
                pos.z += body.pose.position.z
                self.bodies[body.id] = body
        self.load_pallet()
        self.require_scan()
        self.pallet.centered_60 = True
        self.status('상층 중앙 정렬 · 단일 받침 · 지지율 60% 이상 · ±3 mm 검사')
        self.status(f'{mode} · 팔레트 {len(self.pallet.placed)}개 · 버퍼 {len(self.buffers.placed)}개 · {self.state_path}')
        if self.rate:
            super().pause(3.)
        if mode in ('resume', 'baseline'):
            self.status('버퍼 라벨 · ' + ' · '.join(
                f"{e['name']} ({e['label']})" for e in self.saved if e.get('area')))
            if scenario == 'dec19':
                self.restoring = True
                self.status('12/19 B2#10 근접 인식 중단 · 저장 위치에서 가상 재촬영 성공 가정')
            if scenario == 'dec19' and mode == 'resume':
                entry = next(e for e in self.saved if e['name'] == 'B2#10')
                self.buffer_source = entry
                try:
                    initial, _ = buffer_transfer.reference(self, entry)
                    buffer_transfer.verify(self, entry, initial)
                finally:
                    self.buffer_source = None
                self.go_to_scan()
                self.pause(.3)
                self.require_scan()
            if mode == 'resume':
                from . import sim_restack
                sim_restack.run(self, supply)
            buffer_transfer.drain(self, LABEL_TARGETS['H'], self.status, final=True)
        else:
            entries = records[8:9] if mode == 'reach' else records
            sites = [(.753, .068)] if mode == 'reach' else [(.57, -.13), (.74, -.13), (.57, .13), (.74, .13)]
            for i in range(0, len(entries), 4):
                batch = entries[i:i+4]
                self.staged = {xy: (supply(entry, *xy), entry) for xy, entry in zip(sites, batch)}
                if mode == 'reach':
                    self.staged[sites[0]][0].pose.position.z = .0458
                if self.feed_batch(len(batch), self.status) != len(batch):
                    self.status('미처리 공급 물체 유지 · 추가 공급 보류')
                    break
        if mode in ('resume', 'baseline'):
            self.validate_snapshot(records)
        if self.competition:
            if not self.staged and len(self.saved) == series_packing.SERIES_COUNT and self.buffers.placed:
                from . import sim_restack
                sim_restack.finish_competition(self, supply)
            self.validate_snapshot(self.processed)
            self.status(f'계획 궤적 합계 {self.planned_seconds:.2f} s')
        remaining = [e['name'] for e in self.saved if e.get('area')]
        self.status(f'결과 · 공급 {len(self.saved)}/22 · 팔레트 {len(self.pallet.placed)} · 버퍼 {remaining}')

    def validate_snapshot(self, records):
        expected = {e['name']: e['label'] for e in records}
        actual = {e['name']: e['label'] for e in self.saved}
        if (expected != actual or len(actual) != len(self.saved) or self.pallet.check()
                or self.buffers.check() or self.attached() or self.pallet_off()
                or any(e.get('area') == 'temp' for e in self.saved)):
            raise pd.Failure('재배치 후 물체 기록 또는 MoveIt 장면 불일치')
        self.supply_scene()
        limit = series_packing.CENTERED_SUPPORT
        fractions = []
        for part in self.pallet.placed:
            spot = part.placement
            if spot.layer > 1:
                fraction = vertical_packing.verified_support(
                    self.pallet, restack.placed_item(part), spot, nominal_min=limit, shifted_min=limit)
                if len(spot.on) != 1 or fraction < limit:
                    raise pd.Failure(f'{part.name} 받침 재검증 실패')
                fractions.append((fraction, part.name, spot.on[0]))
        minimum = 1.
        if fractions:
            minimum, name, parent = min(fractions)
            self.status(f'최소 지지율 위치 · {name} → 받침 {parent} · {minimum:.2%}')
        heavy = series_packing.heavy_on_deck(self.pallet)
        self.status(f'결과 검증 · 1층 H {heavy}/{list(expected.values()).count("H")} · '
                    f'상층 {len(fractions)}개 · 최소 지지율 {minimum:.1%}')


def replay_snapshot(source, mode, labels):
    """Apply operator-confirmed labels to an in-memory copy of this session only."""
    if source.stem == 'dec28' and (mode not in ('resume', 'baseline') or labels == 'corrected'):
        raise ValueError('dec28 supports only recorded-label baseline and resume')
    snapshot = json.loads(source.read_text())
    corrected = labels == 'corrected' or (
        labels == 'auto' and source.stem == 'dec19' and mode in ('resume', 'baseline'))
    if corrected:
        updates = json.loads(source.with_name('dec19_labels.json').read_text())
        entries = {e['name']: e for e in snapshot['placed']}
        for name, label in updates.items():
            part = entries.get(name)
            if not part or not part.get('area') or part['label'] not in ('H', label) or label != 'N':
                raise ValueError(f'invalid buffer correction for {name}')
            part['label'] = label
    return snapshot


def offset_snapshot(snapshot, seed, column_mm, buffer_mm):
    """Perturb dec28 virtual pickup locations, retaining each column's contacts.

    Each root has its own random stream so the buffer offsets are paired
    across experiments. Apply no correction or resampling on a blocked layout.
    """
    if not all(0 <= v <= 3 for v in (column_mm, buffer_mm)):
        raise ValueError('XY error must be between 0 and 3 mm per axis')
    trial = deepcopy(snapshot)
    roots = {}
    for e in trial['placed']:
        p = e['placement']
        parent = p['on']
        root = roots[parent[0]] if parent else e['name']
        roots[e['name']] = root
        limit = (buffer_mm if e.get('area') else column_mm) / 1000
        if limit:
            rng = random.Random(f'{seed}:{root}')
            dx, dy = rng.uniform(-limit, limit), rng.uniform(-limit, limit)
            p['x'] += dx
            p['y'] += dy
            p['box'] = [v + delta for v, delta in zip(p['box'], (dx, dy, dx, dy), strict=True)]
    return trial


def main():
    domain = os.getenv('PBL_SIM_FEED_DOMAIN')
    if not domain or domain == '0' or os.getenv('ROS_DOMAIN_ID') != domain or os.getenv('ROS_LOCALHOST_ONLY') != '1':
        raise RuntimeError('use sim_feed.launch.py in an isolated domain')
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', choices=['dec19', 'dec28', 'competition'], default='dec19')
    parser.add_argument('--mode', choices=['resume', 'baseline', 'full', 'reach'], required=True)
    parser.add_argument('--labels', choices=['auto', 'recorded', 'corrected'], default='auto')
    parser.add_argument('--rate', type=float, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--column-mm', type=float, default=0.)
    parser.add_argument('--buffer-mm', type=float, default=0.)
    parser.add_argument('--keep', action='store_true')
    args, _ = parser.parse_known_args()
    if not math.isfinite(args.rate) or args.rate < 0.:
        parser.error('rate must be finite and nonnegative')
    competition = args.scenario == 'competition'
    if competition and (args.mode != 'full' or args.labels != 'auto'):
        parser.error('competition requires mode:=full labels:=auto')
    source = Path(get_package_share_directory('pbl_task')) / 'scenarios' / (
        'dec28.json' if competition else f'{args.scenario}.json')
    try:
        snapshot = (json.loads(source.read_text()) if competition else
                    replay_snapshot(source, args.mode, args.labels))
        if args.column_mm or args.buffer_mm:
            if args.scenario != 'dec28':
                parser.error('virtual XY offsets require scenario:=dec28')
            snapshot = offset_snapshot(snapshot, args.seed, args.column_mm, args.buffer_mm)
            print(f'[SIM] seed={args.seed} column_mm={args.column_mm} buffer_mm={args.buffer_mm}', flush=True)
    except ValueError as exc:
        parser.error(str(exc))
    records = sorted(snapshot['placed'], key=lambda e: int(e['name'].split('#')[1]))
    if competition:
        records = competition_order(records, args.seed)
        print(f'[SIM] competition seed={args.seed} ' + ' '.join(
            e['name'] + ':' + e['label'] for e in records), flush=True)
    if args.mode == 'full':
        snapshot['placed'] = []
    elif args.mode == 'reach':
        # The first F had not yet moved to its final layer on B4#21 at 16:55.
        first = deepcopy(records[0])
        first.update(area='F', scene_id='buffer_F_H3_1')
        dx, dy = .069/2, .069/math.sqrt(3)
        first['placement'].update(x=.385, y=-.001, base=-.015, layer=1, support=1., on=[],
                                  box=[.385-dx, -.001-dy, .385+dx, -.001+dy], tcp_above_bottom=.0663)
        snapshot['placed'] = [first] + [e for e in snapshot['placed'] if e in records[1:8]]
        records[8] = dict(records[8], label_view='top')
    path = Path(tempfile.mkdtemp(prefix='pbl_sim_')) / 'pallet.json'
    path.write_text(json.dumps(snapshot))
    options = SimpleNamespace(speed='standard', panel=True, inspection='photo', detector=False, execute=False)
    rclpy.init(args=task_args(options) + ['-p', f'pallet_state:={path}'])
    node = SimFeed(args.rate)
    try:
        node.replay(args.mode, records, args.scenario)
        if args.keep:
            rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
