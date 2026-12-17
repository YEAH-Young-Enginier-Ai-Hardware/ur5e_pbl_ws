"""One operator command per real front90 pick, with a fresh scan each time."""
import argparse
import os
import select
import sys
import termios
import time
from types import SimpleNamespace

import rclpy
from rclpy.time import Time

from pbl_perception.catalog import CATALOG

from . import gripper, pick_demo as pd, real_vertical, wrist_scan
from .pick_demo import Failure
from .real_vertical import ARM, SPEEDS, RealVertical

# Same families as the forward simulation's feed.py. The deck coordinates
# themselves are resolved by vertical_packing for the actual x340 layout.
BASES = ('C4', 'C3', 'B4', 'H1', 'B1')


def task_args(options):
    joint, linear, inspection = SPEEDS[options.speed]
    # ROS parses unquoted '?' as YAML. Pass the literal unknown label.
    params = dict(mode='load', cell_layout='vertical_x340', table_z=-.015, count=1, max_layers=1,
                  execute=options.execute, inspection_pose='front90', inspect_views=1,
                  label="'?'", detector=options.detector, show_before_load=not options.detector, view_hold=.8,
                  velocity_scaling=joint, cartesian_scaling=linear, carry_scaling=linear,
                  inspection_scaling=inspection, wrist_speed=.4, full_open=True, refine=True,
                  refine_match=.02, read_labels=False, wrist_labels=False, startup_timeout=30.,
                  arm_action=f'/{ARM}/follow_joint_trajectory')
    args = ['--ros-args']
    for key, value in params.items():
        if isinstance(value, bool):
            value = str(value).lower()
        args.extend(['-p', f'{key}:={value}'])
    return args


def request_cycle(node, number):
    """Accept input only at rest. Discard commands typed during the previous move."""
    fd = sys.stdin.fileno()
    if not os.isatty(fd) or not termios.tcgetattr(fd)[3] & termios.ICANON:
        raise Failure('manual feed requires an interactive terminal')
    termios.tcflush(fd, termios.TCIFLUSH)
    print(f'\n[{number}] 작업 대기. 보충 전 현장 안전 정지 절차를 따르세요.\n'
          '팔레트 기록 일치, 전원 퇴장, 접근 차단 및 정지 감독 확인 후 GO 입력. 종료는 Q',
          flush=True)
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=.1)
        if not select.select([fd], [], [], 0)[0]:
            continue
        line = os.read(fd, 4096)
        if not line or line.strip().upper() == b'Q':
            return False
        if line.upper() == b'GO\n':
            return True
        print('GO 또는 Q를 입력하세요.', flush=True)
    return False


def sticker_label(top, held):
    """Do not infer N from missing, partial or conflicting single-view evidence."""
    seen = {label for label in (top, held) if label in ('H', 'F')}
    return next(iter(seen)) if len(seen) == 1 else '?'


class RealFeed(RealVertical):
    MANUAL_FEED = True
    moving_cycle = False

    def run_action(self, client, goal, timeout, what):
        if not self.moving_cycle:
            raise RuntimeError(f'feed waiting: motion disabled ({what})')
        return super().run_action(client, goal, timeout, what)

    def feed_label(self, obj, held):
        return sticker_label(self.prelabel(obj), held) if self.detector else '?'

    def require_scan(self):
        self.require_empty()
        if not self.at_scan():
            raise Failure('feed requires scan pose, no automatic repositioning')

    def at_scan(self):
        return wrist_scan.at_target(self, self.scan_joints)

    def at_near_scan(self):
        return wrist_scan.current_near(self) is not None

    def scan_step(self, view):
        """One panel command. No grasp, placement or automatic return."""
        self.moving_cycle = True
        try:
            return wrist_scan.observe(self, view)
        finally:
            self.moving_cycle = False

    def deck_available(self):
        """Stop only if no catalog footprint fits the current first layer."""
        for code, part in CATALOG.items():
            z = self.grasp_tcp_z(code, pd.TABLE_Z + part.height, part.grip)
            example = SimpleNamespace(obj=SimpleNamespace(code=code), open_angle=gripper.OPEN_ANGLE,
                                      tcp_z=z)
            if self.placement(self.item(example, '?')) is not None:
                return True
        return False

    def report_skip(self, obj, reason):
        self.get_logger().warning(f'{obj.code} skipped: {reason}')

    def select_part(self, objects, *, preview=False):
        def priority(obj):
            label = self.prelabel(obj) if self.detector else '?'
            return (label != 'H', label == 'F', obj.code not in BASES, -obj.height)

        for obj in sorted((o for o in objects if o.accepted and o.code in CATALOG), key=priority):
            grasp, reason = self.plan_grasp(obj, objects)
            if not grasp:
                self.report_skip(obj, reason)
                continue
            spot = self.placement(self.item(grasp, '?'))
            if spot is None:
                self.report_skip(obj, 'no free deck position')
                continue
            try:
                self.check_closed_grasp(grasp)
                self.check_front90(obj.code)
                self.inspection_plan(grasp)
            except Failure as error:
                self.report_skip(obj, str(error))
                continue
            p = obj.pose.position
            self.get_logger().info(f'{obj.code} supply ({p.x:.3f}, {p.y:.3f}), '
                                   f'candidate deck ({spot.x:.3f}, {spot.y:.3f}) m')
            return grasp
        return None

    def wait_for_front(self, timeout=3.):
        """Allow startup jitter without accepting a stale camera frame."""
        deadline = time.monotonic() + timeout
        while not self.front_ready():
            if time.monotonic() >= deadline:
                topic = '/front_camera/camera/color/image_raw'
                count = self.count_publishers(topic)
                frame = self.front_image
                detail = 'no frame received'
                if frame is not None:
                    age = (self.get_clock().now() - Time.from_msg(frame.header.stamp)).nanoseconds * 1e-9
                    detail = f'encoding={frame.encoding}, age={age:.3f}s (expected rgb8/bgr8, -0.1..0.5s)'
                raise Failure(f'fixed camera unavailable before scan after {timeout:.1f}s: '
                              f'{topic}, publishers={count}, {detail}')
            self.pause(.05)
            self.check_feedback()

    def multiview(self):
        if not self.enabled or self.moving_cycle or self.mode != 'load' or self.detector:
            raise Failure('다각도 촬영은 대기 중인 실물 패널에서만 가능합니다.')
        self.require_scan()
        self.moving_cycle = True
        try:
            return wrist_scan.reconstruct(self)
        finally:
            self.moving_cycle = False

    def feed_step(self, *, preview=False, multiview=False):
        # A refill can change the driver state, geometry and every detection.
        self.check_drivers()
        self.check_layout()
        self.pause(.3)
        self.require_scan()
        self.wait_for_front()
        self.require_scan()
        if multiview:
            if preview or not self.enabled:
                raise Failure('정지 인식 중에는 다각도 이동을 실행할 수 없습니다.')
            objects = self.multiview()
            if getattr(self, 'registration_error', ''):
                # The final capture is for display only. Keep the existing
                # supply obstacles in MoveIt and do not enter grasp selection.
                return False
            self.require_scan()
            objects = [*objects, *getattr(self, 'multiview_context', ())]
            self.wait_for_front()
            self.require_scan()
        else:
            objects = self.detect_here(settle=1.)
        self.prelabels = []
        if self.detector:
            if not all(self.count_publishers(t) for t in (self.label_topic, '/pbl/detections_2d')):
                raise Failure('sticker publisher disconnected, check detector before picking')
            self.read_staging_labels(objects)
        self.sync_supply(objects)
        grasp = self.select_part(objects, preview=preview)
        if grasp is None:
            self.get_logger().warning('No eligible part. No grasp requested.' if multiview
                                      else 'No eligible part. No motion requested.')
            return False
        if preview or not self.enabled:
            self.get_logger().info('PREVIEW ONLY. Grasp, inspection IK and deck candidate, no motion.')
            return True
        self.require_scan()
        previous = len(self.saved)
        self.moving_cycle = True
        try:
            self.cycle(objects, grasp)
            self.go_to_scan()
        finally:
            self.moving_cycle = False
        self.pause(.3)
        self.require_scan()
        if len(self.saved) != previous + 1 or self.pallet.check():
            raise Failure('check pallet after unexpected placement state')
        self.get_logger().info(f'Completed {self.saved[-1]["name"]}, {len(self.saved)} on deck, back at scan.')
        return True

    def run_feed(self):
        self.require_scan()
        if self.pallet.check():
            raise Failure('saved pallet does not match one-layer feed')
        self.get_logger().info(f'Feed velocity scales: joint {self.speed}, cartesian {self.slow}, '
                               f'inspection {self.inspection_scaling}, detector {self.detector}')
        while rclpy.ok():
            if not self.deck_available():
                self.get_logger().info('No remaining catalog position on layer 1. Feed finished.')
                return True
            if not self.enabled:
                return self.feed_step()
            if not request_cycle(self, len(self.saved)+1):
                return True
            self.feed_step()
        return False


def main():
    parser = argparse.ArgumentParser(description='Front90 single-layer feed. Defaults to a stationary check.')
    parser.add_argument('--execute', action='store_true', help='Enable one cycle per GO at a local terminal')
    parser.add_argument('--panel', action='store_true',
                        help='Connect the operator panel. Only the on-screen button starts a cycle.')
    parser.add_argument('--speed', choices=SPEEDS, default='standard', help='standard 10/8/8%% or fast 15/10/8%%')
    parser.add_argument('--detector', action='store_true', help='Require wrist and fixed sticker publishers')
    options = parser.parse_args()
    if options.panel:
        if options.detector:
            parser.error('The panel uses photo-only inspection. Remove --detector or use terminal mode.')
        from .feed_panel import main as show_panel
        return show_panel(speed=options.speed, connect=True)
    if options.execute and not sys.stdin.isatty():
        parser.error('--execute requires an interactive terminal')
    real_vertical.main(RealFeed, task_args(options))
