"""Forward presentation for the vertical_compact MuJoCo cell only."""
import math
import os
from contextlib import contextmanager

import numpy as np
import rclpy
from pbl_task import pick_demo as pd


CELL = 'vertical_compact'
CENTRE = (.840, 0., .300)
SEED_DEG = (-14., -51., 99., -228., -76., 0.)
J4_MIN_DEG = -235.
J6_MIN_DEG = -182.
ROLLS_DEG = (0., -90., -180., 90.)


def require_simulation():
    if os.environ.get('ROS_LOCALHOST_ONLY') != '1' or os.environ.get('ROS_DOMAIN_ID') not in ('93', '94'):
        raise RuntimeError('Use ./ur5e-forward pick or feed18 on local MuJoCo domain 93 or 94')


def forward_pose(grasp):
    # Keep the part centre fixed as the wrist rolls. The TCP may be above or
    # below the centre of the standing part, depending on the grasp height.
    up = grasp.tcp_z - pd.TABLE_Z - pd.CATALOG[grasp.obj.code].height / 2
    return pd.pose_of(pd.TILT @ pd.down(math.pi / 2), np.asarray(CENTRE) + pd.TILT[:, 2] * up)


class SimFrames:
    """Keep the first fresh exposure even when a software-rendered frame takes >3 s."""

    def __init__(self, camera):
        self.camera = camera

    def snapshot(self, timeout=6., *, check_edges=False):
        # One continuous wait uses the same 3+5 second budget while held.
        # Restarting snapshot would discard a frame already being rendered.
        try:
            return self.camera.snapshot(8. if check_edges else timeout, check_edges=check_edges)
        except TimeoutError as error:
            if check_edges:
                raise pd.Failure(f'forward camera timed out after 8 s: {error}') from error
            raise


class ForwardPick(pd.PickDemo):
    NODE_NAME = 'pbl_forward_pick_sim'

    @contextmanager
    def simulation_limit(self, joint, lower_deg):
        # Only the negative endpoint moves. Widening the old radius alone
        # would wrap J4 from -228 degrees onto the wrong winding (+132).
        centre, width = self.cable_centre[joint], self.cable_bounds[joint]
        hi, lo = centre + width, math.radians(lower_deg)
        self.cable_centre[joint] = (hi + lo) / 2
        self.cable_bounds[joint] = (hi - lo) / 2
        try:
            yield
        finally:
            self.cable_centre[joint], self.cable_bounds[joint] = centre, width

    def check_arm_path(self, trajectory, what, start):
        # Leaving the camera starts below the usual J4 minimum. The first
        # upright carry must restore it. All subsequent steps use base limits.
        if start[3] < self.cable_centre[3] - self.cable_bounds[3]:
            with self.simulation_limit(3, J4_MIN_DEG):
                return super().check_arm_path(trajectory, what, start)
        return super().check_arm_path(trajectory, what, start)

    def check_bridge(self):
        for topic in ('/joint_states', '/gripper/opening'):
            sources = self.get_publishers_info_by_topic(topic)
            if len(sources) != 1 or sources[0].node_name != 'pbl_mujoco':
                raise RuntimeError(f'{topic} requires exactly one pbl_mujoco publisher')

    def wait_for_servers(self):
        require_simulation()
        if os.environ['ROS_DOMAIN_ID'] == '94' and (self.total_objects, self.max_picks) != (18, 18):
            raise RuntimeError('Domain 94 is reserved for the 18-object MuJoCo feed')
        if (self.cell_layout != CELL or self.scan_pose != CELL or self.flow != 'sort'
                or self.place_mode != 'pallet' or not self.read_labels or not self.auto_views
                or not self.square_inspection):
            raise RuntimeError('Use forward_pick.launch.py with the vertical_compact MuJoCo scene')
        super().wait_for_servers()
        self.check_bridge()
        self.label_camera = SimFrames(self.label_camera)
        if self.wrist_camera:
            self.wrist_camera = SimFrames(self.wrist_camera)
        self.get_logger().warning(
            f'MuJoCo only | inspection cable bounds J4 >= {J4_MIN_DEG:g}, '
            f'J6 >= {J6_MIN_DEG:g} deg | not for hardware')

    def run_action(self, client, goal, timeout, what):
        self.check_bridge()
        return super().run_action(client, goal, timeout, what)

    def read_staging_labels(self, objects):
        if not any(obj.accepted for obj in objects):
            self.prelabels = []
            self.top_checked = False
            return
        super().read_staging_labels(objects)

    def present(self, grasp):
        target = forward_pose(grasp)
        joints = self.solve_ik(target, True, np.radians(SEED_DEG).tolist())
        if joints is None:
            raise pd.Failure('forward inspection: no collision-free IK solution')
        what = 'forward inspection'
        try:
            path = self.plan_straight(target, True, what, self.speed, max_duration=12., expect=joints)
            self.check_arm_path(path.joint_trajectory, what, self.arm())
        except pd.Failure as error:
            self.get_logger().info(f'{error}, planning a joint path')
            self.move_to(joints, what, self.speed)
        else:
            self.execute_straight(path, what)

    def roll_to(self, target):
        # The inherited validity sampler uses 18 intervals per turn. Keep
        # spacing <= 5 degrees and use the measured angle at each stop.
        for _ in range(4):
            delta = target - self.arm()[5]
            if abs(delta) < math.radians(.8):
                return
            self.checked_inspection_turn(float(np.clip(delta, -math.pi/2, math.pi/2)))
        if abs(target - self.arm()[5]) >= math.radians(.8):
            raise pd.Failure('forward inspection: wrist did not settle at the requested view')

    def vertical_inspection(self, grasp, closing=None):
        code = grasp.obj.code
        count = 1 if self.prelabel(grasp.obj) in ('H', 'F') else self.inspection_count(code)
        with self.simulation_limit(3, J4_MIN_DEG):
            self.present(grasp)
            with self.simulation_limit(5, J6_MIN_DEG):
                return self.read_views(grasp, count)

    def read_views(self, grasp, count):
        code = grasp.obj.code
        seen = None
        for i, angle in enumerate(ROLLS_DEG[:count]):
            self.roll_to(math.radians(angle))
            try:
                label = self.look_at_held(grasp)
            except pd.Failure:
                # A camera timeout at -180 must not strand J6 outside the
                # ordinary range when the base task puts the object back.
                self.roll_to(0.)
                raise
            message = f'{code} view {i+1}/{count}: {label or "no sticker"}'
            self.status(message)
            self.get_logger().info(message)
            seen = label or seen
            if label in ('H', 'F'):
                break
        # Return from an outer view to keep the next carry inside the
        # original 180-degree per-joint travel budget. No return to scan.
        if abs(self.arm()[5]) > math.radians(60.):
            self.roll_to(math.copysign(math.radians(60.), self.arm()[5]))
        return seen

    def read_label(self, grasp, objects):
        # The base task skips presentation for an H/F already read on the
        # table. Here every first pick includes a fixed-camera observation.
        previous = self.prelabel(grasp.obj)
        if previous in ('H', 'F'):
            held = self.inspect_held(grasp)
            if held in ('H', 'F') and held != previous:
                return '?', 'conflicting table and held labels', grasp
            return previous, 'table label and forward inspection', grasp
        return super().read_label(grasp, objects)


def main():
    require_simulation()
    rclpy.init()
    if os.environ['ROS_DOMAIN_ID'] == '94':
        from .feed import FeedPick
        node = FeedPick()
    else:
        node = ForwardPick()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
