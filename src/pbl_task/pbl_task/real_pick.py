"""Real cell: detect from the scan pose and go for one target object.

    mode:=approach  move the gripper above the target (APPROACH m over the grasp pose),
                    hold there, return to the scan pose. No descent and no gripper needed:
                    checks that the detection lines up with the robot.
    mode:=pick      open, descend, close, check the finger gap, lift, hold, put it back
                    where it was, return to the scan pose (needs the gripper, gripper:=dh).
    mode:=inspect   pick, then show it to the fixed (mast) camera like the simulation:
                    tilted at the inspection point, bottom first, the wrist turned a
                    quarter at a time (4 views), back, put it down where it was. With a
                    sticker detector publishing on `label_topic` the label is read (H, F,
                    ? or N); without one each view is just held for `view_hold` s (e.g.
                    for taking training images). Needs the gripper (gripper:=dh).
    mode:=hover     move down until the finger tips are `clearance` (default 0.02 m) above
                    the object's top, centred on the detected position, and STAY there
                    (the node ends, the arm does not return). For measuring by hand how far
                    the gripper centre is from the real object centre (camera calibration).
                    The next run starts from the scan pose again. No gripper needed.

    target:=B6      catalog code to go for; empty: the first object that can be grasped
                    (tallest first).

It reuses PickDemo's motions (scan, plan_grasp, pick, place 'back', recover), so the
real robot runs exactly the steps tested in the simulation. Needs real.launch.py with
perception:=true (and gripper:=dh for mode pick) running.
"""
import math
import time

import numpy as np
import rclpy
from rclpy.time import Time

from . import gripper
from . import pick_demo as pd
from .pick_demo import APPROACH, SCAN_JOINTS, Failure, PickDemo, tool_pose


class RealPick(PickDemo):
    NODE_NAME = 'pbl_real_pick'

    def __init__(self):
        super().__init__()
        self.mode = self.declare_parameter('mode', 'approach').value
        self.target = str(self.declare_parameter('target', '').value).upper()
        self.hold_seconds = float(self.declare_parameter('hold', 3.).value)
        self.clearance = float(self.declare_parameter('clearance', .02).value)
        self.view_hold = float(self.declare_parameter('view_hold', 2.).value)
        self.label_topic = self.declare_parameter('label_topic', '/front_camera/detections_2d').value
        if self.mode not in ('approach', 'pick', 'hover', 'inspect'):
            raise ValueError(f"mode must be 'approach', 'pick', 'hover' or 'inspect', not {self.mode!r}")
        self.label_camera = self.wrist_camera = None   # no sticker reading before the pick
        self.inspect_camera = None
        if self.mode == 'inspect':
            from .labels import LabelCamera
            self.inspect_camera = LabelCamera(self, self.tf, detections=self.label_topic)

    def look_at_held(self, grasp):
        """One inspection view: read the sticker if a detector runs, otherwise just hold."""
        if self.count_publishers(self.label_topic) == 0:
            self.get_logger().info(f'view held {self.view_hold:.1f} s (no sticker detector on {self.label_topic})')
            self.pause(self.view_hold)
            return None
        self.label_camera = self.inspect_camera
        try:
            self.pause(self.view_hold)
            return super().look_at_held(grasp)
        finally:
            self.label_camera = None

    def wait_for_servers(self):
        if self.mode in ('pick', 'inspect'):
            return super().wait_for_servers()
        # approach: the gripper action is not needed
        hand, self.hand = self.hand, None
        try:
            checks = [(c.srv_name, c.service_is_ready) for c in (self.detect, self.ik, self.cartesian, self.scene)]
            checks += [(c._action_name, c.server_is_ready) for c in (self.move, self.execute)]
            checks.append(('/joint_states', lambda: all(n in self.joints for n in pd.ARM_JOINTS)))
            started = time.monotonic()
            while True:
                missing = [name for name, ready in checks if not ready()]
                if not missing:
                    return
                if time.monotonic() - started > self.startup_timeout:
                    raise RuntimeError('not available: ' + ', '.join(missing))
                rclpy.spin_once(self, timeout_sec=.1)
        finally:
            self.hand = hand

    def recover(self, grasp):
        # After an aborted motion the arm is still slowing down; a plan sent at once fails
        # MoveIt's start check (0.01 rad) again and again. Let it come to rest first.
        self.pause(1.5)
        return super().recover(grasp)

    def tcp_position(self):
        t = self.tf.lookup_transform(pd.WORLD, pd.TCP, Time()).transform.translation
        return np.array([t.x, t.y, t.z])

    def run(self):
        self.wait_for_servers()
        self.get_logger().info(f'real pick: mode {self.mode}, target {self.target or "any"}, '
                               f'table_z {pd.TABLE_Z:+.3f} m, speed {self.speed}')
        objects = self.scan()
        for o in objects:
            self.get_logger().info(f'  seen {o.code} {"accepted" if o.accepted else "REJECTED " + o.reason} at '
                                   f'({o.pose.position.x:.3f}, {o.pose.position.y:.3f}), height {o.height * 1000:.0f} mm')
        candidates = [o for o in objects if o.accepted and (not self.target or o.code == self.target)]
        if not candidates:
            self.get_logger().error(f'no accepted {self.target or "object"} in view')
            return False
        grasp, reasons = None, []
        for obj in sorted(candidates, key=lambda o: -o.height):
            grasp, reason = self.plan_grasp(obj, objects)
            if grasp is not None:
                break
            reasons.append(f'{obj.code}: {reason}')
        if grasp is None:
            self.get_logger().error('no graspable target: ' + '; '.join(reasons))
            return False
        obj = grasp.obj
        x, y = obj.pose.position.x, obj.pose.position.y
        self.get_logger().info(f'target {obj.code} at ({x:.3f}, {y:.3f}), closing yaw {math.degrees(grasp.yaw):+.0f} deg, '
                               f'grasp TCP height {grasp.tcp_z:.3f} m, finger opening {obj.grasp_width * 1000:.0f} mm')
        try:
            if self.mode == 'hover':
                top = obj.pose.position.z
                # lowest finger point below the TCP over the whole stroke (open or closed)
                lowest = float(max(gripper._TIP))
                hover_z = top + self.clearance + lowest
                above = tool_pose(x, y, max(hover_z, grasp.tcp_z) + APPROACH, grasp.yaw)
                try:
                    self.straight(above, True, f'move above {obj.code}', self.speed, max_duration=20.)
                except Failure as error:
                    self.get_logger().info(f'{error}; planning instead')
                    self.move_to(grasp.above_joints, f'move above {obj.code}')
                self.straight(tool_pose(x, y, hover_z, grasp.yaw), False, f'lower over {obj.code}')
                self.pause(.5)
                tcp = self.tcp_position()
                self.get_logger().info(
                    f'STAYING over {obj.code}: finger tips about {self.clearance * 1000:.0f} mm above its top.\n'
                    f'  detected object centre (world) x {x:.3f} m, y {y:+.3f} m, top {top:.3f} m\n'
                    f'  gripper TCP now          x {tcp[0]:.3f} m, y {tcp[1]:+.3f} m, z {tcp[2]:.3f} m\n'
                    f'  fingers close along yaw {math.degrees(grasp.yaw):+.0f} deg (world X = away from the robot base)\n'
                    f'  Measure how far the real object centre is from the gripper centre: along world X '
                    f'(+ = away from the robot) and world Y (+ = robot\'s left, towards the pallet table).')
                return True
            if self.mode == 'approach':
                above = tool_pose(x, y, grasp.tcp_z + APPROACH, grasp.yaw)
                try:
                    self.straight(above, True, f'move above {obj.code}', self.speed, max_duration=20.)
                except Failure as error:
                    self.get_logger().info(f'{error}; planning instead')
                    self.move_to(grasp.above_joints, f'move above {obj.code}')
                self.pause(.5)
                tcp = self.tcp_position()
                want = np.array([x, y, grasp.tcp_z + APPROACH])
                self.get_logger().info(f'above {obj.code}: TCP {np.round(tcp, 3).tolist()} m, target '
                                       f'{np.round(want, 3).tolist()} m, error {np.round((tcp - want) * 1000, 1).tolist()} mm. '
                                       f'Check by eye that the gripper is centred over the object and its fingers '
                                       f'close across the narrow side; holding {self.hold_seconds:.0f} s')
                self.pause(self.hold_seconds)
            elif self.mode == 'inspect':
                self.pick(grasp)
                label = self.inspect_held(grasp)
                reading = (self.count_publishers(self.label_topic) > 0)
                self.get_logger().info(f'{obj.code} inspected: ' + (
                    f'label {label or "N (no sticker seen)"}' if reading else 'views shown, no detector to read them'))
                self.place(grasp, 'back')
            else:
                self.pick(grasp)
                self.get_logger().info(f'lifted {obj.code}; holding {self.hold_seconds:.0f} s')
                self.pause(self.hold_seconds)
                self.place(grasp, 'back')
        except Failure as error:
            self.get_logger().error(f'{obj.code}: {error}')
            if self.mode in ('pick', 'inspect'):
                self.recover(grasp)
            else:
                self.move_to(SCAN_JOINTS, 'return to scan pose')
            return False
        self.move_to(SCAN_JOINTS, 'return to scan pose')
        self.get_logger().info(f'done: {self.mode} {obj.code}')
        return True


def main():
    rclpy.init()
    node = RealPick()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
