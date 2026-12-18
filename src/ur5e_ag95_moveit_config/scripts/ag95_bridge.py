#!/usr/bin/env python3
"""Connect the DH AG95 driver (dh_gripper_driver, namespace /gripper) to the cell.

pick_demo and MoveIt use the simulation's gripper interface; the DH driver has its own:

  cell / MoveIt side                                   DH driver side
  /gripper_controller/follow_joint_trajectory  ---->   /gripper/forward_position_controller/commands
  /joint_states  ag95_left_outer_knuckle_joint  <---   /gripper/joint_states  left_outer_knuckle_joint
  /gripper/opening  (nominal stroke, m)                <---

The two joint angles mean different things. The simulation model's drive angle
(0..0.93 rad) follows the AG95 linkage, and the pad gap is a non-linear function of
it (pbl_task.gripper tables). The DH driver's angle is its 0..1000 position register
scaled to 0..0.93 rad, and that register is linear in the opening: 1000 = fully open
(STROKE), 0 = closed. So the bridge converts through the gap:

  command:  model angle -> gripper.gap_for_angle -> DH angle = CLOSED * (1 - gap / STROKE)
  state:    DH angle -> gap = STROKE * (1 - angle / CLOSED) -> gripper.angle_for_gap -> model angle

/gripper/opening stays in nominal stroke units. With the real B_A tips, the
usable gap at the lips is 6 mm less. The task accounts for the V contact.
The DH driver scale remains 0.93 even though the new command limit is 0.82.

A trajectory goal is done when the fingers reach the target or stop moving (blocked
by an object), like the simulated gripper; pick_demo then reads the settled opening.

The DH driver moves at the gripper's own speed and only takes a target. Closing
is therefore ramped here (parameter close_speed, m/s of opening, 0 = no ramp): the
command steps towards the target, so the jaws meet a part slowly instead of
knocking a tall, narrow part over or out of the V tips. Opening stays immediate.
"""
import threading
import time

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray

from pbl_task import ba_tip, gripper

MODEL_JOINT = gripper.JOINT                  # ag95_left_outer_knuckle_joint
DH_JOINT = 'left_outer_knuckle_joint'
DH_CLOSED = 0.93      # gripper_closed_position of the DH hardware interface (rad)
STROKE = 0.095        # AG95 opening at register 1000 (m); the model's open gap is 0.0952
REACHED = 0.001       # gap within this of the target: done (m)
STILL = 0.0005        # gap change over STILL_TIME below this: stopped (m)
STILL_TIME = 0.3
TIMEOUT = 5.0
# m/s of opening while closing; 0 = the gripper's own full speed (default).
# 0.03 tipped a B3 standing on its 58 x 55 end (2026-12-19), so the ramp is opt-in.
CLOSE_SPEED = 0.
STEP = 0.05           # s between ramp commands


def dh_angle_for_gap(gap):
    return min(max(DH_CLOSED * (1.0 - gap / STROKE), 0.0), DH_CLOSED)


def gap_for_dh_angle(angle):
    return min(max(STROKE * (1.0 - angle / DH_CLOSED), 0.0), STROKE)


class Ag95Bridge(Node):
    def __init__(self):
        super().__init__('pbl_ag95_bridge')
        self.gap = None
        self.lock = threading.Lock()
        self.close_speed = float(self.declare_parameter('close_speed', CLOSE_SPEED).value)
        if not 0. <= self.close_speed <= .2:
            raise ValueError('close_speed must be between 0 (no ramp) and 0.2 m/s')
        self.command = self.create_publisher(Float64MultiArray, '/gripper/forward_position_controller/commands', 10)
        self.joints = self.create_publisher(JointState, '/joint_states', 10)
        self.opening = self.create_publisher(Float64, gripper.OPENING_TOPIC, 10)
        self.create_subscription(JointState, '/gripper/joint_states', self.on_state, 20)
        group = ReentrantCallbackGroup()
        self.active = None
        ActionServer(self, FollowJointTrajectory, '/gripper_controller/follow_joint_trajectory',
                     execute_callback=self.execute, goal_callback=self.accept,
                     cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=group)
        self.get_logger().info('AG95 bridge up: waiting for /gripper/joint_states')

    def on_state(self, msg):
        if DH_JOINT not in msg.name:
            return
        gap = gap_for_dh_angle(msg.position[msg.name.index(DH_JOINT)])
        first = self.gap is None
        with self.lock:
            self.gap = gap
        out = JointState(name=[MODEL_JOINT], position=[gripper.angle_for_gap(gap)])
        out.header.stamp = msg.header.stamp
        self.joints.publish(out)
        self.opening.publish(Float64(data=gap))
        if first:
            self.get_logger().info(f'AG95 connected: opening {gap * 1000:.1f} mm')

    def accept(self, goal):
        trajectory = goal.trajectory
        if trajectory.joint_names != [MODEL_JOINT] or not trajectory.points:
            self.get_logger().warning(f'rejected gripper goal for joints {list(trajectory.joint_names)}')
            return GoalResponse.REJECT
        if any(len(p.positions) != 1 or not 0. <= p.positions[0] <= ba_tip.CLOSED_ANGLE
               for p in trajectory.points):
            self.get_logger().warning('rejected opening outside B_A tip joint limits')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def execute(self, handle):
        result = FollowJointTrajectory.Result()
        if self.gap is None:
            handle.abort()
            result.error_code = FollowJointTrajectory.Result.INVALID_JOINTS
            result.error_string = 'no state from the DH driver (/gripper/joint_states)'
            return result
        token = object()
        self.active = token   # a newer goal replaces this one, as a trajectory controller does
        angle = float(handle.request.trajectory.points[-1].positions[0])
        target = gripper.gap_for_angle(angle)
        with self.lock:
            commanded = self.gap
        # Ramp only a closing move. The command never runs ahead of the target.
        ramp = self.close_speed > 0. and target < commanded
        if not ramp:
            commanded = target
        self.command.publish(Float64MultiArray(data=[dh_angle_for_gap(commanded)]))
        start = time.monotonic()
        history = []
        timeout = TIMEOUT
        while rclpy.ok():
            time.sleep(STEP)
            if self.active is not token:
                handle.abort()
                result.error_code = FollowJointTrajectory.Result.INVALID_GOAL
                result.error_string = 'preempted by a newer goal'
                return result
            if handle.is_cancel_requested:
                handle.canceled()
                return result
            if commanded > target:
                commanded = max(target, commanded - self.close_speed*STEP)
                self.command.publish(Float64MultiArray(data=[dh_angle_for_gap(commanded)]))
                # Reached, stillness and the timeout count only from the full close command.
                start, history = time.monotonic(), []
                continue
            with self.lock:
                gap = self.gap
            now = time.monotonic()
            history = [(t, g) for t, g in history if now - t <= STILL_TIME] + [(now, gap)]
            reached = abs(gap - target) <= REACHED
            stopped = now - start > STILL_TIME + 0.2 and history[0][0] <= now - STILL_TIME + 0.06 and \
                max(g for _, g in history) - min(g for _, g in history) < STILL
            if reached or stopped or now - start > timeout:
                if now - start > timeout and not (reached or stopped):
                    self.get_logger().warning(f'gripper still moving after {TIMEOUT:.0f} s '
                                              f'(gap {gap * 1000:.1f} mm, target {target * 1000:.1f} mm)')
                handle.succeed()
                result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
                result.error_string = (f'gap {gap * 1000:.1f} mm (target {target * 1000:.1f} mm, '
                                       f'{"reached" if reached else "stopped"})')
                return result
        handle.abort()
        return result


def main():
    rclpy.init()
    node = Ag95Bridge()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
