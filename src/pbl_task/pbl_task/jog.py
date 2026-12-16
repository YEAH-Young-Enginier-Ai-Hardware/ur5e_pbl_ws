"""Move the gripper TCP (ag95_grasp_link) a few millimetres in a straight line.

    ros2 run pbl_task jog --z 10            # 10 mm up (world Z)
    ros2 run pbl_task jog --z -10           # 10 mm down
    ros2 run pbl_task jog --x 5 --y -3      # world X / Y, mm
    ros2 run pbl_task jog --x 10 --frame tool   # along the TCP axes: tool X points out of the
                                                # fingertips (10 mm further in), Y the closing axis
    ros2 run pbl_task jog --z 10 -y         # no confirmation prompt

The orientation stays as it is. Needs move_group (real.launch.py or sim.launch.py).
MoveIt plans the straight line with collision checking and executes it slowly
(--speed, default 0.05 of the joint limits). Moves longer than --max (default 50 mm)
are refused.
"""
import argparse
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.srv import GetCartesianPath
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

GROUP, TCP, WORLD = 'ur_manipulator', 'ag95_grasp_link', 'world'
SUCCESS = 1


def rotation_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Jog(Node):
    def __init__(self):
        super().__init__('pbl_jog')
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.cartesian = self.create_client(GetCartesianPath, '/compute_cartesian_path')
        self.execute = ActionClient(self, ExecuteTrajectory, '/execute_trajectory')

    def wait(self, future, timeout, what):
        end = time.monotonic() + timeout
        while not future.done():
            if time.monotonic() > end:
                raise RuntimeError(f'{what}: no answer within {timeout:.0f} s')
            rclpy.spin_once(self, timeout_sec=.05)
        return future.result()

    def tcp(self, timeout=5.):
        end = time.monotonic() + timeout
        while not self.tf.can_transform(WORLD, TCP, Time()):
            if time.monotonic() > end:
                raise RuntimeError(f'no TF {WORLD} -> {TCP} (is the robot driver running?)')
            rclpy.spin_once(self, timeout_sec=.05)
        return self.tf.lookup_transform(WORLD, TCP, Time()).transform

    def ready(self, timeout=10.):
        end = time.monotonic() + timeout
        while not (self.cartesian.service_is_ready() and self.execute.server_is_ready()):
            if time.monotonic() > end:
                raise RuntimeError('move_group not available (/compute_cartesian_path, /execute_trajectory)')
            rclpy.spin_once(self, timeout_sec=.1)

    def plan(self, target, speed):
        request = GetCartesianPath.Request()
        request.header.frame_id = WORLD
        request.start_state.is_diff = True
        request.group_name, request.link_name = GROUP, TCP
        request.waypoints = [target]
        request.max_step = .001
        request.revolute_jump_threshold = .5
        request.avoid_collisions = True
        request.max_velocity_scaling_factor = request.max_acceleration_scaling_factor = speed
        response = self.wait(self.cartesian.call_async(request), 10., 'plan')
        points = response.solution.joint_trajectory.points
        if response.fraction < .999 or not points:
            raise RuntimeError(f'straight path only {100 * response.fraction:.0f}% feasible '
                               f'(collision, joint limit or wrist flip on the way)')
        return response.solution

    def run(self, solution):
        handle = self.wait(self.execute.send_goal_async(ExecuteTrajectory.Goal(trajectory=solution)), 10., 'execute')
        if not handle.accepted:
            raise RuntimeError('execution rejected')
        result = self.wait(handle.get_result_async(), 60., 'execute').result
        if result.error_code.val != SUCCESS:
            raise RuntimeError(f'execution error {result.error_code.val}')


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument('--x', type=float, default=0., help='mm')
    args.add_argument('--y', type=float, default=0., help='mm')
    args.add_argument('--z', type=float, default=0., help='mm')
    args.add_argument('--frame', choices=('world', 'tool'), default='world',
                      help='world: base/table axes, Z up (default); tool: the TCP axes, X out of the fingertips')
    args.add_argument('--speed', type=float, default=.05, help='velocity and acceleration scaling (0-1]')
    args.add_argument('--max', type=float, default=50., help='refuse longer moves (mm)')
    args.add_argument('-y', '--yes', action='store_true', help='do not ask before moving')
    opts = args.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    delta = np.array([opts.x, opts.y, opts.z]) / 1000.
    length = float(np.linalg.norm(delta)) * 1000.
    if length == 0.:
        args.error('give --x, --y and/or --z in mm')
    if length > opts.max:
        args.error(f'{length:.1f} mm is more than --max {opts.max:.0f} mm')
    if not 0. < opts.speed <= 1.:
        args.error('--speed must be in (0, 1]')

    rclpy.init()
    node = Jog()
    try:
        node.ready()
        now = node.tcp()
        start = np.array([now.translation.x, now.translation.y, now.translation.z])
        step = rotation_matrix(now.rotation) @ delta if opts.frame == 'tool' else delta
        end = start + step
        target = Pose()
        target.position.x, target.position.y, target.position.z = map(float, end)
        target.orientation = now.rotation
        solution = node.plan(target, opts.speed)
        last = solution.joint_trajectory.points[-1].time_from_start
        print(f'TCP  now    {np.round(start * 1000, 1).tolist()} mm (world)\n'
              f'     target {np.round(end * 1000, 1).tolist()} mm, moving {np.round(step * 1000, 1).tolist()} mm '
              f'in {last.sec + last.nanosec * 1e-9:.1f} s')
        if not opts.yes and input('move? [y/N] ').strip().lower() not in ('y', 'yes'):
            print('not moved')
            return
        node.run(solution)
        settle = time.monotonic() + .5   # let TF catch up with the final joint state
        while time.monotonic() < settle:
            rclpy.spin_once(node, timeout_sec=.05)
        after = node.tcp()
        got = np.array([after.translation.x, after.translation.y, after.translation.z])
        print(f'done: TCP {np.round(got * 1000, 1).tolist()} mm, moved {np.round((got - start) * 1000, 1).tolist()} mm')
    except RuntimeError as error:
        print(f'jog: {error}', file=sys.stderr)
        sys.exit(1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
