#!/usr/bin/env python3
"""Fixed collision boxes of the real cell for MoveIt (the simulator's sim_bridge does this in sim).

Reads config/real/scene.yaml and applies the boxes once move_group is up. Every
few seconds it checks that they are still there (move_group restarted) and
re-applies only then: re-sending the scene while the arm moves makes MoveIt
re-validate the running trajectory.

Also publishes the AG95 drive joint as open (0 rad) on /joint_states when
--gripper-placeholder is given, so the robot state is complete while no
gripper driver runs.
"""
import argparse
from pathlib import Path

import rclpy
import yaml
from pbl_cell.cell_layouts import LAYOUTS, VERTICAL_POSES
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene, PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from rclpy.node import Node
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

GRIPPER_JOINT = 'ag95_left_outer_knuckle_joint'


def cell_boxes(scene_file, layout, table_z):
    boxes = yaml.safe_load(Path(scene_file).read_text())['boxes']
    if layout == 'current':
        return boxes
    cell = LAYOUTS[layout]
    regions = {'staging': cell['staging'], 'pallet_deck': cell['pallet'],
               'buffer_n': cell['buffers']['N'], 'buffer_f': cell['buffers']['F']}
    for box in boxes:
        if box['name'] not in regions:
            continue
        x0, x1, y0, y1 = regions[box['name']]
        box['size'][:2] = [x1-x0, y1-y0]
        box['position'][:2] = [(x0+x1)/2, (y0+y1)/2]
        if box['name'] != 'pallet_deck':
            box['position'][2] = table_z - box['size'][2]/2
    return boxes


class RealScene(Node):
    def __init__(self, scene_file, placeholder, layout, table_z):
        super().__init__('pbl_real_scene')
        self.boxes = cell_boxes(scene_file, layout, table_z)
        self.first_update = True
        self.apply = self.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.get = self.create_client(GetPlanningScene, '/get_planning_scene')
        self.pending = None
        self.create_timer(3.0, self.check)
        if placeholder:
            self.joints = self.create_publisher(JointState, '/joint_states', 10)
            self.create_timer(0.05, self.publish_gripper)
            self.get_logger().info(f'No gripper driver: publishing {GRIPPER_JOINT} = 0 (open)')

    def publish_gripper(self):
        msg = JointState(name=[GRIPPER_JOINT], position=[0.0])
        msg.header.stamp = self.get_clock().now().to_msg()
        self.joints.publish(msg)

    def check(self):
        if self.pending is not None or not self.get.service_is_ready():
            return
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        self.pending = self.get.call_async(request)
        self.pending.add_done_callback(self.on_scene)

    def on_scene(self, future):
        self.pending = None
        try:
            present = {o.id for o in future.result().scene.world.collision_objects}
        except Exception as error:  # move_group went away mid-call
            self.get_logger().warning(f'get_planning_scene failed: {error}')
            return
        missing = [b for b in self.boxes if b['name'] not in present]
        if self.apply.service_is_ready() and (self.first_update or missing):
            # A running MoveIt may still have boxes with the same names from another layout.
            self.send(self.boxes if self.first_update else missing)
            self.first_update = False

    def send(self, boxes):
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        for box in boxes:
            obj = CollisionObject(id=box['name'], operation=CollisionObject.ADD)
            obj.header.frame_id = 'world'
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = map(float, box['position'])
            pose.orientation.w = 1.0
            obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in box['size']])]
            obj.primitive_poses = [pose]
            scene.world.collision_objects.append(obj)
        self.apply.call_async(ApplyPlanningScene.Request(scene=scene))
        self.get_logger().info(f'Applied {len(boxes)} cell collision boxes: ' + ', '.join(b['name'] for b in boxes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', required=True)
    parser.add_argument('--cell-layout', choices=('current', *VERTICAL_POSES), default='current')
    parser.add_argument('--table-z', type=float, default=-.015)
    parser.add_argument('--gripper-placeholder', action='store_true')
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = RealScene(args.scene, args.gripper_placeholder, args.cell_layout, args.table_z)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
