"""Record published observations and poses without sending control commands."""
import json
from pathlib import Path
import re
import sys
import time

import cv2
from moveit_msgs.msg import PlanningScene
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String

from pbl_forward_sim.sim_runtime import LocalSession


class Recorder:
    def __init__(self, node, directory):
        self.path = directory
        self.stream = (directory/'log.jsonl').open('x', buffering=1)
        self.joints, self.poses, self.held = {}, {}, set()
        self.last, self.image, self.tick = '', None, 0.
        node.create_subscription(PlanningScene, '/planning_scene', self.world, 10)
        node.create_subscription(JointState, '/joint_states',
                                 lambda j: self.joints.update(zip(j.name, j.position)), 20)
        node.create_subscription(String, '/pbl/labels/status', self.label, 10)
        node.create_subscription(Image, '/front_camera/camera/color/image_raw',
                                 self.camera, qos_profile_sensor_data)

    def log(self, event):
        now = time.time()
        line = json.dumps([now, event, self.last, sorted(self.held), self.joints, self.poses])
        print(line, file=self.stream)
        temp = self.path/'snapshot.tmp'
        temp.write_text(line)
        temp.replace(self.path/'latest.json')
        if event != 'state':
            print(len(self.poses), event, flush=True)
        return now

    def world(self, scene):
        events = []
        for obj in scene.world.collision_objects:
            if (re.fullmatch(r'[BCH]\d+(?:_\d+)?', obj.id) and obj.primitive_poses
                    and obj.operation == obj.ADD):
                p = obj.primitive_poses[0]
                v, q = p.position, p.orientation
                self.poses[obj.id] = [v.x, v.y, v.z, q.w, q.x, q.y, q.z]
        for attachment in scene.robot_state.attached_collision_objects:
            obj = attachment.object
            if obj.operation == obj.ADD:
                self.held.add(obj.id)
                self.last = obj.id
                events.append('attached '+obj.id)
            elif obj.operation == obj.REMOVE:
                self.held.discard(obj.id)
                events.append('released '+obj.id)
        if events:
            self.log(', '.join(events))
        elif time.monotonic()-self.tick > 4.:
            self.log('state')
            self.tick = time.monotonic()

    def camera(self, image):
        self.image = image

    def label(self, status):
        stamp = self.log(status.data)
        view = re.search(r'view (\d+)/', status.data)
        image = self.image
        if image is not None and view:
            pixels = np.frombuffer(image.data, dtype='uint8').reshape(image.height, image.step)
            frame = pixels[:, :3*image.width].reshape(image.height, image.width, 3)
            if image.encoding == 'rgb8':
                frame = frame[:, :, ::-1]
            name = f'{self.last}-view-{view[1]}-{stamp:.3f}.png'
            if not cv2.imwrite(str(self.path/name), frame):
                raise OSError(f'could not save {name}')


def main():
    session = LocalSession()
    node = rclpy.create_node('capacity_audit')
    recorder = Recorder(node, Path(sys.argv[1]))
    try:
        session.spin(node)
    finally:
        recorder.log('end')
        recorder.stream.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
