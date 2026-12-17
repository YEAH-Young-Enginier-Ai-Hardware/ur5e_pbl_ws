"""Take a non-contact wrist survey from above the empty vertical_x340 pallet."""
import math
from pathlib import Path
import time

import message_filters
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image

from pbl_perception.object_node import colour_bgr, depth_metres, rotation_matrix
from . import pick_demo as pd
from .real_pick import WRIST_CAMERA
from .vertical_preview import tcp_pose


def record_deck(node):
    """Store a stationary RGB-D burst with exposure-time poses, without changing the scene."""
    samples = []
    start = node.get_clock().now()

    def record(depth, colour, info):
        stamp = Time.from_msg(depth.header.stamp)
        if (stamp > start and depth.header.frame_id == colour.header.frame_id == WRIST_CAMERA
                and (depth.height, depth.width) == (colour.height, colour.width)):
            samples.append((stamp, depth, colour, info))

    inputs = [message_filters.Subscriber(node, kind, '/camera/camera/' + suffix,
                                         qos_profile=qos_profile_sensor_data)
              for kind, suffix in [(Image, 'aligned_depth_to_color/image_raw'),
                                   (Image, 'color/image_raw'), (CameraInfo, 'color/camera_info')]]
    sync = message_filters.ApproximateTimeSynchronizer(inputs, 10, .034)
    sync.registerCallback(record)
    end = time.monotonic() + 4.
    while len(samples) < 12 and time.monotonic() < end:
        node.pause(.1)
    if len(samples) < 12:
        raise pd.Failure('no complete aligned wrist burst')
    positions, rotations = [], []
    for stamp, _, _, _ in samples[:9]:
        if not node.tf.can_transform(pd.WORLD, WRIST_CAMERA, stamp):
            raise pd.Failure('no camera transform during survey')
        t = node.tf.lookup_transform(pd.WORLD, WRIST_CAMERA, stamp).transform
        positions.append([t.translation.x, t.translation.y, t.translation.z])
        rotations.append(rotation_matrix(t.rotation))
    if np.max(np.ptp(positions, axis=0)) > .001 or np.max(np.ptp(rotations, axis=0)) > .002:
        raise pd.Failure('camera moved during survey')
    path = Path(node.state_path).parent / f'deck_{samples[4][0].nanoseconds}.npz'
    np.savez_compressed(path, R=rotations[4], T=positions[4],
                        K=np.array(samples[4][3].k)[[0, 4, 2, 5]], colour=colour_bgr(samples[4][2]),
                        depth=np.stack([depth_metres(s[1]) for s in samples[:9]]))
    node.get_logger().info(f'Empty deck survey saved to {path}')


def view_empty_deck(node):
    """Plan all legs without execution first. Move with the usual feedback and cable checks."""
    if node.cell_layout != 'vertical_x340' or node.saved or node.opening < .090 or node.attached():
        raise pd.Failure('survey needs vertical_x340, empty pallet and empty open gripper')
    initial = np.array(node.arm())
    current = tcp_pose(node, initial)
    p = current.position
    route = []
    if np.linalg.norm([p.x-.480, p.y-.490, p.z-.1857]) < .005:
        current.position.z = .405
        route.append((current, 'lift clear of pallet'))
    elif not np.allclose(initial, node.scan_joints, atol=.003, rtol=0):
        raise pd.Failure('survey starts at scan or above the X-max Y-max check point')
    route += [(pd.tool_pose(.275, .365, .405, math.pi/2), 'view deck'),
              (tcp_pose(node, np.array(node.scan_joints)), 'return to scan')]
    joints = initial.tolist()
    planned = []
    for pose, name in route:
        trajectory = node.plan_straight(pose, True, name, start=joints)
        arm = trajectory.joint_trajectory
        node.check_arm_path(arm, name, joints)
        planned.append((name, joints, trajectory))
        joints = [arm.points[-1].positions[arm.joint_names.index(j)] for j in pd.ARM_JOINTS]
    if not np.allclose(joints, node.scan_joints, atol=.003, rtol=0):
        raise pd.Failure('survey would end off the scan pose')
    for name, start, trajectory in planned:
        node.pause(.3)
        node.check_feedback()
        if node.opening < .090 or not np.allclose(node.arm(), start, atol=.005, rtol=0):
            raise pd.Failure('arm or gripper not at planned survey start')
        node.execute_straight(trajectory, name)
        if name == 'view deck':
            node.pause(.6)
            record_deck(node)
    node.pause(.4)
    node.check_feedback()
    if not np.allclose(node.arm(), node.scan_joints, atol=.005, rtol=0):
        raise pd.Failure('scan pose not confirmed')
    return True
