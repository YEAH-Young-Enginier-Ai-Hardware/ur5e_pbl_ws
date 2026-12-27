#!/usr/bin/env python3
"""pbl_perception's object_estimator for hardware:=virtual. Same node, same recognition code.

One computer draws both cameras, simulates and recognises here, often next to other jobs. The
node's single thread then falls behind: it reads one TF message per round of images, so a still
frame has no camera TF yet. Only the plumbing differs from the real cell:

  * TF arrives on its own thread
  * RGB to BGR through OpenCV (identical bytes, several times faster than a reversed copy)
  * a still burst may take BURST_PERIOD per frame. A laptop that lowers its clock draws two or
    three frames a second for a minute. The capture cutoff and the motion check still apply.
"""
import cv2
import numpy as np
import rclpy
from pbl_perception import object_node
from tf2_ros import TransformListener


def colour_bgr(image):
    if image.encoding != 'rgb8':
        return REAL_COLOUR(image)
    rows = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.step)
    return cv2.cvtColor(rows[:, :image.width*3].reshape(image.height, image.width, 3), cv2.COLOR_RGB2BGR)


def listener(buffer, node):
    return TransformListener(buffer, rclpy.create_node(node.get_name()+'_tf', use_global_arguments=False),
                             spin_thread=True)


REAL_COLOUR = object_node.colour_bgr
BURST_PERIOD = 1.       # s
if __name__ == '__main__':
    object_node.colour_bgr = colour_bgr
    object_node.TransformListener = listener
    object_node.BURST_PERIOD = BURST_PERIOD
    object_node.main()
