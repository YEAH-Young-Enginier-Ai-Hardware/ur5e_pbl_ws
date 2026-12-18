"""Read the visible colour topics independently of the robot connection."""
from collections import deque
from contextlib import ExitStack
from threading import Event, Thread
import time

import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class LiveCamera:
    def __init__(self):
        self._request = {}
        self._stop = Event()
        self.error = ''
        self._thread = Thread(target=self._run, name='panel-camera', daemon=True)
        self._thread.start()

    def select(self, *namespaces):
        # Publish a new mapping atomically. Keep the slot for each continuing
        # camera, but never let a late callback write to a re-opened stream.
        self._request = {ns: self._request.get(ns, deque(maxlen=1)) for ns in namespaces}
        return self._request

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.)

    def _run(self):
        while not self._stop.is_set():
            try:
                self._listen()
            except Exception as exc:
                # Preview failures must not stop the panel or the task executor.
                self.error = str(exc)
            self._stop.wait(2.)

    def _listen(self):
        # The task starts/stops the default ROS context on each robot connection.
        # Never spin its callbacks or initialise its controller clients here.
        with ExitStack() as cleanup:
            context = Context()
            context.init(args=[], initialize_logging=False)
            cleanup.callback(context.try_shutdown)
            node = rclpy.create_node('pbl_panel_camera', context=context, enable_rosout=False,
                                     start_parameter_services=False)
            cleanup.callback(node.destroy_node)
            executor = SingleThreadedExecutor(context=context)
            cleanup.callback(executor.shutdown)
            executor.add_node(node)
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            current, subscriptions = {}, {}
            while not self._stop.is_set() and context.ok():
                request = self._request
                if request is not current:
                    for namespace, frames in current.items():
                        if request.get(namespace) is not frames:
                            node.destroy_subscription(subscriptions.pop(namespace))
                    for namespace, frames in request.items():
                        if namespace not in subscriptions:
                            subscriptions[namespace] = node.create_subscription(
                                Image, namespace + '/color/image_raw',
                                lambda msg, slot=frames: slot.append((time.monotonic(), msg)), qos)
                    current = request
                    self.error = ''
                executor.spin_once(timeout_sec=.05)
