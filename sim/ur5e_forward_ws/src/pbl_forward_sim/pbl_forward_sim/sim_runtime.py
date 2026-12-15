"""Keep shutdown signals from interrupting a physics step or a camera callback."""
import signal

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions

from .capacity_layout import check_session


class LocalSession:
    """Process-local, single-threaded ROS executor for the simulation helpers."""

    def __init__(self, args=None):
        check_session()
        self.stopping = False
        signal.signal(signal.SIGINT, self.request_stop)
        signal.signal(signal.SIGTERM, self.request_stop)
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)

    def request_stop(self, *_):
        self.stopping = True

    def spin(self, node):
        try:
            while not self.stopping and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=.1)
        except ExternalShutdownException:
            pass


def estimate():
    from pbl_perception.object_node import ObjectEstimator
    session = LocalSession()
    node = ObjectEstimator()
    try:
        session.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
