"""Isolated finite stream and contact monitoring for the installed MuJoCo bridge."""
import argparse
import json
import os
from pathlib import Path
import sys

from ament_index_python.packages import get_package_share_directory
import numpy as np
import rclpy

from .sim_runtime import LocalSession

from .capacity_layout import CELL, check_session, choose_layout, check_limit
from .supply import configure


class Contacts:
    """Observe rigid tool/arm contact with parts at 100 Hz, excluding gripping fingers."""

    LINKS = {'d435_mount', 'ag95_ag95_base_link', 'ag95_ag95_body',
             'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link'}

    def __init__(self, model, objects):
        self.names = [model.body(model.geom_bodyid[i]).name for i in range(model.ngeom)]
        self.tool = np.array([name in self.LINKS for name in self.names])
        self.objects = np.array([name in objects for name in self.names])
        self.summaries = {}
        self.samples = 0

    def sample(self, data):
        self.samples += 1
        if not data.ncon:
            return
        both = data.contact.geom
        mask = self.tool[both] & self.objects[both[:, ::-1]]
        for i, j in zip(*np.nonzero(mask)):
            a, b = both[i, j], both[i, 1-j]
            key = f'{self.names[a]}/{self.names[b]}'
            row = self.summaries.setdefault(key, dict(t=round(data.time, 3), peak_mm=0., points=0))
            row['peak_mm'] = max(row['peak_mm'], round(float(-1000*data.contact.dist[i]), 3))
            row['points'] += 1

    def report(self):
        return dict(samples=self.samples, contacts=self.summaries)


class CapturedSteps(list):
    """Bridge.step appends here once immediately after each MuJoCo tick."""

    def __init__(self, monitor, data):
        super().__init__()
        self.monitor = monitor
        self.data = data

    def append(self, entry):
        self.monitor.sample(self.data)
        super().append(entry)


def main():
    check_session()
    options = argparse.ArgumentParser()
    options.add_argument('--limit', required=True, type=check_limit)
    options.add_argument('--pallet', required=True, choices=('auto', 'original'))
    options.add_argument('--seed', required=True, type=int)
    options.add_argument('--trace', type=argparse.FileType('xb'))
    options.add_argument('--viewer', action='store_true')
    args = options.parse_args()
    os.environ['PBL_CELL_LAYOUT'] = CELL
    scripts = Path(get_package_share_directory('ur5e_ag95_moveit_config'))/'scripts'
    sys.path[:0] = [get_package_share_directory('pbl_cell'), str(scripts)]
    import scene
    layout = choose_layout(args.pallet)
    configure(scene, args.seed, args.limit, layout.rect)
    print(f'MuJoCo supply limit {args.limit}, pallet {layout.rect}', flush=True)
    from pbl_cell.cell_layouts import VERTICAL_POSES
    from sim_bridge import Bridge

    class AuditedBridge(Bridge):
        def control(self):
            if self.arm_trace is None:
                self.monitor.sample(self.data)
            super().control()

    session = LocalSession(args=[])
    node = AuditedBridge(args.viewer, 'feed', args.seed, True, 'all', list(VERTICAL_POSES[CELL]),
                         record_arm=args.trace is not None)
    node.monitor = Contacts(node.model, set(node.objects))
    if node.arm_trace is not None:
        node.arm_trace = CapturedSteps(node.monitor, node.data)
    try:
        session.spin(node)
    finally:
        print('TOOL_CHECK '+json.dumps(node.monitor.report(), separators=(',', ':')), flush=True)
        for device in (node.rgbd, node.front, node.viewer):
            if device:
                device.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if args.trace is not None:
            with args.trace as output:
                np.save(output, np.asarray(node.arm_trace, dtype=float).reshape(-1, 7))


if __name__ == '__main__':
    main()
