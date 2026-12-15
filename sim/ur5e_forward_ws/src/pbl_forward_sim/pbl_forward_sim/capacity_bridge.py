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

from .capacity_layout import CELL, PALLET_MODES, check_session, choose_layout, check_limit
from .supply import configure


class Contacts:
    """Observe rigid tool/arm contact with parts at 100 Hz, excluding gripping fingers."""

    LINKS = {'d435_mount', 'ag95_ag95_base_link', 'ag95_ag95_body',
             'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link'}

    def __init__(self, model, objects, *, record_pairs=False, drive=None):
        self.names = [model.body(model.geom_bodyid[i]).name for i in range(model.ngeom)]
        self.tool = np.array([name in self.LINKS for name in self.names])
        self.objects = np.array([name in objects for name in self.names])
        self.summaries = {}
        self.samples = 0
        self.pairs = {} if record_pairs else None
        self.drive = drive
        self.last_angle = None
        self.jaw_moves = []
        if record_pairs:
            self.robot = np.array([name != 'world' and name not in objects for name in self.names])
            self.labels = [model.geom(i).name if name == 'world' else name
                           for i, name in enumerate(self.names)]

    def record_pairs(self, both, distances):
        """Keep robot contacts and part-to-part contacts, including finger pads.

        Store intervals with one-based tick indices to align them with arm.npy.
        Normal contact between each part and the work surface is excluded.
        """
        keep = self.robot[both].any(axis=1) | self.objects[both].all(axis=1)
        for i in np.flatnonzero(keep):
            a, b = sorted(both[i])
            spans = self.pairs.setdefault((self.labels[a], self.labels[b]), [])
            if not spans or self.samples > spans[-1][1]+1:
                spans.append([self.samples, self.samples, 0., 0])
            span = spans[-1]
            span[1] = self.samples
            span[2] = max(span[2], round(float(-1000*distances[i]), 4))
            span[3] += 1

    def save_pairs(self, trace):
        if self.pairs is not None:
            records = [(a, b, *span) for (a, b), spans in self.pairs.items() for span in spans]
            with Path(trace).with_suffix('.contacts.json').open('x') as output:
                json.dump(dict(samples=self.samples, contacts=records, jaw_moves=self.jaw_moves),
                          output, separators=(',', ':'))

    def record_jaw(self, angle):
        """Track actual close/open command intervals without using camera timestamps."""
        old, self.last_angle = self.last_angle, float(angle)
        if old is None or abs(angle-old) < 1.e-8:
            return
        last = self.jaw_moves[-1] if self.jaw_moves else None
        if last and last[1] == self.samples-1 and (last[3]-last[2])*(angle-old) > 0.:
            last[1], last[3] = self.samples, self.last_angle
        else:
            self.jaw_moves.append([self.samples, self.samples, old, self.last_angle])

    def sample(self, data):
        self.samples += 1
        if self.pairs is not None and self.drive is not None:
            self.record_jaw(data.ctrl[self.drive])
        if not data.ncon:
            return
        both = data.contact.geom
        if self.pairs is not None:
            self.record_pairs(both, data.contact.dist)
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
    """Bridge.step appends here once after each 10 ms control interval."""

    def __init__(self, monitor, data, *, record_scene=False):
        super().__init__()
        self.monitor = monitor
        self.data = data
        self.scene = bytearray() if record_scene else None

    def append(self, entry):
        self.monitor.sample(self.data)
        if self.scene is not None:
            self.scene.extend(np.asarray(self.data.qpos, dtype='<f4').tobytes())
        super().append(entry)

    def save_scene(self, trace):
        if self.scene is not None:
            poses = np.frombuffer(self.scene, dtype='<f4').reshape(len(self), self.data.qpos.size)
            with Path(trace).with_suffix('.scene.npy').open('xb') as output:
                np.save(output, poses, allow_pickle=False)


def main():
    check_session()
    options = argparse.ArgumentParser()
    options.add_argument('--limit', required=True, type=check_limit)
    options.add_argument('--pallet', required=True, choices=PALLET_MODES)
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
    from sim_bridge import Bridge, GRIPPER

    class AuditedBridge(Bridge):
        def control(self):
            if self.arm_trace is None:
                self.monitor.sample(self.data)
            super().control()

    session = LocalSession(args=[])
    node = AuditedBridge(args.viewer, 'feed', args.seed, True, 'all', list(VERTICAL_POSES[CELL]),
                         record_arm=args.trace is not None)
    detail = args.trace is not None and os.environ.get('PBL_CAPACITY_TRACE_SCENE') == '1'
    node.monitor = Contacts(node.model, set(node.objects), drive=GRIPPER[0],
                            record_pairs=args.trace is not None and (detail or args.pallet == 'x290'))
    if node.arm_trace is not None:
        node.arm_trace = CapturedSteps(node.monitor, node.data, record_scene=detail)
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
            node.monitor.save_pairs(args.trace.name)
            node.arm_trace.save_scene(args.trace.name)


if __name__ == '__main__':
    main()
