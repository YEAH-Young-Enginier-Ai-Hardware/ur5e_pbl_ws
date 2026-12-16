"""Replay depth snapshots offline without creating ROS publishers or service clients."""
import argparse
from pathlib import Path

import numpy as np

from .cad import View, close_summary, detect_cad, summary
from .geometry import Params, fuse
from .segmentation import Workspace


def replay(path, table_z=None, workspace=None, *, close=None):
    with np.load(path, allow_pickle=False) as s:
        def view(prefix):
            d = s[prefix+'depth']
            return View(fuse(d[-5:]) if d.ndim == 3 else d, s[prefix+'intrinsics'],
                        s[prefix+'rotation'], s[prefix+'translation'])
        if workspace is None:
            workspace = Workspace(*s.get('workspace', (.46, .85, -.27, .27)))
        if table_z is None:
            table_z = float(s.get('table_z', -.015))
        if str(s.get('stage', '')) == 'finish':
            if close:
                raise ValueError('multi-view snapshots cannot be replayed as close-ups')
            from .multiview import replay_views
            return replay_views(s, Params(table_z=table_z, min_top_area=.0011), workspace, {})
        wrist = view('')
        front = view('front_') if 'front_depth' in s else None
        if close is None:
            close = bool(s.get('close', False))
    return detect_cad(wrist, Params(table_z=table_z, min_top_area=.0011), workspace, front, close=close)


def main():
    from .multiview import RegistrationError
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path, nargs='+')
    parser.add_argument('--table-z', type=float)
    parser.add_argument('--workspace', type=float, nargs=4)
    parser.add_argument('--close', action=argparse.BooleanOptionalAction, default=None,
                        help='replay a wrist close-up with the local floor check, or --no-close for raw')
    args = parser.parse_args()
    for path in args.snapshot:
        print(path.name)
        try:
            estimates = replay(path, args.table_z, Workspace(*args.workspace) if args.workspace else None,
                               close=args.close)
        except RegistrationError as exc:
            print(f'  정합 보류 · {exc} · cad_viewer --snapshot 으로 원본 점군 확인 가능')
            continue
        for e in estimates:
            if hasattr(e, 'close'):
                print('  ', close_summary(e))
            print('  ', 'MATCH' if e.ok else 'REJECT', e.center.round(4), summary(e), e.reason)
        print(f'{sum(e.ok for e in estimates)}/{len(estimates)} 3D matches, no grasp planning')
