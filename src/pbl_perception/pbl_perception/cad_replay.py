"""Replay depth snapshots offline without creating ROS publishers or service clients."""
import argparse
import json
from collections import ChainMap
from pathlib import Path

import numpy as np

from .cad import View, close_summary, detect_cad, summary
from .geometry import Params
from .segmentation import Workspace
from .wrist_views import EXTRA


def replay(path, table_z=None, workspace=None, *, close=None, scan_floor=None, debug=None):
    with np.load(path, allow_pickle=False) as data:
        # Override just the scan option for A/B tests, keeping the stored inputs intact.
        s = data
        if scan_floor is not None:
            prefixes = ('', 'start_', 'left_', 'right_', *(name+'_' for name in EXTRA))
            s = ChainMap({p+'scan_floor': scan_floor for p in prefixes}, data)
        if workspace is None:
            workspace = Workspace(*s.get('workspace', (.46, .85, -.27, .27)))
        if table_z is None:
            table_z = float(s.get('table_z', -.015))
        scan = json.loads(str(s['scan_result'])) if 'scan_result' in s else None
        params = Params(**scan['params']) if scan else Params(min_top_area=.0011)
        params.table_z = table_z
        if str(s.get('stage', '')) == 'finish':
            if close:
                raise ValueError('multi-view snapshots cannot be replayed as close-ups')
            from .multiview import replay_views
            return replay_views(s, params, workspace, {} if debug is None else debug)
        if scan and 'stage' in s:
            # A failed intermediate burst is not an independent single scan.
            from .multiview import Sequence
            sequence = Sequence()
            route = s['stages']
            for index, (stage, stamp) in enumerate(zip(route, s['history_ns'], strict=True)):
                prefix = '' if index == len(route)-1 else stage+'_'
                sequence.capture(stage, View.from_snapshot(s, prefix), s[prefix+'stamps'], int(stamp),
                                 params, workspace, {}, diagnostic=True)
            raise ValueError('다각도 중간 촬영까지만 저장됨 · 최종 정합 없음')
        wrist = View.from_snapshot(s)
        front = View.from_snapshot(s, 'front_') if 'front_depth' in s else None
        if scan and scan['detector'] == 'cad_dual' and front is None:
            raise ValueError('고정 카메라 입력 누락 · 두 카메라 재생 불가')
        if close is None:
            close = bool(s.get('close', False))
        top_only = close and bool(s.get('top_only', False))
        reference = json.loads(str(s['top_reference'])) if top_only and 'top_reference' in s else None
    # Same height cutoff as the live single scan (cad_runtime).
    from .multiview import VERTICAL_VIEW_MIN_Z
    vertical = not close and -wrist.rotation[2, 2] >= 0.996194698
    return detect_cad(wrist, params, workspace, front, debug,
                      close=close, top_only=top_only, reference=reference,
                      merge_near_surface_for_replay=bool(scan and vertical and front is None),
                      **({'min_z': VERTICAL_VIEW_MIN_Z} if vertical else {}))


def main():
    from .multiview import RegistrationError
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path, nargs='+')
    parser.add_argument('--table-z', type=float)
    parser.add_argument('--workspace', type=float, nargs=4)
    parser.add_argument('--scan-floor', action=argparse.BooleanOptionalAction, default=None,
                        help='override per-object scan height correction, including on older depth snapshots')
    parser.add_argument('--close', action=argparse.BooleanOptionalAction, default=None,
                        help='use stored close-up settings, or --no-close for scan mode')
    args = parser.parse_args()
    for path in args.snapshot:
        print(path.name)
        with np.load(path, allow_pickle=False) as data:
            if 'scan_result' in data:
                print('  [촬영 당시 3D 검사]')
                print(json.loads(str(data['scan_result']))['report'])
                print('  [현재 코드로 재검사]')
            if 'close_result' in data:
                then = json.loads(str(data['close_result']))
                print('   촬영 당시', 'MATCH' if then['ok'] else 'REJECT', then['summary'], then['reason'])
        debug = {}
        try:
            estimates = replay(path, args.table_z, Workspace(*args.workspace) if args.workspace else None,
                               close=args.close, scan_floor=args.scan_floor, debug=debug)
        except RegistrationError as exc:
            print(f'  정합 보류 · {exc} · cad_viewer --snapshot 으로 원본 점군 확인 가능')
            continue
        except ValueError as exc:
            print(f'   REJECT {exc}')
            continue
        if 'noise_report' in debug:
            print('  ', debug['noise_report'])
        for e in estimates:
            if hasattr(e, 'close'):
                print('  ', close_summary(e))
            print('  ', 'MATCH' if e.ok else 'REJECT', e.center.round(4), summary(e), e.reason)
        print(f'{sum(e.ok for e in estimates)}/{len(estimates)} 3D matches, no grasp planning')
