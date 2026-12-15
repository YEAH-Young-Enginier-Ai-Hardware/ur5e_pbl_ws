"""Headless one-shot run with an independent ROS observer and offline review."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from pbl_forward_sim.capacity_layout import PALLET_MODES, check_limit, check_session, choose_layout


ROOT = Path(__file__).resolve().parents[1]


def run(args):
    check_session()
    dest = (args.output or ROOT/'runs/maximize'/datetime.now().strftime('%Y%m%d-%H%M%S')).resolve()
    dest.mkdir(parents=True)
    (dest/'ros').mkdir()
    os.environ['ROS_LOG_DIR'] = str(dest/'ros')
    # Keep machine-readable ROUTE and summary lines free of terminal escapes.
    os.environ['RCUTILS_COLORIZED_OUTPUT'] = '0'
    rect = choose_layout(args.pallet).rect
    metadata = dict(seed=args.seed, limit=args.limit, pallet=rect, pallet_mode=args.pallet, check_tool=True)
    if args.pallet == 'x290':
        metadata['lift_profile'] = 'x290'
    os.environ['PBL_CAPACITY_TRACE_SCENE'] = '1' if args.scene_trace else '0'
    if args.scene_trace:
        metadata['scene_trace'] = True
    (dest/'metadata.json').write_text(json.dumps(metadata)+'\n')
    print('실행 기록', dest, flush=True)
    command = ['ros2', 'launch', 'pbl_forward_sim', 'maximize.launch.py', 'viewer:=false',
               'camera_view:=false', 'shutdown_when_done:=true', 'arm_trace:='+str(dest/'arm.npy'),
               f'limit:={args.limit}', f'seed:={args.seed}', 'pallet:='+args.pallet]
    finished = False
    with (dest/'camera.log').open('x') as images, (dest/'run.log').open('x') as log:
        recorder = subprocess.Popen([sys.executable, '-u', ROOT/'tools/capture.py', dest],
                                    stdout=images, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors='replace') as sim:
                for line in sim.stdout:
                    log.write(line)
                    if 'CAPACITY_FINISHED' in line:
                        finished = True
                    if ('pbl_capacity_sim]' in line or 'feed:' in line or 'TOOL_CHECK' in line
                            or 'pallet check:' in line or 'ERROR]' in line):
                        log.flush()
                        print(line, end='', flush=True)
                code = sim.wait()
        finally:
            if recorder.poll() is None:
                recorder.send_signal(signal.SIGINT)
            recorder.wait(timeout=15.)
    if code or recorder.returncode or not finished or not (dest/'arm.npy').exists():
        raise SystemExit(f'실행이 완료되지 않았습니다. {dest}/run.log 및 camera.log를 확인하세요.')
    return dest


def review(run):
    out = run/'review'
    python = os.environ['MUJOCO_PYTHON']
    check = subprocess.run([python, ROOT/'tools/capacity_report.py', run, '--output', out,
                            '--render', '--check'])
    if (out/'settle.csv').exists() and (out/'approaches.csv').exists():
        subprocess.run([python, ROOT/'tools/capacity_gallery.py', run, out], check=True)
        for name in ('index.html', 'gallery.js'):
            shutil.copyfile(ROOT/'docs/maximize'/name, out/name)
        print('적재 결과', out/'index.html', flush=True)
    if check.returncode:
        raise SystemExit('검증을 통과하지 못했습니다. 결과 요약과 원본 로그를 확인하세요.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', default=13, type=int)
    parser.add_argument('--limit', default=30, type=check_limit)
    parser.add_argument('--pallet', choices=PALLET_MODES, default='auto')
    parser.add_argument('--output', type=Path, help='New directory for this recording')
    parser.add_argument('--scene-trace', action='store_true',
                        help='Save full MuJoCo poses at 100 Hz and contact intervals for clearance analysis')
    review(run(parser.parse_args()))
