"""One-shot progress from the recording on disk; never connects to ROS."""
import argparse
import json
from pathlib import Path
import re
import time

from route_report import report


def latest(root):
    logs = [p for p in (root/'runs').glob('**/camera.log')
            if (p.parent/'metadata.json').exists() and (p.parent/'run.log').exists()]
    if logs:
        return max(logs, key=lambda p: p.stat().st_mtime_ns).parent
    return root/'docs/maximize/record'


def read_status(run):
    meta = json.loads((run/'metadata.json').read_text())
    raw = (run/'run.log').read_bytes().decode(errors='replace')
    # A writer may be in the middle of the last JSON payload.
    log = raw.rpartition('\n')[0] if not raw.endswith('\n') else raw
    groups = report(log)
    actions = re.findall(r'\[([0-9.]+)\] \[pbl_capacity_sim\]: ([^\r\n]+)', log)
    stage = '시작 준비 중'
    delay = None
    if actions:
        stamp, last = actions[-1]
        stage = last if not last.startswith('ROUTE ') else '이송 경로 후보 검토 완료'
        delay = max(0, int(time.time()-float(stamp)))
    batch = re.search(r'feed: (\d+) objects? on the table, \d+ waiting', log)
    initial = int(batch[1]) if batch else 0
    arrived = initial+len(set(re.findall(r'feed: (\w+) put on the table', log)))
    positions = re.findall(r'\]: (placed|loaded) \w+ \([HFN?]\) (.+?) at \(', log)
    loaded = sum('pallet' in place for _, place in positions)
    buffered = sum(1 if action == 'placed' else -1 for action, place in positions if 'buffer' in place)
    summary = run/'review/summary.json'
    if not summary.exists():
        summary = run.parent/'summary.json' if run.name == 'record' else summary
    try:
        result = json.loads(summary.read_text()) if summary.exists() else None
    except json.JSONDecodeError:
        # The audit may just have opened the file for writing.
        if (summary.parent/'index.html').exists():
            raise
        result = None
    if result:
        stage = '검증 보류' if result['errors'] else '적재 검증 통과'
        if not (summary.parent/'index.html').exists():
            stage += ' · 결과 화면 생성 중'
        loaded, arrived = result['on_pallet'], result['arrived']
    elif 'CAPACITY_FINISHED' in log:
        stage = '시뮬레이션 종료 · 검증 결과 대기'
    elif 'Traceback (most recent call last)' in log:
        stage = '실행 오류 · run.log 확인 필요'
    return dict(loaded=loaded, buffered=buffered, arrived=arrived, limit=meta['limit'],
                groups=groups, stage=stage, delay=delay, complete=result is not None)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', type=Path)
    run = parser.parse_args().run or latest(root)
    if not (run/'metadata.json').is_file() or not (run/'run.log').is_file():
        parser.error('record로 만든 실행 폴더를 지정하세요.')
    value = read_status(run)
    g = value['groups']
    print(run)
    print('공급 {arrived}/{limit}개 · 팔레트 {loaded}개 · 임시 보관 {buffered}개'.format(**value))
    print(f"이송 경로 탐색 {g['transfers']}회 · 평균 {g['average_search_ms']/1000:.2f}초 · "
          f"최장 {g['longest_search_ms']/1000:.2f}초 · 누계 {g['grouped_ms']/1000:.1f}초 · "
          f"시간 초과 {g['budget_hits']}회 · "
          f"경로 없음 {g['unable']}회")
    print(f"관절 경로 계획 최장 {g['joint_max_s']:.2f}초 · 직선에서 관절 경로로 전환 {g['joint_fallbacks']}회 "
          f"(시간값 오류 {g['timestamp_fallbacks']}회) · 재계획 {g['joint_replans']}회 · "
          f"파지 자세 탐색 시간 초과 {g['grasp_limits']}회")
    print(f"카메라 대기와 판독 누계  공급대 {g['camera_at_table_s']:.1f}초 · "
          f"정면 {g['held_s']:.1f}초 ({g['held_count']}장)")
    print(f"적재 후보가 여러 곳인 {g['distance_choices']}회 중 가장 먼 곳 선택 {g['farthest_selected']}회")
    print(value['stage'])
    if value['complete']:
        gallery = (run.parent if run.name == 'record' else run/'review')/'index.html'
        if gallery.is_file():
            print('적재 순서와 사진', gallery)
    if not value['complete'] and value['delay'] is not None:
        print(f"마지막 제어 로그는 {value['delay']}초 전입니다. 적재 수는 완료 로그 기준 잠정치입니다.")


if __name__ == '__main__':
    main()
