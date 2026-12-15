"""Collect original camera observations and chronological pallet data for the local report."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import shutil
import sys

from capacity_report import prepare, metrics, fd
from placement_order import compare
from step_views import render_steps


def export(run, out):
    meta, first, later = prepare(run)
    rows, pending, summary = metrics(run, meta, first, later)
    if (out/'summary.json').exists():
        audited = json.loads((out/'summary.json').read_text())
        if any(audited.get(k) != v for k, v in json.loads(json.dumps(summary)).items() if k != 'errors'):
            raise ValueError('The review and run describe different simulations')
        summary = audited
    previews = {}
    timeline = compare(run, out, previews=previews)
    moves = [r for r in timeline if r['policy'] == 'recorded']
    overlap = {p: sum(bool(r['obstruction']) for r in timeline if r['policy'] == p)
               for p in dict.fromkeys(r['policy'] for r in timeline)}
    views, labels, _, _ = fd.decisions(run)
    truth = dict(fd.parts(meta['seed']))
    lookup = {r['name']:r for r in rows+pending}
    frames = defaultdict(list)
    poses = json.loads((run/'latest.json').read_text())[-1]
    (out/'frames').mkdir(exist_ok=True)
    for line in (run/'log.jsonl').read_text().splitlines():
        stamp, event, name = json.loads(line)[:3]
        match = re.search(r'view (\d+)/\d+: (.*)', event)
        if not match:
            continue
        idx = int(match[1])
        source = min(run.glob(f'{name}-view-{idx}-*.png'),
                     key=lambda f: abs(float(f.stem.split('-')[-1])-stamp))
        if abs(float(source.stem.split('-')[-1])-stamp) > 1.5:
            raise ValueError(f'missing camera observation for {event}')
        target = f'frames/{name}-{len(frames[name])+1}.png'
        # An archived gallery may share its images with the original capture.
        photo = out/target
        if not photo.exists() or not source.samefile(photo):
            if photo.exists() and photo.stat().st_nlink > 1:
                raise ValueError(f'gallery path is linked to another capture: {target}')
            shutil.copyfile(source, photo)
        code, label, face = truth[name]
        info = '이 방향에서 라벨이 보이지 않음'
        if match[2] in ('H','F'):
            info = '정면에서 '+match[2]+' 라벨 확인'
        elif match[2] == '?':
            info = '스티커 일부만 보임'
        elif face == 'top' and labels.get(name) == label:
            info = '파지 전 윗면에서 '+label+' 라벨 확인'
        elif labels.get(name) in ('H', 'F') and views[name] == 1:
            info = '파지 전 '+labels[name]+' 라벨 확인'
        frames[name].append([['0°','−90°','−180°','+90°'][idx-1], target, info])
    for name, row in lookup.items():
        row['frames'] = frames[name]
        if len(frames[name]) != views.get(name, 0):
            raise ValueError(f'missing views of {name}')
        row['face'] = truth[name][2]
        row['best'] = next((i for i, (_, _, text) in enumerate(frames[name])
                            if text.startswith('정면에서')), 0)
    for move in moves:
        name = move['name']
        move['candidates'] = previews[name]
        code = truth[name][0]
        face = fd.outlines(code, poses[name])[1]
        step = 4 if len(face) == 128 else 1
        move['points'] = [[round(float(x),1),round(float(y),1)] for x,y in face[::step]]
    render_steps(run, out, meta, moves)
    with (out/'settle.csv').open() as stream:
        drift = max(float(v['max_displacement_mm']) for v in csv.DictReader(stream))
    order = list(views) + [n for n in lookup if n not in views]
    payload = dict(summary=summary, rows=[lookup[n] for n in order], moves=moves,
                   overlaps=overlap, drift=drift)
    (out/'data.js').write_text('window.feed = '+json.dumps(payload, ensure_ascii=False,
                                                        allow_nan=False, indent=2)+'\n')
    print(f'{len(rows)} physically placed, {len(views)} inspected, {sum(views.values())} camera frames')


if __name__ == '__main__':
    export(Path(sys.argv[1]), Path(sys.argv[2]))
