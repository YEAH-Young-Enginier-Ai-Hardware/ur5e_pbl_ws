"""Summarise the four-variant full runs (via_<A|B|C|D>_<seed>.log)."""
import re, json, glob, os, collections
RUNS = os.path.dirname(os.path.abspath(__file__))
ANSI = re.compile(r'\x1b\[[0-9;]*m')
out = {}
for path in sorted(glob.glob(f'{RUNS}/via_*_*.log') + glob.glob(f'{RUNS}/via2_*_*.log') + glob.glob(f'{RUNS}/final_*_*.log')):
    base = os.path.basename(path)[:-4]
    batch, name, seed = base.split('_')
    if batch == 'via2':
        seed = seed + 'v2'
    elif batch == 'final':
        seed = seed + 'f'
    text = ANSI.sub('', open(path, errors='replace').read())
    r = dict(variant=name, seed=int(re.match(r'\d+', seed).group()), batch=batch)
    m = re.search(r'time: sorting (\d+) s, loading the buffers (\d+) s, total (\d+) s', text)
    if m:
        r.update(sorting=int(m.group(1)), loading=int(m.group(2)), total=int(m.group(3)))
    m = re.search(r'on the pallet (\d+) \(', text)
    r['on_pallet'] = int(m.group(1)) if m else None
    m = re.search(r'pallet check: (\d+) of \d+ not where planned', text)
    r['fallen'] = int(m.group(1)) if m else 0
    r['pallet'] = (r['on_pallet'] - r['fallen']) if r['on_pallet'] is not None else None
    r['left_buffers'] = sum(len(x.split()) for x in re.findall(r'left in the [NF] buffer \(no room on the pallet\): (.*)', text))
    r['left_table'] = len(re.findall(r'^\[pick_demo-5\]\s+left at ', text, re.M))
    r['moveit_errors'] = text.count('MoveIt error')
    r['fallbacks'] = len(re.findall(r'pbl_pick_demo\]: .*(instead|through the scan pose|other arm configuration)', text))
    r['moved'] = len(re.findall(r'moved or fell', text))
    m = re.search(r'time by step: (.*)', text)
    r['steps'] = dict((k, int(v)) for v, k in [(p.split()[-2], ' '.join(p.split()[:-2])) for p in m.group(1).split(', ')]) if m else {}
    loads = collections.defaultdict(list)
    for kind, secs in re.findall(r'loaded \S+ \(\S\) from the (N|F) buffer onto the pallet at .* in ([\d.]+) s', text):
        loads[kind].append(float(secs))
    r['load_avg'] = {k: round(sum(v) / len(v), 1) for k, v in loads.items()}
    sorts = [float(x) for x in re.findall(r'placed \S+ \(\S\) in .* in ([\d.]+) s', text)]
    r['sort_avg'] = round(sum(sorts) / len(sorts), 1) if sorts else None
    r['done'] = 'total' in r
    out[f'{name}{seed}'] = r
json.dump(out, open(f'{RUNS}/results.json', 'w'), indent=1)
for k, r in out.items():
    print(k, {x: r.get(x) for x in ('total', 'sorting', 'loading', 'on_pallet', 'fallen', 'pallet', 'left_buffers', 'left_table', 'moveit_errors', 'fallbacks', 'sort_avg', 'load_avg')})
