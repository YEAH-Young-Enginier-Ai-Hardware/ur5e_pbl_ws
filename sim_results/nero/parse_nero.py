import re, glob, os, json, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
ANSI = re.compile(r'\x1b\[[0-9;]*m')
out = {}
for path in sorted(glob.glob(f'{D}/*_*.log')):
    key = os.path.basename(path)[:-4]
    t = ANSI.sub('', open(path, errors='replace').read())
    r = {}
    m = re.search(r'time: sorting (\d+) s, loading the buffers (\d+) s, total (\d+) s', t)
    if m: r.update(sorting=int(m[1]), loading=int(m[2]), total=int(m[3]))
    m = re.search(r'on the pallet (\d+) \(', t); r['on_pallet'] = int(m[1]) if m else None
    m = re.search(r'pallet check: (\d+) of \d+ not where planned', t); r['fallen'] = int(m[1]) if m else 0
    m = re.search(r'NERO: (\d+) jobs, (\d+) stored in the N buffer, (\d+) read and put back, (\d+) failed; UR5e waited (\d+) s', t)
    if m: r.update(nero_jobs=int(m[1]), nero_stored=int(m[2]), nero_back=int(m[3]), nero_failed=int(m[4]), ur_wait=int(m[5]))
    r['nero_secs'] = [float(x) for x in re.findall(r'nero_helper\]: \S+: \w+ \(label \S+\) in ([\d.]+) s', t)]
    r['arm_contacts'] = t.count('ARM CONTACT')
    r['knocked'] = len(re.findall(r'moved without being held', t))
    r['moveit_errors'] = t.count('MoveIt error')
    r['left'] = ' '.join(re.findall(r'left in the [NF] buffer \(no room on the pallet\): (.*)', t))
    out[key] = r
    print(key, r)
json.dump(out, open(f'{D}/results.json', 'w'), indent=1)
