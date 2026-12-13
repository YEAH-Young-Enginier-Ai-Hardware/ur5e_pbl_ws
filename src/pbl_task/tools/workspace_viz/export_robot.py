"""URDF (UR5e + AG95 + wrist camera) -> robot.json for three.js: joint tree, link visuals,
decimated meshes (about 50k triangles), the DH fit used by the page's IK, and the named poses.

    python3 export_robot.py out/robot.json      # needs open3d
"""
import base64, json, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, open3d as o3d
import urik as U

WS = U.WS; ASSETS = WS / 'src/pbl_cell/assets'
root = ET.parse(U.URDF).getroot()
# Named poses shown on the page (pbl_task/pick_demo.py). scan_high and vertical are proposals
# from the cable/layout work (docs/handover/HANDOVER_cable_layout_2026-12-13.md).
POSES = {'scan': [-2.772574489, -1.941409139, -0.471920462, 0.842533276, -1.570796330, 3.510610822],
         'scan_high': [-2.523204959, -1.647358890, -0.631307127, 0.845682340, -1.473365243, 3.753250789],
         'vertical': [-0.246155, -1.173898, 0.359791, -0.756798, -1.570867, -0.246196]}
SKIP = ('Table_Plus',)   # table meshes: drawn as boxes instead (90k-triangle frames)
def vec(s, n=3): return [float(v) for v in (s or ' '.join(['0'] * n)).split()]
materials = {m.get('name'): vec(m.find('color').get('rgba'), 4) for m in root.findall('material') if m.find('color') is not None}
joints = []
for j in root.findall('joint'):
    o = j.find('origin'); a = j.find('axis'); lim = j.find('limit')
    joints.append(dict(name=j.get('name'), type=j.get('type'), parent=j.find('parent').get('link'), child=j.find('child').get('link'),
                       xyz=vec(o.get('xyz') if o is not None else None), rpy=vec(o.get('rpy') if o is not None else None),
                       axis=vec(a.get('xyz')) if a is not None else [0, 0, 1],
                       lower=float(lim.get('lower')) if lim is not None and lim.get('lower') else None,
                       upper=float(lim.get('upper')) if lim is not None and lim.get('upper') else None))
meshes, links, tri_total = {}, {}, 0
budget = {'base': 1500, 'shoulder': 2500, 'upperarm': 3500, 'forearm': 3500, 'wrist': 1800}
for link in root.findall('link'):
    vis = []
    for v in link.findall('visual'):
        g = v.find('geometry'); m = g.find('mesh') if g is not None else None
        o = v.find('origin'); mat = v.find('material'); rgba = [.7, .7, .7, 1]
        if mat is not None:
            c = mat.find('color'); rgba = vec(c.get('rgba'), 4) if c is not None else materials.get(mat.get('name'), rgba)
        entry = dict(xyz=vec(o.get('xyz') if o is not None else None), rpy=vec(o.get('rpy') if o is not None else None), rgba=rgba)
        if m is None:
            box = g.find('box') if g is not None else None; cyl = g.find('cylinder') if g is not None else None
            if box is not None: entry['box'] = vec(box.get('size'))
            elif cyl is not None: entry['cylinder'] = [float(cyl.get('radius')), float(cyl.get('length'))]
            else: continue
            vis.append(entry); continue
        fname = m.get('filename').split('/')[-1]
        if any(fname.startswith(s) for s in SKIP): continue
        scale = vec(m.get('scale'), 3) if m.get('scale') else [1, 1, 1]
        key = fname
        if key not in meshes:
            tm = o3d.io.read_triangle_mesh(str(ASSETS / fname))
            target = next((n for k, n in budget.items() if fname.startswith(k)), 1200)
            if len(tm.triangles) > target:
                tm = tm.simplify_quadric_decimation(target)
            tm.remove_unreferenced_vertices()
            P = np.asarray(tm.vertices, dtype=np.float32); I = np.asarray(tm.triangles, dtype=np.uint32).ravel()
            I = I.astype(np.uint16) if len(P) < 65536 else I
            meshes[key] = dict(p=base64.b64encode(P.tobytes()).decode(), i=base64.b64encode(I.tobytes()).decode(), i32=I.dtype == np.uint32)
            tri_total += len(I) // 3
        entry.update(mesh=key, scale=scale); vis.append(entry)
    links[link.get('name')] = vis
dh = dict(pre=U.PRE.round(9).tolist(), post=U.POST.round(9).tolist(), d=U.D.tolist(), a=U.A.tolist(), alpha=U.AL.tolist())
Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
json.dump(dict(joints=joints, links=links, meshes=meshes, dh=dh, poses=POSES), open(sys.argv[1], 'w'), separators=(',', ':'))
print('meshes', len(meshes), 'triangles', tri_total, 'size', round(Path(sys.argv[1]).stat().st_size / 1024), 'KB')
print('arm joints', [j['name'] for j in joints if j['type'] == 'revolute'][:6])
