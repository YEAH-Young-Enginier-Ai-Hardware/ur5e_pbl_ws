"""Offline inverse, forward and differential kinematics of the vertical UR5e + AG95."""
import argparse
import csv
from itertools import product
import math
import os
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

base = Path(os.environ.get('UR5E_PBL_WS', Path.home()/'ur5e_pbl_ws'))
os.environ['PBL_CELL_LAYOUT'] = 'vertical_compact'
sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'src/pbl_forward_sim'),
                str(base/'src'), str(base/'src/pbl_task/tools')]
import layout_reach as chain  # noqa: E402
import verify_vertical as model_tools  # noqa: E402
from pbl_task import pick_demo as pd  # noqa: E402
from pbl_forward_sim import capacity_layout as cl  # noqa: E402


def differential(m, d, target, q):
    """Joint-vector change in deg/mm of TCP displacement at fixed orientation."""
    d.qpos[:6] = q
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    jac = np.empty((6, m.nv))
    mj.mj_jacBody(m, d, jac[:3], jac[3:], m.body(pd.TCP).id)
    # Each column is the response to an infinitesimal translation in world X, Y or Z.
    # Setting all three angular rates to zero avoids mixing rotation and translation units.
    dq = np.linalg.solve(jac[:, :6], np.eye(6)[:, :3])
    h = 1.e-6
    numeric = np.column_stack([(cl.upright(*(target+delta))-cl.upright(*(target-delta)))/(2*h)
                               for delta in h*np.eye(3)])
    if not np.allclose(dq, numeric, atol=2.e-6, rtol=1.e-5):
        raise ValueError('Jacobian and finite differences disagree at '+str(target))
    return float(np.linalg.norm(np.degrees(dq)*.001, 2))


def inspect(m, d, x_mm):
    origin = np.asarray(cl.VERTICAL_POSES['vertical'])
    bounds = np.radians([150., 115., 140., 125., 105., 150.])
    desired = pd.down(math.pi/2)
    probes = list(product((-115, -39, 38, 110), (-65, 0, 65), cl.HEIGHTS))
    # Additional recorded eighth-layer point is separate from the 84 static probes.
    for i, (x, y, z) in enumerate(probes+[(103, 53, .4781)]):
        target = np.array([(x+x_mm)/1000., (400+y)/1000., z])
        q = cl.upright(*target)
        finite = np.isfinite(q).all()
        inside = bool(finite and np.all(np.abs(q-origin) <= bounds) and q[2] > 0.)
        row = dict(x_mm=x_mm, y_mm=400, test='grid' if i < len(probes) else 'eighth',
                   tcp_x_mm=x+x_mm, tcp_y_mm=400+y, tcp_z_mm=round(z*1000, 3), valid=int(inside),
                   **{'j%d_deg'%(j+1):round(float(v), 6) if finite else '' for j,v in enumerate(np.degrees(q))},
                   fk_error_mm='', rot_error_deg='', max_dq_deg_per_mm='')
        if finite:
            r, p = chain.fk(q)
            k = differential(m, d, target, q)
            tip = d.body(pd.TCP)
            error = 1000*max(np.linalg.norm(p-target), np.linalg.norm(tip.xpos-target))
            angle = max(math.degrees(math.acos(np.clip((np.trace(desired.T@b)-1.)/2., -1., 1.)))
                        for b in (r, tip.xmat.reshape(3, 3)))
            if error > .001 or angle > .001:
                raise ValueError('Mismatch between analytic IK, URDF and MuJoCo')
            row.update(fk_error_mm=round(float(error), 10), rot_error_deg=round(angle, 8),
                       max_dq_deg_per_mm=round(k, 6))
        yield row


def run(output):
    model = model_tools.model([])
    if [model.joint(i).name for i in range(6)] != chain.ARM:
        raise ValueError('Wrong joint order in this model')
    data = mj.MjData(model)
    rows = []
    for x_mm in (270, 275, 280, 285, 290, 295, 300, 310, 330, 340, 345, 355, 500):
        group = list(inspect(model, data, x_mm))
        accepted = [r for r in group if r['valid'] and r['test']=='grid']
        score = cl.evaluate((x_mm-500)/1000.)
        if score.reachable != len(accepted) or score.probes != len(group)-1:
            raise ValueError('Mismatch with layout selection')
        worst = max(accepted, key=lambda r:r['max_dq_deg_per_mm'])
        print(x_mm, len(accepted), 'of 84, cost', round(score.cost, 3), 'min elbow', round(score.minimum_elbow, 3),
              'max deg/mm', worst['max_dq_deg_per_mm'], 'eighth', group[-1]['max_dq_deg_per_mm'])
        rows.extend(group)
    if output:
        with output.open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    run(parser.parse_args().output)

