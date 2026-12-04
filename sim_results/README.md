# sim_results (sim-nero): UR5e + AgileX NERO

`cell:=opt3n` is layout ③ (C) plus a NERO (public URDF, MIT) with the cell's AG95 gripper. The two arms share the table, the front inspection spot and the N buffer through zone locks.

| Files | What |
|---|---|
| `nero/run_nero.sh <seed>...` | Runs C (UR5e alone) and CN (+ NERO) side by side. |
| `nero/runs/`, `nero/parse_nero.py` | Logs and parsed results for seeds 13 and 42. |
| `nero/runs_deadlock_try/` | Earlier run that found the idle-UR5e zone deadlock (since fixed). |
| `final_comparison.py` → `final_comparison.png` | UR5e improvements and the NERO comparison. |
| `nero/pipeline_idea.py` → `pipeline_idea.png` | Why the shared table gave no gain, plus the proposed pipeline (estimate only). |

Results:

| Seed | C (UR5e only) | CN (+ NERO) |
|---|---|---|
| 13 | 1002 s, 17 on pallet | 1033 s, 15 on pallet |
| 42 | 920 s, 16 on pallet | stopped: UR5e put-back failure (open) |

In seed 13, NERO did 5 jobs taking 76–106 s each, and the UR5e waited 157 s for zones. There was no arm contact.

There was no gain because objects that NERO stores in the N buffer still need a UR5e reload, so each NERO job saves only about 33 s.

Next idea, not yet simulated:
- NERO picks, inspects and sorts objects into H/N/F lanes.
- The UR5e only moves objects from the lanes to the pallet.
- This needs a NERO job of ≤45 s to beat C; the break-even is about 74 s.

Run:

    ros2 launch pbl_task sim_pick.launch.py cell:=opt3n via:=true seed:=13 rviz:=false camera_view:=false

The recorded C/CN runs used the camera above the table. Since 2026-12-05 it is off by default (wrist D435 at the
scan pose); add `table_camera:=true` to reproduce them (`run_nero.sh` does).

The NERO node runs under `MUJOCO_PYTHON` (default `/home/taehyun/venvs/fr5_mujoco/bin/python`); set it to a Python that has `mujoco` installed.
