# sim_results (sim-layout3): UR5e-only experiments

All numbers come from MuJoCo simulation. Only compare runs from the same batch: PC load changes total time by up to ~30%.

| Files | What |
|---|---|
| `full_{current,opt3}_{13,42}.log`, `layout_compare.png` | Layout ③ (`cell:=opt3`) without the via layer. It was 13–39% slower than the current layout because of IK branch flips and MoveIt failures. |
| `s4_{cam,opt3}.log` | Short 4-object checks. |
| `via_layer/via_*`, `via_layer/final_*` | Variants A/B/C/D, seeds 13 and 42. `via_*` ran in one batch and `final_*` in another (8 concurrent runs). |
| `via_layer/parse.py` → `results.json` | Parses the logs in this folder. |
| `via_layer/figure.py` → `via_compare.png` | Comparison figure. `variants_layout.png` shows the layouts. |

Variants:

| Variant | Launch args | Layout | Motion | Camera |
|---|---|---|---|---|
| A | `cell:=current via:=false` | current | original | wrist (scan pose) |
| B | `cell:=current via:=true` | current | via poses | wrist (scan pose) |
| D | `cell:=cam via:=true` | current | via poses | fixed, above the table |
| C | `cell:=opt3 table_camera:=true via:=true` | ③ | via poses | fixed, above the table |

Since 2026-12-05 the camera above the table is off by default (wrist D435 at the scan pose, as on main). C was recorded with it: add `table_camera:=true` to reproduce it. `cell:=cam` keeps it on.

Final batch (s): A 1265/1335, B 1239/1267, D 1189/1140, C 1217/1076 (seed 13/42). That is about −4%, −10% and −12% vs A. In a lower-load batch, A averaged 993 s and C 824 s (−17%).

Run C (needs about 5 GB free memory; 1–2 sims at once):

    ros2 launch pbl_task sim_pick.launch.py cell:=opt3 table_camera:=true via:=true seed:=13 rviz:=false camera_view:=false

Layout ③ with the wrist camera only: leave out `table_camera:=true`.
