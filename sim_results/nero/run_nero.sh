#!/bin/bash
# C (opt3 + via + table camera, UR5e alone) vs CN (the same + NERO). One seed at a time, the two
# variants side by side (two simulations at once: memory).
WS=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$WS/sim_results/nero/runs
mkdir -p $OUT
source /opt/ros/humble/setup.bash; source $WS/install/setup.bash
dom=130
for seed in "$@"; do
  for v in "C opt3" "CN opt3n"; do
    set -- $v; name=$1; cell=$2
    ( export ROS_DOMAIN_ID=$dom; timeout 3000 ros2 launch pbl_task sim_pick.launch.py cell:=$cell table_camera:=true via:=true seed:=$seed \
        viewer:=false rviz:=false camera_view:=false shutdown_when_done:=true > $OUT/${name}_${seed}.log 2>&1;
      echo "done $name $seed rc=$?" >> $OUT/status.txt ) &
    dom=$((dom+1))
  done
  wait
done
echo ALL_DONE >> $OUT/status.txt
