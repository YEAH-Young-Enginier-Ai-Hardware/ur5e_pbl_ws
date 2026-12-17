#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
source /opt/ros/humble/setup.bash
if [[ -f "$HOME/realsense_ws/install/local_setup.bash" ]]; then
    source "$HOME/realsense_ws/install/local_setup.bash"
fi
source install/local_setup.bash
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$PWD/install/ur5e_ag95_moveit_config/share/ur5e_ag95_moveit_config/config/fastdds_large_images.xml}"
exec "$PWD/install/pbl_task/lib/pbl_task/feed_panel"
