"""Process-local MoveIt compatibility for the UR5e cell launches."""
import os
from pathlib import Path

from ament_index_python.packages import get_package_prefix


def move_group_environment():
    """Keep the Humble 2.5.10 controller plugin loaded until move_group exits."""
    # In this version the trajectory execution manager can destroy a callback
    # group after unloading the controller library (SIGSEGV on clean shutdown).
    # Limit the workaround to the move_group process and the tested binary.
    if os.environ.get('ROS_DISTRO') != 'humble' or os.environ.get('LD_PRELOAD'):
        return {}
    library = Path(get_package_prefix('moveit_simple_controller_manager')) / 'lib/libmoveit_simple_controller_manager.so'
    if (library.is_file() and library.resolve().name == 'libmoveit_simple_controller_manager.so.2.5.10'
            and not any(c in str(library) for c in (' ', ':'))):
        return {'LD_PRELOAD': str(library)}
    return {}
