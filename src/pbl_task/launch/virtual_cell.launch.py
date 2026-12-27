"""The real launch and the real operator panel on a MuJoCo cell. No hardware is contacted.

    ros2 launch pbl_task virtual_cell.launch.py

Starts real.launch.py with the arguments of the real cell and hardware:=virtual, the
feed panel with its own records, and a window to refill the supply and compare every
scan with the true poses. All of it runs in ROS domain `domain` on this computer only.
In another terminal: export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
"""
import os
from datetime import datetime
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction,
                            SetEnvironmentVariable, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def efficiency_cores(path='/sys/devices/cpu_atom/cpus'):
    """Efficiency cores of a hybrid Intel processor, empty on any other computer."""
    try:
        spans = [[int(n) for n in span.split('-')] for span in Path(path).read_text().strip().split(',')]
        return {cpu for span in spans for cpu in range(span[0], span[-1]+1)}
    except (OSError, ValueError):
        return set()


def start(context):
    arg = lambda name: LaunchConfiguration(name).perform(context)
    cores = efficiency_cores() & os.sched_getaffinity(0)
    if arg('cores') == 'efficient' and len(cores) >= 6:
        # On all cores this load made the laptop cut its power limit to 12 W and its clock to
        # 400 MHz within a minute. Every process started below inherits this choice.
        os.sched_setaffinity(0, cores)
    domain = int(arg('domain'))
    if not 1 <= domain <= 101 or str(domain) == os.environ.get('ROS_DOMAIN_ID', '0'):
        raise ValueError('domain must be 1..101 and differ from the ROS_DOMAIN_ID of this terminal (real cell)')
    # A fresh cell starts with an empty pallet, so its records start empty too.
    folder = Path(arg('directory')).expanduser()/datetime.now().strftime('%Y%m%d_%H%M%S')
    folder.mkdir(parents=True)
    actions = [
        SetEnvironmentVariable('ROS_DOMAIN_ID', str(domain)),
        SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '1'),
        SetEnvironmentVariable('PBL_VIRTUAL_CELL', str(domain)),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(
                Path(get_package_share_directory('ur5e_ag95_moveit_config'))/'launch/real.launch.py')),
            launch_arguments={
                # The command of docs/launch_guide_ko.md for the real cell.
                'cell_layout': 'vertical_x340', 'gripper': 'dh', 'cameras': 'true', 'perception': 'true',
                'cloud_mode': 'multi', 'green_screen': 'true', 'cad_local_floor': 'true',
                'hardware': 'virtual', 'virtual_dir': str(folder), 'virtual_seed': arg('seed'),
                'virtual_lying': arg('lying'), 'virtual_auto_supply': arg('auto_supply'),
                'virtual_viewer': arg('viewer'), 'virtual_noise': arg('noise'),
                'virtual_mount_error': arg('mount_error'),
                'rviz': arg('rviz'), 'camera_view': arg('camera_view')}.items())]
    if arg('panel') == 'true':
        actions += [
            TimerAction(period=2., actions=[Node(package='pbl_task', executable='virtual_operator', output='screen')]),
            # The panel connects on its own and waits up to 30 s for move_group and perception.
            # Not a Node action: real_feed parses its own arguments and refuses --ros-args.
            TimerAction(period=8., actions=[ExecuteProcess(
                cmd=[str(Path(get_package_prefix('pbl_task'))/'lib/pbl_task/real_feed'), '--panel',
                     '--speed', arg('speed'), '--inspection', 'yolo', '--virtual-dir', str(folder)],
                output='screen', emulate_tty=True)])]
    return actions


def generate_launch_description():
    switch = dict(choices=['true', 'false'])
    return LaunchDescription([
        DeclareLaunchArgument('seed', default_value='1', description='part colours, stickers and supply poses'),
        DeclareLaunchArgument('lying', default_value='0.15', description='share of boxes and hexagons lying on a side'),
        DeclareLaunchArgument('auto_supply', default_value='true', **switch,
                              description='put the next parts down when the supply is empty and the arm waits'),
        DeclareLaunchArgument('noise', default_value='true', **switch,
                              description='depth noise, stereo shadows and holes fitted to the real scans'),
        DeclareLaunchArgument('mount_error', default_value='0,0,0,0,0,0',
                              description='wrist camera error against its TF: x,y,z mm, rx,ry,rz deg'),
        DeclareLaunchArgument('speed', default_value='standard', choices=['standard', 'fast']),
        DeclareLaunchArgument('panel', default_value='true', **switch, description='operator panel and supply window'),
        DeclareLaunchArgument('viewer', default_value='true', **switch, description='MuJoCo window'),
        DeclareLaunchArgument('rviz', default_value='false', **switch),
        DeclareLaunchArgument('camera_view', default_value='false', **switch,
                              description='rqt window with the perception debug image'),
        DeclareLaunchArgument('cores', default_value='efficient', choices=['efficient', 'all'],
                              description='efficient: stay on the efficiency cores of a hybrid processor'),
        DeclareLaunchArgument('domain', default_value='77'),
        DeclareLaunchArgument('directory', default_value='~/.ros/pbl_virtual_cell'),
        OpaqueFunction(function=start)])
