"""Simulator + MoveIt + depth perception + pick demo, all from one launch.

    ros2 launch pbl_task sim_pick.launch.py                    # 18-object feed, sort then load, seed 7
    ros2 launch pbl_task sim_pick.launch.py layout:=random flow:=direct   # one batch straight onto the pallet
    ros2 launch pbl_task sim_pick.launch.py seed:=42 layout:=random place:=back
    ros2 launch pbl_task sim_pick.launch.py viewer:=false rviz:=false camera_view:=false shutdown_when_done:=true

The pick demo waits until move_group, the simulated gripper and the
perception node are up, so nothing has to be started by hand. The simulator
keeps running after the demo finishes unless shutdown_when_done:=true.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start(context):
    sim = Path(get_package_share_directory('ur5e_ag95_moveit_config')) / 'launch/sim.launch.py'
    arg = LaunchConfiguration
    actions = [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(sim)),
        launch_arguments={
            'layout': arg('layout'), 'seed': arg('seed'), 'feed_set': arg('feed_set'),
            'viewer': arg('viewer'), 'rviz': arg('rviz'), 'camera_view': arg('camera_view'),
            'perception': 'true', 'rgbd': 'true',
            'depth_noise': arg('depth_noise'), 'detector': arg('detector'),
            'cell': arg('cell'), 'table_camera': arg('table_camera'),
        }.items())]
    total = int(arg('total_objects').perform(context))
    if total < 0:   # default: the feed layout delivers the 18-object rehearsal set
        # (feed_set ag95 too: with the STL sizes the AG95 grasps all of them)
        total = 18 if arg('layout').perform(context) == 'feed' else 0
    extra = {}
    pallet = arg('pallet').perform(context).strip()
    if pallet:   # 'x_min,x_max,y_min,y_max' (m): the area the demo loads, inside the simulated pallet
        extra['pallet'] = [float(v) for v in pallet.split(',')]
    if arg('cell').perform(context) in ('opt3', 'opt3n'):
        # Must match pbl_cell/scene.py (CELL == 'opt3').
        extra.setdefault('pallet', [-.360, -.060, .320, .520])
        extra.update({'n_buffer': [.000, .250, .232, .607], 'f_buffer': [.145, .395, -.555, -.305],
                      'n_buffer_x_min_used': -1.0, 'load_direct': True})
    if arg('cell').perform(context) == 'cam' or arg('table_camera').perform(context).lower() == 'true':
        # Detect with the camera above the table instead of the wrist camera at the scan pose.
        extra.update({'fixed_scan': True})
    if arg('via').perform(context).lower() == 'true':
        extra['via_moves'] = True
    nero = arg('cell').perform(context) == 'opt3n'
    if nero:
        # Two-arm cell: NERO beside the table's +Y half; the UR5e parks on the -Y side, away from it.
        extra.update({'nero': True, 'nero_base': [.50, .49], 'park_pan': -1.22})
    demo = Node(package='pbl_task', executable='pick_demo', output='screen', emulate_tty=True,
                parameters=[extra, {
                    'flow': arg('flow'),
                    'total_objects': total,
                    'place': arg('place'),
                    'max_layers': ParameterValue(arg('max_layers'), value_type=int),
                    'max_picks': ParameterValue(arg('max_picks'), value_type=int),
                    'velocity_scaling': ParameterValue(arg('velocity_scaling'), value_type=float),
                    'carry_scaling': ParameterValue(arg('carry_scaling'), value_type=float),
                    'cartesian_scaling': ParameterValue(arg('cartesian_scaling'), value_type=float),
                    'direct_n': ParameterValue(arg('direct_n'), value_type=bool),
                    'startup_timeout': ParameterValue(arg('startup_timeout'), value_type=float),
                    'read_labels': ParameterValue(arg('read_labels'), value_type=bool),
                }])
    actions.append(demo)
    if nero:
        import os
        actions.append(ExecuteProcess(
            cmd=[os.environ.get('MUJOCO_PYTHON', '/home/taehyun/venvs/fr5_mujoco/bin/python'), '-m', 'pbl_task.nero_node',
                 '--ros-args', '-p', f"layout:={arg('layout').perform(context)}",
                 '-p', f"seed:={arg('seed').perform(context)}", '-p', f"feed_set:={arg('feed_set').perform(context)}"],
            output='screen', additional_env={'PBL_CELL': 'opt3n', 'MUJOCO_GL': os.environ.get('MUJOCO_GL', 'egl')}))
    if arg('shutdown_when_done').perform(context).lower() == 'true':
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=demo, on_exit=[EmitEvent(event=Shutdown(reason='pick demo finished'))])))
    return actions


def generate_launch_description():
    return LaunchDescription([
        # The demo is tested on 'random' (one layer of 4-6 objects). 'basic' is left
        # out: it stacks objects on top of others, which perception does not handle yet.
        DeclareLaunchArgument('layout', default_value='feed', choices=('feed', 'random', 'table'),
                              description='staging layout (feed: the 18-object set, 4-6 on the table and one '
                                          'more each time one leaves it; random: one batch of 4-6; '
                                          'table: all 13 types in one layer)'),
        DeclareLaunchArgument('seed', default_value='7', description='layout seed'),
        DeclareLaunchArgument('via', default_value='false',
                              description='via-pose motion layer: joint-space moves in the scan-pose arm '
                                          'configuration, through via poses when a line is not clear'),
        DeclareLaunchArgument('cell', default_value='current', choices=('current', 'opt3', 'cam', 'opt3n'),
                              description='cell variant: opt3 = layout study 3 (pallet and buffers moved, '
                                          'buffer -> pallet direct); cam = current layout + table camera'),
        DeclareLaunchArgument('table_camera', default_value='false', choices=('true', 'false'),
                              description='fixed D435 above the table instead of the wrist camera at the '
                                          'scan pose (cell cam: always). Off = wrist D435 only, as on main'),
        DeclareLaunchArgument('feed_set', default_value='all', choices=('all', 'ag95'),
                              description='feed: all 18 objects, or only those the simulated AG95 can grasp '
                                          '(with the STL sizes: all 18 as well)'),
        DeclareLaunchArgument('viewer', default_value='true', description='MuJoCo viewer window'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('camera_view', default_value='true',
                              description='window: live camera with the detections | depth processing'),
        DeclareLaunchArgument('depth_noise', default_value='true', description='add D435-like depth noise'),
        DeclareLaunchArgument('detector', default_value='depth', choices=('depth', 'boxes')),
        DeclareLaunchArgument('place', default_value='pallet', choices=('pallet', 'back'),
                              description='pallet: load the pallet (up to max_layers); back: put each object back where it was'),
        DeclareLaunchArgument('max_layers', default_value='3', description='layers allowed on the pallet (team: 3)'),
        DeclareLaunchArgument('pallet', default_value='',
                              description="area to load, 'x_min,x_max,y_min,y_max' in m (default: the whole "
                                          "simulated pallet, scene.py PALLET)"),
        DeclareLaunchArgument('flow', default_value='sort', choices=('sort', 'direct'),
                              description='sort: H onto the pallet, N and F into their buffers, then load ?, N, F; '
                                          'direct: everything onto the pallet as it comes'),
        DeclareLaunchArgument('total_objects', default_value='-1',
                              description='objects expected in all (-1: 18 for feed, else unknown); '
                                          'sorting ends after this many or when the table stays empty'),
        DeclareLaunchArgument('max_picks', default_value='30'),
        DeclareLaunchArgument('velocity_scaling', default_value='0.6', description='free moves'),
        DeclareLaunchArgument('carry_scaling', default_value='0.4', description='moves holding an object'),
        DeclareLaunchArgument('cartesian_scaling', default_value='0.35',
                              description='short straight moves (descend, lift, lower, retreat)'),
        DeclareLaunchArgument('direct_n', default_value='true',
                              description='sort: N that fits on top of others, and F that fits in the top layer, go straight onto the pallet'),
        DeclareLaunchArgument('startup_timeout', default_value='180.0',
                              description='seconds to wait for move_group, simulator and perception'),
        DeclareLaunchArgument('read_labels', default_value='true',
                              description='read N/H/F with the fixed mast camera (tilt the held object in front of it)'),
        DeclareLaunchArgument('shutdown_when_done', default_value='false',
                              description='stop the simulator when the demo ends (for batch tests)'),
        OpaqueFunction(function=start),
    ])
