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

from pbl_cell.cell_layouts import COMPACT_LAYOUTS, LAYOUTS, VERTICAL_POSES

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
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
    pose = arg('scan_pose').perform(context)
    if pose == 'auto':
        layout = arg('cell_layout').perform(context)
        pose = layout if layout in VERTICAL_POSES else 'scan'
    actions = [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(sim)),
        launch_arguments={
            'layout': arg('layout'), 'seed': arg('seed'), 'feed_set': arg('feed_set'),
            'arm_trace': arg('arm_trace'),
            'cell_layout': arg('cell_layout'),
            'start_pose': pose if pose in VERTICAL_POSES else 'scan',
            'viewer': arg('viewer'), 'rviz': arg('rviz'), 'camera_view': arg('camera_view'),
            'perception': 'true', 'rgbd': 'true',
            'depth_noise': arg('depth_noise'), 'detector': arg('detector'),
        }.items())]
    total = int(arg('total_objects').perform(context))
    if total < 0:   # default: the feed layout delivers the 18-object rehearsal set
        # (feed_set ag95 too: with the STL sizes the AG95 grasps all of them)
        total = 18 if arg('layout').perform(context) == 'feed' else 0
    extra = {}
    pallet = arg('pallet').perform(context).strip()
    if pallet:   # 'x_min,x_max,y_min,y_max' (m): the area the demo loads, inside the simulated pallet
        extra['pallet'] = [float(v) for v in pallet.split(',')]
    demo = Node(package='pbl_task', executable='pick_demo', output='screen', emulate_tty=True,
                parameters=[extra, {
                    'flow': arg('flow'),
                    'scan_pose': pose,
                    'cell_layout': arg('cell_layout'),
                    'square_inspection': arg('cell_layout').perform(context) in COMPACT_LAYOUTS,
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
                    'inspect_views': ParameterValue(arg('views'), value_type=int),
                }])
    actions.append(demo)
    if arg('shutdown_when_done').perform(context).lower() == 'true':
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=demo, on_exit=[EmitEvent(event=Shutdown(reason='pick demo finished'))])))
    return actions


def generate_launch_description():
    return LaunchDescription([
        # The demo is tested on 'random' (one layer of 4-6 objects). 'basic' is left
        # out: it stacks objects on top of others, which perception does not handle yet.
        DeclareLaunchArgument('arm_trace', default_value='', description='new .npy path for simulated J1..J6 at 100 Hz'),
        DeclareLaunchArgument('layout', default_value='feed', choices=('feed', 'random', 'table'),
                              description='staging layout (feed: the 18-object set, 4-6 on the table and one '
                                          'more each time one leaves it; random: one batch of 4-6; '
                                          'table: all 13 types in one layer)'),
        DeclareLaunchArgument('seed', default_value='7', description='layout seed'),
        DeclareLaunchArgument('cell_layout', default_value='current', choices=tuple(LAYOUTS),
                              description='pallet and buffer positions (pick_demo CELL_LAYOUTS)'),
        DeclareLaunchArgument('scan_pose', default_value='auto', choices=('auto', 'scan', 'scan_high', *VERTICAL_POSES),
                              description='pose used for detection and return above the table'),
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
        DeclareLaunchArgument('max_layers', default_value='0', description='layers allowed on the pallet (0: unlimited)'),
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
                              description='sort: N that fits on top of others goes straight onto the pallet'),
        DeclareLaunchArgument('startup_timeout', default_value='180.0',
                              description='seconds to wait for move_group, simulator and perception'),
        DeclareLaunchArgument('read_labels', default_value='true',
                              description='read N/H/F with the fixed mast camera (tilt the held object in front of it)'),
        DeclareLaunchArgument('views', default_value='-1', choices=('-1', '1', '2', '3', '4'),
                              description='-1: inspect up to four sides in compact simulation, stop on a readable label'),
        DeclareLaunchArgument('shutdown_when_done', default_value='false',
                              description='stop the simulator when the demo ends (for batch tests)'),
        OpaqueFunction(function=start),
    ])
