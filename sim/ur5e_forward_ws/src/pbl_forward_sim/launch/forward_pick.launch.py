"""Start only the local MuJoCo bridge, MoveIt, perception and forward sorting."""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from pbl_cell.cell_layouts import LAYOUTS
from pbl_forward_sim.forward_pick import CELL, CENTRE, require_simulation


def start(context):
    require_simulation()
    arg = LaunchConfiguration
    layout = arg('layout').perform(context)
    batch = os.environ['ROS_DOMAIN_ID'] == '94'
    if batch and (layout != 'feed' or arg('max_picks').perform(context) != '18'):
        raise ValueError('feed18 requires layout:=feed and max_picks:=18')
    camera = arg('camera_view').perform(context) == 'true'
    sim = Path(get_package_share_directory('ur5e_ag95_moveit_config')) / 'launch/sim.launch.py'
    # Start the estimator once, with the crop centred on our own target.
    actions = [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(sim)),
        launch_arguments={
            'cell_layout': CELL, 'start_pose': CELL, 'layout': layout,
            'seed': arg('seed'), 'feed_set': 'all', 'arm_trace': arg('arm_trace'),
            'viewer': arg('viewer'), 'rviz': arg('rviz'), 'rgbd': 'true',
            'perception': 'false', 'camera_view': 'false', 'anygrasp': 'off',
        }.items())]
    x0, x1, y0, y1 = LAYOUTS[CELL]['staging']
    actions.append(Node(
        package='pbl_perception', executable='object_estimator', output='screen',
        parameters=[{'sim_depth_noise': True, 'detector': 'depth', 'debug_image': camera,
                     'max_age': 3.5 if batch else 1.5,
                     'front_zoom_point': list(CENTRE), 'split_merged_tops': True,
                     'workspace': [x0-.02, x1+.02, y0-.02, y1+.02]}]))
    if camera:
        actions.append(Node(package='rqt_image_view', executable='rqt_image_view',
                            arguments=['/pbl/perception/debug_image']))
    # The batch uses all seven columns, including the original grid margins.
    inset = .001 * int(arg('pallet_inset_mm').perform(context))
    px0, px1, py0, py1 = LAYOUTS[CELL]['pallet']
    demo = Node(
        package='pbl_forward_sim', executable='forward_pick', output='screen', emulate_tty=True,
        parameters=[{'cell_layout': CELL, 'scan_pose': CELL, 'flow': 'sort', 'place': 'pallet',
                     'pallet': [px0 + inset, px1 - inset, py0 + inset, py1 - inset],
                     'max_picks': int(arg('max_picks').perform(context)),
                     'total_objects': 18 if layout == 'feed' else 0,
                     'read_labels': True, 'inspect_views': -1, 'square_inspection': True,
                     'inspection_centre': list(CENTRE), 'inspection_tilt': 90.,
                     'inspection_azimuth': 0.}])
    if arg('shutdown_when_done').perform(context) == 'true':
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=demo, on_exit=[EmitEvent(event=Shutdown(reason='forward pick finished'))])))
    return [*actions, demo]


def generate_launch_description():
    boolean = ('true', 'false')
    batch = os.environ.get('ROS_DOMAIN_ID') == '94'
    return LaunchDescription([
        DeclareLaunchArgument('layout', default_value='feed' if batch else 'random',
                              choices=('feed',) if batch else ('random', 'feed', 'table')),
        DeclareLaunchArgument('seed', default_value='13'),
        DeclareLaunchArgument('viewer', default_value='true', choices=boolean),
        DeclareLaunchArgument('camera_view', default_value='true', choices=boolean),
        DeclareLaunchArgument('rviz', default_value='false', choices=boolean),
        DeclareLaunchArgument('shutdown_when_done', default_value='false', choices=boolean),
        DeclareLaunchArgument('arm_trace', default_value='', description='New .npy path for J1..J6'),
        DeclareLaunchArgument('max_picks', default_value='18' if batch else '30'),
        DeclareLaunchArgument('pallet_inset_mm', default_value='0' if batch else '5',
                              choices=('0',) if batch else ('0', '5', '10'),
                              description='Extra planning margin at each edge of the pallet in mm'),
        OpaqueFunction(function=start),
    ])
