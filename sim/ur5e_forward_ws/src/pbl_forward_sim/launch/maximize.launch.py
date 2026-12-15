"""Local simulation with a finite supply and route-aware pallet loading."""
import os
from pathlib import Path
import runpy

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo,
                            OpaqueFunction, RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit, OnProcessIO
from launch.events import Shutdown
from launch_ros.actions import Node
from pbl_cell.cell_layouts import LAYOUTS
from pbl_forward_sim.capacity_layout import CELL, PALLET_MODES, check_session, check_limit, choose_layout
from pbl_forward_sim.forward_pick import CENTRE


def start(context):
    check_session()
    args = context.launch_configurations
    limit, mode, seed = check_limit(args['limit']), args['pallet'], int(args['seed'])
    choice = choose_layout(mode)
    camera = args['camera_view'] == 'true'
    # Use the installed simulator's MoveIt parameters, state publisher and RViz.
    # Replace only its first action (the separate MuJoCo bridge process).
    args.update(cell_layout=CELL, start_pose=CELL, layout='feed', feed_set='all',
                rgbd='true', perception='false', anygrasp='off')
    sim = Path(get_package_share_directory('ur5e_ag95_moveit_config'))/'launch/sim.launch.py'
    launch = runpy.run_path(str(sim))
    actions = launch['start'](context)
    if type(actions[0]) is not ExecuteProcess:
        raise RuntimeError('Unrecognised simulator launch structure')
    command = [os.environ['MUJOCO_PYTHON'], '-m', 'pbl_forward_sim.capacity_bridge',
               '--limit', str(limit), '--pallet', mode, '--seed', str(seed)]
    if args['arm_trace']:
        command.extend(['--trace', args['arm_trace']])
    if args['viewer'] == 'true':
        command.append('--viewer')
    actions[0] = ExecuteProcess(cmd=command, output='screen')
    x0, x1, y0, y1 = LAYOUTS[CELL]['staging']
    actions.append(Node(
        package='pbl_forward_sim', executable='capacity_estimator', output='screen',
        parameters=[{'sim_depth_noise': True, 'detector': 'depth', 'debug_image': camera,
                     'max_age': 3.5, 'front_zoom_point': list(CENTRE),
                     'split_merged_tops': True, 'workspace': [x0-.02, x1+.02, y0-.02, y1+.02]}]))
    if camera:
        actions.append(Node(package='rqt_image_view', executable='rqt_image_view',
                            arguments=['/pbl/perception/debug_image']))
    task = Node(
        package='pbl_forward_sim', executable='capacity_pick', output='screen', emulate_tty=True,
        parameters=[{'cell_layout': CELL, 'scan_pose': CELL, 'flow': 'sort', 'place': 'pallet',
                     'pallet': list(choice.rect), 'total_objects': limit, 'max_picks': limit,
                     'read_labels': True, 'inspect_views': -1, 'square_inspection': True,
                     'direct_n': False, 'inspection_centre': list(CENTRE),
                     'inspection_tilt': 90., 'inspection_azimuth': 0.}])
    if args['shutdown_when_done'] == 'true':
        # End a headless recording even if ROS teardown of the task node
        # stalls. Keep the exit handler as a fallback for abnormal exits.
        requested = False

        def stop(event, *_):
            nonlocal requested
            if not requested:
                requested = True
                return [EmitEvent(event=Shutdown(reason='capacity run finished'))]
            return []

        def done(event):
            if b'CAPACITY_FINISHED' in event.text:
                return [TimerAction(period=4., actions=[OpaqueFunction(function=stop)])]
            return []

        actions.append(RegisterEventHandler(OnProcessIO(target_action=task, on_stdout=done, on_stderr=done)))
        actions.append(RegisterEventHandler(OnProcessExit(target_action=task, on_exit=stop)))
    return [*launch['large_image_transport'](), LogInfo(msg=f'Supply up to {limit} | pallet {mode} {choice.rect} | '
                        f'upright probes {choice.reachable}/{choice.probes}'), *actions, task]


def generate_launch_description():
    switch = ('true', 'false')
    return LaunchDescription([
        DeclareLaunchArgument('limit', default_value='30', description='Supply ceiling, 1 to 30'),
        DeclareLaunchArgument('seed', default_value='13'),
        DeclareLaunchArgument('pallet', default_value='auto', choices=PALLET_MODES),
        DeclareLaunchArgument('viewer', default_value='true', choices=switch),
        DeclareLaunchArgument('camera_view', default_value='true', choices=switch),
        DeclareLaunchArgument('rviz', default_value='false', choices=switch),
        DeclareLaunchArgument('shutdown_when_done', default_value='false', choices=switch),
        DeclareLaunchArgument('arm_trace', default_value='', description='New .npy path for J1..J6'),
        OpaqueFunction(function=start),
    ])
