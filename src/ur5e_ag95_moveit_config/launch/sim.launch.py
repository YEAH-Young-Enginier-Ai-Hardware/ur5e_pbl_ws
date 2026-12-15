import os
from pathlib import Path

import yaml
from pbl_cell.cell_layouts import COMPACT_LAYOUTS, FRONT_INSPECTION_CENTRE, LAYOUTS, VERTICAL_POSES
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def move_group_environment():
    """Keep the Humble 2.5.10 controller plugin loaded until move_group exits."""
    # In this version the trajectory execution manager can destroy a callback
    # group after unloading the controller library (SIGSEGV on clean shutdown).
    # Limit the workaround to this simulator process and the tested binary.
    if os.environ.get('ROS_DISTRO') != 'humble' or os.environ.get('LD_PRELOAD'):
        return {}
    library = Path(get_package_prefix('moveit_simple_controller_manager')) / 'lib/libmoveit_simple_controller_manager.so'
    if (library.is_file() and library.resolve().name == 'libmoveit_simple_controller_manager.so.2.5.10'
            and not any(c in str(library) for c in (' ', ':'))):
        return {'LD_PRELOAD': str(library)}
    return {}


def start(context):
    root=Path(get_package_share_directory('ur5e_ag95_moveit_config'))
    config=root/'config'
    ur=Path(get_package_share_directory('ur_moveit_config'))
    def load(path):return yaml.safe_load(path.read_text())
    desc={'robot_description':(config/'robot.urdf').read_text()}
    semantic={'robot_description_semantic':(config/'robot.srdf').read_text()}
    kin={'robot_description_kinematics':{'ur_manipulator':{
        'kinematics_solver':'kdl_kinematics_plugin/KDLKinematicsPlugin',
        'kinematics_solver_timeout':0.08}}}
    ompl=load(Path(get_package_share_directory('moveit_configs_utils'))/'default_configs/ompl_planning.yaml')
    ompl.update(load(ur/'config/ompl_planning.yaml'))
    planning={'planning_pipelines':['ompl'],'default_planning_pipeline':'ompl','ompl':ompl}
    common=[desc,semantic,kin,planning,{'robot_description_planning':load(config/'limits.yaml')}]
    viewer=LaunchConfiguration('viewer').perform(context).lower()=='true'
    bridge = [
        os.environ.get('MUJOCO_PYTHON', '/home/taehyun/venvs/fr5_mujoco/bin/python'),
        str(root/'scripts/sim_bridge.py'),
        '--layout', LaunchConfiguration('layout'),
        '--seed', LaunchConfiguration('seed'),
        '--feed-set', LaunchConfiguration('feed_set'),
    ]
    layout = LaunchConfiguration('cell_layout').perform(context)
    trace = LaunchConfiguration('arm_trace').perform(context)
    if trace:
        bridge.extend(['--arm-trace', trace])
    pose = LaunchConfiguration('start_pose').perform(context)
    if pose == 'auto':
        pose = layout if layout in VERTICAL_POSES else 'scan'
    start = START_POSES[pose]
    if start:
        bridge.append('--start-joints=' + ','.join(str(v) for v in start))   # '=': values start with '-'
    if viewer:
        bridge.append('--viewer')
    if LaunchConfiguration('rgbd').perform(context).lower() != 'true':
        bridge.append('--no-rgbd')
    actions = [
        ExecuteProcess(cmd=bridge, output='screen',
            additional_env={'MUJOCO_GL': os.environ.get('MUJOCO_GL', 'egl'),
                            'PBL_CELL_LAYOUT': LaunchConfiguration('cell_layout').perform(context)}),
        Node(package='robot_state_publisher',executable='robot_state_publisher',parameters=[desc, {'publish_frequency': 100.0}]),
        Node(package='moveit_ros_move_group',executable='move_group',output='screen',
             additional_env=move_group_environment(),parameters=common+[{
            'moveit_controller_manager':'moveit_simple_controller_manager/MoveItSimpleControllerManager',
            'moveit_simple_controller_manager':load(config/'controllers.yaml'),
            'trajectory_execution.allowed_start_tolerance':0.035,
            'trajectory_execution.allowed_goal_duration_margin':2.5,
            # The simulator falls behind real time when the PC is busy (rendering,
            # other programs). Let a motion take up to 3x its planned time.
            'trajectory_execution.allowed_execution_duration_scaling':3.0,
            'publish_planning_scene':True,
            'publish_geometry_updates':True,
            'publish_state_updates':True,
            'publish_transforms_updates':True,
            'publish_robot_description_semantic':True}]),
        Node(package='rviz2',executable='rviz2',arguments=['-d',str(config/'sim.rviz')],
            parameters=common,condition=IfCondition(LaunchConfiguration('rviz')))]

    grasp_mode = LaunchConfiguration('anygrasp').perform(context)
    if grasp_mode != 'off':
        if LaunchConfiguration('rgbd').perform(context).lower() != 'true':
            raise ValueError('AnyGrasp requires the RGB-D stream (rgbd:=true)')
        actions.append(ExecuteProcess(
            cmd=[os.environ.get('ANYGRASP_PYTHON', '/usr/bin/python3'),
                 str(root/'scripts/anygrasp_node.py'), '--mode', grasp_mode,
                 '--sdk-dir', LaunchConfiguration('anygrasp_sdk_dir'),
                 '--checkpoint', LaunchConfiguration('anygrasp_checkpoint')],
            output='screen'))

    if LaunchConfiguration('perception').perform(context).lower() == 'true':
        if LaunchConfiguration('rgbd').perform(context).lower() != 'true':
            raise ValueError('Perception requires the RGB-D stream (rgbd:=true)')
        noise = LaunchConfiguration('depth_noise').perform(context).lower() == 'true'
        detector = LaunchConfiguration('detector').perform(context)
        camera_view = LaunchConfiguration('camera_view').perform(context).lower() == 'true'
        # Search the staging area of the chosen cell layout (plus 20 mm, as segmentation.Workspace).
        x0, x1, y0, y1 = LAYOUTS[layout]['staging']
        actions.append(Node(package='pbl_perception', executable='object_estimator', output='screen',
                            parameters=[{'sim_depth_noise': noise, 'detector': detector,
                                         'debug_image': camera_view,
                                         **({'front_zoom_point': list(FRONT_INSPECTION_CENTRE)}
                                            if layout in COMPACT_LAYOUTS else {}),
                                         'split_merged_tops': layout in COMPACT_LAYOUTS,
                                         'workspace': [x0 - .02, x1 + .02, y0 - .02, y1 + .02]}]))
        if camera_view:
            # Live camera with the last detection drawn on it | depth processing of that detection.
            # Second row: the fixed mast D435i with the sticker detections (label reading).
            actions.append(Node(package='rqt_image_view', executable='rqt_image_view',
                                arguments=['/pbl/perception/debug_image']))
    return actions


# Arm pose the simulation starts in. scan: the model's keyframe. vertical: pbl_task
# pick_demo SCAN_VERTICAL_JOINTS (another arm configuration; real_pick with
# scan_pose:=vertical centres its cable limits there and cannot start from scan).
START_POSES = {'scan': None, **VERTICAL_POSES}


def large_image_transport():
    """Fast DDS drops most best-effort images over 512 KB (see config/fastdds_large_images.xml)."""
    if 'FASTRTPS_DEFAULT_PROFILES_FILE' in os.environ or \
            os.environ.get('RMW_IMPLEMENTATION', 'rmw_fastrtps_cpp') != 'rmw_fastrtps_cpp':
        return []
    profile = Path(get_package_share_directory('ur5e_ag95_moveit_config'))/'config/fastdds_large_images.xml'
    return [SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', str(profile))]


def generate_launch_description():
    return LaunchDescription(large_image_transport() + [DeclareLaunchArgument('viewer',default_value='true'),
        DeclareLaunchArgument('rviz',default_value='true'),
        DeclareLaunchArgument('layout',default_value='basic',choices=('basic','table','random','feed')),
        DeclareLaunchArgument('seed',default_value='42'),
        DeclareLaunchArgument('arm_trace',default_value='',description='save the simulated arm trace to a new .npy file'),
        DeclareLaunchArgument('start_pose',default_value='auto',choices=('auto', *START_POSES),
                              description='arm pose at start (vertical: for scan_pose:=vertical)'),
        DeclareLaunchArgument('cell_layout',default_value='current',choices=tuple(LAYOUTS),
                              description='pallet and buffer positions (pbl_cell/scene.py LAYOUTS)'),
        DeclareLaunchArgument('feed_set',default_value='all',choices=('all','ag95'),
                              description='layout feed: all 18 objects, or those the AG95 can grasp (all 18 with the STL sizes)'),
        DeclareLaunchArgument('rgbd',default_value='true'),
        DeclareLaunchArgument('anygrasp', default_value='off', choices=('off', 'cloud', 'sdk')),
        DeclareLaunchArgument('anygrasp_sdk_dir', default_value=''),
        DeclareLaunchArgument('anygrasp_checkpoint', default_value=''),
        DeclareLaunchArgument('perception', default_value='false'),
        DeclareLaunchArgument('depth_noise', default_value='true'),
        DeclareLaunchArgument('detector', default_value='depth', choices=('depth', 'boxes')),
        DeclareLaunchArgument('camera_view', default_value='true',
                              description='with perception: window with the camera image and the CV processing'),
        OpaqueFunction(function=start)])
