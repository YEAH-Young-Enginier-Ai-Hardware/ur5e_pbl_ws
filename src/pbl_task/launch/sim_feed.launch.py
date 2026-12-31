"""Plan-only real-cell digital replay. No driver, controller or physical sensor."""
import os
from pathlib import Path
import subprocess

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ur5e_ag95_moveit_config.move_group_env import move_group_environment


def start(context):
    root = Path(get_package_share_directory('ur5e_ag95_moveit_config'))
    config = root / 'config'
    ur = Path(get_package_share_directory('ur_moveit_config'))
    rviz = LaunchConfiguration('rviz').perform(context) == 'true'
    model = subprocess.run([
        'xacro', str(root/'urdf/ur5e_ag95_real.urdf.xacro'), 'ur_type:=ur5e', 'name:=ur5e',
        f'kinematics_params:={config}/real/ur5e_kinematics.yaml', 'robot_ip:=127.0.0.1'],
        check=True, text=True, stdout=subprocess.PIPE).stdout
    desc = {'robot_description': model}
    defaults = Path(get_package_share_directory('moveit_configs_utils'))/'default_configs/ompl_planning.yaml'
    ompl = yaml.safe_load(defaults.read_text())
    ompl.update(yaml.safe_load((ur/'config/ompl_planning.yaml').read_text()))
    common = [desc, {
        'robot_description_semantic': (config/'real/robot.srdf').read_text(),
        'robot_description_kinematics': {'ur_manipulator': {
            'kinematics_solver': 'kdl_kinematics_plugin/KDLKinematicsPlugin',
            'kinematics_solver_timeout': .08}},
        'planning_pipelines': ['ompl'], 'default_planning_pipeline': 'ompl', 'ompl': ompl,
        'robot_description_planning': yaml.safe_load((config/'limits.yaml').read_text())}]
    # Isolate even the simulated joint states from the operator's ROS domain.
    domain = str(60 + int.from_bytes(os.urandom(2), "big") % 40)
    # Concurrent headless trials must never share a MoveIt scene.
    slot = os.getenv('PBL_SIM_FEED_SLOT')
    if slot is not None:
        if not slot.isdecimal() or int(slot) >= 40:
            raise ValueError('simulation slot must be in 0..39')
        domain = str(60 + int(slot))
        if domain == os.getenv('ROS_DOMAIN_ID'):
            raise ValueError('simulation slot matches the caller ROS domain')
    elif domain == os.getenv('ROS_DOMAIN_ID'):
        domain = '59'
    actions = [
        SetEnvironmentVariable('ROS_DOMAIN_ID', domain),
        SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '1'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[desc, {'publish_frequency': 100.}]),
        Node(package='moveit_ros_move_group', executable='move_group', output='screen',
             additional_env=move_group_environment(), parameters=common + [{
                 'capabilities': 'pbl/LiftPreview',
                 'allow_trajectory_execution': False, 'publish_planning_scene': True,
                 'publish_geometry_updates': True, 'publish_state_updates': True,
                 'publish_transforms_updates': True, 'publish_robot_description_semantic': True}]),
        ExecuteProcess(cmd=['python3', str(root/'scripts/real_scene.py'), '--scene',
                            str(config/'real/scene.yaml'), '--cell-layout', 'vertical_x340',
                            '--table-z', '-0.015'], output='screen')]
    cameras = yaml.safe_load((config/'real/cameras.yaml').read_text())['cameras']
    for camera in cameras.values():
        pose = camera['optical_pose']
        args = ['--frame-id', camera['parent'], '--child-frame-id', camera['camera_name'] + '_color_optical_frame']
        for name, value in zip(('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'), pose['xyz'] + pose['quat_xyzw']):
            args.extend(['--' + name, str(value)])
        actions.append(Node(package='tf2_ros', executable='static_transform_publisher', arguments=args))
    if rviz:
        view = Path(get_package_share_directory('pbl_task'))/'scenarios/sim_feed.rviz'
        actions.append(Node(package='rviz2', executable='rviz2', arguments=['-d', str(view)],
                            parameters=common, on_exit=Shutdown()))
    actions.append(Node(package='pbl_task', executable='sim_feed', output='screen',
                        additional_env={'PBL_SIM_FEED_DOMAIN': domain},
                        arguments=['--mode', LaunchConfiguration('mode'), '--rate', LaunchConfiguration('rate'),
                                   '--scenario', LaunchConfiguration('scenario'),
                                   '--labels', LaunchConfiguration('labels'),
                                   '--seed', LaunchConfiguration('seed'),
                                   '--column-mm', LaunchConfiguration('column_mm'),
                                   '--buffer-mm', LaunchConfiguration('buffer_mm'),
                                   *(['--keep'] if rviz else [])], on_exit=Shutdown()))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('scenario', default_value='dec19', choices=['dec19', 'dec28', 'competition']),
        DeclareLaunchArgument('mode', default_value='resume', choices=['resume', 'baseline', 'full', 'reach']),
        DeclareLaunchArgument('labels', default_value='auto', choices=['auto', 'corrected', 'recorded'],
                              description='auto uses confirmed labels only for dec19 resume and baseline'),
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('seed', default_value='0', description='Seed for competition supply order or dec28 XY offsets'),
        DeclareLaunchArgument('column_mm', default_value='0', description='Per-stack XY error bound (0..3 mm)'),
        DeclareLaunchArgument('buffer_mm', default_value='0', description='Per-buffer-item XY error bound (0..3 mm)'),
        DeclareLaunchArgument('rate', default_value='8', description='Playback speed, 0 for endpoints only'),
        OpaqueFunction(function=start)])
