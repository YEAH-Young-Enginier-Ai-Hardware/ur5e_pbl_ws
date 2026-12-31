"""Real UR5e + AG95 cell: ur_robot_driver, MoveIt and the cell's collision boxes.

    ros2 launch ur5e_ag95_moveit_config real.launch.py
    ros2 launch ur5e_ag95_moveit_config real.launch.py driver:=false   # driver already running with this model
    ros2 launch ur5e_ag95_moveit_config real.launch.py driver:=false rviz:=false   # cameras etc. only

realsense2_camera must match the installed librealsense2. The apt
ros-humble-realsense2-camera 4.58 needs librealsense2 2.58 but 2.56 is
installed, so source ~/realsense_ws (4.56) before this workspace until
both apt packages are upgraded together.

The driver gets the combined model (urdf/ur5e_ag95_real.urdf.xacro: UR description
with the robot's own calibration, AG95, wrist D435i, table) so a single
robot_state_publisher publishes the whole TF tree. MoveIt uses the same model and
the same planning group names as simulation. The real B_A TCP is 25.1 mm longer.

hardware:=virtual keeps everything above and only swaps the UR driver, the AG95 driver
and the two RealSense nodes for MuJoCo (scripts/virtual_hardware.py, virtual_camera.py).
Start it through pbl_task virtual_cell.launch.py, which isolates the ROS domain.
"""
import os
import subprocess
from pathlib import Path

import yaml
from pbl_cell.cell_layouts import COMPACT_LAYOUTS, LAYOUTS, VERTICAL_POSES
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ur5e_ag95_moveit_config.move_group_env import move_group_environment

PACKAGE = 'ur5e_ag95_moveit_config'
XACRO = 'ur5e_ag95_real.urdf.xacro'


MUJOCO_PYTHON = os.environ.get('MUJOCO_PYTHON', '/home/taehyun/venvs/fr5_mujoco/bin/python')


def virtual_cell(arg, config, urdf):
    """Arguments shared by the virtual hardware and cameras. Refuses the operator's ROS domain."""
    domain = os.environ.get('ROS_DOMAIN_ID', '0')
    if domain in ('', '0') or os.environ.get('ROS_LOCALHOST_ONLY') != '1' or os.environ.get('PBL_VIRTUAL_CELL') != domain:
        raise RuntimeError('hardware:=virtual: use "ros2 launch pbl_task virtual_cell.launch.py" (isolated ROS domain)')
    if arg('cell_layout') != 'vertical_x340' or arg('gripper') != 'dh':
        raise ValueError('hardware:=virtual models cell_layout:=vertical_x340 with gripper:=dh')
    folder = Path(arg('virtual_dir')).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'robot.urdf').write_text(urdf)
    return ['--urdf', str(folder/'robot.urdf'), '--cameras', str(config/'real/cameras.yaml'),
            '--front-preview', str(config/'real/front_multi_preview.json'), '--seed', arg('virtual_seed')]


def start(context):
    root = Path(get_package_share_directory(PACKAGE))
    config = root/'config'
    ur = Path(get_package_share_directory('ur_moveit_config'))
    arg = lambda name: LaunchConfiguration(name).perform(context)
    kinematics_file = arg('kinematics_params_file') or str(config/'real/ur5e_kinematics.yaml')

    def load(path):
        return yaml.safe_load(Path(path).read_text())

    urdf = subprocess.run(
        ['xacro', str(root/'urdf'/XACRO), 'ur_type:=ur5e', 'name:=ur5e',
         f'kinematics_params:={kinematics_file}', f'robot_ip:={arg("robot_ip")}'],
        check=True, capture_output=True, text=True).stdout
    desc = {'robot_description': urdf}
    semantic = {'robot_description_semantic': (config/'real/robot.srdf').read_text()}
    kin = {'robot_description_kinematics': {'ur_manipulator': {
        'kinematics_solver': 'kdl_kinematics_plugin/KDLKinematicsPlugin',
        'kinematics_solver_timeout': 0.08}}}
    ompl = load(Path(get_package_share_directory('moveit_configs_utils'))/'default_configs/ompl_planning.yaml')
    ompl.update(load(ur/'config/ompl_planning.yaml'))
    planning = {'planning_pipelines': ['ompl'], 'default_planning_pipeline': 'ompl', 'ompl': ompl}
    common = [desc, semantic, kin, planning, {'robot_description_planning': load(config/'limits.yaml')}]

    actions = []
    virtual = arg('hardware') == 'virtual'
    if virtual:
        virtual_args = virtual_cell(arg, config, urdf)
        actions += [
            ExecuteProcess(cmd=[MUJOCO_PYTHON, str(root/'scripts/virtual_hardware.py'), *virtual_args,
                                '--lying', arg('virtual_lying'), '--supply',
                                *(['--auto-supply'] if arg('virtual_auto_supply').lower() == 'true' else []),
                                *(['--viewer'] if arg('virtual_viewer').lower() == 'true' else [])], output='screen'),
            # Default rate, as ur_control.launch.py: five times the TF starves the estimator.
            Node(package='robot_state_publisher', executable='robot_state_publisher', parameters=[desc])]
    layout = arg('cell_layout')
    x0, x1, y0, y1 = LAYOUTS[layout]['staging']
    cloud = arg('cloud_mode')
    calibration = arg('front_calibration')
    if cloud != 'off':
        if arg('cameras').lower() != 'true' or arg('perception').lower() != 'true':
            raise ValueError('cloud_mode requires cameras:=true perception:=true')
    if calibration or cloud == 'dual':
        from pbl_perception.front_calibration import load as load_calibration
        load_calibration(calibration)
    if arg('driver').lower() == 'true' and not virtual:
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(
                Path(get_package_share_directory('ur_robot_driver'))/'launch/ur_control.launch.py')),
            launch_arguments={
                'ur_type': 'ur5e',
                'robot_ip': arg('robot_ip'),
                'description_package': PACKAGE,
                'description_file': XACRO,
                'kinematics_params_file': kinematics_file,
                'launch_rviz': 'false',
            }.items()))

    if arg('cameras').lower() == 'true':
        cameras = load(config/'real/cameras.yaml')['cameras']
        # A single 1080p RGB message exceeds the default Fast DDS SHM segment.
        camera_env = {}
        if ('FASTRTPS_DEFAULT_PROFILES_FILE' not in os.environ and
                os.environ.get('RMW_IMPLEMENTATION', 'rmw_fastrtps_cpp') == 'rmw_fastrtps_cpp'):
            camera_env['FASTRTPS_DEFAULT_PROFILES_FILE'] = str(config/'fastdds_large_images.xml')
        if virtual:
            for name in cameras:
                actions.append(ExecuteProcess(
                    cmd=[MUJOCO_PYTHON, str(root/'scripts/virtual_camera.py'), '--camera', name, *virtual_args,
                         '--mount-error='+arg('virtual_mount_error'),
                         *([] if arg('virtual_noise').lower() == 'true' else ['--no-noise'])],
                    additional_env=dict(camera_env, MUJOCO_GL=os.environ.get('MUJOCO_GL', 'egl')), output='screen'))
        for cam in () if virtual else cameras.values():
            # Node name 'camera' under the namespace gives /<namespace>/camera/... topics
            # (as in the simulation); camera_name sets the TF frame prefix.
            actions.append(Node(
                package='realsense2_camera', executable='realsense2_camera_node',
                namespace=cam['namespace'], name='camera', output='screen',
                additional_env=camera_env,
                parameters=[{
                    'camera_name': cam['camera_name'],
                    'serial_no': cam['serial'],
                    'rgb_camera.color_profile': cam['color_profile'],
                    'depth_module.depth_profile': cam['depth_profile'],
                    'align_depth.enable': True,
                    'enable_gyro': False, 'enable_accel': False,
                    # The node opens both IR streams by default (848x480 at 30 fps); next to
                    # 15 fps depth they never deliver and spam "Frames didn't arrive". Unused.
                    'enable_infra1': False, 'enable_infra2': False,
                    # Set every start: the camera keeps option values across node restarts
                    # (a manual 20000 us exposure left over from a test made black tops read
                    # 16 mm low, 2026-12-11).
                    'depth_module.enable_auto_exposure': True,
                    'depth_module.emitter_enabled': 1,
                    'depth_module.laser_power': 150.0,
                    'pointcloud.enable': False,
                }]))
        camera_tf = ['python3', str(root/'scripts/camera_tf.py'), '--config', str(config/'real/cameras.yaml')]
        if calibration:
            camera_tf += ['--front-calibration', calibration]
        actions.append(ExecuteProcess(cmd=camera_tf, output='screen'))
        camera_view = arg('camera_view').lower() == 'true'
        if arg('perception').lower() == 'true':
            detector = 'green' if arg('green_screen').lower() == 'true' else 'depth'
            options = {}
            env = {}
            if cloud != 'off':
                detector = 'cad_wrist' if cloud == 'multi' else 'cad_' + cloud
                options['cad_green_screen'] = arg('green_screen').lower() == 'true'
                options['cad_local_floor'] = arg('cad_local_floor').lower() == 'true'
                env = dict(camera_env, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                if cloud == 'dual':
                    options['front_calibration'] = calibration
                if cloud == 'multi':
                    options['multiview_front'] = True
                    if calibration:
                        options['front_calibration'] = calibration
                    preview = arg('front_preview') or config/'real/front_multi_preview.json'
                    options['front_preview'] = str(Path(preview).expanduser().resolve())
                if virtual:
                    # Never mix virtual scans with the saved real ones.
                    options['cad_directory'] = str(Path(arg('virtual_dir')).expanduser()/'cad')
                    options['max_age'] = 6.     # s, a slow computer draws the still burst late
            # Virtual: the same node with its TF on a separate thread, see the script.
            estimator = (dict(executable='python3', arguments=[str(root/'scripts/virtual_estimator.py')]) if virtual
                         else dict(package='pbl_perception', executable='object_estimator'))
            actions.append(Node(**estimator, output='screen',
                                additional_env=env,
                                parameters=[{**options, 'sim_depth_noise': False, 'detector': detector,
                                             'debug_image': camera_view,
                                             'camera_overlay': arg('camera_overlay').lower() == 'true',
                                             'split_merged_tops': layout in COMPACT_LAYOUTS,
                                             # The depth edge filter can shrink the usable C1 top.
                                             'min_top_area': 0.0011,
                                             'workspace': [x0-.02, x1+.02, y0-.02, y1+.02],
                                             # The real deck carries no 15 mm staging board.
                                             'table_z': float(arg('table_z'))}]))
            if camera_view:
                # One window for both RGB cameras and the depth processing view.
                actions.append(Node(package='rqt_image_view', executable='rqt_image_view',
                                    arguments=['/pbl/perception/debug_image']))
        elif camera_view:
            # One window: every camera's colour and aligned depth tiled into /pbl/camera_grid.
            grid = ['python3', str(root/'scripts/camera_grid.py')]
            for key, cam in cameras.items():
                grid += ['--camera', f'{key}=/{cam["namespace"]}/camera']
            actions.append(ExecuteProcess(cmd=grid, output='screen'))
            actions.append(Node(package='rqt_image_view', executable='rqt_image_view',
                                name='camera_grid_view', arguments=['/pbl/camera_grid']))

    gripper = arg('gripper')
    scene_cmd = ['python3', str(root/'scripts/real_scene.py'), '--scene', str(config/'real/scene.yaml')]
    if layout in VERTICAL_POSES:
        scene_cmd += ['--cell-layout', layout, '--table-z', arg('table_z')]
    controllers = load(config/'real/controllers.yaml')
    if gripper == 'none':
        scene_cmd.append('--gripper-placeholder')
    else:
        # DH driver in /gripper (its own controller manager and standalone TF, kept out
        # of the cell's TF tree) + the bridge to the simulation's gripper interface.
        # The virtual hardware already speaks the DH driver's topics.
        actions += [] if virtual else [IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(
                Path(get_package_share_directory('dh_gripper_driver'))/'launch/dh_ag95_control.launch.py')),
            launch_arguments={
                'namespace': 'gripper',
                'com_port': arg('gripper_port'),
                'use_mock_hardware': 'true' if gripper == 'mock' else 'false',
                'force_multiplier': arg('gripper_force'),
                'gui': 'false',
            }.items())]
        actions.append(ExecuteProcess(cmd=['python3', str(root/'scripts/ag95_bridge.py'), '--ros-args',
                                           '-p', f"close_speed:={float(arg('gripper_close_speed'))}"],
                                      output='screen'))
        controllers['controller_names'].append('gripper_controller')
        controllers['gripper_controller'] = {
            'action_ns': 'follow_joint_trajectory', 'default': True, 'type': 'FollowJointTrajectory',
            'joints': ['ag95_left_outer_knuckle_joint']}
    actions.append(ExecuteProcess(cmd=scene_cmd, output='screen'))

    actions += [
        Node(package='moveit_ros_move_group', executable='move_group', output='screen',
             additional_env=move_group_environment(), parameters=common + [{
            'capabilities': 'pbl/LiftPreview',
            'moveit_controller_manager': 'moveit_simple_controller_manager/MoveItSimpleControllerManager',
            'moveit_simple_controller_manager': controllers,
            # Real hardware: tight start check, little slack on execution time.
            'trajectory_execution.allowed_start_tolerance': 0.01,
            'trajectory_execution.allowed_goal_duration_margin': 0.5,
            # The virtual arm falls behind the clock when the computer is busy.
            'trajectory_execution.allowed_execution_duration_scaling': 4. if virtual else 1.2,
            'publish_planning_scene': True,
            'publish_geometry_updates': True,
            'publish_state_updates': True,
            'publish_transforms_updates': True,
            'publish_robot_description_semantic': True}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', str(config/'sim.rviz')],
             parameters=common, condition=IfCondition(LaunchConfiguration('rviz'))),
    ]
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('cell_layout', default_value='current', choices=('current', *VERTICAL_POSES),
                              description='physical layout for MoveIt and the wrist perception region'),
        DeclareLaunchArgument('hardware', default_value='real', choices=('real', 'virtual'),
                              description='virtual: MuJoCo arm, AG95 and cameras, see virtual_cell.launch.py'),
        DeclareLaunchArgument('virtual_dir', default_value='~/.ros/pbl_virtual_cell'),
        DeclareLaunchArgument('virtual_seed', default_value='1'),
        DeclareLaunchArgument('virtual_lying', default_value='0.15'),
        DeclareLaunchArgument('virtual_auto_supply', default_value='true'),
        DeclareLaunchArgument('virtual_viewer', default_value='true'),
        DeclareLaunchArgument('virtual_noise', default_value='true'),
        DeclareLaunchArgument('virtual_mount_error', default_value='0,0,0,0,0,0'),
        DeclareLaunchArgument('robot_ip', default_value='192.168.0.2'),
        DeclareLaunchArgument('driver', default_value='true',
                              description='start ur_robot_driver with the combined model'),
        DeclareLaunchArgument('kinematics_params_file', default_value='',
                              description='UR calibration (default: config/real/ur5e_kinematics.yaml)'),
        DeclareLaunchArgument('gripper', default_value='none', choices=('none', 'dh', 'mock'),
                              description='dh: real AG95 (DH driver + bridge); mock: the DH driver with mock '
                                          'hardware; none: no gripper, the AG95 is shown open'),
        DeclareLaunchArgument('gripper_port', default_value='/dev/robot/dh_ag95_gripper',
                              description='AG95 USB-RS485 device (udev name, see src/ur5e_ros2/docs)'),
        DeclareLaunchArgument('gripper_close_speed', default_value='0',
                              description='AG95 closing ramp in the bridge, m/s of opening (0 = full gripper speed, '
                                          'default; a slow close tipped a standing B3)'),
        DeclareLaunchArgument('gripper_force', default_value='0.25',
                              description='AG95 force: register 20 + 80 * value (%); 0.25 = 40 %, the '
                                          'simulation holds 0.6 kg with about 40 N'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('cameras', default_value='true',
                              description='wrist and mast D435i (config/real/cameras.yaml)'),
        DeclareLaunchArgument('camera_view', default_value='true',
                              description='with cameras: one image window (all cameras, colour + depth; '
                                          'with perception:=true the perception window)'),
        DeclareLaunchArgument('camera_overlay', default_value='false', choices=('true', 'false'),
                              description='Draw debug overlays on the RGB camera images'),
        DeclareLaunchArgument('table_z', default_value='-0.015',
                              description='with perception: world Z of the surface the objects stand on (m). '
                                          'Real deck -0.015 (measured -0.0166 at the scan pose, 2026-12-11); '
                                          'the simulation has a staging board at 0'),
        DeclareLaunchArgument('perception', default_value='false',
                              description='with cameras: depth object estimator and its camera window'),
        DeclareLaunchArgument('front_preview', default_value='',
                              description='Override the installed 425 mm front alignment preview (multi only)'),
        DeclareLaunchArgument('cloud_mode', default_value='off', choices=('off', 'wrist', 'dual', 'multi'),
                              description='3D STL detection, optionally with green_screen:=true'),
        DeclareLaunchArgument('front_calibration', default_value='',
                              description='validated calibrate_front JSON required for dual mode'),
        DeclareLaunchArgument('green_screen', default_value='false', choices=('true', 'false'),
                              description='Use aligned RGB to exclude green cloth, including in CAD views'),
        DeclareLaunchArgument('cad_local_floor', default_value=LaunchConfiguration('green_screen'),
                              choices=('true', 'false'),
                              description='Measure CAD scan heights above each local floor (defaults to green_screen)'),
        OpaqueFunction(function=start)])
