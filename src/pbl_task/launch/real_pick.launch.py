"""One target object on the real cell, with real.launch.py (perception:=true) running.

    ros2 launch pbl_task real_pick.launch.py target:=B6                 # go above it and back (no gripper)
    ros2 launch pbl_task real_pick.launch.py target:=B6 mode:=pick      # grasp, lift, put back (gripper:=dh)
    ros2 launch pbl_task real_pick.launch.py target:=B6 mode:=hover     # stop 2 cm over it and stay (measure)
    ros2 launch pbl_task real_pick.launch.py target:=B6 mode:=inspect   # grasp, show 2 views to the mast camera, put back
    ros2 launch pbl_task real_pick.launch.py mode:=pallet_check         # gripper over the pallet corners (check its place)
    ros2 launch pbl_task real_pick.launch.py mode:=unwind               # back to the scan pose from a wound-up arm
    ros2 launch pbl_task real_pick.launch.py mode:=load count:=3 labels:="B6=H,C3=F"   # load onto the pallet

Slow by default: velocity 0.15, straight moves 0.1. Keep a hand on the e-stop.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from pbl_cell.cell_layouts import VERTICAL_POSES
from pbl_task.real_pick import CABLE_RANGE


def generate_launch_description():
    arg = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='approach', choices=('approach', 'pick', 'hover', 'inspect', 'load', 'pallet_check', 'unwind')),
        DeclareLaunchArgument('count', default_value='1', description='mode load: objects to load this run'),
        DeclareLaunchArgument('cell_layout', default_value='current', choices=('current', *VERTICAL_POSES),
                              description='must match the physical cell and real.launch.py'),
        DeclareLaunchArgument('scan_pose', default_value='auto', choices=('auto', 'scan', 'scan_high', *VERTICAL_POSES),
                              description='pose used for detection and return above the table'),
        DeclareLaunchArgument('max_layers', default_value='0', description='mode load: pallet layer limit (0: unlimited)'),
        DeclareLaunchArgument('label', default_value='', description='mode load: label of objects not in labels (empty: N)'),
        DeclareLaunchArgument('labels', default_value='', description='mode load: per code, e.g. "B6=H,C3=F"'),
        DeclareLaunchArgument('reset_pallet', default_value='false',
                              description='mode load: forget the saved pallet (after emptying the real one)'),
        DeclareLaunchArgument('wrist_speed', default_value='0.8',
                              description='mode inspect: wrist_3 speed for the view turns (rad/s)'),
        DeclareLaunchArgument('views', default_value='-1', choices=('-1', '0', '1', '2', '3', '4'),
                              description='-1: two manual views or three for vertical sticker detection, 0: skip'),
        DeclareLaunchArgument('cable_range_deg', default_value=CABLE_RANGE,
                              description='six joint half-ranges from scan in degrees, shoulder pan through wrist 3'),
        DeclareLaunchArgument('cable_travel_deg', default_value='180.0',
                              description='maximum cumulative travel of any joint in one trajectory (degrees)'),
        DeclareLaunchArgument('view_hold', default_value='2.0',
                              description='mode inspect: seconds per view in front of the mast camera'),
        DeclareLaunchArgument('clearance', default_value='0.02',
                              description='mode hover: finger tips this far above the object top (m)'),
        DeclareLaunchArgument('full_open', default_value='true',
                              description='open the gripper fully before a pick and on release '
                                          '(false: object width + 8 mm each side, which packs the pallet tighter)'),
        DeclareLaunchArgument('refine', default_value='true',
                              description='before the grasp, detect the target again with the wrist camera '
                                          'straight over it and plan the grasp from that view'),
        DeclareLaunchArgument('refine_height', default_value='0.30',
                              description='refine: wrist camera this far above the object top (m)'),
        DeclareLaunchArgument('refine_match', default_value='0.05',
                              description='refine: the close detection must lie this close to the scan one (m)'),
        DeclareLaunchArgument('target', default_value='', description='catalog code, e.g. B6; empty: any'),
        DeclareLaunchArgument('hold', default_value='3.0', description='seconds above / holding the object'),
        DeclareLaunchArgument('velocity_scaling', default_value='0.15'),
        DeclareLaunchArgument('cartesian_scaling', default_value='0.1'),
        DeclareLaunchArgument('table_z', default_value='-0.015', description='real deck (no staging board)'),
        Node(package='pbl_task', executable='real_pick', output='screen', emulate_tty=True, parameters=[{
            'mode': arg('mode'),
            'target': ParameterValue(arg('target'), value_type=str),
            'hold': ParameterValue(arg('hold'), value_type=float),
            'clearance': ParameterValue(arg('clearance'), value_type=float),
            'full_open': ParameterValue(arg('full_open'), value_type=bool),
            'refine': ParameterValue(arg('refine'), value_type=bool),
            'refine_height': ParameterValue(arg('refine_height'), value_type=float),
            'refine_match': ParameterValue(arg('refine_match'), value_type=float),
            'view_hold': ParameterValue(arg('view_hold'), value_type=float),
            'inspect_views': ParameterValue(arg('views'), value_type=int),
            'wrist_speed': ParameterValue(arg('wrist_speed'), value_type=float),
            'cable_range_deg': ParameterValue(arg('cable_range_deg'), value_type=str),
            'cable_travel_deg': ParameterValue(arg('cable_travel_deg'), value_type=float),
            'count': ParameterValue(arg('count'), value_type=int),
            'cell_layout': arg('cell_layout'),
            'scan_pose': arg('scan_pose'),
            'max_layers': ParameterValue(arg('max_layers'), value_type=int),
            'label': ParameterValue(arg('label'), value_type=str),
            'labels': ParameterValue(arg('labels'), value_type=str),
            'reset_pallet': ParameterValue(arg('reset_pallet'), value_type=bool),
            'table_z': ParameterValue(arg('table_z'), value_type=float),
            'velocity_scaling': ParameterValue(arg('velocity_scaling'), value_type=float),
            'carry_scaling': ParameterValue(arg('cartesian_scaling'), value_type=float),
            'cartesian_scaling': ParameterValue(arg('cartesian_scaling'), value_type=float),
            'arm_action': '/scaled_joint_trajectory_controller/follow_joint_trajectory',
            'place': 'back',
            'read_labels': False,
            'wrist_labels': False,
            'startup_timeout': 60.0,
        }]),
    ])
