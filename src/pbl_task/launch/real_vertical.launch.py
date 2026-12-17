"""Upright UR5e task. Start real.launch.py separately with the same cell_layout."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from pbl_task.real_vertical import ARM, INSPECTION_CHOICES, LAYOUTS, SPEEDS, RealVertical
from pbl_task.wrist_scan import VIEWS


def generate_launch_description():
    declarations = []
    params = {}

    def option(name, default, description, choices=None, key=None):
        declarations.append(DeclareLaunchArgument(
            name, default_value=str(default).lower() if isinstance(default, bool) else str(default),
            choices=choices, description=description))
        params[key or name] = ParameterValue(LaunchConfiguration(name), value_type=type(default))

    option('cell_layout', 'vertical_x340', 'Must match real.launch.py and the physical pallet', LAYOUTS)
    option('mode', 'check', 'check and all preview modes send no motion commands', RealVertical.MODES)
    option('scan_pose', 'auto', 'Wrist view for mode:=scan only. Stop here after one detection.',
           ('auto', *VIEWS), 'observation_pose')
    option('execute', False, 'Require explicit opt-in for all movement', ('true', 'false'))
    option('target', '', 'Catalog code, empty selects a graspable object')
    option('count', 1, 'Objects per load run')
    option('max_layers', 1, 'Positive layer limit, increase after validating placement')
    option('drop_region', '', 'Optional first-layer bounds in metres: xmin,xmax,ymin,ymax')
    option('reset_pallet', False, 'Only in check mode after physically clearing the pallet and gripper')
    option('label', '?', 'Manual default. Unknown means deck only and no stacking above', ('?', 'H', 'F', 'N'))
    option('labels', '', 'Manual labels by code, e.g. B6=H,C3=F')
    option('detector', False, 'In load mode use wrist and mast sticker detections')
    option('show_before_load', False, 'Show the part to the fixed camera before loading it as unknown (?)',
           ('true', 'false'))
    option('inspection_pose', 'front', 'front (52 deg), bottom90 (C3), front90 (simulation pose) or oblique',
           INSPECTION_CHOICES)
    option('views', -1, 'Inspection views: automatic or 1-3', ('-1', '1', '2', '3'), 'inspect_views')
    option('table_z', -.015, 'Measured supply surface in world (m), must match real.launch.py')
    option('inspection_scaling', SPEEDS['standard'][2],
           'Front90 velocity scaling, capped by Cartesian scaling and 0.08')
    option('view_hold', 2., 'Seconds to hold the part in front of the camera')
    option('velocity_scaling', .10, 'Joint-space scaling, up to 0.15')
    option('cartesian_scaling', .08, 'Cartesian scaling, up to 0.10')
    params.update({
        'carry_scaling': params['cartesian_scaling'],
        'arm_action': f'/{ARM}/follow_joint_trajectory',
        'wrist_speed': .4,
        'read_labels': False, 'wrist_labels': False,
        'full_open': True, 'refine': True, 'refine_match': .02,
        'startup_timeout': 30.,
    })
    return LaunchDescription(declarations + [
        Node(package='pbl_task', executable='real_vertical', output='screen', emulate_tty=True,
             parameters=[params])])
