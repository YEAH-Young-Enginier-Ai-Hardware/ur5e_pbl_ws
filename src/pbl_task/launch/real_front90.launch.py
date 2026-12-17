"""C3 in the first forward simulation view, using the real vertical task."""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression

from pbl_task.real_vertical import SPEEDS


def generate_launch_description():
    mode = LaunchConfiguration('mode')
    profile = LaunchConfiguration('speed')

    def scale(index):
        return PythonExpression([str(SPEEDS['fast'][index]), " if '", profile, "' == 'fast' else ",
                                 str(SPEEDS['standard'][index])])

    task = PythonLaunchDescriptionSource(str(Path(__file__).with_name('real_vertical.launch.py')))
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='inspection_preview',
                              choices=['inspection_preview', 'inspection_path_preview', 'inspect', 'load']),
        DeclareLaunchArgument('execute', default_value='false', choices=['false', 'true']),
        DeclareLaunchArgument('speed', default_value='standard', choices=list(SPEEDS)),
        DeclareLaunchArgument('velocity_scaling', default_value=scale(0)),
        DeclareLaunchArgument('cartesian_scaling', default_value=scale(1)),
        DeclareLaunchArgument('inspection_scaling', default_value=scale(2),
                              description='Front90 entry and return speed scaling, up to 0.08'),
        DeclareLaunchArgument('view_hold', default_value='0.8', description='Camera dwell in seconds'),
        IncludeLaunchDescription(task, launch_arguments={
            'mode': mode, 'execute': LaunchConfiguration('execute'),
            'velocity_scaling': LaunchConfiguration('velocity_scaling'),
            'cartesian_scaling': LaunchConfiguration('cartesian_scaling'),
            'inspection_scaling': LaunchConfiguration('inspection_scaling'),
            'view_hold': LaunchConfiguration('view_hold'),
            'cell_layout': 'vertical_x340', 'target': 'C3', 'inspection_pose': 'front90',
            'views': '1', 'count': '1', 'max_layers': '1',
            'detector': 'false', 'label': '?', 'labels': '',
            'show_before_load': PythonExpression(["'true' if '", mode, "' == 'load' else 'false'"]),
        }.items()),
    ])
