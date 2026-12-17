from glob import glob
from setuptools import setup

package_name = 'pbl_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/objects', sorted(glob('../../stl/objects/*.stl'))),
    ],
    install_requires=['setuptools'],
    extras_require={'cad': ['open3d>=0.18', 'scipy', 'reportlab']},
    zip_safe=False,
    maintainer='PBL team',
    maintainer_email='team@example.org',
    description='Object pose and size from YOLO boxes and aligned depth',
    license='See bundled licenses',
    entry_points={
        'console_scripts': [
            'calibrate_front = pbl_perception.front_calibration:main',
            'cad_replay = pbl_perception.cad_replay:main',
            'cad_viewer = pbl_perception.cad_viewer:main',
            'object_estimator = pbl_perception.object_node:main',
        ],
    },
)
