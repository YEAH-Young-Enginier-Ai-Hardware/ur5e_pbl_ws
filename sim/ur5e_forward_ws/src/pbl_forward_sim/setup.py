from setuptools import setup

name = 'pbl_forward_sim'
setup(
    name=name,
    version='0.1.0',
    packages=[name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml']),
        ('share/' + name + '/launch', ['launch/forward_pick.launch.py', 'launch/maximize.launch.py']),
    ],
    install_requires=['setuptools'],
    entry_points={'console_scripts': [
        'forward_pick = pbl_forward_sim.forward_pick:main',
        'capacity_estimator = pbl_forward_sim.sim_runtime:estimate',
        'capacity_pick = pbl_forward_sim.capacity_pick:main',
    ]},
)
