from setuptools import setup

package_name = 'pbl_task'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/models',
         ['../../docs/sticker-vision/hfn-20261217/sticker_hfn_release.zip']),
        ('share/' + package_name + '/launch', ['launch/sim_pick.launch.py', 'launch/real_pick.launch.py',
                                                'launch/real_vertical.launch.py', 'launch/real_front90.launch.py']),
    ],
    install_requires=['setuptools'],
    tests_require=['pytest'],
    zip_safe=True,
    maintainer='PBL team',
    maintainer_email='team@example.org',
    description='Task-level nodes: pick demo and, later, the full sequence',
    license='See bundled licenses',
    entry_points={
        'console_scripts': [
            'pick_demo = pbl_task.pick_demo:main',
            'real_pick = pbl_task.real_pick:main',
            'real_vertical = pbl_task.real_vertical:main',
            'real_feed = pbl_task.real_feed:main',
            'feed_panel = pbl_task.feed_panel:main',
            'jog = pbl_task.jog:main',
        ],
    },
)
