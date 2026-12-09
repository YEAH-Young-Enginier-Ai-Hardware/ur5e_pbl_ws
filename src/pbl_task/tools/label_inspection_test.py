"""Experiment (2026-11-28): show each picked object to the fixed mast camera.

Run with the simulator up (perception on), e.g.
    ros2 launch ur5e_ag95_moveit_config sim.launch.py layout:=random seed:=1 perception:=true
    python3 src/pbl_task/tools/label_inspection_test.py /tmp/inspect 0.84,0,0.30

For every object it picks: tilt it 90 deg so its bottom faces the camera (the
side facing up is seen too), spin the last wrist joint 90/180/270 deg (each
side comes up in turn), go back the way it came, and place it in the bin.
Cylinders are put back, grasped again turned 90 deg and inspected again.
Saves the camera frames and prints the time of each step. Not part of the
pick demo yet; see docs/handover/HANDOVER.md 4.1 for the results.
"""
import math, sys, time
import numpy as np, cv2, rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import GetPlanningScene
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from pbl_perception.catalog import CATALOG
from pbl_task.pick_demo import APPROACH, Failure, Grasp, PickDemo, quaternion, tool_pose

OUT = sys.argv[1]
import os; os.makedirs(OUT, exist_ok=True)
CENTRE = np.array([float(v) for v in sys.argv[2].split(',')]) if len(sys.argv) > 2 else np.array([.70, 0., .22])
rclpy.init()
demo = PickDemo()
latest = {}
def on_image(m):
    latest['img'] = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)[..., ::-1].copy()
    latest['t'] = time.monotonic()
demo.create_subscription(Image, '/front_camera/camera/color/image_raw', on_image, qos_profile_sensor_data)

def snap(name):
    t = time.monotonic()
    while latest.get('t', 0) < t + .15:   # a frame taken after the arm stopped
        demo.pause(.05)
    cv2.imwrite(f'{OUT}/{name}.png', latest['img'])

def pose(rotation, position):
    p = Pose(); p.position.x, p.position.y, p.position.z = map(float, position)
    o = p.orientation; o.x, o.y, o.z, o.w = quaternion(rotation); return p

def down(yaw):  # columns: approach, closing, third (as tool_pose)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[0., c, s], [0., s, -c], [-1., 0., 0.]])

UPRIGHT = np.array([.50, .15, .38])
RY = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])   # turns the bottom (-Z) to face +X, the camera

def go(target, what, speed=.3):
    """Straight line first, joint-space plan if that fails."""
    try:
        demo.straight(target, True, what, speed, max_duration=8.)
    except Failure:
        joints = demo.solve_ik(target, True)
        if joints is None:
            raise Failure(f'{what}: no IK')
        demo.move_to(joints, what, speed)

def inspect(grasp, tag):
    obj = grasp.obj
    h = CATALOG[obj.code].height
    up = grasp.tcp_z - h / 2            # TCP above the object centre, along the object's up axis
    yaw = math.pi / 2                  # fingers close along world Y: tilting keeps them horizontal
    if abs(math.remainder(grasp.yaw - yaw, 2 * math.pi)) > math.pi / 2:
        yaw = -math.pi / 2
    times = {}
    t = time.monotonic()
    before = demo.arm()                 # upright, lifted: the way back
    # One tilted pose: the bottom faces the camera; the side facing up is seen too.
    go(pose(RY @ down(yaw), CENTRE + RY @ [0, 0, up]), 'tilt to inspection pose', .6); times['move'] = time.monotonic() - t
    t = time.monotonic()
    snap(f'{tag}_turn000')
    joints = demo.arm()
    for turn in (90, 180, 270):          # spin the last wrist joint: each side comes up in turn
        target = list(joints); target[5] += math.radians(turn)
        demo.move_to(target, f'turn {turn}', .8)
        snap(f'{tag}_turn{turn:03d}')
    times['turns'] = time.monotonic() - t
    t = time.monotonic()
    demo.move_to(joints, 'unwind wrist', .8)
    demo.move_to(before, 'back upright', .6)          # the way we came: always feasible
    times['back'] = time.monotonic() - t
    gap = demo.settled_opening()
    return times, gap

def object_position(name):
    req = GetPlanningScene.Request(); req.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
    res = demo.wait(demo.scene.call_async(req), 5., 'scene')
    for o in res.scene.world.collision_objects:
        if o.id == name:
            return np.array([o.pose.position.x, o.pose.position.y, o.pose.position.z]) if o.pose.position.z else \
                np.array([o.primitive_poses[0].position.x, o.primitive_poses[0].position.y, o.primitive_poses[0].position.z])

demo.wait_for_servers()
objects = demo.scan(3., 60.)
for n in range(6):
    grasp = demo.choose(objects)
    if grasp is None: break
    obj = grasp.obj
    start = time.monotonic()
    try:
        demo.pick(grasp)
        gap0 = demo.settled_opening()
        times, gap1 = inspect(grasp, f'{n}_{obj.code}')
        if obj.shape == 'cylinder':
            t = time.monotonic()
            demo.place(grasp, mode='back')            # put it down where it was
            yaw2 = grasp.yaw + math.pi / 2
            above = demo.solve_ik(tool_pose(obj.pose.position.x, obj.pose.position.y, grasp.tcp_z + APPROACH, yaw2), True)
            grasp = Grasp(obj, yaw2, grasp.open_angle, grasp.tcp_z, above)
            demo.pick(grasp)
            regrasp = time.monotonic() - t
            times2, _ = inspect(grasp, f'{n}_{obj.code}_regrasp')
            print(f'  regrasp {regrasp:.1f} s, second inspection {sum(times2.values()):.1f} s', flush=True)
        spot = demo.place(grasp)
    except Failure as e:
        print('FAILED', obj.code, e, flush=True); demo.skip(obj, str(e), permanent=True); demo.recover(grasp); objects = demo.scan(); continue
    print(f'{obj.code}: to pose {times["move"]:.1f} s, 4 views {times["turns"]:.1f} s, back {times["back"]:.1f} s, '
          f'finger gap {1000*gap0:.0f} -> {1000*gap1:.0f} mm, placed at {spot[0]:.3f},{spot[1]:.3f}, '
          f'total {time.monotonic()-start:.0f} s', flush=True)
    objects = demo.scan()
rclpy.shutdown()
