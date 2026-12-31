"""Quarter-turn on an exposed support in the virtual restacking scene."""
from dataclasses import asdict, dataclass
import math

from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, RobotTrajectory
import numpy as np

from pbl_perception import side_box
from . import ba_tip, gripper, pick_demo as pd, real_vertical as rv, sim_restack as sr
from .packing import Placement
from .restack import TURN_RELEASE


@dataclass
class Plan:
    above: list
    grasp: pd.Grasp
    down: RobotTrajectory
    lift: RobotTrajectory
    rotate: RobotTrajectory
    lower: RobotTrajectory
    retreat: RobotTrajectory
    reset: RobotTrajectory
    body: CollisionObject


def _frames(step, width):
    """TCP X points horizontally. TCP Y holds the same pair of faces or ridges."""
    yaw = math.pi/2 if step.site.closing == 'y' else 0.
    item = step.turn.item
    if item.shape == 'hex':
        angles = [yaw + k*math.pi/3 for k in (2, 1, 0, 3, -1, -2)]
    else:
        if not math.isclose(width, item.along_closing, abs_tol=1e-6):
            yaw += math.pi/2
        angles = [yaw, yaw+math.pi]
    for angle in angles:
        c, s = math.cos(angle-math.pi/2), math.sin(angle-math.pi/2)
        for sign in (-1, 1):
            yield np.array([[c, -s*sign, 0.], [s, c*sign, 0.], [0., 0., sign]])


def _path(node, pose, start, name, payload=None):
    options = dict(payload=payload) if payload else dict(open_angle=gripper.OPEN_ANGLE)
    path = node.plan_straight(pose, True, name, start=start, max_duration=60., **options)
    node.check_arm_path(path.joint_trajectory, name, start)
    return path


def preview(node, step, supply):
    """Plan to contact, through the turn and back, without changing joint feedback."""
    entry = next(e for e in node.saved if e['name'] == step.name)
    p = Placement(**entry['placement'])
    turn = step.turn
    in_buffer = (getattr(node, 'competition', False) and entry.get('area') in ('F', 'N')
                 and step.site.layer == 1 and math.isclose(step.site.base, pd.TABLE_Z))
    if (entry['stl_pose'] != turn.source_pose or (entry.get('area') and not in_buffer)
            or any(step.name in e['placement']['on'] for e in node.saved)):
        raise sr.NoTransfer('source is not an exposed part in the expected pose')
    obj = supply(entry, p.x, p.y)
    if turn.transverse:
        obj.label = side_box.TURNED
    part = side_box.part_of(obj)
    if not math.isclose(part.length, turn.item.height, abs_tol=1e-6):
        raise sr.NoTransfer('grip axis inconsistent with turn')
    gap = node.expected_gap(obj)
    tcp = max(ba_tip.min_tcp_z(0.), part.height/2 - .010)
    yaw = math.pi/2 if (p.closing == 'y') != turn.transverse else 0.
    old = node.scene_object(entry['scene_id'], entry['shape'], p, entry['height'])
    body = node.scene_object(old.id, turn.item.shape, step.site, turn.item.height)
    remove = CollisionObject(id=old.id, operation=CollisionObject.REMOVE)
    errors = []
    try:
        rv.RealVertical.apply_objects(node, [remove])
        for angle in (yaw+math.pi, yaw):
            grasp = pd.Grasp(obj, angle, gripper.OPEN_ANGLE, pd.TABLE_Z+tcp, None)
            payload = rv.attachment(grasp), gripper.angle_for_gap(gap)
            z = max(.370, node.carry_height(grasp, 'pallet'),
                    p.base + max(part.height, turn.item.height) + pd.APPROACH)
            high = pd.tool_pose(p.x, p.y, z, angle)
            q = node.solve_ik(high, True)
            if q is None or abs(q[5]-node.arm()[5]) > math.radians(node.cable_travel):
                continue
            try:
                down = _path(node, pd.tool_pose(p.x, p.y, p.base+tcp, angle), q, 'turn pickup')
                node._check_strokes(obj.code, sr._end(down), [], (gap,))
                lift = _path(node, high, sr._end(down), 'turn lift', payload)
            except (pd.BlockedDescent, pd.PathRejected) as exc:
                errors.append(str(exc))
                continue
            for frame in _frames(step, part.width):
                # The attachment centre is offset from the TCP along its X axis.
                origin = np.array([p.x, p.y, z]) - frame[:, 0]*(tcp-part.height/2)
                try:
                    rotate = _path(node, pd.pose_of(frame, origin), sr._end(lift), 'turn', payload)
                    origin[2] = step.site.base + turn.item.height/2 + TURN_RELEASE
                    lower = _path(node, pd.pose_of(frame, origin), sr._end(rotate), 'turn lower', payload)
                    node._check_strokes(obj.code, sr._end(lower), [], (gap, .095))
                    rv.RealVertical.apply_objects(node, [body])
                    try:
                        origin[2] = z
                        retreat = _path(node, pd.pose_of(frame, origin), sr._end(lower), 'turn retreat')
                        reset = _path(node, high, sr._end(retreat), 'turn reset')
                    finally:
                        rv.RealVertical.apply_objects(node, [remove])
                    return Plan(q, grasp, down, lift, rotate, lower, retreat, reset, body)
                except (pd.BlockedDescent, pd.PathRejected) as exc:
                    errors.append(str(exc))
    finally:
        rv.RealVertical.apply_objects(node, [old])
    raise sr.NoTransfer(f'{step.name} turn rejected: {errors[:3]}')


def _verify(node, expected):
    request = pd.GetPlanningScene.Request()
    request.components.components = pd.PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
    scene = node.wait(node.scene.call_async(request), 5., 'turn verification').scene
    body = next((b for b in scene.world.collision_objects if b.id == expected.id), None)
    if not body or len(body.primitives) != 1 or len(body.primitive_poses) != 1:
        raise pd.Failure('missing reoriented object')
    pos = body.primitive_poses[0].position
    target = expected.primitive_poses[0].position
    if (body.primitives[0].type != expected.primitives[0].type
            or not np.allclose(body.primitives[0].dimensions, expected.primitives[0].dimensions)
            or any(abs(getattr(pos, a)+getattr(body.pose.position, a)-getattr(target, a)) > 1e-5
                   for a in 'xyz')):
        raise pd.Failure('reoriented object does not match planned pose')


def play(node, step, plan):
    entry = next(e for e in node.saved if e['name'] == step.name)
    item = step.turn.item
    node.status(f'자세 변경 {step.name} · {step.turn.source_pose} → {step.turn.target_pose} · 90°')
    node.virtual_gap = node.expected_gap(plan.grasp.obj)
    node.set_gripper(gripper.OPEN_ANGLE, 'open')
    node.move_to(plan.above, 'above '+step.name)
    node.apply_objects([CollisionObject(id=entry['scene_id'], operation=CollisionObject.REMOVE)])
    node.execute_straight(plan.down, 'turn pickup')
    node.set_gripper(0., 'grasp')
    node.active = step.site.x, step.site.y
    node.apply_objects([], [rv.attachment(plan.grasp)])
    node.execute_straight(plan.lift, 'turn lift')
    node.execute_straight(plan.rotate, 'turn')
    node.execute_straight(plan.lower, 'turn lower')
    node.set_gripper(gripper.OPEN_ANGLE, 'release')
    remove = CollisionObject(id=rv.HELD, operation=CollisionObject.REMOVE)
    node.apply_objects([], [AttachedCollisionObject(link_name=pd.TCP, object=remove)])
    node.apply_objects([remove, plan.body])
    node.active = None
    board = node.buffers if entry.get('area') else node.pallet
    board.remove(step.name)
    board.add(step.name, entry['label'], step.site, item.height, item.shape)
    entry.update(placement=asdict(step.site), shape=item.shape, height=item.height,
                 stl_pose=step.turn.target_pose)
    node.saved.remove(entry)
    node.saved.append(entry)
    node.save_pallet(node.saved)
    node.execute_straight(plan.retreat, 'turn retreat')
    node.execute_straight(plan.reset, 'turn reset')
    _verify(node, plan.body)
    node.status(f'재배치 완료 {step.name} · 자세 변경 확인')
