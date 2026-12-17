"""Read-only MoveIt geometry probe for a change of elbow posture.

No execution path. The real cable routing, loose objects and actual joint
speed near singularities cannot be assessed by this static model.
"""
import math

import numpy as np
from moveit_msgs.srv import GetPositionFK, GetStateValidity
from sensor_msgs.msg import JointState

from . import pick_demo as pd


def samples(points, step=math.radians(.5)):
    """Include endpoints, using raw angles so a long turn stays visible."""
    yield points[0]
    for a, b in zip(points, points[1:]):
        count = max(1, math.ceil(np.max(np.abs(b - a)) / step))
        yield from np.linspace(a, b, count+1)[1:]


def tcp_pose(node, start):
    fk = node.create_client(GetPositionFK, '/compute_fk')
    try:
        if not fk.wait_for_service(timeout_sec=3.):
            raise pd.Failure('no /compute_fk service')
        req = GetPositionFK.Request(fk_link_names=[pd.TCP])
        req.header.frame_id = pd.WORLD
        req.robot_state.is_diff = True
        req.robot_state.joint_state = JointState(name=pd.ARM_JOINTS, position=start.tolist())
        response = node.wait(fk.call_async(req), 3., 'entry FK')
        if response.error_code.val != pd.SUCCESS or not response.pose_stamped:
            raise pd.Failure('cannot get current TCP pose')
        return response.pose_stamped[0].pose
    finally:
        node.destroy_client(fk)


def preview_inspection_path(node, target, expected):
    """Query both empty-gripper Cartesian legs. Never return an executable trajectory."""
    if node.mode != 'inspection_path_preview' or node.enabled:
        raise pd.Failure('inspection path preview must be stationary')
    node.check_feedback()
    start = np.asarray(node.arm())
    if node.attached() or node.opening < .090 or not np.allclose(start, node.scan_joints, atol=.005, rtol=0.):
        raise pd.Failure('inspection path preview needs an open empty gripper at scan')
    home = tcp_pose(node, start)
    q = start.tolist()
    errors = []
    for name, pose, goal, returning in [('inspection entry', target, expected, False),
                                        ('return to scan', home, start, True)]:
        traj = node.plan_inspection_leg(pose, name, q, goal).joint_trajectory
        try:
            node.check_inspection_leg(traj, name, q, returning=returning)
        except pd.Failure as error:
            # Report both legs even when the outward path is outside the envelope.
            errors.append(str(error))
        if not traj.points or set(traj.joint_names) != set(pd.ARM_JOINTS):
            raise pd.Failure(f'{name}: invalid preview trajectory')
        indices = [traj.joint_names.index(j) for j in pd.ARM_JOINTS]
        if any(len(pt.positions) != len(indices) for pt in traj.points):
            raise pd.Failure(f'{name}: incomplete preview trajectory')
        rows = np.array([q]+[[pt.positions[i] for i in indices] for pt in traj.points])
        if not np.isfinite(rows).all() or not np.allclose(rows[-1], goal, atol=.005, rtol=0.):
            raise pd.Failure(f'{name}: preview endpoint mismatch')
        j4 = np.degrees(rows[:, 3])
        node.get_logger().info(f'PREVIEW ONLY {name}: J4 {j4.min():.2f} to {j4.max():.2f} deg, '
                               f'travel {np.abs(np.diff(j4)).sum():.2f} deg')
        q = rows[-1].tolist()
    node.check_feedback()
    if node.opening < .090 or not np.allclose(node.arm(), start, atol=.002, rtol=0.):
        raise pd.Failure('arm or gripper changed during preview, discard results')
    if errors:
        raise pd.Failure(' | '.join(errors))
    node.get_logger().info('Preview only. No motion commanded. External wiring is not modeled.')


def preview_entry(node):
    """Sample an initial lift and raw joint interpolation without sending goals."""
    log = node.get_logger()
    start, target = np.asarray(node.arm()), np.asarray(node.scan_joints)
    log.info(f'PREVIEW ONLY. Current joints {np.degrees(start).round(1).tolist()} deg, '
             f'scan {np.degrees(target).round(1).tolist()} deg')
    issues = node.posture_issues(start)
    if issues:
        log.warning('Motion blocked: ' + ', '.join(issues))
    if not node.validity.wait_for_service(timeout_sec=3.):
        raise pd.Failure('no /check_state_validity service')
    pose = tcp_pose(node, start)
    log.info(f'TCP {1000*pose.position.z:.1f} mm in world, '
             f'{1000*(pose.position.z-pd.TABLE_Z):.1f} mm above supply')
    points = [start]
    if pose.position.z < .25:
        pose.position.z = .25
        lift = node.plan_straight(pose, True, 'virtual lift', start=start.tolist()).joint_trajectory
        indices = [lift.joint_names.index(name) for name in pd.ARM_JOINTS]
        points.extend(np.array([pt.positions[j] for j in indices]) for pt in lift.points)
    points.append(target)
    travel = np.degrees(np.abs(np.diff(points, axis=0)).sum(axis=0))
    log.info(f'Candidate joint travel {travel.round(1).tolist()} deg')
    if travel.max() > node.cable_travel:
        log.warning(f'Candidate exceeds {node.cable_travel:g}° single-path travel limit')
    if start[2] * target[2] <= 0.:
        log.warning('Elbow crosses J3 = 0° (singularity region)')
    request = GetStateValidity.Request()
    request.robot_state.is_diff = True
    for count, q in enumerate(samples(points), 1):
        request.robot_state.joint_state = JointState(name=pd.ARM_JOINTS, position=q.tolist())
        response = node.wait(node.validity.call_async(request), 3., 'geometry sample')
        if not response.valid:
            pairs = sorted({f'{c.contact_body_1}/{c.contact_body_2}' for c in response.contacts})
            raise pd.Failure(f'preview invalid at sample {count}: {pairs or "no contact details"}')
    node.check_signals()
    if np.max(np.abs(np.asarray(node.arm())-start)) > .002 or node.opening < .090:
        raise pd.Failure('arm or gripper changed during preview, discard results')
    log.info(f'{count} samples without modeled collision. No commands sent. '
             'This does not clear the arm for motion or verify cable clearance.')
