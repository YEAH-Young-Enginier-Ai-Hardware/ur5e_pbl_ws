"""Offline checks. No ROS nodes, controller connections or simulated movement."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from geometry_msgs.msg import Pose, Transform
from moveit_msgs.msg import CollisionObject, PlanningScene
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from pbl_task import pick_demo as pd
from pbl_task.labels import depth_matches_edges
from pbl_task.real_pick import RealPick


def arm_fixture():
    # Skip the Node constructor and use the same pure checks as the controller.
    arm = RealPick.__new__(RealPick)
    arm.cell_layout = arm.scan_pose = 'vertical_compact'
    cell = pd.CELL_LAYOUTS[arm.cell_layout]
    arm.pallet_area, arm.areas = cell['pallet'], dict(cell['buffers'])
    arm.scan_joints = list(pd.SCAN_POSES[arm.scan_pose])
    arm.vertical = arm.check_cables = True
    arm.top_checked = True
    arm.mode = 'load'
    arm.declare_parameter = lambda _, default: SimpleNamespace(value=default)
    arm.wrist_speed = .8
    arm.configure_cables()
    arm.arm = lambda: list(arm.scan_joints)
    return arm


class TestVertical(unittest.TestCase):
    def setUp(self):
        self.arm = arm_fixture()

    def test_same_cable_reference_and_no_flips(self):
        arm = self.arm
        np.testing.assert_allclose(arm.cable_centre, pd.SCAN_POSES['vertical'])
        np.testing.assert_allclose(arm.in_cable_range(arm.scan_joints), arm.scan_joints)
        for idx, value in [(2, -.1), (4, .01), (4, -math.pi-.1)]:
            joints = list(arm.scan_joints)
            joints[idx] = value
            self.assertIsNone(arm.in_cable_range(joints))
        wrapped = list(arm.scan_joints)
        wrapped[5] += 2*math.pi
        np.testing.assert_allclose(arm.in_cable_range(wrapped), arm.scan_joints)

    def test_path_checks_all_waypoints_and_cumulative_turn(self):
        arm = self.arm
        def check(*rows):
            # Reverse the controller's joint ordering to catch positional indexing.
            path = JointTrajectory(joint_names=list(reversed(pd.ARM_JOINTS)),
                                   points=[JointTrajectoryPoint(positions=list(reversed(row))) for row in rows])
            arm.validate_arm_trajectory(path, 'test')
        start = arm.scan_joints
        check(start, arm.cable_centre.tolist())
        for idx, value, reason in [(2, -.01, 'vertical'), (4, .01, 'vertical'),
                                   (5, math.pi, 'range'), (1, math.nan, 'non-finite')]:
            mid = list(start)
            mid[idx] = value
            with self.assertRaisesRegex(pd.Failure, reason):
                check(start, mid, start)
        with self.assertRaisesRegex(pd.Failure, 'travel'):
            check(start, start[:5]+[start[5]+math.radians(100.)], start)

    def test_sweep_budget_and_order(self):
        for count in range(1, 5):
            for code in ('B6', 'C2', 'H2', 'H3'):
                first = pd.vertical_views(count, -1., code=code)
                last = pd.vertical_views(count, 1., code=code)
                self.assertEqual(len(first), count)
                np.testing.assert_allclose(first, last[::-1])
                self.assertTrue(np.all(abs(np.diff(first)) <= math.pi/2 + 1.e-9))
                for offset in (137., 141.):
                    turns = math.radians(offset) - first
                    self.assertTrue(np.all(abs(turns-self.arm.cable_centre[5]) < self.arm.cable_bounds[5]))
        self.assertEqual(len(pd.vertical_views(0, 0.)), 0)

    def test_compact_sim_shows_side_and_bottom_level_in_the_mast_camera(self):
        # The mast looks down 45 degrees. A horizontal line in its image
        # has constant (x-z)/(x+z) along the length of the held part.
        ray = np.array([1.084, 0., .501]) - pd.FRONT_INSPECTION_CENTRE
        a = math.radians(pd.FRONT_AZIMUTH)
        c, s = math.cos(a), math.sin(a)
        tilt = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ pd.tilt(pd.FRONT_TILT)
        x, _, z = (ray[:, None] + tilt[:, 2:3] * np.array([-.055, .055]))
        rows = 360 / math.tan(math.radians(21)) * (x-z) / (x+z)
        self.assertLess(abs(rows[1] - rows[0]), 1.)
        direction = ray / np.linalg.norm(ray)
        for yaw in pd.front_views(4, 0.):
            bottom, side_a, side_b = direction @ tilt @ pd.down(yaw)
            self.assertGreater(bottom, .70)
            self.assertGreater(max(abs(side_a), abs(side_b)), .60)
            self.assertLess(min(abs(side_a), abs(side_b)), .01)

    def test_compact_sim_quarter_turns_keep_one_continuous_wrist_branch(self):
        for count in range(1, 5):
            angles = pd.front_views(count, 1.)
            self.assertEqual(len(angles), count)
            np.testing.assert_allclose(angles, pd.front_views(count, -1.)[::-1])
            np.testing.assert_allclose(np.diff(angles), math.pi/2)
            for offset in (240., 247.):
                rolls = math.radians(offset) - angles
                self.assertTrue(np.all(abs(rolls-self.arm.cable_centre[5]) < self.arm.cable_bounds[5]))
        self.assertEqual(len(pd.front_views(0, 0.)), 0)

    def test_compact_sim_stops_on_label_and_leaves_from_inner_view(self):
        arm = self.arm
        arm.square_inspection, arm.auto_views, arm.inspect_views = True, False, 4
        arm.inspection_centre, arm.inspection_tilt = np.array(pd.FRONT_INSPECTION_CENTRE), np.eye(3)
        arm.speed = .3
        arm.solve_ik = lambda target, avoid, seed: seed
        arm.straight, arm.status = Mock(), Mock()
        grasp = SimpleNamespace(obj=SimpleNamespace(code='B4'), tcp_z=.03)
        for sign in (-1, 1):
            arm.arm = lambda: arm.scan_joints[:5] + [float(sign)]
            for labels, turns in [(['H'], [-1]), ([None, 'F'], [-1]), ([None]*4, [-1, -1, -1, 1])]:
                arm.checked_inspection_turn = Mock()
                arm.look_at_held = Mock(side_effect=labels)
                self.assertEqual(arm.vertical_inspection(grasp, None), labels[-1])
                self.assertEqual(arm.look_at_held.call_count, len(labels))
                steps = [call.args[0] for call in arm.checked_inspection_turn.call_args_list]
                np.testing.assert_allclose(steps, sign*np.array(turns)*math.pi/2)

    def test_auto_sort_roll_order_keeps_views_and_limits_the_longest_leg(self):
        arm = self.arm
        arm.direct_n = False
        arm.spot = Mock(return_value=SimpleNamespace(x=.365, y=.576, closing='y'))
        angles = pd.vertical_views(3, 0., code='B2')
        result = arm.sort_view_order(None, angles, 0.)
        np.testing.assert_allclose(result, angles[::-1])
        # From the recorded B2 grasp at 0 degrees to a Y release near +46.
        def legs(a):
            return np.abs(np.diff([0., *(138. - np.degrees(a)), 46.]))
        self.assertAlmostEqual(max(legs(angles)), 118.)
        self.assertAlmostEqual(max(legs(result)), 72.)
        self.assertLess(legs(result).sum(), legs(angles).sum())
        arm.spot.return_value.closing = 'x'
        np.testing.assert_allclose(arm.sort_view_order(None, angles, 0.), angles)

    def test_sort_previews_only_use_a_possible_destination(self):
        arm = self.arm
        arm.direct_n = True
        angles = pd.vertical_views(3, 0., code='B2')
        buffer = SimpleNamespace(x=.365, y=.576, closing='x')
        upper = SimpleNamespace(x=.510, y=.405, closing='y')
        arm.spot = Mock(side_effect=[buffer, upper])
        np.testing.assert_allclose(arm.sort_view_order(None, angles, 0.), angles[::-1])
        arm.spot.assert_called_with(None, 'pallet', label='N', upper=True)
        arm.spot.side_effect = [None, None]
        np.testing.assert_allclose(arm.sort_view_order(None, angles, 0.), angles)
        arm.spot.assert_called_with(None, 'pallet', label='N')

    def test_alternative_buffer_pick_must_reduce_roll_and_pass_preview(self):
        arm = self.arm
        old = arm.scan_joints[:5] + [math.radians(46.)]
        arm.arm = lambda: old[:5] + [math.radians(-62.)]
        obj = SimpleNamespace(shape='cylinder', code='C1', pose=Pose())
        obj.pose.position.x, obj.pose.position.y = .375, .580
        grasp = pd.Grasp(obj, math.pi/2, pd.gripper.angle_for_gap(.060), .03, old)
        spot = SimpleNamespace(x=.380, y=.330, closing='x')
        arm.solve_ik = Mock(return_value=old[:5] + [math.radians(-44.)])
        arm.measured_opening = Mock(return_value=.055)
        arm.plan_straight = Mock()
        arm.check_arm_path = Mock()
        arm.get_logger = Mock()
        self.assertIs(arm.aligned_buffer_grasp(grasp, spot), grasp)
        arm.solve_ik.assert_not_called()
        arm.measured_opening.return_value = .070
        alternative = arm.aligned_buffer_grasp(grasp, spot)
        self.assertEqual(alternative.yaw, math.pi)
        self.assertEqual(grasp.yaw, math.pi/2)
        self.assertIs(arm.plan_straight.call_args.args[1], True)
        arm.check_arm_path.assert_called_once()
        arm.check_arm_path.side_effect = pd.Failure('preview blocked')
        self.assertIs(arm.aligned_buffer_grasp(grasp, spot), grasp)
        arm.solve_ik.reset_mock()
        obj.shape = 'box'
        self.assertIs(arm.aligned_buffer_grasp(grasp, spot), grasp)
        arm.solve_ik.assert_not_called()

    def test_return_to_buffer_crosses_above_the_highest_part(self):
        arm = self.arm
        arm.pallet = SimpleNamespace(max_height=.190)
        arm.buffers = SimpleNamespace(max_height=.070)
        current = Transform()
        current.translation.x, current.translation.y, current.translation.z = .525, .330, .201
        current.rotation.w = 1.
        arm.tf = Mock()
        arm.tf.lookup_transform.return_value.transform = current
        above = pd.tool_pose(.263, .338, .138, math.pi/2)
        rise, across = arm.buffer_waypoints(above)
        np.testing.assert_allclose([rise.position.x, rise.position.y, rise.position.z], [.525, .330, .220])
        np.testing.assert_allclose([across.position.x, across.position.y, across.position.z], [.263, .338, .220])
        self.assertEqual(across.orientation, above.orientation)
        self.assertEqual(above.position.z, .138)
        current.translation.z = .251
        self.assertEqual(arm.buffer_waypoints(above), [across])
        arm.pallet.max_height = .090
        self.assertEqual(arm.buffer_waypoints(above), [])

    def test_failed_buffer_crossing_never_falls_back_to_low_joint_path(self):
        arm = self.arm
        arm.set_gripper = Mock()
        arm.speed = .2
        arm.move_to = Mock()
        arm.execute_straight = Mock()
        arm.buffer_waypoints = Mock(return_value=[pd.tool_pose(.263, .338, .220, math.pi/2)])
        arm.plan_straight = Mock(side_effect=pd.Failure('only 62% feasible'))
        arm.get_logger = Mock()
        obj = SimpleNamespace(code='B4', pose=Pose())
        obj.pose.position.x, obj.pose.position.y = .263, .338
        grasp = pd.Grasp(obj, math.pi/2, .1, .038, arm.scan_joints)
        with self.assertRaisesRegex(pd.BlockedBufferApproach, '62%'):
            arm.pick(grasp, from_buffer=True)
        self.assertTrue(arm.plan_straight.call_args.args[1])
        self.assertEqual(arm.plan_straight.call_args.kwargs['via'], arm.buffer_waypoints.return_value)
        arm.move_to.assert_not_called()
        arm.execute_straight.assert_not_called()
        arm.check_arm_path = Mock()
        arm.plan_straight.side_effect = [Mock(), pd.Failure('camera hits the stack')]
        with self.assertRaisesRegex(pd.BlockedBufferApproach, 'camera hits'):
            arm.pick(grasp, from_buffer=True)
        self.assertEqual(arm.plan_straight.call_args.kwargs['start'], arm.scan_joints)
        self.assertTrue(arm.plan_straight.call_args.args[1])
        arm.execute_straight.assert_not_called()
        arm.move_to.assert_not_called()

    def test_b4_repick_pad_clears_shorter_b5_in_both_buffers(self):
        for name in pd.COMPACT_LAYOUTS:
            zones = pd.CELL_LAYOUTS[name]['buffers']
            bounds = [op(a, b) for op, a, b in zip((min, max, min, max), zones['N'], zones['F'])]
            board = pd.Pallet(*bounds, top=0., max_layers=1, keep_grip=True, fill='rows', check_repick=True)
            for code in ('B4', 'B5'):
                item = pd.CATALOG[code]
                angle = pd.gripper.angle_for_gap(item.width + 2*pd.OPEN_MARGIN)
                tcp = item.height - .003 - pd.gripper.PAD_LENGTH + pd.gripper.tip_for_angle(
                    pd.gripper.angle_for_gap(item.width))
                slot = board.find(item.width, item.length, item.height, 'N', angle, tcp, region=zones['F'])
                self.assertIsNotNone(slot)
                board.add(code, 'N', slot, item.height)
            first, second = (p.placement for p in board.placed)
            self.assertEqual(first.closing, 'y')
            pad = pd.gripper.gap_for_angle(first.open_angle)/2 + pd.gripper.PAD_THICKNESS
            self.assertGreaterEqual(second.box[1] - first.y - pad, .003)

    def test_buffer_fingers_cover_the_sloped_link_and_near_edge_of_a_cell(self):
        # MuJoCo convex hull at a gap of 82 mm, 0/20/35/50 mm above TCP.
        opening = pd.gripper.angle_for_gap(.082)
        reach = pd.gripper.repick_reach(opening, np.array([0., .020, .035, .050]))
        self.assertTrue(np.all(reach >= [.0531, .0597, .0684, .0747]))
        board = pd.Pallet(0., .12, 0., .20, 0., max_layers=1, check_repick=True)
        board.height[board.PAD + 24, board.PAD + 12] = .070
        self.assertFalse(board.fingers_clear(.060, .063, .033, .033, 'y', 0., opening, .038))

    def test_two_widest_cylinders_fit_in_the_f_buffer(self):
        for name in pd.COMPACT_LAYOUTS:
            region = pd.CELL_LAYOUTS[name]['buffers']['F']
            board = pd.Pallet(*region, top=0., max_layers=1, keep_grip=True, fill='rows', check_repick=True)
            for n in range(2):
                slot = board.find(.08, .08, .045, 'N', 0., .009, 'cylinder', region=region)
                self.assertIsNotNone(slot)
                self.assertEqual(slot.closing, 'x')
                board.add(str(n), 'N', slot, .045, 'cylinder')

    def test_region_crop_preserves_candidate_locations_and_order(self):
        board = pd.Pallet(.180, .550, .300, .670, 0., max_layers=1, fill='rows')
        board.height[board.PAD+10:board.PAD+18, board.PAD+6:board.PAD+14] = .05
        board.layer[board.height > 0.] = 1
        for region in [(.180, .300, .300, .500), (.251, .548, .551, .668)]:
            x0, x1, y0, y1 = region
            hx, hy, m = .028, .038, board.MARGIN - 1.e-9
            full = board.candidates(hx, hy, 'N')
            expected = [row for row in full if x0+m <= row[1]-hx and row[1]+hx <= x1-m
                        and y0+m <= row[2]-hy and row[2]+hy <= y1-m]
            self.assertTrue(expected)
            self.assertEqual(board.candidates(hx, hy, 'N', region=region), expected)

    def test_background_sticker_edge_behind_held_object(self):
        centre = SimpleNamespace(position=SimpleNamespace(x=1106.5, y=289.0))
        box = SimpleNamespace(center=centre, size_x=54., size_y=21.)
        # Seed 7, B3 in the gripper in front of the H on B2_2.
        depth = np.full((720, 1280), 430, dtype=np.uint16)
        depth[279:300, 1131:1134] = 655
        self.assertFalse(depth_matches_edges(depth, box, .430))
        depth[279:300, 1131:1134] = 477   # still within the sticker diagonal
        self.assertTrue(depth_matches_edges(depth, box, .430))
        depth[279:300, 1131:1134] = 0     # missing depth is inconclusive
        self.assertTrue(depth_matches_edges(depth, box, .430))

    def test_preview_does_not_count_as_travel(self):
        arm = self.arm
        start = arm.scan_joints
        end = start[:5] + [start[5] + math.radians(35.)]
        path = JointTrajectory(joint_names=pd.ARM_JOINTS,
                               points=[JointTrajectoryPoint(positions=end),
                                       JointTrajectoryPoint(positions=start)])
        arm.check_arm_path(path, 'preview', start)
        self.assertEqual(arm.total_travel.sum(), 0.)
        for _ in range(2):
            arm.validate_arm_trajectory(path, 'turn')
        self.assertAlmostEqual(arm.total_travel[5], 140.)
        self.assertAlmostEqual(arm.peak_travel[5], 70.)

    def test_detector_and_explicit_view_count(self):
        arm = self.arm
        arm.auto_views, arm.inspect_views = True, 2
        arm.label_topic = '/test'
        arm.count_publishers = lambda _: 0
        self.assertEqual(arm.inspection_count(), 2)
        arm.count_publishers = lambda _: 1
        self.assertEqual(arm.inspection_count(), 3)
        arm.auto_views = False
        self.assertEqual(arm.inspection_count(), 2)
        arm.inspect_views = 0
        self.assertEqual(arm.inspection_count(), 0)

    def test_no_carry_for_blocked_descent(self):
        arm = self.arm
        arm.solve_ik = Mock(return_value=arm.scan_joints)
        arm.plan_straight = Mock(side_effect=pd.Failure('partial descent'))
        arm.carry_height = Mock(return_value=.18)
        arm.move_to = Mock()
        arm.straight = Mock()
        grasp = SimpleNamespace(obj=SimpleNamespace(code='B2'), tcp_z=.03)
        with self.assertRaises(pd.BlockedDescent):
            arm.put_down(grasp, (.605, .326), [math.pi/2, -math.pi/2], .025, 'pallet')
        self.assertEqual(arm.plan_straight.call_count, 2)
        arm.move_to.assert_not_called()
        arm.straight.assert_not_called()

    def test_sweep_rejected_before_tilt(self):
        arm = self.arm
        arm.inspect_views, arm.auto_views = 3, False
        arm.inspection_centre = np.array([.730, .190, .255])
        arm.inspection_tilt = np.eye(3)
        arm.solve_ik = Mock(return_value=arm.scan_joints[:5] + [math.radians(90.)])
        arm.move_to, arm.straight = Mock(), Mock()
        grasp = SimpleNamespace(obj=SimpleNamespace(code='B2'), tcp_z=.03)
        with self.assertRaisesRegex(pd.Failure, 'sweep'):
            arm.vertical_inspection(grasp, None)
        arm.move_to.assert_not_called()
        arm.straight.assert_not_called()

    def test_mismatched_scene_stops_before_moving(self):
        arm = self.arm
        arm.scene = Mock()
        arm.wait = Mock(return_value=SimpleNamespace(scene=SimpleNamespace(
            world=SimpleNamespace(collision_objects=[]))))
        with patch('time.monotonic', side_effect=[0., 16.]):
            with self.assertRaisesRegex(pd.Failure, 'MoveIt does not match'):
                arm.check_layout()

    def test_outside_override_cannot_bypass_scene_check(self):
        arm = self.arm
        arm.areas['F'] = pd.CELL_LAYOUTS['current']['buffers']['F']
        with self.assertRaisesRegex(pd.Failure, 'buffer_f packing area'):
            arm.check_layout()

    def test_surfaces_match_layout_height_and_orientation(self):
        for name in pd.COMPACT_LAYOUTS:
            arm = self.arm
            cell = pd.CELL_LAYOUTS[name]
            arm.cell_layout, arm.areas, arm.pallet_area = name, cell['buffers'], cell['pallet']
            arm.pallet = SimpleNamespace(top=.025)
            arm.scene = Mock()
            world = PlanningScene()
            for key, rect in [('staging', cell['staging']), ('pallet_deck', cell['pallet']),
                              ('buffer_n', arm.areas['N']), ('buffer_f', arm.areas['F'])]:
                x0, x1, y0, y1 = rect
                obj = CollisionObject(id=key)
                obj.header.frame_id = pd.WORLD
                top = arm.pallet.top if key == 'pallet_deck' else pd.TABLE_Z
                obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[x1-x0, y1-y0, .015])]
                pose = Pose()
                pose.position.x, pose.position.y = (x1+x0)/2, (y1+y0)/2
                pose.position.z = top-.0075
                obj.primitive_poses = [pose]
                world.world.collision_objects.append(obj)
            arm.wait = Mock(return_value=SimpleNamespace(scene=world))
            arm.check_layout()
            for bad_height, bad_orientation in ((.006, 0.), (0., .5)):
                pose.position.z = pd.TABLE_Z-.0075+bad_height
                pose.orientation.z = bad_orientation
                with patch('time.monotonic', side_effect=[0., 16.]):
                    with self.assertRaisesRegex(pd.Failure, 'buffer_f'):
                        arm.check_layout()

    def test_empty_scan_after_a_pick_is_checked_stationary(self):
        arm = self.arm
        arm.get_logger = Mock()
        arm.scan = Mock(return_value=[])
        arm.detect_here = Mock(return_value=['new part'])
        self.assertEqual(arm.scan_for_load(False), [])
        arm.detect_here.assert_not_called()
        self.assertEqual(arm.scan_for_load(True), ['new part'])
        arm.detect_here.assert_called_once_with(settle=1.)
        arm.detect_here.return_value = []
        with self.assertRaisesRegex(pd.Failure, 'unexpected empty'):
            arm.scan_for_load(True)
        self.assertEqual(arm.scan.call_count, 3)

    def test_short_inspection_does_not_turn_unseen_sticker_into_n(self):
        arm = self.arm
        arm.prelabel = Mock(return_value=None)
        arm.inspect_held = Mock(return_value=None)
        arm.auto_views = False
        grasp = SimpleNamespace(obj=SimpleNamespace(shape='box', code='B4'))
        for count, label in [(0, '?'), (1, '?'), (2, '?'), (3, 'N'), (4, 'N')]:
            arm.inspect_views = count
            self.assertEqual(arm.read_label(grasp, [])[0], label)
        arm.square_inspection = True
        for count, label in [(3, '?'), (4, 'N')]:
            arm.inspect_views = count
            self.assertEqual(arm.read_label(grasp, [])[0], label)
        arm.inspect_views = 1
        arm.inspect_held.return_value = 'F'
        self.assertEqual(arm.read_label(grasp, [])[0], 'F')

    def test_single_bottom_view_requires_top_and_no_side_faces(self):
        arm = pd.PickDemo.__new__(pd.PickDemo)
        arm.cell_layout = 'vertical_compact'
        arm.auto_views = arm.vertical = arm.top_checked = True
        arm.label_camera = Mock()
        arm.prelabel = Mock(return_value=None)
        arm.inspect_held = Mock(return_value=None)
        for code in ('C1', 'C2', 'C3', 'C4', 'H1'):
            self.assertEqual(arm.inspection_count(code), 1)
        for code in ('B1', 'B6', 'H2', 'H3'):
            self.assertEqual(arm.inspection_count(code), 3)
        arm.square_inspection = True
        for code in ('B1', 'B6', 'H2', 'H3'):
            self.assertEqual(arm.inspection_count(code), 4)
        for code in ('C1', 'C2', 'C3', 'C4', 'H1'):
            self.assertEqual(arm.inspection_count(code), 1)
        arm.square_inspection = False
        grasp = SimpleNamespace(obj=SimpleNamespace(shape='cylinder', code='C2'))
        self.assertEqual(arm.read_label(grasp, [])[0], 'N')
        arm.top_checked = False
        self.assertEqual(arm.inspection_count('C2'), 3)
        self.assertEqual(arm.read_label(grasp, [])[0], '?')


if __name__ == '__main__':
    unittest.main()
