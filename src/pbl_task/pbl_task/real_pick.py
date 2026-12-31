"""Real cell: detect from the scan pose and go for one target object.

    mode:=approach  move the gripper above the target (APPROACH m over the grasp pose),
                    hold there, return to the scan pose. No descent and no gripper needed:
                    checks that the detection lines up with the robot.
    mode:=pick      open, descend, close, check the finger gap, lift, hold, put it back
                    where it was, return to the scan pose (needs the gripper, gripper:=dh).
    mode:=inspect   pick, then show it to the fixed (mast) camera like the simulation:
                    tilted at the inspection point, bottom first, then a quarter turn
                    for the second view by default, back, put it down where it was. With a
                    sticker detector publishing on `label_topic` the label is read (H, F,
                    ? or N); without one each view is just held for `view_hold` s (e.g.
                    for taking training images). Needs the gripper (gripper:=dh).
    mode:=load      load `count` objects onto the pallet, one after the other: scan, pick
                    (H first, then N, ?, F; tallest first), show it to the fixed camera
                    like mode:=inspect (views > 0; views:=0 skips it), read the label
                    there if a sticker detector runs, otherwise take it from `labels`
                    ("B6=H,C3=F") or `label` (default N), and put it where the packing
                    planner says (pallet rules: H on the deck, nothing on F). Each placed
                    object is added to MoveIt's scene, and the pallet is saved to
                    `pallet_state` so the next run goes on stacking (reset_pallet:=true
                    after emptying the real pallet).
    mode:=unwind    bring the arm back to the scan pose from a wound-up configuration (e.g. a
                    flipped wrist left by a placement next to the base, which MoveIt then
                    cannot plan back from in one go): rise, raise the arm upright, set the
                    wrist joints to the scan values, then the scan pose. The vertical scans do not
                    perform this detour automatically on a failed return.
    mode:=pallet_check  hold the gripper 5 cm above the pallet's four corners and centre,
                    to check by eye that the real pallet stands where the planner thinks.
    mode:=hover     move down until the finger tips are `clearance` (default 0.02 m) above
                    the object's top, centred on the detected position, and STAY there
                    (the node ends, the arm does not return). For measuring by hand how far
                    the gripper centre is from the real object centre (camera calibration).
                    The next run starts from the scan pose again. No gripper needed.

    target:=B6      catalog code to go for; empty: the first object that can be grasped
                    (tallest first).
    refine:=true    (default) in every mode that goes for an object: after the scan, move
                    the wrist camera straight over the target (`refine_height`, 0.30 m above
                    its top), detect again and plan the grasp from that closer view. The
                    log shows how far the estimate moved. refine:=false grasps from the
                    scan detection alone.
    full_open:=true (default) open the gripper fully before the grasp and on release.

It reuses PickDemo's motions (scan, plan_grasp, pick, place 'back', recover), so the
real robot runs exactly the steps tested in the simulation. Needs real.launch.py with
perception:=true (and gripper:=dh for mode pick) running.
"""
from copy import deepcopy
from dataclasses import asdict
import json
import math
import os
import tempfile
import time

import numpy as np
import rclpy
from rclpy.time import Time

from geometry_msgs.msg import Pose
from rcl_interfaces.msg import ParameterDescriptor
from rcl_interfaces.srv import GetParameters
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import SolidPrimitive

from pbl_perception import side_box
from pbl_perception.catalog import CATALOG, RESIDUAL_BOX

from . import ba_tip, gripper
from .packing import Placement
from . import pick_demo as pd
from .pick_demo import APPROACH, Failure, PickDemo, tool_pose

WRIST_CAMERA = 'camera_color_optical_frame'


# Keep hardware defaults independent of simulation joint ranges.
CABLE_RANGE = '150,115,140,200,105,150'


def placed_scene_id(name):
    """MoveIt ID of a part the task placed: on the pallet, or left in buffer N or F.

    Not the fixed cell surfaces pallet_deck, buffer_n and buffer_f.
    """
    return ((name.startswith('pallet_') and name != 'pallet_deck')
            or name.startswith(('buffer_N_', 'buffer_F_')))


class RealPick(PickDemo):
    COMPETITION_POLICY = False
    FINGERS = ba_tip
    DEFAULT_CABLE_RANGE = CABLE_RANGE
    NODE_NAME = 'pbl_real_pick'
    MODES = ('approach', 'pick', 'hover', 'inspect', 'load', 'pallet_check', 'unwind')
    REQUIRE_CABLE_LIMITS = True
    MOTION_DEFAULTS = (.15, .10, .10)
    INSPECTION_DEFAULTS = (2, .8)
    # Legacy real_pick view. RealVertical selects its own inspection pose.
    INSPECTION_POSE = ([.72, 0., .38], 65.)

    def __init__(self):
        super().__init__()
        self.mode = self.declare_parameter('mode', self.MODES[0]).value
        self.target = str(self.declare_parameter('target', '').value).upper()
        self.hold_seconds = float(self.declare_parameter('hold', 3.).value)
        self.clearance = float(self.declare_parameter('clearance', .02).value)
        # Approach and release with the gripper fully open (not object width + margin).
        # In load mode the pallet layout spaces items by this opening, so fewer fit.
        self.full_open = bool(self.declare_parameter('full_open', True).value)
        # Second look before the grasp: the wrist camera straight over the target, closer
        # than from the scan pose, and the grasp planned from that detection.
        self.refine = bool(self.declare_parameter('refine', True).value)
        self.refine_height = float(self.declare_parameter('refine_height', .30).value)
        self.refine_match = float(self.declare_parameter('refine_match', .05).value)
        self.view_hold = float(self.declare_parameter('view_hold', 2.).value)
        self.label_topic = self.declare_parameter('label_topic', '/front_camera/detections_2d').value
        self.count = int(self.declare_parameter('count', 1).value)
        # 'N' passed through a launch file is YAML for false: accept any type and map it back.
        raw = self.declare_parameter('label', 'N', ParameterDescriptor(dynamic_typing=True)).value
        self.default_label = 'N' if raw in (False, None, '') else str(raw).upper()
        self.code_labels = {}
        for pair in str(self.declare_parameter('labels', '').value).replace(' ', '').split(','):
            if '=' in pair:
                code, lab = pair.split('=', 1)
                self.code_labels[code.upper()] = lab.upper()
        suffix = '' if self.cell_layout == 'current' else '_' + self.cell_layout
        self.state_path = os.path.expanduser(str(self.declare_parameter(
            'pallet_state', f'~/ur5e_pbl_ws/data/real/pallet_state{suffix}.json').value))
        if os.getenv('PBL_VIRTUAL_CELL') and os.path.realpath(self.state_path).startswith(
                os.path.realpath(os.path.expanduser('~/ur5e_pbl_ws/data/real')) + os.sep):
            raise ValueError('the virtual cell must not use the real pallet records (set pallet_state)')
        self.reset_pallet = bool(self.declare_parameter('reset_pallet', False).value)
        if self.mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, not {self.mode!r}")
        self.apply_scene = self.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.scene_ids = []
        self.label_camera = self.wrist_camera = None   # no sticker reading before the pick
        self.inspect_camera = None
        if self.mode in ('inspect', 'load'):
            from .labels import LabelCamera
            self.inspect_camera = LabelCamera(self, self.tf, detections=self.label_topic)

    def open_gap(self, width):
        # Also used for the neighbour check, so a fully open grasp is checked fully open.
        return gripper.MAX_GAP if self.full_open else super().open_gap(width + 2*ba_tip.LIP_INSET)

    @staticmethod
    def expected_gap(obj):
        return ba_tip.contact_gap(obj.code, side_box.part_of(obj) if hasattr(obj, 'shape') else None)

    def grasp_tcp_z(self, code, top, width, part=None):
        return ba_tip.grasp_z(code, top, pd.TABLE_Z, part)

    def grasp_geometry(self, obj):
        width, yaw, period = super().grasp_geometry(obj)
        if side_box.part_of(obj).shape == 'hex':
            # Leave the detection in its original frame for outline and close-view checks.
            return ba_tip.approach_span(obj), yaw + ba_tip.HEX_YAW_OFFSET, math.pi / 3
        if obj.code in side_box.ANY_FACE:
            return side_box.envelope(obj.code).width, yaw, period
        return width, yaw, period

    def item(self, grasp, label):
        item = super().item(grasp, label)
        if grasp.obj.code in side_box.ANY_FACE:
            part = side_box.envelope(grasp.obj.code)
            item.along_closing, item.along_other = part.width, part.length
        if item.shape == 'hex':
            # At release the corner diagonal runs along the jaw axis.
            item.along_closing, item.along_other = item.along_other, item.along_closing
        return item

    def plan_grasp(self, obj, objects, *, minimum_tcp_z=-math.inf):
        if obj.code not in CATALOG:
            return None, 'unknown B_A contact geometry'
        if side_box.part_of(obj).shape == 'hex':
            q = obj.pose.orientation
            if not (obj.shape == 'hex' and obj.length > 0 and abs(math.hypot(q.z, q.w)-1.) < 1.e-5):
                return None, 'invalid hexagonal prism dimensions or yaw'
        # A part accepted despite a scan rejection (its reason is kept) uses its
        # catalog size: the measured width includes depth spill.
        width = side_box.part_of(obj).width if obj.accepted and getattr(obj, 'reason', '') else obj.width
        if not all(0 < width <= ba_tip.MAX_OPENING - 2*pd.MIN_MARGIN
                   for width in (width, obj.grasp_width, ba_tip.approach_span(obj))):
            return None, 'insufficient clearance at the 89 mm B_A tip opening'
        return super().plan_grasp(obj, objects, minimum_tcp_z=minimum_tcp_z)

    def move_for_close(self, grasp):
        """Aim the wrist camera at the estimated top centre."""
        obj = grasp.obj
        top = np.array([obj.pose.position.x, obj.pose.position.y, obj.pose.position.z])
        try:
            camera = self.tf.lookup_transform(pd.TCP, WRIST_CAMERA, Time())
        except Exception as error:   # tf2 raises several unrelated exception types
            raise Failure(f'no TF from {pd.TCP} to {WRIST_CAMERA}: {error}')
        offset = np.array([camera.transform.translation.x, camera.transform.translation.y,
                           camera.transform.translation.z])
        q = camera.transform.rotation
        axis = np.array([2 * (q.x * q.z + q.y * q.w), 2 * (q.y * q.z - q.x * q.w), 1 - 2 * (q.x * q.x + q.y * q.y)])
        buffer = getattr(self, 'buffer_source', None)
        what = f'look at {obj.code} from close'
        detours = []
        # The camera sits beside the TCP: try the closing yaw first, then quarter turns.
        for k in range(4):
            if buffer is not None:
                if k:
                    self.require_scan()
                self.status(f"{buffer['name']} 버퍼 근접 촬영 · 기준 대비 {90*k}° · {k+1}/4")
            yaw = grasp.yaw + k * math.pi / 2
            rotation = pd.down(yaw)
            view = rotation @ axis   # optical axis in the world
            if view[2] > -.5:
                raise Failure(f'the wrist camera does not look down with the gripper down (axis {np.round(view, 2)})')
            # Optical axis through the top centre, refine_height above it (back along the view).
            camera_at = top - view * (self.refine_height / -view[2])
            pose = pd.pose_of(rotation, camera_at - rotation @ offset)
            joints = self.solve_ik(pose, True)
            if joints is None:
                if buffer is not None:
                    self.status(f"{buffer['name']} · {90*k}° 촬영 자세 IK 불가")
                continue
            try:
                self.straight(pose, True, what, self.speed, max_duration=20.)
                return
            except Failure as error:
                if buffer is not None and not isinstance(error, pd.PathRejected):
                    raise
                self.get_logger().info(f'{error}; planning instead')
            if buffer is not None and self.COMPETITION_POLICY:
                detours.append((k, joints))
                continue
            try:
                self.move_to(joints, what)
                return
            except pd.PathRejected as error:
                if buffer is None:
                    raise
                self.status(f"{buffer['name']} · {90*k}° 촬영 경로 불가 · {error}")
        # Prefer a direct view from another angle to a joint detour.
        # A rejected repick still needs an empty return from the camera pose.
        for k, joints in detours:
            self.require_scan()
            try:
                self.plan_buffer_joints(joints, self.scan_joints, gripper.angle_for_gap(self.opening),
                                        'preview empty buffer return')
                self.status(f"{buffer['name']} · {90*k}° 촬영 후 빈손 복귀 사전 검증 통과")
                self.move_to(joints, what)
                return
            except pd.PathRejected as error:
                self.status(f"{buffer['name']} · {90*k}° 촬영 경로 불가 · {error}")
        if buffer is not None:
            raise pd.BlockedBufferApproach('근접 촬영 4방향 모두 접근 불가')
        raise Failure(f'no reachable pose with the wrist camera {self.refine_height * 1000:.0f} mm above {obj.code}')

    def observe_close(self, grasp):
        self.move_for_close(grasp)
        return self.detect_here(settle=1.)

    def refine_grasp(self, grasp, objects):
        """Replan from close above, keeping scan neighbours outside the close view."""
        obj = grasp.obj
        top = np.array([obj.pose.position.x, obj.pose.position.y, obj.pose.position.z])
        seen = self.observe_close(grasp)
        if any((entry.get('close') or {}).get('method') == 'top_iou'
               for entry in (getattr(self, 'close_entries', None) or ())):
            # Keep scan Z for the same part. Only a new lying-prism
            # identity can replace the original height and top Z.
            index = next(i for i, entry in enumerate(self.close_entries) if entry.get('close'))
            close, info = seen[index], self.close_entries[index]['close']
            target = obj
            if info.get('aligned'):
                target = deepcopy(obj)
                target.pose.position.x = close.pose.position.x
                target.pose.position.y = close.pose.position.y
                target.pose.orientation = deepcopy(close.pose.orientation)
            changed = info.get('reclassified')
            if changed:
                # Preserve the scan object for the original scene and history.
                from .real_vertical import RECLASSIFIED_REASON
                for field in ('code', 'shape', 'length', 'width', 'grasp_width', 'yaw_symmetry'):
                    setattr(target, field, getattr(close, field))
                target.accepted, target.reason = True, RECLASSIFIED_REASON
                self.get_logger().warning(f"close top outline: {changed['scan']} -> {changed['close']}")
                self.status(f"근접 윗면 형상으로 판정 변경 · {changed['scan']} → {changed['close']}")
            if changed and close.shape == side_box.HEX_SIDE:
                if not (info.get('aligned') and info.get('hex_height')):
                    raise Failure(f'{close.code} 누움 근접 높이 재검증 결과 없음')
                target.pose.position.z = close.pose.position.z
                target.height = close.height
            if side_box.transverse_hex(close.code, close.shape):
                if not info.get('h3_width'):
                    raise Failure('H3 누움 근접 폭 재검증 결과 없음')
                target.width = close.width
            obstacles = [o for o, entry in zip(seen, self.close_entries, strict=True)
                         if not entry.get('close')]
            # The scan copy of the target must not remain as its own neighbour.
            others = [target if o is obj else o for o in objects]
            refined, reason = self.plan_grasp(target, [*others, *obstacles])
            if refined is None:
                raise Failure(f'{target.code} 윗면 일치 · 파지 경로 보류 · {reason}')
            if info.get('aligned'):
                self.get_logger().info(
                    f"{obj.code} 근접 윗면 정렬 · 이동 {info['shift_mm']:.1f} mm · 회전 {info['turn_deg']:+.1f}° · "
                    f"겹침률 {info['scan_iou']:.1%} → {info['top_iou'][info.get('identity', obj.code)]:.1%} · "
                    f"정렬 자세로 파지")
            else:
                self.get_logger().info(f'{obj.code} 윗면 일치 · 스캔 파지 위치와 방향 유지')
            return refined

        def distance(o):
            return math.hypot(o.pose.position.x - top[0], o.pose.position.y - top[1])

        near = [o for o in seen if distance(o) <= self.refine_match]
        accepted = [o for o in near if o.accepted]
        if not accepted:
            found = '; '.join(f'{o.code} {o.reason}' for o in near) or 'nothing there'
            raise Failure(f'{obj.code} not confirmed from close above within {self.refine_match * 1000:.0f} mm '
                          f'of the scan estimate ({found})')
        new = min([o for o in accepted if o.code == obj.code] or accepted, key=distance)
        if new.code != obj.code:
            self.get_logger().warning(f'from close above {obj.code} reads as {new.code}; using {new.code}')
        old_yaw = 2 * math.atan2(obj.pose.orientation.z, obj.pose.orientation.w)
        new_yaw = 2 * math.atan2(new.pose.orientation.z, new.pose.orientation.w)
        turn = math.degrees(math.atan2(math.sin(new_yaw - old_yaw), math.cos(new_yaw - old_yaw)))
        shift = (np.array([new.pose.position.x, new.pose.position.y, new.pose.position.z]) - top) * 1000
        self.get_logger().info(f'{new.code} from close above: moved {np.round(shift, 1).tolist()} mm (x, y, top z), '
                               f'yaw {turn:+.1f} deg, height {new.height * 1000:.0f} mm '
                               f'(scan {obj.height * 1000:.0f} mm)')
        # A top-only verification updates just the selected part. Even a
        # similarly located blob in the crop cannot replace a scan obstacle.
        top_only = any((entry.get('close') or {}).get('method') == 'top'
                       for entry in (getattr(self, 'close_entries', None) or ()))
        others = [o for o in objects if o is not obj and
                  (top_only or getattr(o, 'shape', '') == RESIDUAL_BOX or
                   all(math.hypot(o.pose.position.x - s.pose.position.x, o.pose.position.y - s.pose.position.y)
                       > self.refine_match for s in seen))]
        refined, reason = self.plan_grasp(new, seen + others)
        if refined is None:
            raise Failure(f'{new.code} from close above: {reason}')
        return refined

    def inspection_turn(self):
        return math.pi / 2 if self.arm()[5] < self.cable_centre[5] else -math.pi / 2

    def direct_joints(self, target, duration, what):
        # The cosine profile's peak speed is π/2 times the mean speed.
        distance = max(abs(want - have) for want, have in zip(target, self.arm()))
        super().direct_joints(target, max(duration, math.pi * distance / (2 * self.wrist_speed)), what)

    def inspection_count(self, code=None):
        if self.auto_views and self.vertical and self.count_publishers(self.label_topic):
            return 3
        return self.inspect_views

    def look_at_held(self, grasp):
        """One inspection view: read the sticker if a detector runs, otherwise just hold."""
        if self.count_publishers(self.label_topic) == 0:
            self.get_logger().info(f'view held {self.view_hold:.1f} s (no sticker detector on {self.label_topic})')
            self.pause(self.view_hold)
            return None
        self.label_camera = self.inspect_camera
        try:
            self.pause(self.view_hold)
            return super().look_at_held(grasp)
        finally:
            self.label_camera = None

    def wait_for_servers(self):
        if self.mode in ('pick', 'inspect', 'load'):
            return super().wait_for_servers()
        # approach: the gripper action is not needed
        hand, self.hand = self.hand, None
        try:
            services = (self.ik, self.cartesian, self.scene) if self.mode == 'unwind' else \
                (self.detect, self.ik, self.cartesian, self.scene)   # unwind needs no perception
            checks = [(c.srv_name, c.service_is_ready) for c in services]
            checks += [(c._action_name, c.server_is_ready) for c in (self.move, self.execute)]
            checks.append(('/joint_states', lambda: all(n in self.joints for n in pd.ARM_JOINTS)))
            started = logged = time.monotonic()
            while True:
                missing = [name for name, ready in checks if not ready()]
                if not missing:
                    return
                if time.monotonic() - started > self.startup_timeout:
                    raise RuntimeError('not available: ' + ', '.join(missing) +
                                       ' (is real.launch.py running, with perception:=true?)')
                if time.monotonic() - logged > 5.:
                    self.get_logger().info(f'waiting {time.monotonic() - started:.0f} s for: ' + ', '.join(missing) +
                                           ' (real.launch.py running?)')
                    logged = time.monotonic()
                rclpy.spin_once(self, timeout_sec=.1)
        finally:
            self.hand = hand

    # The simulation checks placed objects against the simulator's scene; on the real cell
    # they are added to MoveIt only after placing, so that check reported every new one moved.
    def report_disturbed(self, placed):
        return

    def go_to_scan(self, what='return to scan pose'):
        """move_to(scan); if MoveIt cannot plan it in one go, unwind step by step."""
        try:
            self.move_to(self.scan_joints, what)
        except Failure as error:
            if self.vertical:
                raise  # The upright unwind is a large excursion on this arm branch.
            self.get_logger().warning(f'{error}; unwinding step by step')
            self.unwind()

    def unwind(self):
        """Rise, raise the arm upright, turn the wrists to the scan values, then the scan pose.

        Each step is a short joint-space plan MoveIt finds easily; the one big move from a
        flipped wrist next to the base to the scan pose kept passing the forearm through the
        gripper (real cell, 2026-12-11).
        """
        try:
            self.rise()
        except Exception as error:   # noqa: BLE001 - already high is fine
            self.get_logger().info(f'rise skipped: {error}')
        q = self.arm()
        upright = [q[0], -math.pi / 2, 0., q[3], q[4], q[5]]
        wrists = [q[0], -math.pi / 2, 0.] + self.scan_joints[3:]
        turned = [self.scan_joints[0], -math.pi / 2, 0.] + self.scan_joints[3:]
        for joints, what in ((upright, 'unwind: arm upright'), (wrists, 'unwind: wrists to the scan values'),
                             (turned, 'unwind: base to the scan heading'), (self.scan_joints, 'unwind: scan pose')):
            self.move_to(joints, what)
        self.get_logger().info(f'unwound: at {self.scan_pose}')

    def recover(self, grasp):
        # After an aborted motion the arm is still slowing down; a plan sent at once fails
        # MoveIt's start check (0.01 rad) again and again. Let it come to rest first.
        self.pause(1.5)
        return super().recover(grasp)

    # ---- pallet state and MoveIt scene ---------------------------------------
    def scene_object(self, name, shape, placement, height, remove=False):
        obj = CollisionObject(id=name, operation=CollisionObject.REMOVE if remove else CollisionObject.ADD)
        obj.header.frame_id = pd.WORLD
        if not remove:
            x0, y0, x1, y1 = placement.box
            pose = Pose()
            pose.position.x, pose.position.y = (x0 + x1) / 2, (y0 + y1) / 2
            pose.position.z = placement.base + height / 2
            pose.orientation.w = 1.
            if shape == 'box':
                prim = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[x1 - x0, y1 - y0, height])
            else:   # cylinder; a hexagon as its circumscribed cylinder (as in the simulation)
                prim = SolidPrimitive(type=SolidPrimitive.CYLINDER,
                                      dimensions=[height, max(x1 - x0, y1 - y0) / 2])
            obj.primitives, obj.primitive_poses = [prim], [pose]
        return obj

    def apply_objects(self, objects, attached=()):
        if not objects and not attached:
            return
        if not self.apply_scene.wait_for_service(timeout_sec=5.):
            raise Failure('/apply_planning_scene not available')
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects = list(attached)
        scene.world.collision_objects = objects
        response = self.wait(self.apply_scene.call_async(ApplyPlanningScene.Request(scene=scene)), 5., 'apply scene')
        if not response.success:
            raise Failure('MoveIt rejected the planning scene update')

    def _pallet_scene_ids(self):
        request = pd.GetPlanningScene.Request()
        request.components.components = (pd.PlanningSceneComponents.WORLD_OBJECT_NAMES |
                                         pd.PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
        scene = self.wait(self.scene.call_async(request), 5., 'check pallet reset').scene
        if scene.robot_state.attached_collision_objects:
            raise Failure('pallet reset blocked: MoveIt still has an attached object')
        ids = {obj.id for obj in scene.world.collision_objects}
        if 'pallet_deck' not in ids:
            raise Failure('pallet reset blocked: pallet_deck is missing from MoveIt')
        return {name for name in ids if placed_scene_id(name)}

    def _reset_pallet_scene(self, entries):
        # A restarted MoveIt may have only the deck. REMOVE for an absent
        # object fails the entire diff, even if other removals already ran.
        saved = set()
        for entry in entries:
            name = entry.get('scene_id')
            if not isinstance(name, str) or not placed_scene_id(name):
                raise Failure(f'pallet reset blocked: invalid stored object ID {name!r}')
            saved.add(name)
        present = self._pallet_scene_ids()
        unexpected = present - saved
        if unexpected:
            raise Failure(f'pallet reset blocked: unrecorded MoveIt objects {sorted(unexpected)}')
        if present:
            self.apply_objects([self.scene_object(name, None, None, 0, remove=True)
                                for name in sorted(present)])
            remaining = self._pallet_scene_ids()
            if remaining:
                raise Failure(f'pallet reset incomplete: MoveIt still contains {sorted(remaining)}')
        self.get_logger().info(f'팔레트 초기화 확인 · MoveIt에서 제거 {len(present)}개, '
                               f'이미 없는 물체 {len(saved - present)}개')

    def clear_pallet_records(self, entries):
        self._reset_pallet_scene(entries)
        self.save_pallet([])
        self.pallet.clear()
        if hasattr(self, 'buffers'):
            self.buffers.clear()
        self.saved = []
        self.get_logger().info('pallet reset: empty')

    def load_pallet(self):
        entries = []
        if os.path.exists(self.state_path):
            with open(self.state_path) as f:
                state = json.load(f)
            entries = state.get('placed', [])
            same_deck = (tuple(state.get('pallet', ())) == self.pallet_area
                         and state.get('top', pd.PALLET_TOP) == self.pallet.top)
            if entries and not self.reset_pallet and not same_deck:
                raise Failure('saved pallet belongs to a different layout; check pallet_state')
        if self.reset_pallet:
            self.clear_pallet_records(entries)
            return
        objects = []
        for e in entries:
            placement = Placement(**{k: (tuple(v) if k == 'box' else v) for k, v in e['placement'].items()})
            # Parts left in a buffer by the batch feed are recorded with their area.
            board = self.buffers if e.get('area') in ('N', 'F') else self.pallet
            board.add(e['name'], e['label'], placement, e['height'], e['shape'])
            objects.append(self.scene_object(e['scene_id'], e['shape'], placement, e['height']))
        self.apply_objects(objects)
        self.saved = entries
        if entries:
            self.get_logger().info(f'pallet from {self.state_path}: ' + ', '.join(
                f'{e["name"]}:{e["label"]} ' + (f'(buffer {e["area"]})' if e.get('area') else
                                                f'(layer {e["placement"]["layer"]})') for e in entries))

    def save_pallet(self, entries):
        directory = os.path.dirname(os.path.abspath(self.state_path))
        os.makedirs(directory, exist_ok=True)
        state = json.dumps({'pallet': list(self.pallet_area), 'top': self.pallet.top, 'placed': entries},
                           indent=1, allow_nan=False)
        with tempfile.NamedTemporaryFile('w', dir=directory, delete=False) as f:
            f.write(state)
        os.replace(f.name, self.state_path)

    def label_for(self, code):
        return self.code_labels.get(code, self.default_label)

    # ---- modes -----------------------------------------------------------------
    def pallet_check(self):
        x0, x1, y0, y1 = self.pallet_area
        top = self.pallet.top
        inset = .01
        points = [((x0 + x1) / 2, (y0 + y1) / 2, 'centre'), (x0 + inset, y0 + inset, 'corner X-min Y-min'),
                  (x1 - inset, y0 + inset, 'corner X-max Y-min'), (x1 - inset, y1 - inset, 'corner X-max Y-max'),
                  (x0 + inset, y1 - inset, 'corner X-min Y-max')]
        z = top + .05 + float(max(gripper._TIP))   # finger tips 5 cm above the deck
        self.move_to(self.scan_joints, 'go to scan pose')
        checked = []
        for x, y, what in points:
            reached = None
            for yaw in (math.pi / 2, 0.):   # the pallet is next to the base: the planner may need either
                above = tool_pose(x, y, z + APPROACH, yaw)
                try:
                    try:
                        self.straight(above, True, f'above pallet {what}', self.speed, max_duration=20.)
                    except Failure:
                        joints = self.solve_ik(above, True, self.seed_towards(x, y))
                        if joints is None:
                            raise Failure('no IK solution')
                        self.move_to(joints, f'above pallet {what}', attempts=1)
                    reached = yaw
                    break
                except Failure as error:
                    self.get_logger().info(f'above pallet {what} with yaw {math.degrees(yaw):.0f} deg: {error}')
            if reached is None:
                self.get_logger().warning(f'pallet {what}: not reachable from here; skipped')
                continue
            self.straight(tool_pose(x, y, z, reached), False, f'lower over pallet {what}')
            self.get_logger().info(f'pallet {what}: gripper centre at ({x:.3f}, {y:.3f}), finger tips about 50 mm '
                                   f'over the deck (Z {top:.3f}). Check it is over the real pallet {what}.')
            checked.append(what)
            self.pause(self.hold_seconds)
            self.straight(tool_pose(x, y, z + APPROACH, reached), False, 'rise')
        self.get_logger().info(f'pallet check: {len(checked)}/{len(points)} points shown')
        self.go_to_scan()
        return len(checked) == len(points)

    def scan_for_load(self, expected_more):
        objects = self.scan()
        if self.vertical and expected_more and not objects:
            # A transient empty frame used to end the batch successfully even
            # when several accepted parts were visible just before the pick.
            # Stay at scan height. Never reuse the last set of grasp poses.
            self.get_logger().warning('unexpected empty staging area, repeating detection without moving')
            objects = self.detect_here(settle=1.)
            if not objects:
                raise Failure('unexpected empty staging area on two scans, check the camera and remaining parts')
        return objects

    def load(self):
        self.load_pallet()
        order = {'H': 0, 'N': 1, '?': 2, 'F': 3}
        loaded = []
        expected_more = False
        for k in range(self.count):
            objects = self.scan_for_load(expected_more)
            expected_more = sum(o.accepted for o in objects) > 1
            candidates = [o for o in objects if o.accepted and (not self.target or o.code == self.target)]
            candidates.sort(key=lambda o: (order.get(self.label_for(o.code), 1), -o.height))
            grasp, reasons = None, []
            for obj in candidates:
                g, reason = self.plan_grasp(obj, objects)
                if g is None:
                    reasons.append(f'{obj.code}: {reason}')
                    continue
                planned = self.spot(g, 'pallet', label=self.label_for(obj.code))
                if planned is None:
                    reasons.append(f'{obj.code}: no room left on the pallet for label {self.label_for(obj.code)}')
                    continue
                grasp = g
                break
            if grasp is None:
                self.get_logger().info('nothing more to load' + (': ' + '; '.join(reasons) if reasons else ''))
                break
            obj = grasp.obj
            label = self.label_for(obj.code)
            self.get_logger().info(f'[{k + 1}/{self.count}] {obj.code} (label {label}) at '
                                   f'({obj.pose.position.x:.3f}, {obj.pose.position.y:.3f})')
            try:
                if self.refine:
                    grasp = self.refine_grasp(grasp, objects)
                    obj = grasp.obj
                    label = self.label_for(obj.code)
                    planned = self.spot(grasp, 'pallet', label=label)
                    if planned is None:
                        raise Failure(f'no room left on the pallet for label {label} (after the close look)')
                self.pick(grasp)
                if self.inspect_camera is not None and self.inspect_views > 0:
                    # The inspection motion runs with or without a sticker detector (the
                    # views are then only held); only a detector's reading changes the label.
                    reading = self.count_publishers(self.label_topic) > 0
                    # Only a roll hint. place() recalculates the spot after label reading.
                    seen = self.inspect_held(grasp, planned.closing)
                    if reading:
                        label = seen or '?'
                        self.get_logger().info(f'{obj.code}: label read {label}')
                    else:
                        self.get_logger().info(f'{obj.code}: views shown, no sticker detector; label {label} as given')
                x, y, yaw, found = self.place(grasp, 'pallet', label)
            except Failure as error:
                self.get_logger().error(f'{obj.code}: {error}')
                self.recover(grasp)
                return False
            placed = self.pallet.placed[-1]
            scene_id = f'pallet_{placed.name.replace("#", "_")}'
            self.apply_objects([self.scene_object(scene_id, placed.shape, found, placed.height)])
            self.saved.append(dict(name=placed.name, label=label, height=placed.height, shape=placed.shape,
                                   scene_id=scene_id, placement=asdict(found)))
            self.save_pallet(self.saved)
            loaded.append(f'{obj.code}:{label} layer {found.layer} at ({x:.3f}, {y:.3f})')
            self.get_logger().info(f'placed {obj.code} ({label}) on the pallet, layer {found.layer}, '
                                   f'at ({x:.3f}, {y:.3f}), base Z {found.base:.3f}')
        self.go_to_scan()
        self.get_logger().info(f'loaded this run: {len(loaded)}\n  ' + '\n  '.join(loaded) +
                               f'\n  on the pallet now: {len(self.pallet.placed)} '
                               f'(state saved to {self.state_path})')
        return True

    def tcp_position(self):
        t = self.tf.lookup_transform(pd.WORLD, pd.TCP, Time()).transform.translation
        return np.array([t.x, t.y, t.z])

    def check_tip_model(self):
        """Both TF and move_group must have been restarted with the new hand."""
        try:
            offset = self.tf.lookup_transform('ag95_ag95_base_link', pd.TCP, Time()).transform.translation
        except Exception as error:
            raise Failure(f'cannot verify B_A TCP transform: {error}') from error
        if not np.allclose([offset.x, offset.y, offset.z], [0., 0., ba_tip.TCP_Z], atol=1e-6, rtol=0):
            raise Failure('stale AG95 TF, expected B_A TCP 215.1 mm. Restart real.launch.py')
        self.check_moveit_tip()

    def check_moveit_tip(self):
        client = self.create_client(GetParameters, '/move_group/get_parameters')
        try:
            if not client.wait_for_service(timeout_sec=3.):
                raise Failure('cannot verify MoveIt B_A tip model')
            request = GetParameters.Request(names=['robot_description'])
            values = self.wait(client.call_async(request), 5., 'MoveIt tip model').values
            if len(values) != 1 or not ba_tip.model_matches(values[0].string_value):
                raise Failure('MoveIt is missing the B_A collision model. Restart real.launch.py')
        finally:
            self.destroy_client(client)

    def check_layout(self):
        """Require the selected MoveIt surfaces before the first vertical move."""
        self.check_tip_model()
        layout = pd.CELL_LAYOUTS[self.cell_layout]
        regions = {'staging': layout['staging'], 'pallet_deck': layout['pallet'],
                   'buffer_n': layout['buffers']['N'], 'buffer_f': layout['buffers']['F']}
        # Allow a smaller packing area, but never command a placement outside
        # the vertical layout whose physical surfaces are checked below.
        for key, area in [('pallet_deck', self.pallet_area), ('buffer_n', self.areas['N']),
                          ('buffer_f', self.areas['F'])]:
            x0, x1, y0, y1 = regions[key]
            if not (x0 <= area[0] < area[1] <= x1 and y0 <= area[2] < area[3] <= y1):
                raise Failure(f'{key} packing area is outside {self.cell_layout}')
        request = pd.GetPlanningScene.Request()
        request.components.components = pd.PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        deadline = time.monotonic() + 15.
        while True:
            scene = self.wait(self.scene.call_async(request), 5., 'layout check').scene
            missing = set(regions)
            for obj in scene.world.collision_objects:
                if (obj.id not in regions or obj.header.frame_id != pd.WORLD or len(obj.primitives) != 1
                        or len(obj.primitive_poses) != 1 or obj.primitives[0].type != SolidPrimitive.BOX):
                    continue
                # Both scene publishers use axis-aligned boxes in world.
                if any(max(abs(q.x), abs(q.y), abs(q.z)) > 1e-5
                       for q in (obj.pose.orientation, obj.primitive_poses[0].orientation)):
                    continue
                x0, x1, y0, y1 = regions[obj.id]
                p, b = obj.pose.position, obj.primitive_poses[0].position
                size = obj.primitives[0].dimensions
                if len(size) != 3:
                    continue
                top = self.pallet.top if obj.id == 'pallet_deck' else pd.TABLE_Z
                if np.allclose([p.x+b.x, p.y+b.y, p.z+b.z+size[2]/2, size[0], size[1]],
                               [(x0+x1)/2, (y0+y1)/2, top, x1-x0, y1-y0], atol=.002, rtol=0):
                    missing.discard(obj.id)
            if not missing:
                return
            if time.monotonic() > deadline:
                raise Failure(f'MoveIt does not match {self.cell_layout}: {sorted(missing)}')
            self.pause(.25)

    def run(self):
        self.wait_for_servers()
        if self.cell_layout in pd.VERTICAL_POSES:
            self.check_layout()
        else:
            self.check_tip_model()
        self.get_logger().info(f'real pick: mode {self.mode}, target {self.target or "any"}, '
                               f'scan pose {self.scan_pose}, table_z {pd.TABLE_Z:+.3f} m, speed {self.speed}')
        if self.mode == 'unwind':
            self.unwind()
            return True
        self.go_to_scan('go to scan pose')   # unwinds first if the arm was left wound up
        if self.mode == 'pallet_check':
            return self.pallet_check()
        if self.mode == 'load':
            return self.load()
        objects = self.scan()
        for o in objects:
            self.get_logger().info(f'  seen {o.code} {"accepted" if o.accepted else "REJECTED " + o.reason} at '
                                   f'({o.pose.position.x:.3f}, {o.pose.position.y:.3f}), height {o.height * 1000:.0f} mm')
        candidates = [o for o in objects if o.accepted and (not self.target or o.code == self.target)]
        if not candidates:
            self.get_logger().error(f'no accepted {self.target or "object"} in view')
            return False
        grasp, reasons = None, []
        for obj in sorted(candidates, key=lambda o: -o.height):
            grasp, reason = self.plan_grasp(obj, objects)
            if grasp is not None:
                break
            reasons.append(f'{obj.code}: {reason}')
        if grasp is None:
            self.get_logger().error('no graspable target: ' + '; '.join(reasons))
            return False
        obj = grasp.obj
        x, y = obj.pose.position.x, obj.pose.position.y
        self.get_logger().info(f'target {obj.code} at ({x:.3f}, {y:.3f}), closing yaw {math.degrees(grasp.yaw):+.0f} deg, '
                               f'grasp TCP height {grasp.tcp_z:.3f} m, expected stroke {self.expected_gap(obj) * 1000:.0f} mm')
        try:
            if self.refine:
                grasp = self.refine_grasp(grasp, objects)
                obj = grasp.obj
                x, y = obj.pose.position.x, obj.pose.position.y
                self.get_logger().info(f'target {obj.code} from close above at ({x:.3f}, {y:.3f}), closing yaw '
                                       f'{math.degrees(grasp.yaw):+.0f} deg, grasp TCP height {grasp.tcp_z:.3f} m')
            if self.mode == 'hover':
                top = obj.pose.position.z
                # lowest finger point below the TCP over the whole stroke (open or closed)
                lowest = float(max(gripper._TIP))
                hover_z = top + self.clearance + lowest
                above = tool_pose(x, y, max(hover_z, grasp.tcp_z) + APPROACH, grasp.yaw)
                try:
                    self.straight(above, True, f'move above {obj.code}', self.speed, max_duration=20.)
                except Failure as error:
                    self.get_logger().info(f'{error}; planning instead')
                    self.move_to(grasp.above_joints, f'move above {obj.code}')
                self.straight(tool_pose(x, y, hover_z, grasp.yaw), False, f'lower over {obj.code}')
                self.pause(.5)
                tcp = self.tcp_position()
                self.get_logger().info(
                    f'STAYING over {obj.code}: finger tips about {self.clearance * 1000:.0f} mm above its top.\n'
                    f'  detected object centre (world) x {x:.3f} m, y {y:+.3f} m, top {top:.3f} m\n'
                    f'  gripper TCP now          x {tcp[0]:.3f} m, y {tcp[1]:+.3f} m, z {tcp[2]:.3f} m\n'
                    f'  fingers close along yaw {math.degrees(grasp.yaw):+.0f} deg (world X = away from the robot base)\n'
                    f'  Measure how far the real object centre is from the gripper centre: along world X '
                    f'(+ = away from the robot) and world Y (+ = robot\'s left, towards the pallet table).')
                return True
            if self.mode == 'approach':
                above = tool_pose(x, y, grasp.tcp_z + APPROACH, grasp.yaw)
                try:
                    self.straight(above, True, f'move above {obj.code}', self.speed, max_duration=20.)
                except Failure as error:
                    self.get_logger().info(f'{error}; planning instead')
                    self.move_to(grasp.above_joints, f'move above {obj.code}')
                self.pause(.5)
                tcp = self.tcp_position()
                want = np.array([x, y, grasp.tcp_z + APPROACH])
                self.get_logger().info(f'above {obj.code}: TCP {np.round(tcp, 3).tolist()} m, target '
                                       f'{np.round(want, 3).tolist()} m, error {np.round((tcp - want) * 1000, 1).tolist()} mm. '
                                       f'Check by eye that the gripper is centred over the object and its fingers '
                                       f'close across the narrow side; holding {self.hold_seconds:.0f} s')
                self.pause(self.hold_seconds)
            elif self.mode == 'inspect':
                self.pick(grasp)
                label = self.inspect_held(grasp)
                reading = (self.count_publishers(self.label_topic) > 0)
                self.get_logger().info(f'{obj.code} inspected: ' + (
                    f'label {label or "? (inspection inconclusive)"}' if reading else 'views shown, no detector to read them'))
                self.place(grasp, 'back')
            else:
                self.pick(grasp)
                self.get_logger().info(f'lifted {obj.code}; holding {self.hold_seconds:.0f} s')
                self.pause(self.hold_seconds)
                self.place(grasp, 'back')
        except Failure as error:
            self.get_logger().error(f'{obj.code}: {error}')
            if self.mode in ('pick', 'inspect'):
                self.recover(grasp)
            else:
                self.move_to(self.scan_joints, 'return to scan pose')
            return False
        self.move_to(self.scan_joints, 'return to scan pose')
        self.get_logger().info(f'done: {self.mode} {obj.code}')
        return True


def main():
    rclpy.init()
    node = RealPick()
    try:
        complete = node.run()
        if node.vertical:
            node.get_logger().info(node.travel_summary())
        if not complete:
            raise SystemExit(1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
