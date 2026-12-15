"""Finite, route-aware, vertical pick and place in local MuJoCo only."""
from collections import Counter
import copy
import math
import time

import numpy as np
import rclpy
from pbl_task import pick_demo as pd

from .buffer_plan import access, threatened
from .capacity_layout import CELL, PALLET_MODES, X290, check_limit, check_session, choose_layout
from .feed import BASES
from .forward_pick import ForwardPick, SimFrames
from .placement import USUAL, blocks_open_column, options, buffer_options
from .routes import BUDGET, NoRoute, RoutePlanner, final_state


class ScanFrames(SimFrames):
    """Read both table cameras from the same stationary scan interval."""
    after_ns = None

    def snapshot(self, timeout=3., *, check_edges=False):
        if self.after_ns is None or check_edges:
            return super().snapshot(timeout, check_edges=check_edges)
        camera = self.camera
        end = time.monotonic() + timeout
        while True:
            boxes = camera.boxes
            if boxes is not None and camera.info is not None:
                stamp = camera.key(boxes.header.stamp)
                depth = camera.depths.get(stamp)
                if stamp > self.after_ns and depth is not None:
                    return camera.locate(boxes, depth)
            if time.monotonic() >= end:
                raise TimeoutError('no matching depth and detections since scan pose settled')
            camera.node.pause(.05)


class CapacityPick(RoutePlanner, ForwardPick):
    NODE_NAME = 'pbl_capacity_sim'
    IK_RETRIES = 2

    def run(self):
        self.route_log = []
        self.loaded_early = []
        self.tried_buffers = set()
        super().run()
        # PickDemo logs a failed final return and still prints a pallet count.
        # Do not emit the completion marker at a different arm pose.
        if self.pallet_area == X290:
            deadline = time.monotonic()+1.
            while not np.allclose(self.arm(), self.scan_joints, rtol=0., atol=.01):
                if time.monotonic() >= deadline:
                    raise RuntimeError('X290 did not return to the scan pose')
                rclpy.spin_once(self, timeout_sec=.05)
        times = [r['ms'] for r in self.route_log]
        denied = sum('reject' in t for r in self.route_log for t in r['trials'])
        budget = sum(r['budget_hit'] for r in self.route_log)
        self.get_logger().info(
            f'CAPACITY placed {len(self.pallet.placed)}, ceiling {self.total_objects}, '
            f'buffered {sum(map(len, self.stored.values()))} | '
            f'{len(times)} route searches, {denied} rejected previews, '
            f'{budget} budget hits, max search {max(times, default=0.):.1f} ms')
        print('CAPACITY_FINISHED', flush=True)

    def wait_for_servers(self):
        check_session()
        if (self.total_objects != check_limit(self.max_picks)
                or not any(self.pallet_area == choose_layout(m).rect for m in PALLET_MODES)
                or self.cell_layout != CELL or self.scan_pose != CELL or self.flow != 'sort'
                or self.place_mode != 'pallet' or not self.read_labels or not self.auto_views
                or not self.square_inspection or not self.check_cables):
            raise RuntimeError('Use maximize.launch.py with the vertical_compact MuJoCo scene')
        pd.PickDemo.wait_for_servers(self)
        self.wait_for_bridge_names()
        self.check_bridge()
        self.label_camera = ScanFrames(self.label_camera)
        if self.wrist_camera:
            self.wrist_camera = ScanFrames(self.wrist_camera)
        self.direct_n = False
        self.feed_wait = 0.
        self.observed = {}
        self.get_logger().warning(
            f'MuJoCo only | inspection bounds J4 >= -235, J6 >= -182 deg | '
            f'supply ceiling {self.total_objects} | pallet {self.pallet_area}')

    def wait_for_bridge_names(self):
        """DDS can discover an endpoint before it resolves its node name."""
        deadline = time.monotonic()+4.
        while True:
            pending = False
            for topic in ('/joint_states', '/gripper/opening'):
                names = [s.node_name for s in self.get_publishers_info_by_topic(topic)]
                if names == ['pbl_mujoco']:
                    continue
                if names not in ([], ['_NODE_NAME_UNKNOWN_'], ['']):
                    raise RuntimeError(f'{topic} has unexpected publishers: {names}')
                pending = True
            if not pending:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError('MuJoCo publisher discovery timed out')
            rclpy.spin_once(self, timeout_sec=.1)

    def move_to(self, joints, what, scaling=None, attempts=2, planning_time=1.):
        return super().move_to(joints, what, scaling, min(attempts, 2), min(planning_time, 1.))

    def plan_straight(self, pose, avoid_collisions, what, *args, **kwargs):
        path = super().plan_straight(pose, avoid_collisions, what, *args, **kwargs)
        # A full Cartesian fraction can still have failed time parameterization.
        # Reject it while present() can still ask for a checked joint plan.
        if self.pallet_area == X290:
            previous = -1
            for point in path.joint_trajectory.points:
                t = point.time_from_start
                ns = t.sec*1_000_000_000+t.nanosec
                if ns <= previous:
                    raise pd.Failure(f'{what}: Cartesian timestamps do not increase')
                previous = ns
        return path

    def run_action(self, client, goal, timeout, what):
        if client != self.move:
            return super().run_action(client, goal, timeout, what)
        started = time.monotonic()
        try:
            return super().run_action(client, goal, min(timeout, 4.), what)
        finally:
            self.get_logger().info(f'JOINT_PLAN {time.monotonic()-started:.3f} s {what}')

    def scan(self, settle=1., retry_for=5.):
        # Take any urgent buffer action before returning a fresh frame
        # for the next table pick. Never reuse a pre-transfer observation.
        self.load_before_blocked()
        start = time.monotonic()
        try:
            result = super().scan(max(settle, 3.6), retry_for)
        finally:
            for camera in (self.label_camera, self.wrist_camera):
                if camera:
                    camera.after_ns = None
        now = time.monotonic()
        self.get_logger().info(f'SCAN {now-start:.2f} s incl. return, {len(result)} objects, '
                               f'camera {now-self._stationary:.2f} s')
        return result

    def detect_here(self, settle=1., deadline=None):
        # The bridge stamps an exposure with the arm state it rendered.
        # At rest, the 3.6 s fusion interval also covers both label streams.
        self._stationary = time.monotonic()
        since = self.get_clock().now().nanoseconds + 150_000_000
        for camera in (self.label_camera, self.wrist_camera):
            if camera:
                camera.after_ns = since
        return super().detect_here(settle, deadline)

    def look_at_held(self, grasp):
        started = time.monotonic()
        try:
            return super().look_at_held(grasp)
        finally:
            self.get_logger().info(f'HELD_CAMERA {time.monotonic()-started:.3f} s {grasp.obj.code}')

    def pallet_off(self):
        # As in PickDemo.pallet_off, associate the nearest physical centre
        # with each placed part, without referencing the unseen supply.
        request = pd.GetPlanningScene.Request()
        request.components.components = pd.PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        response = self.wait(self.scene.call_async(request), 2., 'planning scene')
        centres = []
        for obj in response.scene.world.collision_objects:
            if obj.primitives and obj.primitive_poses:
                p, q = obj.pose, obj.primitive_poses[0].position
                r = p.orientation
                rotation = pd.rotation_matrix(r) if any((r.x, r.y, r.z, r.w)) else np.eye(3)
                centre = np.array([p.position.x, p.position.y, p.position.z]) + rotation @ [q.x, q.y, q.z]
                axes = rotation @ pd.rotation_matrix(obj.primitive_poses[0].orientation)
                centres.append((centre, axes))
        observed, off = {}, []
        for placed in self.pallet.placed:
            a = placed.placement
            want = np.array([a.x, a.y, a.base+placed.height/2])
            closest = min(centres, key=lambda c: np.linalg.norm(c[0]-want), default=None)
            if closest is None or np.linalg.norm(closest[0]-want) > .015:
                off.append(placed.name)
            else:
                position, axes = closest
                surface = position + axes[:, 2]*placed.height/2
                observed[placed.name] = (surface[0], surface[1], math.atan2(axes[1, 0], axes[0, 0]))
        self.observed = observed
        return off

    def candidates(self, grasp, label, **kwargs):
        return options(self.pallet, self.pallet_area, self.item(grasp, label),
                       grasp.obj.code, self.observed, **kwargs)

    def spot(self, grasp, area, label=None, prefer='low', upper=False, min_layer=1, skip=()):
        if area != 'pallet':
            return super().spot(grasp, area, label, prefer, upper, min_layer, skip)
        choices = self.candidates(grasp, label, upper=upper, min_layer=min_layer, skip=skip)
        return choices[0].spot if choices else None

    def where_to(self, grasp, label):
        if label == '?' or self.destination(label) is None:
            return None, 'unclassified object'
        choices = self.candidates(grasp, label)
        if choices:
            best = choices[0]
            code = grasp.obj.code
            paired = (code in ('B6', 'C1') and best.station in USUAL[code] and best.spot.layer > 1
                      and not blocks_open_column(self.pallet, self.pallet_area, best, pd.CATALOG[code].height))
            if label != 'F' or paired:
                return 'pallet', None
        if label == 'F' and self.spot(grasp, 'F'):
            return 'F', None
        return ('pallet', None) if choices else (None, 'no legal support or free space')

    def request_ik(self, pose, avoid_collisions, seed=None):
        deadline = getattr(self, '_grasp_limit', None)
        if deadline is None:
            return super().request_ik(pose, avoid_collisions, seed)
        if time.monotonic() >= deadline:
            return None
        self._planning_until = deadline
        try:
            return super().request_ik(pose, avoid_collisions, seed)
        except pd.Failure:
            if time.monotonic() >= deadline:
                return None
            raise
        finally:
            self._planning_until = None

    def plan_grasp(self, obj, objects):
        self._grasp_limit = time.monotonic()+1.5
        try:
            grasp, reason = super().plan_grasp(obj, objects)
            if grasp is None or self.pallet_area != X290 or obj.shape != 'cylinder':
                return grasp, reason
            # Keep the upper rim below the inner knuckle. Recheck both
            # poses at the raised TCP with the original time budget. The
            # buffer, inspection and release all use this same offset.
            # A high grip on a long cylinder gives it too much leverage
            # to tilt while turning out of the forward inspection pose.
            z = grasp.tcp_z + (.002 if pd.CATALOG[obj.code].height >= .100 else .005)
            if not self.fingers_free(obj, objects, grasp.yaw, grasp.open_angle, z):
                return None, 'cylinder approach obstructed'
            p = obj.pose.position
            above = pd.tool_pose(p.x, p.y, z+pd.APPROACH, grasp.yaw)
            joints = self.solve_ik(above, True, grasp.above_joints)
            if joints is None or self.solve_ik(pd.tool_pose(p.x, p.y, z, grasp.yaw), False, joints) is None:
                return None, 'no IK for raised cylinder grasp'
            return pd.Grasp(obj, grasp.yaw, grasp.open_angle, z, joints), reason
        finally:
            if time.monotonic() >= self._grasp_limit:
                self.get_logger().warning(f'GRASP_LIMIT {obj.code}: stopped testing IK after 1.5 s')
            self._grasp_limit = None

    def choose(self, objects):
        def priority(obj):
            label = self.prelabel(obj)
            # Among fragile parts, remove one beside a potential next
            # grasp first. It can unlock a small, otherwise crowded part.
            xy = obj.pose.position
            beside = label == 'F' and any(
                other is not obj and other.accepted and self.prelabel(other) is None
                and math.hypot(xy.x-other.pose.position.x, xy.y-other.pose.position.y) < .105
                for other in objects)
            return (self.attempts(obj), label != 'H', label == 'F', not beside,
                    obj.code not in BASES, -obj.height)

        blocked = Counter()
        deferred = None
        for obj in sorted((o for o in objects if o.accepted and not self.is_skipped(o)), key=priority):
            grasp, reason = self.plan_grasp(obj, objects)
            if grasp is None:
                blocked[reason] += 1
                continue
            label = self.prelabel(obj)
            # N may use the deck or an upper surface. If neither this nor
            # a buffer fits an unknown part, there is no reason to lift it.
            if label in (None, 'N', '?'):
                choices = self.candidates(grasp, 'N')
                if choices:
                    best = choices[0]
                    wide = best.station in (4, 6) and obj.code not in ('C4', 'H3')
                    if (best.spot.layer == 1 and (best.station not in USUAL[obj.code] or wide)
                            or blocks_open_column(self.pallet, self.pallet_area, best,
                                                  pd.CATALOG[obj.code].height)):
                        # Keep the last wide deck slot or side approach
                        # available while another visible part can stack.
                        self.get_logger().info(f'KEEP_CLEAR {obj.code}: try other visible parts first')
                        deferred = deferred or grasp
                        continue
                    return grasp
                # A free N buffer behind the loaded pallet does not create
                # a support. Leave unmatched parts on the supply instead.
                if label in (None, '?') and self.spot(grasp, 'F'):
                    deferred = deferred or grasp
                    continue
            elif self.where_to(grasp, label)[0] is not None:
                return grasp
            blocked[f'no room for {obj.code} ({label or "unseen"})'] += 1
        if deferred is not None:
            return deferred
        self.get_logger().info(f'CAPACITY no eligible pick | {len(objects)} visible | {dict(blocked)}')
        return None

    def skip(self, obj, reason, permanent=False):
        super().skip(obj, reason, permanent or 'no short checked route' in reason or 'no legal support' in reason)

    def place(self, grasp, where=None, label=None, prefer='low', upper=False, min_layer=1):
        if where == 'back':
            # Recovery must be able to return the item to its original pose.
            return super().place(grasp, where)
        where = where or 'pallet'
        it = self.item(grasp, label)
        code = grasp.obj.code
        if where == 'pallet':
            choices = self.candidates(grasp, label, upper=upper, min_layer=min_layer)
        else:
            choices = buffer_options(self.buffers, self.areas[where], it)
        if not choices:
            raise pd.Failure('no legal support or free space')
        deadline = time.monotonic()+BUDGET
        try:
            route = self.select_route(grasp, where, choices, deadline=deadline)
        except NoRoute:
            if where != 'pallet' or deadline-time.monotonic() < .25:
                raise
            excluded = [(c.spot.x, c.spot.y, c.spot.closing) for c in choices]
            fallback = self.candidates(grasp, label, upper=upper, min_layer=min_layer, skip=excluded)
            if not fallback or deadline-time.monotonic() < .1:
                raise
            route = self.select_route(grasp, where, fallback, deadline=deadline)
        found = route.candidate.spot
        x, y, yaw = float(found.x), float(found.y), route.yaw
        self.execute_straight(route.path, f'carry {code}')
        gap = self.settled_opening()
        if abs(gap - grasp.obj.grasp_width) > pd.GAP_TOLERANCE:
            raise pd.Failure(f'{code} was lost during carry (gap {gap:.3f})')
        if self.refill_pending:
            if where in self.areas and self.areas[where][2] < .3:
                self.refill_pending = False
                self.get_logger().info('REFILL WAIT: F buffer beside the staging area')
            else:
                self.refill_on(code)
        end, _ = final_state(route.path)
        if np.max(np.abs(np.subtract(end, self.arm()))) > .01:
            raise pd.Failure('arm did not reach the start of the planned descent')
        self.execute_straight(route.descent, f'lower {code}')
        # As in the base task the final 20 mm are for contact.
        contact = pd.tool_pose(x, y, route.place, yaw)
        self.straight(contact, False, f'lower {code} the last 2 cm')
        self.set_gripper(grasp.open_angle, f'release {code}')
        if not self.wait_attached(False, timeout=2.):
            raise pd.Failure(f'{code} still attached after release')
        try:
            self.straight(pd.tool_pose(x, y, route.place+.02, yaw), False, 'retreat the first 2 cm')
            self.straight(pd.tool_pose(x, y, route.above, yaw), True, 'retreat')
        except pd.Failure as error:
            raise RuntimeError(f'{code} released but retreat blocked: {error}') from error
        if where in self.areas:
            self.buffered += 1
            self.buffers.add(f'{code}@{where}{self.buffered}', 'N', found, it.height, it.shape)
        else:
            self.pallet.add(it.name, label, found, it.height, it.shape)
            self.report_disturbed(it.name)
            if self.disturbed:
                raise RuntimeError(f'Pallet changed after {it.name}: {sorted(self.disturbed)}')
            if found.layer > 1:
                self.get_logger().info(f'{code} stacked on {", ".join(found.on)} '
                                       f'({found.support:.0%} supported, layer {found.layer})')
        return x, y, yaw, found

    def load_before_blocked(self):
        for item in list(self.stored['F']):
            if item.name in self.tried_buffers:
                continue
            choices = self.candidates(item.grasp, item.label)
            if not threatened(self.pallet, self.observed, item, choices):
                continue
            self.get_logger().info(f'LOAD_EARLY {item.obj.code}: protect a low release from a rising neighbour')
            self.move_to(self.scan_joints, 'return to scan before buffer')
            line = self.unload('F', item, 'low')
            if line:
                self.loaded_early.append(line)

    def unload(self, buffer, item, prefer):
        """Use the known buffer pose once. Replanning after the same failure
        used to cost another pick, return and release of an identical part.
        """
        if item.name in self.tried_buffers:
            return None
        code = item.obj.code
        choices = self.candidates(item.grasp, item.label)
        candidates = [(c, access(self.pallet, self.observed, item.grasp, c)) for c in choices]
        feasible = [(c, yaws) for c, yaws in candidates if yaws]
        if not feasible:
            reason = 'no support' if not choices else 'camera would be blocked'
            self.get_logger().warning(f'BUFFER_SKIP {code}: {reason}, stays in {buffer} buffer')
            return None
        self.tried_buffers.add(item.name)
        target, yaws = feasible[0]
        started = time.monotonic()
        self.status(f'loading {code} ({item.label}) from {pd.AREA_NAMES[buffer]}')
        grasp = copy.deepcopy(item.grasp)
        try:
            normal = min(yaws, key=lambda yaw: abs(math.remainder(yaw-grasp.yaw, 2*math.pi)))
            if math.cos(normal-grasp.yaw) < -.9:
                grasp.yaw += math.pi
            self.aim(grasp)
            if len(self.stored[buffer]) == 1:
                grasp = self.aligned_buffer_grasp(grasp, target.spot)
            self.pick(grasp, from_buffer=True)
            x, y, _, spot = self.place(grasp, 'pallet', item.label, prefer)
        except pd.BlockedBufferApproach as error:
            self.get_logger().warning(f'BUFFER_SKIP {code}: {error}')
            return None
        except pd.Failure as error:
            self.get_logger().warning(f'BUFFER_RETURN {code}: {error}')
            self.recover(grasp)
            return None
        self.buffers.remove(item.name)
        self.stored[buffer].remove(item)
        self.get_logger().info(f'loaded {code} ({item.label}) from {pd.AREA_NAMES[buffer]} onto the pallet at '
                               f'({x:.3f}, {y:.3f}, layer {spot.layer}) in {time.monotonic()-started:.1f} s')
        return f'{code}:{item.label}'

    def buffer_priority(self, item):
        """Use the least flexible part first; count each support only once."""
        sites = {tuple(sorted(option.spot.on)) or (option.station,)
                 for option in self.candidates(item.grasp, item.label)
                 if access(self.pallet, self.observed, item.grasp, option)}
        return (not sites, len(sites), -pd.CATALOG[item.obj.code].height)

    def clear_stack_before_return(self):
        """At the near pallet, leave the last low column vertically before turning."""
        if self.pallet_area != X290 or not self.pallet.placed:
            return
        here = self.tf.lookup_transform(pd.WORLD, pd.TCP, pd.Time()).transform
        x, y, z = here.translation.x, here.translation.y, here.translation.z
        xa, xb, ya, yb = self.pallet_area
        # Same clearance above the stack as PickDemo.buffer_waypoints().
        high = max(self.pallet.max_height, self.buffers.max_height) + .030
        if not (xa <= x <= xb and ya <= y <= yb) or z >= high-.001:
            return
        if not self.wait_attached(False, timeout=2.):
            raise RuntimeError('Cannot lift before final return with a part attached')
        target = pd.Pose()
        target.position.x, target.position.y, target.position.z = x, y, high
        target.orientation = here.rotation
        self.get_logger().info(f'PALLET_EXIT vertical lift from Z {z:.4f} to {high:.4f} m')
        self.straight(target, True, 'clear pallet before final return', max_duration=5.5)

    def load(self):
        done = list(self.loaded_early)
        for buffer in ('N', 'F'):
            remaining = [it for it in self.stored[buffer] if it.name not in self.tried_buffers]
            while remaining:
                # Re-evaluate after each release: F closes its support.
                item = min(remaining, key=self.buffer_priority)
                remaining.remove(item)
                line = self.unload(buffer, item, 'low')
                if line:
                    done.append(line)
        self.clear_stack_before_return()
        return done


def main():
    check_session()
    rclpy.init()
    node = CapacityPick()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            # The headless launch may stop the process during ROS cleanup.
            pass
