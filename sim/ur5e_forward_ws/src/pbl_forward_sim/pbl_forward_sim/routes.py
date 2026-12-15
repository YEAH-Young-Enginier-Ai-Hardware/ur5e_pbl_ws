"""Short, collision-checked Cartesian transfers with a shared planning budget."""
import copy
from dataclasses import dataclass
import json
import math
import time

import numpy as np
from pbl_task import pick_demo as pd

from .capacity_layout import approach_z, PREFERRED_ENTRY_Z, X290
from .support import mount_blocker


# Limits for rejecting inefficient *plans*, not speed commands.
BUDGET = 1.8
MAX_CARRY = 8.
MAX_LOWER = 5.5
MAX_EXCESS_DEG = 135.
MAX_WRIST_DEG = 125.
MAX_CANDIDATES = 5


def final_state(solution):
    path = solution.joint_trajectory
    last = path.points[-1]
    result = dict(zip(path.joint_names, last.positions))
    duration = last.time_from_start
    return [result[name] for name in pd.ARM_JOINTS], duration.sec + duration.nanosec*1e-9


def assess(start, end, travel, duration):
    direct = np.degrees(np.abs(np.subtract(end, start))).sum()
    total = float(np.sum(travel))
    excess = max(0., total-direct)
    if not (np.isfinite(direct) and np.isfinite(total) and np.isfinite(duration)):
        raise pd.Failure('non-finite carry preview')
    if travel[5] > MAX_WRIST_DEG:
        raise pd.Failure(f'wrist travel {travel[5]:.1f} deg exceeds {MAX_WRIST_DEG:g} deg')
    if duration > MAX_CARRY:
        raise pd.Failure(f'carry duration {duration:.2f} s exceeds {MAX_CARRY:g} s')
    if excess > MAX_EXCESS_DEG or (excess > 60. and total > 1.60*direct):
        raise pd.Failure(f'detour {total:.1f} deg vs endpoint travel {direct:.1f} deg')
    return excess


@dataclass
class Transfer:
    candidate: object
    yaw: float
    above: float
    place: float
    path: object
    descent: object
    score: float
    record: dict


class NoRoute(pd.Failure):
    """All attempts rejected before starting a transfer."""


def clearance(board, here, spot, minimum):
    """Highest support underneath a transfer corridor, before MoveIt checks.

    Include the radius of both footprints and release error. Remote towers
    must not force the entire arm to lift beyond the far edge's reach.
    """
    x, y = here.translation.x, here.translation.y
    dx, dy = spot.x-x, spot.y-y
    height = minimum
    for p in board.placed:
        a = p.placement
        t = ((a.x-x)*dx + (a.y-y)*dy) / max(dx*dx+dy*dy, 1e-9)
        t = max(0., min(1., t))
        if math.hypot(a.x-x-t*dx, a.y-y-t*dy) < .125:
            height = max(height, a.base+p.height)
    return height


def lift_waypoint(here, goal, *, near_pallet=False):
    """Reach clearance before crossing the pallet, blending the inspection exit."""
    pose = pd.Pose()
    x, y = here.translation.x, here.translation.y
    pose.position.x, pose.position.y = x, y
    pose.position.z = goal.position.z
    pose.orientation = copy.deepcopy(here.rotation)
    # Only blend out of the front camera pose over the clear staging area.
    # At a buffer start, lift straight up beside the neighbouring objects.
    if x > .75 and abs(y) < .05 and here.translation.z > .25:
        # The steeper lift to a high support can consume the entire
        # transfer budget. Move toward the pallet during that lift, but
        # reach full clearance while still on the near side of the deck.
        high = goal.position.z >= PREFERRED_ENTRY_Z
        if near_pallet:
            # At X290 turn toward the auxiliary table early. Delay the
            # inward swing on lower entries to limit joint reversals.
            dx, dy, t = (.50, .55, .50) if high else (.35, .55, .40)
        else:
            dx, dy, t = (.35, .43, .35) if high else (.22, .22, .22)
        pose.position.x += dx*(goal.position.x-x)
        pose.position.y += dy*(goal.position.y-y)
        a, b = [np.array([q.x, q.y, q.z, q.w]) for q in (here.rotation, goal.orientation)]
        if a @ b < 0.:
            b = -b
        value = (1.-t)*a + t*b
        q = pose.orientation
        q.x, q.y, q.z, q.w = (value/np.linalg.norm(value)).tolist()
    return pose


def windings(spot, wrist):
    """Prefer the nearer equivalent vertical wrist orientation at an X grasp."""
    if spot.closing == 'y':
        return [math.pi/2, -math.pi/2]
    pan = math.atan2(spot.y, spot.x) - math.asin(.134/math.hypot(spot.x, spot.y))
    return sorted([0., math.pi], key=lambda yaw: abs(pan+math.pi/2-yaw-wrist))


def prefer_far(transfers):
    """Use distance only within a small group of equivalent short paths."""
    fastest = min(transfers, key=lambda t: t.score)
    comparable = [t for t in transfers if t.score <= fastest.score+.25
                  and t.candidate.cost <= fastest.candidate.cost+.15
                  and t.record['carry'] <= fastest.record['carry']+.25
                  and t.record['travel'] <= fastest.record['travel']+12.
                  and t.record['wrist'] <= fastest.record['wrist']+10.]
    return max(comparable,
               key=lambda t: (math.hypot(t.candidate.spot.x, t.candidate.spot.y), -t.score))


class RoutePlanner:
    _planning_until = None

    def wait(self, future, timeout, what):
        # Bound planning service calls only. Never cancel an executing move
        # because its earlier path-search deadline has expired.
        deadline = self._planning_until
        if deadline is None:
            return super().wait(future, timeout, what)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            future.cancel()
            raise pd.Failure('planning budget reached')
        try:
            return super().wait(future, min(timeout, remaining), what)
        finally:
            if not future.done():
                future.cancel()

    def plan_option(self, grasp, where, candidate, yaw, here, start):
        spot = candidate.spot
        target_z = spot.base + .003 + grasp.tcp_z - pd.TABLE_Z
        obstruction = mount_blocker(self.pallet, self.observed, spot, yaw, target_z)
        if obstruction:
            raise pd.Failure(f'release clearance: {obstruction}')
        above = max(target_z+pd.APPROACH, self.carry_height(grasp))
        if where in ('pallet', 'N'):
            highest = clearance(self.pallet, here, spot, pd.TABLE_Z+pd.BUFFER_TALLEST)
            minimum = max(self.carry_height(grasp), highest+.030+grasp.tcp_z-pd.TABLE_Z)
            above = approach_z(spot.x, spot.y, target_z, minimum, pd.APPROACH)
            if above is None:
                raise pd.Failure('approach outside upright working range')
        goal = pd.tool_pose(spot.x, spot.y, float(above), yaw)
        via = []
        if where in ('pallet', 'N') and here.translation.z < above-.01:
            via.append(lift_waypoint(here, goal,
                                     near_pallet=where == 'pallet' and self.pallet_area == X290))
        path = self.plan_straight(goal, True, 'preview carry', self.carry_speed,
                                  max_duration=MAX_CARRY, start=start, via=via)
        travel = self.check_arm_path(path.joint_trajectory, 'preview carry', start)
        end, duration = final_state(path)
        excess = assess(start, end, travel, duration)
        lower = self.plan_straight(pd.tool_pose(spot.x, spot.y, target_z+.020, yaw),
                                   True, 'preview lower', max_duration=MAX_LOWER, start=end)
        self.check_arm_path(lower.joint_trajectory, 'preview lower', end)
        _, seconds = final_state(lower)
        # Compare actual time-scaled paths. Include wrist rotation to return
        # to scan, without ever executing a preliminary test motion.
        score = (duration + .5*seconds + np.sum(travel)/300 + excess/120
                 + abs(end[5]-self.scan_joints[5])*.35 + candidate.cost)
        record = dict(carry=round(duration, 3), lower=round(seconds, 3), height=round(above, 4),
                      descent_mm=round(1000*(above-target_z), 2),
                      travel=round(float(np.sum(travel)), 2), excess=round(excess, 2),
                      wrist=round(float(travel[5]), 2), score=round(float(score), 3))
        return Transfer(candidate, yaw, above, target_z, path, lower, score, record)

    def select_route(self, grasp, where, options, *, deadline=None):
        if not self.check_cables:
            raise RuntimeError('Route evaluation requires joint travel checks')
        started = time.monotonic()
        self._planning_until = deadline if deadline is not None else started+BUDGET
        available = self._planning_until - started
        rows, best, feasible = [], None, []
        try:
            here = self.tf.lookup_transform(pd.WORLD, pd.TCP, pd.Time()).transform
            start = list(self.arm())
            # Try the short winding of several positions before a half-turn
            # at the first one. Cylinders may additionally close across X.
            plans = []
            for rank, candidate in enumerate(options[:MAX_CANDIDATES]):
                spot = candidate.spot
                for flip, yaw in enumerate(windings(spot, start[5])):
                    plans.append((flip, rank, yaw, candidate))
            for flip, rank, yaw, candidate in sorted(plans):
                spot = candidate.spot
                if time.monotonic() >= self._planning_until:
                    break
                # A valid short winding does not need its 180 degree mate.
                if flip and best:
                    break
                if best and rank >= 2 and candidate.cost > best.candidate.cost+2.:
                    continue
                row = dict(rank=rank, xy=[round(spot.x, 4), round(spot.y, 4)],
                           layer=spot.layer, yaw=round(math.degrees(yaw)))
                before = time.monotonic()
                try:
                    route = self.plan_option(grasp, where, candidate, yaw, here, start)
                except pd.Failure as error:
                    row['reject'] = str(error)
                else:
                    row.update(route.record)
                    route.record = row
                    feasible.append(route)
                    if best is None or route.score < best.score:
                        best = route
                row['ms'] = round(1000*(time.monotonic()-before), 1)
                rows.append(row)
        finally:
            self._planning_until = None
        elapsed = time.monotonic()-started
        if where == 'pallet' and len(feasible) > 1:
            best = prefer_far(feasible)
        selected = next((i for i, row in enumerate(rows) if best and row is best.record), None)
        line = dict(code=grasp.obj.code, area=where, choices=len(options),
                    ms=round(1000*elapsed, 1), budget_hit=elapsed >= available, selected=selected, trials=rows)
        self.get_logger().info('ROUTE '+json.dumps(line, ensure_ascii=False, separators=(',', ':')))
        if hasattr(self, 'route_log'):
            self.route_log.append(line)
        if not best:
            raise NoRoute(f'{where}: no short checked route among {len(rows)} previews ({elapsed:.2f} s)')
        return best
