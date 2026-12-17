"""Whole-body policy executor: modes, watchdogs and the 50 Hz control step. No middleware in here.

The caller feeds LowState (pelvis IMU + joints), SLAM poses (T_map_body) and operator commands, and calls
step(now) every 20 ms; step returns the LowCmd to publish (or None in IDLE/SHADOW). The ROS node and the
closed-loop MuJoCo harness wrap exactly this class.

Modes
  IDLE      nothing is published (Unitree's own controller, or nothing, drives the robot)
  SHADOW    the policy runs on live data, actions are logged, NOTHING is ever sent to the motors
  STAND_UP  3 s ramp from the measured posture to the nominal pose (robot hanging on the gantry)
  STAND     PD hold of the nominal pose (gantry only: there is no balance control in this mode)
  POLICY    policy targets + PD gains of the training contract + waist/arm gravity feedforward
  DAMP      kp = 0, kd = damping on all body joints; latched, entered on a critical fault or the remote's L2+B

Faults while walking (POLICY). A humanoid falls when it is damped, so DAMP is kept for what the policy cannot stand
through: L2+B, LowState lost or non-finite, invalid policy output, pelvis tilt / height (already falling), joints
beyond their limits, motor temperature, an internal error, the SLAM pose lost for `soft_pose_lost_s`, and control step
overruns that repeat. Everything else (fields stale, real obstacles stale, SLAM pose stale or jumping, outside the
geofence, a single overrun) is a SOFT HOLD: the policy stays on and balances in place (goal = here, as R1+B); only
R1+A walks on, and 'go' is refused while the cause lasts.

Active modes (STAND_UP..DAMP) publish every step, including DAMP: the motor drivers keep executing the last
command they received, so the executor must keep sending damping instead of going quiet.
"""
import math
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from wholebody_core import ObservationBuilder
from .frames import PelvisChain, heading, yaw_matrix
from wholebody_core import quat_matrix
from .lowlevel import LowCmd, NUM_BODY, remote_buttons, remote_sticks

IDLE, SHADOW, STAND_UP, STAND, POLICY, DAMP = 'IDLE', 'SHADOW', 'STAND_UP', 'STAND', 'POLICY', 'DAMP'
ACTIVE = (STAND_UP, STAND, POLICY, DAMP)


@dataclass
class Limits:
    lowstate_timeout_s: float = 0.05        # 25 LowState periods
    pose_timeout_s: float = 0.35            # FAST_LIO_G1 odometry: 50 Hz (the first pipeline: 10 Hz)
    pose_jump_m: float = 0.15               # + pose_speed_mps * dt between consecutive SLAM updates
    pose_jump_deg: float = 10.0             # + pose_rate_dps * dt
    pose_speed_mps: float = 1.5
    pose_rate_dps: float = 300.0
    fields_timeout_s: float = 8.0           # virtual scenes are static; the Jetson needs ~2-3 s per solve
    obstacle_timeout_s: float = 2.0         # real / both with the lidar layer: age of the cloud behind the sdf in use (a full
                                            # solve or the ~10 Hz refresh); without it a dead relay meant 8 s of blind walking
    step_budget_s: float = 0.018            # observe + policy + command; the policy dies at a full 20 ms delay
    step_budget_violations: int = 5         # consecutive
    step_hard_limit_s: float = 0.040
    max_tilt_deg: float = 40.0              # pelvis IMU, STAND/POLICY. 25 fired falsely ducking under the 1.16 m beam (16 Dec
                                            # 2026: 26 deg, policy pitch to -23 in a clean run): 40. A fall the rope holds up
                                            # reached 38 deg (2026-11-19) and is no longer caught by this alone
    min_pelvis_z_m: float = 0.45            # the sim's fall criterion
    joint_margin_rad: float = 0.20          # beyond the contract's soft limits
    max_policy_s: float = 0.0               # POLICY time limit [s]; 0: none (was 180 s for the first gantry runs)
    max_motor_temp_c: int = 90
    soft_pose_lost_s: float = 3.0           # soft hold on a stale SLAM pose; blind for this long -> DAMP
    overrun_damp_count: int = 3             # step overruns (hard limit or a run of budget violations) ...
    overrun_damp_window_s: float = 5.0      # ... this many within this window -> DAMP; fewer -> soft hold


@dataclass
class Config:
    mount: str = 'unitree_urdf'
    kp_scale: float = 1.0
    damp_kd: Optional[np.ndarray] = None    # default: contract kd x 2
    stand_up_s: float = 3.0
    stand_up_kp_start: float = 0.2          # fraction of the contract kp at the start of the ramp
    geofence: Optional[tuple] = None        # (xmin, xmax, ymin, ymax) of REAL free floor in the map; optional (None: no fence)
    use_imu_tilt: bool = True
    imu_heading: bool = True                # heading between SLAM updates from the pelvis IMU (offset fixed at the scan time)
    allow_active: bool = False              # the node sets this only with --active; otherwise motors are never driven
    remote_estop: frozenset = frozenset({'L2', 'B'})
    remote_stand: frozenset = frozenset({'L1', 'A'})
    remote_go: frozenset = frozenset({'R1', 'A'})
    remote_stop: frozenset = frozenset({'R1', 'B'})
    remote_reset: frozenset = frozenset({'L1', 'Y'})   # DAMP -> IDLE
    remote_balance: frozenset = frozenset({'L1', 'X'}) # STAND -> POLICY, goal = here
    remote_joy: frozenset = frozenset({'R1', 'X'})     # POLICY: the left stick moves the goal (like the demo's WASD)
    joy_min_m: float = 0.5                  # goal distance just past the dead zone ...
    joy_max_m: float = 1.5                  # ... and at full stick
    joy_deadzone: float = 0.2
    joy_update_m: float = 0.10              # re-plan when the wanted goal moved this much
    remote_hold_s: float = 0.5
    prefetch_radius_m: float = 2.0          # request the next waypoint's fields this far before the switch
    upper_filter: str = 'none'              # waist + arms command filter: none | avg2 | avg3 | avg4 | median3 | ema | butter2 | rate
    leg_filter: str = 'none'                # legs (0..11): none | avg2 | avg4. 16 Dec: combo_fix's leg targets zig-zag step to
                                            # step on the robot (~25 Hz buzz in knees/ankles); avg2 cancels it (+10 ms)
    upper_alpha: float = 0.5                # ema: weight of the new target
    upper_cutoff_hz: float = 6.0            # butter2: 2nd-order Butterworth low-pass cutoff
    upper_rate: float = 0.5                 # rate: slew limit of the commanded target, rad/s
    speed: Optional[float] = None           # operator speed, m/s (only for policies trained with it: contract 'command')
    arrive_radius_m: float = 0.25           # operator speed: stand within this of the final goal / hold point ...
    release_radius_m: float = 0.45          # ... and walk again only once farther than this (hysteresis)
    goal_fence_margin_m: float = 0.3        # an operator goal must lie this far inside the geofence
    hold_goal_tolerance_m: float = 0.5      # 'balance' starts the policy only on hold fields solved this close to here
    plan_latency_s: float = 0.08            # plan-tracking policies: expected planner answer time (continuation start)
    plan_stale_s: float = 1.3               # drop the reference (reactive mode) when the plan or a request is this old
    limits: Limits = field(default_factory=Limits)


class Fault(Exception):
    pass


class Executor:
    def __init__(self, contract, kinematics, infer: Callable, planner, fields_source, config=None, clock=time.monotonic,
                 plans=None):
        self.c, self.kin, self.infer, self.planner, self.fields_source = contract, kinematics, infer, planner, fields_source
        self.cfg = config or Config()
        self.clock = clock
        self.chain = PelvisChain(kinematics, self.cfg.mount)
        self.builder = ObservationBuilder(contract, kinematics, speed=self.cfg.speed)
        # plan-tracking policies: plans = a planner source (request(req, fields) / poll()); None = reactive mode (the
        # 41 reference inputs stay 0, as training's 'none' source)
        self.plans, self.tracker = plans, None
        if plans is not None:
            if not contract.get('tracker'):
                raise ValueError('a planner source needs a plan-tracking policy (contract tracker)')
            from plan_tracker import PlanTracker
            self.tracker = PlanTracker(contract['nominal'][12:], stale_s=self.cfg.plan_stale_s,
                                       expected_latency_s=self.cfg.plan_latency_s)
            self.builder.tracker = self.tracker
        self.plan_active = False; self.plan_new_world = False; self.plan_fields = None; self.plan_seq = 0; self.pelvis_hist = []   # plan_fields: goal of the path's fields
        self.damp_kd = np.asarray(self.cfg.damp_kd if self.cfg.damp_kd is not None else 2 * contract['kd'], float)
        self.mode = IDLE
        self.reason = 'start'
        self.state = None; self.pose = None; self.prev_pose = None
        self.fields = None; self.fields_time = None; self.field_goal = None; self.field_hold = False; self.next_field_request = 0.
        self.inflight = None                # what the pending field request is for: ('current'|'next'|'hold', waypoint, route)
        self.route_gen = 0                  # bumped with every new route: answers asked for an older one are dropped
        self.obstacles_time = None          # when the sdf in use last took in a lidar cloud (real obstacles)
        self.obstacles_grace_until = 0.     # after a world change: its first solve may take seconds
        self.prefetched = None              # (fields, goal, waypoint index) solved ahead of the waypoint switch
        self.mode_since = clock(); self.policy_started = None; self.builder_ready = False
        self.stand_from = None
        self.budget_violations = 0
        self.overrun_times = []             # recent step overruns (soft hold; repeated -> DAMP)
        self.soft = None                    # soft hold: dict(reason, since, cleared) while the policy balances in place
        self.held = {}                      # remote combo -> first time seen
        self.upper_state = None             # upper_filter memory (waist + arms)
        self.leg_state = None               # leg_filter memory
        self.joy = False                    # joystick mode: the left stick places the goal
        self.joy_heading = None             # robot heading when the stick left the dead zone (its 'forward')
        self.last = {}                      # diagnostics of the last step
        self.log = []                       # per-step records (caller decides what to keep)
        self.imu_heading_hist = []          # (time, unwrapped IMU heading) for the last ~1 s
        self.heading_offset = None          # SLAM chain heading - IMU heading, at the SLAM scan time

    # ------------------------------------------------------------------ inputs
    def on_lowstate(self, state):
        if state.received is None:
            state.received = self.clock()
        self.state = state
        h = heading(quat_matrix(state.quat_wxyz))
        if self.imu_heading_hist:
            last = self.imu_heading_hist[-1][1]; h = last + (h - last + np.pi) % (2 * np.pi) - np.pi     # unwrap
        self.imu_heading_hist.append((state.received, h))
        while len(self.imu_heading_hist) > 2 and self.imu_heading_hist[0][0] < state.received - 1.0:
            self.imu_heading_hist.pop(0)

    def _imu_heading_at(self, t):
        hist = self.imu_heading_hist
        if not hist:
            return None
        times = np.array([x[0] for x in hist]); values = np.array([x[1] for x in hist])
        return float(np.interp(t, times, values))

    def on_slam_pose(self, t_map_body, stamp, received=None, age_s=None):
        """T_map_body (4x4) from FAST-LIO + localisation. stamp: scan time (any clock); received: arrival on this
        executor's clock; age_s: how long before `received` the scan was taken (clock-independent)."""
        self.prev_pose = self.pose
        received = self.clock() if received is None else received
        taken = received - (age_s or 0.)
        self.pose = dict(t=np.asarray(t_map_body, float), stamp=stamp, received=received, taken=taken)
        if self.cfg.imu_heading and self.state is not None:
            imu_then = self._imu_heading_at(taken)
            chain = self.chain.pelvis_from_body(self.pose['t'], self.state.q)[:3, :3]
            if imu_then is not None:
                self.pose['heading_offset'] = heading(chain) - imu_then

    def command(self, name, source=None):
        """Operator command: shadow | stand | balance | go | stop | idle | damp | reset. True if accepted. source (remote
        L2+B, viewer, g1 op): goes into the DAMP reason, so a DAMP always says who asked for it."""
        try:
            return self._command(name, source)
        except Fault as exc:
            self.reason = 'refused %s: %s' % (name, exc)
            return False

    def _command(self, name, source=None):
        now = self.clock()
        if name == 'damp':
            return self._enter(DAMP, 'operator' if source is None else 'operator: %s' % source)
        if name == 'reset':
            if self.mode == DAMP:
                return self._enter(IDLE, 'operator reset after damp')
            return False
        if name == 'idle':
            if self.mode in (SHADOW, IDLE):
                return self._enter(IDLE, 'operator')
            return False                    # an active robot is never released silently: use damp
        if name == 'shadow' and self.mode == IDLE:
            self.builder_ready = False; self.planner.hold_xy = None
            return self._enter(SHADOW, 'operator')
        if name == 'stand' and self.mode == IDLE:
            if not self.cfg.allow_active:
                self.reason = 'refused: executor started without --active'; return False
            self._require_state(now)
            self.stand_from = self.state.q.copy()
            if self.last.get('pelvis_xy') is not None:     # solve "stay here" while standing: ready for 'balance'
                self.planner.hold_xy = np.asarray(self.last['pelvis_xy']); self._request_fields(now, force=True)
            return self._enter(STAND_UP, 'operator')
        if name == 'balance' and self.mode == STAND:
            # the policy takes over and stands in place (goal = here); 'go' then walks the scene
            self._check_policy_preconditions(now)
            if self.last.get('pelvis_xy') is None:
                raise Fault('no pelvis pose')
            self.builder_ready = False; self.planner.hold_xy = np.asarray(self.last['pelvis_xy'])
            self._request_fields(now, force=True)
            return self._enter(POLICY, 'operator balance')
        if name == 'go':
            if self.mode == STAND:
                self._check_policy_preconditions(now); self._check_route()
                self.builder_ready = False; self.planner.hold_xy = None; self.soft = None
                self._route_fields(now)
                return self._enter(POLICY, 'operator')
            if self.mode == POLICY and self.planner.hold_xy is not None:
                if self.soft is not None:               # walk on only once the cause is gone
                    self._check_policy_preconditions(now)
                    causes = self._soft_checks(now, self.last.get('pelvis_xy'), pose_jump=False)
                    if causes:
                        raise Fault('; '.join(causes))
                self._check_route()
                self.soft = None; self.reason = 'operator'
                self.planner.hold_xy = None; self._route_fields(now)
                self._resume()
                return True
        if name == 'joy' and self.mode == POLICY and self.soft is not None:
            self.reason = 'refused joy: %s (R1+A first)' % self.reason; return False
        if name == 'joy' and self.mode == POLICY and self.last.get('pelvis_xy') is not None:
            xy = np.asarray(self.last['pelvis_xy'])
            self._set_joy(True); self.planner.hold_xy = None; self._set_route(xy, xy)   # stand here until the stick moves
            self.next_field_request = 0.
            self.reason = 'joystick'; return True
        if name in ('stop', 'go', 'damp'):
            self._set_joy(False)
        if name == 'stop' and self.mode in (POLICY, SHADOW) and self.last.get('pelvis_xy') is not None:
            self.planner.hold_xy = np.asarray(self.last['pelvis_xy']); self._request_fields(now, force=True)
            return True
        self.reason = 'refused: %s in %s' % (name, self.mode)
        return False

    def set_goal(self, goal_xy, now=None):
        """Operator goal (a click in the viewer): straight route from the pelvis. Standing robots keep standing until
        'go'; a walking robot turns to it at once. Refused outside the geofence. True if accepted."""
        now = self.clock() if now is None else now
        xy = self.last.get('pelvis_xy'); g = np.asarray(goal_xy, float)[:2]; m = self.cfg.goal_fence_margin_m
        if xy is None:
            self.reason = 'refused goal: no pelvis pose'; return False
        fence = self.cfg.geofence
        if fence is not None and not (fence[0] + m <= g[0] <= fence[1] - m and fence[2] + m <= g[1] <= fence[3] - m):
            self.reason = 'refused goal (%.2f, %.2f): not %.1f m inside the geofence' % (g[0], g[1], m); return False
        self._set_route(xy, g)
        if self.mode == POLICY and self.planner.hold_xy is None:
            self._request_fields(now, force=True)
        self.reason = 'goal (%.2f, %.2f)' % (g[0], g[1])
        return True

    def replace_world(self, planner, now=None):
        """New virtual scene or obstacle source (its planner = the scene's waypoints). Refused while walking; the
        fields of the new world are asked for at once (answers for the old one are dropped by the source)."""
        now = self.clock() if now is None else now
        if self.mode == POLICY and self.planner.hold_xy is None:
            self.reason = 'refused: change the world while standing (stop first)'; return False
        planner.hold_xy = self.planner.hold_xy
        self.planner, self.prefetched, self.inflight = planner, None, None
        self.route_gen += 1; self.plan_new_world = True       # its first fields rebuild the planner's guidance path
        self.obstacles_grace_until = now + self.cfg.limits.fields_timeout_s     # the new world's first answer is still to come
        self._request_fields(now, force=True)
        return True

    # ------------------------------------------------------------------ helpers
    def _set_route(self, start, goal):
        """A new route. Fields asked for the old one (in flight or prefetched) must never be used for it: its
        waypoint indices mean other places."""
        self.planner.set_route(start, goal); self.prefetched = None; self.route_gen += 1

    def _enter(self, mode, reason):
        if self.mode == DAMP and mode not in (DAMP, IDLE):
            return False                    # damping is latched
        if mode != self.mode:
            self.mode, self.reason, self.mode_since = mode, reason, self.clock()
            if mode != POLICY:
                self._set_joy(False); self.soft = None
            if mode == POLICY:
                self.policy_started = self.mode_since
        return True

    def _require_state(self, now):
        s = self.state
        if s is None or now - s.received > self.cfg.limits.lowstate_timeout_s:
            raise Fault('no fresh LowState')
        if not (np.isfinite(s.q).all() and np.isfinite(s.dq).all() and np.isfinite(s.quat_wxyz).all()):
            raise Fault('non-finite LowState')
        return s

    def _check_policy_preconditions(self, now):
        if self.fields is None:
            raise Fault('no fields yet')
        if self.fields_time is None or now - self.fields_time > self.cfg.limits.fields_timeout_s:
            raise Fault('fields stale')           # refused here, not accepted and damped one step later
        self._check_obstacles(now)
        if self.pose is None or now - self.pose['received'] > self.cfg.limits.pose_timeout_s:
            raise Fault('no fresh SLAM pose')

    def _check_obstacles(self, now):
        """Real obstacles through the lidar layer: the sdf in use must come from a recent cloud."""
        fs = self.fields_source
        if getattr(fs, 'mode', 'virtual') == 'virtual' or not getattr(fs, 'dynamic', False) or now < self.obstacles_grace_until:
            return
        if self.obstacles_time is None or now - self.obstacles_time > self.cfg.limits.obstacle_timeout_s:
            raise Fault('real obstacles stale: no lidar update of the fields for %.1f s' %
                        (float('inf') if self.obstacles_time is None else now - self.obstacles_time))

    def _check_route(self):
        """'go': the rest of the route must stay inside the geofence (a scene laid out at the robot may not)."""
        f = self.cfg.geofence
        if f is None:
            return
        for x, y in np.asarray(self.planner.waypoints, float).reshape(-1, 2)[self.planner.active:]:
            if not (f[0] <= x <= f[1] and f[2] <= y <= f[3]):
                raise Fault('route leaves the geofence at (%.2f, %.2f)' % (x, y))

    def _request_fields(self, now, force=False):
        """Periodic / forced refresh of the active goal's fields; prefetch of the next waypoint when close."""
        xy = self.last.get('pelvis_xy')
        if xy is None:
            return
        p = self.planner
        if p.hold_xy is not None:
            if self.mode in (STAND_UP, STAND):
                p.hold_xy = np.asarray(xy, float).copy()     # on the gantry the hold point follows the robot
            kind, index, goal = 'hold', p.active, p.hold_xy
            # standing with its own fields in use: solve the route's fields too, so 'go' walks off at once
            if not force and self.mode in (STAND, POLICY) and self.field_hold and not p.reached and p.waypoints \
                    and (self.prefetched is None or self.prefetched[2] != p.active):
                kind, index, goal = 'route', p.active, p.waypoints[p.active]
        else:
            kind, index, goal = 'current', p.active, p.waypoints[p.active]
            close = np.linalg.norm(np.asarray(p.waypoints[p.active]) - xy) < self.cfg.prefetch_radius_m
            nxt = p.active + 1
            if not force and close and nxt < len(p.waypoints) and (self.prefetched is None or self.prefetched[2] != nxt) \
                    and self.fields is not None:
                kind, index, goal = 'next', nxt, p.waypoints[nxt]
        if force or kind in ('next', 'route') or now >= self.next_field_request:
            if self.fields_source.request(xy, goal):
                self.inflight = (kind, index, self.route_gen)
                if kind not in ('next', 'route'):
                    self.next_field_request = now + p.period
            elif force:                             # the worker is busy: ask again as soon as it is free
                self.next_field_request = 0.

    def _route_fields(self, now):
        """'go' from standing: the route's fields solved while standing at once, else solve them now."""
        p = self.planner
        if self.prefetched is not None and self.prefetched[2] == p.active:
            fields, goal, _ = self.prefetched; self.prefetched = None
            self._take_fields(now, fields, goal)
            self.next_field_request = now + p.period
        else:
            self._request_fields(now, force=True)

    def _take_fields(self, now, fields, goal, hold=False):
        previous_goal = self.field_goal
        self.fields, self.field_goal, self.field_hold = fields, goal, hold; self.fields_time = self.obstacles_time = now
        if self.plan_new_world:         # same goal, other obstacles (an edit while standing): the old path may cross them
            self.plan_fields = None; self.plan_new_world = False
        moved = previous_goal is None or np.linalg.norm(np.asarray(goal)[:2] - np.asarray(previous_goal)[:2]) > .05
        # training's stop latch keeps a stopped robot standing; a new goal (fields that arrived after the robot had
        # started stopping on the old goal's fields, as with slow field solves) resumes it, unless the scene is done
        if moved and self.builder_ready and not self.planner.reached and self.planner.hold_xy is None:
            self._resume()

    def _poll_fields(self, now):
        new = self.fields_source.poll()
        if new is None:
            return
        fields, goal = new
        kind, index, gen = self.inflight or ('current', self.planner.active, self.route_gen); self.inflight = None
        p = self.planner
        if gen != self.route_gen:                 # asked for a route replaced meanwhile (goal click, joystick, new world)
            self.next_field_request = 0.          # dropped; ask for the present route at once
            return
        if kind == 'next':
            if index == p.active + 1:
                self.prefetched = (fields, goal, index)       # held until the switch
            elif index == p.active:
                self._take_fields(now, fields, goal)          # the switch happened while it was being solved
        elif kind == 'route':
            if index == p.active and p.hold_xy is not None:
                self.prefetched = (fields, goal, index)       # held until 'go'
            elif index == p.active:
                self._take_fields(now, fields, goal)          # 'go' came while it was being solved
            else:
                self.next_field_request = 0.
        elif kind == 'hold' and p.hold_xy is not None:
            if np.linalg.norm(np.asarray(goal, float)[:2] - p.hold_xy) <= self.cfg.hold_goal_tolerance_m:
                self._take_fields(now, fields, goal, hold=True)
            else:                                 # the hold point moved while this was solved (stop -> go -> stop)
                self.next_field_request = 0.
        elif kind == 'current' and index == p.active and p.hold_xy is None:
            self._take_fields(now, fields, goal)
        elif self.fields is None:
            self._take_fields(now, fields, goal, hold=kind == 'hold')
        # anything else is a stale answer to an outdated question: dropped

    def _refresh_fields(self, now):
        """Real obstacles: swap in the lidar refresh of the fields in use (same window and goal, newer sdf), start the
        next one. Sources without refresh (virtual-only, the simulators' DelayedFields) are left as they are."""
        fs = self.fields_source
        if not hasattr(fs, 'refresh'):
            return
        got = fs.take_refreshed()
        if got is not None:
            src, grid = got
            if self.fields is src:
                self.fields = grid; self.obstacles_time = now
            if self.prefetched is not None and self.prefetched[0] is src:
                self.prefetched = (grid,) + tuple(self.prefetched[1:])
        fs.hold([self.fields, self.prefetched[0] if self.prefetched is not None else None,
                 getattr(self.plans, 'holding', None)])         # the planner process reads that slot
        fs.refresh(self.fields, now)

    def _advance(self, now):
        """Waypoint switched: use the prefetched fields at once if they are for this waypoint, else solve now."""
        if self.prefetched is not None and self.prefetched[2] == self.planner.active:
            fields, goal, _ = self.prefetched; self.prefetched = None
            self._take_fields(now, fields, goal)
            self.next_field_request = now + self.planner.period
        else:
            self._request_fields(now, force=True)
            if self.builder_ready:
                self._resume()

    def _resume(self):
        """Undo the training stop latch for a new goal. stop > 50: walking; 1..50: stopping (the gait phase still
        runs, so walking on keeps it); 0: standing (restart the gait in anti-phase)."""
        if self.builder.stop <= 0:
            self.builder.rearm()
        elif self.builder.stop <= 50:
            self.builder.stop = 100

    def _pelvis(self, s):
        if self.pose is None:
            return None
        imu = s.quat_wxyz if self.cfg.use_imu_tilt else None
        pos, quat, rot = self.chain.pelvis_pose(self.pose['t'], s.q, imu)
        offset = self.pose.get('heading_offset')
        if self.cfg.imu_heading and imu is not None and offset is not None and self.imu_heading_hist:
            rot = yaw_matrix(self.imu_heading_hist[-1][1] + offset - heading(rot)) @ rot
            from .frames import matrix_quat
            quat = matrix_quat(rot)
        return pos, quat, rot

    def _watchdogs(self, now, s, pelvis):
        L = self.cfg.limits
        if now - s.received > L.lowstate_timeout_s:
            raise Fault('LowState stale %.0f ms' % (1e3 * (now - s.received)))
        if not _finite_state(s):
            raise Fault('non-finite LowState')
        tilt = np.degrees(np.arccos(np.clip(np.abs(_gravity_z(s.quat_wxyz)), -1, 1)))
        if not tilt <= L.max_tilt_deg and self.mode in (STAND, POLICY):     # a robot hanging in the gantry may swing
            raise Fault('pelvis tilt %.0f deg' % tilt)
        lo, hi = self.c['soft_lower'] - L.joint_margin_rad, self.c['soft_upper'] + L.joint_margin_rad
        bad = np.flatnonzero((s.q < lo) | (s.q > hi))
        if len(bad) and self.mode in (STAND, POLICY):
            raise Fault('joint %s outside limits' % self.c['joint_order'][bad[0]])
        if s.temperature is not None and np.max(s.temperature) > L.max_motor_temp_c:
            raise Fault('motor temperature %d C' % np.max(s.temperature))
        if self.mode == POLICY:
            if pelvis is not None and pelvis[0][2] < L.min_pelvis_z_m:
                raise Fault('pelvis height %.2f m' % pelvis[0][2])
            causes = self._soft_checks(now, None if pelvis is None else pelvis[0][:2])
            if causes:
                self._soft_hold(now, '; '.join(causes), rehold=any(c.startswith('SLAM pose jump') for c in causes))
            elif self.soft is not None and not self.soft['cleared']:
                self.soft['cleared'] = True
                self.reason = 'soft hold (%s): cleared, R1+A walks on' % self.soft['reason']

    def _soft_checks(self, now, xy, pose_jump=True):
        """Causes of a soft hold (POLICY): the robot is fine, its world model is not. Raises Fault only for a SLAM pose
        lost so long that balancing on the last one is blind."""
        L = self.cfg.limits
        causes = []
        if self.pose is None or now - self.pose['received'] > L.pose_timeout_s:
            lost = now - (self.pose['received'] if self.pose is not None else self.mode_since)
            if lost > L.soft_pose_lost_s:
                raise Fault('SLAM pose lost %.1f s' % lost)
            causes.append('SLAM pose stale')
        elif pose_jump and self.prev_pose is not None and self.pose is not self.last.get('checked_pose'):
            d = self.pose['t'][:3, 3] - self.prev_pose['t'][:3, 3]
            r = self.prev_pose['t'][:3, :3].T @ self.pose['t'][:3, :3]
            angle = np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
            dt = max(1e-3, self.pose['taken'] - self.prev_pose['taken'])
            self.last['checked_pose'] = self.pose
            if np.linalg.norm(d) > L.pose_jump_m + L.pose_speed_mps * dt or angle > L.pose_jump_deg + L.pose_rate_dps * dt:
                causes.append('SLAM pose jump %.2f m / %.0f deg' % (np.linalg.norm(d), angle))
        if self.fields_time is None or now - self.fields_time > L.fields_timeout_s:
            causes.append('fields stale')
        try:
            self._check_obstacles(now)
        except Fault as exc:
            causes.append(str(exc))
        if xy is not None and self.cfg.geofence is not None:
            xmin, xmax, ymin, ymax = self.cfg.geofence
            if not (xmin <= xy[0] <= xmax and ymin <= xy[1] <= ymax):
                causes.append('outside geofence (%.2f, %.2f)' % (xy[0], xy[1]))
        if L.max_policy_s > 0 and self.policy_started is not None and now - self.policy_started > L.max_policy_s:
            causes.append('policy time limit')
        return causes

    def _soft_hold(self, now, cause, rehold=False):
        """Balance in place instead of DAMP (POLICY only): goal = here, as R1+B. rehold: the hold point moves to the
        pelvis as now seen (after a SLAM jump the robot has not moved, the map has; the old point would make it walk)."""
        if self.mode != POLICY:
            return
        xy = self.last.get('pelvis_xy')
        if self.soft is None:
            self.soft = dict(reason=cause, since=now, cleared=False)
            self._set_joy(False)
        else:
            self.soft.update(reason=cause, cleared=False)
        if xy is not None and (self.planner.hold_xy is None or rehold):
            self.planner.hold_xy = np.asarray(xy, float).copy(); self._request_fields(now, force=True)
        self.reason = 'soft hold: %s' % cause

    def _remote(self, now, s):
        pressed = remote_buttons(s.remote)
        if self.cfg.remote_estop <= pressed:
            return 'damp'
        for name, combo in (('reset', self.cfg.remote_reset), ('stand', self.cfg.remote_stand), ('balance', self.cfg.remote_balance),
                            ('go', self.cfg.remote_go), ('stop', self.cfg.remote_stop), ('joy', self.cfg.remote_joy)):
            if combo <= pressed:
                first = self.held.setdefault(name, now)
                if now - first >= self.cfg.remote_hold_s:
                    self.held[name] = float('inf')        # fire once per press
                    return name
            else:
                self.held.pop(name, None)
        return None

    # ------------------------------------------------------------------ the step
    def step(self, now=None):
        now = self.clock() if now is None else now
        t0 = time.perf_counter()
        s = self.state
        cmd = None
        try:
            if s is None:
                if self.mode in ACTIVE and self.mode != DAMP:
                    raise Fault('no LowState')
                return None
            remote = self._remote(now, s)               # first: L2+B must act whatever fails below
            if remote is not None:
                self.command(remote, 'remote L2+B' if remote == 'damp' else 'remote')
            if self.mode == DAMP:                       # latched damping never waits for perception, nor dies with it
                try:
                    self._perceive(now, s)              # still wanted: the status and a later 'stand' use the pose
                except Exception:
                    pass
                return self._damp(s)
            if self.mode in (STAND_UP, STAND, POLICY) and not _finite_state(s):
                raise Fault('non-finite LowState')      # before the kinematics, which reject it with another error
            pelvis = self._perceive(now, s)
            if self.mode in (STAND_UP, STAND, POLICY):
                self._watchdogs(now, s, pelvis)
            if self.mode == STAND_UP:
                cmd = self._stand(s, min(1., (now - self.mode_since) / self.cfg.stand_up_s))
                if now - self.mode_since >= self.cfg.stand_up_s:
                    self._enter(STAND, 'stand-up done')
            elif self.mode == STAND:
                cmd = self._stand(s, 1.)
            elif self.mode in (POLICY, SHADOW):
                cmd = self._policy(s, pelvis, now)
                if self.mode == SHADOW:
                    cmd = None                          # computed, logged, never sent
            return cmd
        except Fault as exc:
            return self._fault(s, str(exc))
        except Exception as exc:                        # a bug or bad data: the motors must not keep their last targets
            self.last['error'] = traceback.format_exc()
            return self._fault(s, 'internal error: %r' % (exc,), internal=True)
        finally:
            elapsed = time.perf_counter() - t0
            self.last.update(mode=self.mode, reason=self.reason, step_s=elapsed,
                             latency_s=(now - s.received + elapsed) if s is not None else None)
            if self.mode in (POLICY, STAND, STAND_UP):
                L = self.cfg.limits
                self.budget_violations = self.budget_violations + 1 if elapsed > L.step_budget_s else 0
                if elapsed > L.step_hard_limit_s or self.budget_violations >= L.step_budget_violations:
                    # one late step is not a fall: soft hold; repeated overruns mean the policy can no longer keep time
                    self.budget_violations = 0
                    self.overrun_times = [t for t in self.overrun_times if now - t < L.overrun_damp_window_s] + [now]
                    text = 'control step overrun %.1f ms' % (1e3 * elapsed)
                    if len(self.overrun_times) >= L.overrun_damp_count:
                        self._enter(DAMP, '%s (%d in %.0f s)' % (text, len(self.overrun_times), L.overrun_damp_window_s))
                    elif self.mode == POLICY:
                        self._soft_hold(now, text)
                    else:
                        self.reason = text

    def _perceive(self, now, s):
        """Fields in, pelvis pose, route progress, field requests. Returns the pelvis pose (or None without SLAM)."""
        self._poll_fields(now)
        self._refresh_fields(now)
        pelvis = self._pelvis(s)
        if pelvis is not None:
            self.last['pelvis_xy'] = pelvis[0][:2].copy()
            if self.joy and self.mode == POLICY:
                self._joystick(s, pelvis)
            if self.planner.update(pelvis[0]):
                self._advance(now)
            self._request_fields(now)
        return pelvis

    def _fault(self, s, text, internal=False):
        if self.mode in ACTIVE:
            self._enter(DAMP, text)
            return self._damp(s) if s is not None else None
        if self.mode == SHADOW:
            self.reason = 'shadow paused: %s' % text; self.builder_ready = False
        elif internal:
            self.reason = text
        return None

    def _damp(self, s):
        q = np.where(np.isfinite(s.q), s.q, 0.)        # kp = 0: the target does not act, but the command must be finite
        return LowCmd.body(s.mode_machine, q, np.zeros(NUM_BODY), self.damp_kd, tau=np.zeros(NUM_BODY))

    def _stand(self, s, alpha):
        target = (1 - alpha) * self.stand_from + alpha * self.c['nominal'] if self.stand_from is not None else self.c['nominal']
        kp = self.c['kp'] * self.cfg.kp_scale * (self.cfg.stand_up_kp_start + (1 - self.cfg.stand_up_kp_start) * alpha)
        ff = np.zeros(NUM_BODY)
        if self.c['upper_gravity_compensation']:
            ff[12:] = self.kin.upper_gravity(s.q, s.quat_wxyz)
        return LowCmd.body(s.mode_machine, target, kp, self.c['kd'], tau=ff)

    def _arrived(self, pos):
        """Operator-speed policies: at the final waypoint or the hold point, stand (arrive / release hysteresis)."""
        p = self.planner
        target = p.hold_xy if p.hold_xy is not None else (p.waypoints[-1] if p.active == len(p.waypoints) - 1 else None)
        if target is None:
            return False
        distance = float(np.linalg.norm(np.asarray(pos, float)[:2] - np.asarray(target, float)[:2]))
        return distance < (self.cfg.release_radius_m if self.builder.arrived else self.cfg.arrive_radius_m)

    def _policy(self, s, pelvis, now):
        if pelvis is None:
            raise Fault('no pelvis pose')
        if self.fields is None:
            raise Fault('no fields')
        pos, quat, rot = pelvis
        self.last['policy_wait'] = None
        if not self.builder_ready:
            hold = self.planner.hold_xy
            if hold is not None and not (self.field_hold and
                                         np.linalg.norm(np.asarray(self.field_goal)[:2] - hold) <= self.cfg.hold_goal_tolerance_m):
                self.last['policy_wait'] = 'fields of the hold point'
                return self._stand(s, 1.)               # never start on another goal's fields: the policy would walk
            obs = self.builder.reset(s.q, pos, quat, self.fields, dq=s.dq, gyro=s.gyro, pelvis_rotation=rot)
            self.builder_ready = True; self.upper_state = None; self.leg_state = None; self.plan_active = False; self.pelvis_hist = []
            self._plan(now, s, pos, quat)
        else:
            if self.cfg.speed is not None:
                self.builder.arrived = self._arrived(pos)
            self._plan(now, s, pos, quat)
            obs = self.builder.observe(s.q, s.dq, s.gyro, pos, quat, self.fields, pelvis_rotation=rot)
        action = np.asarray(self.infer(obs), float)
        if action.shape != (NUM_BODY,) or not np.isfinite(action).all():
            raise Fault('invalid policy output')
        if self.mode == SHADOW and self.reason.startswith('shadow paused'):
            self.reason = 'shadow'                      # recovered: a full policy step ran again
        policy_targets = self.builder.act(action)
        targets = self._filter_legs(self._filter_upper(policy_targets))
        ff = np.zeros(NUM_BODY)
        if self.c['upper_gravity_compensation']:
            ff[12:] = self.kin.upper_gravity(s.q, quat)
        self.last.update(action=action, targets=targets, policy_targets=policy_targets, command=self.builder.command.copy(), heading=heading(rot),
                         goal=np.asarray(self.planner.goal, float).copy())
        return LowCmd.body(s.mode_machine, targets, self.c['kp'] * self.cfg.kp_scale, self.c['kd'], tau=ff)


    def _plan(self, now, s, pos, quat):
        """Plan reference (training order: tracker step, re-anchor, replan; then the observation). Active while walking
        to a goal; in hold / stop / arrival the reference is dropped and the policy stands in its reactive mode."""
        tr = self.tracker
        if tr is None:
            return
        from plan_tracker import field_direction
        pos = np.asarray(pos, float)
        self.pelvis_hist.append((now, pos.copy()))
        while len(self.pelvis_hist) > 2 and self.pelvis_hist[0][0] < now - 0.2:
            self.pelvis_hist.pop(0)
        direction = field_direction(self.fields)
        active = self.planner.hold_xy is None and not self.builder.arrived and self.cfg.speed is not None
        if not active:
            if self.plan_active:
                tr.reset(pos[:2], None); self.plan_active = False
            self.last['plan'] = dict(valid=False, active=False, plans=tr.plans, drops=tr.drops)
            return
        if not self.plan_active:
            tr.reset(pos[:2], direction, self.cfg.speed); self.plan_active = True
            self.plan_fields = None if self.field_goal is None else np.asarray(self.field_goal, float)[:2]
        else:
            tr.step(pos[:2], self.c['control_dt'], direction, self.cfg.speed)
        got = self.plans.poll()
        if got is not None and tr.pending is not None and got.get('id') == tr.pending.get('id'):
            tr.take(now, got)
            self.last['plan_result'] = got
        if tr.lost:
            tr.cancel()
        if tr.pending is not None and now - tr.pending['time'] > self.cfg.plan_stale_s:
            tr.cancel(); tr.drops += 1                  # the planner never answered: ask again
        goal = None if self.field_goal is None else np.asarray(self.field_goal, float)[:2]
        if tr.has_plan and goal is not None and self.plan_fields is not None \
                and np.linalg.norm(goal - self.plan_fields) > .05:
            tr.cancel(); tr.replan_in = 0.               # fields toward a new goal: replan now, not at the next interval
        if tr.due():
            if goal is not None and (self.plan_fields is None or np.linalg.norm(goal - self.plan_fields) > .05):
                # fields toward another goal (waypoint switch, operator click): the route follows the new guidance.
                # Lidar refreshes of the same goal keep the path (training's field is static; the planner's grid
                # carries the obstacles)
                tr.rebuild_path(pos[:2], direction); self.plan_fields = goal
            (t0, p0), (t1, p1) = self.pelvis_hist[0], self.pelvis_hist[-1]
            velocity = (p1 - p0)/(t1 - t0) if t1 - t0 > 0.05 else np.zeros(3)
            qpos = np.concatenate((pos, quat, s.q)); qvel = np.concatenate((velocity, s.gyro, s.dq))
            req = tr.request(now, qpos, qvel)
            self.plan_seq += 1; req['id'] = self.plan_seq
            if not self.plans.request(req, self.fields):
                tr.cancel()
        self.last['plan'] = dict(valid=tr.valid, active=True, plan_t=tr.plan_t, plans=tr.plans, drops=tr.drops,
                                 go=tr.go(pos[:2]), speed=tr.speed, pending=tr.pending is not None)

    def _set_joy(self, on):
        """Joystick mode on/off; while on, the field source may solve several goals at once (fast goal updates)."""
        self.joy, self.joy_heading = on, None
        if hasattr(self.fields_source, 'max_pending'):
            self.fields_source.max_pending = getattr(self.fields_source, 'n', 1) if on else 1

    def _joystick(self, s, pelvis):
        """The demo's WASD on the left stick: the goal goes out in the stick's direction, joy_min_m .. joy_max_m with
        the deflection, relative to the heading the robot had when the stick left the dead zone (so 'forward' does
        not turn with the robot), clipped into the geofence; stick centred -> goal = here."""
        lx, ly, _, _ = remote_sticks(s.remote)
        xy = pelvis[0][:2]; goal = self.planner.operator_goal; mag = min(1., math.hypot(lx, ly)); dz = self.cfg.joy_deadzone
        if mag > dz:
            if self.joy_heading is None:
                self.joy_heading = heading(pelvis[2])
            c, sn = math.cos(self.joy_heading), math.sin(self.joy_heading)
            d = np.array([ly, -lx]) / math.hypot(lx, ly)             # stick right = robot's -y
            dist = self.cfg.joy_min_m + (self.cfg.joy_max_m - self.cfg.joy_min_m) * (mag - dz) / (1 - dz)
            want = xy + dist * np.array([c * d[0] - sn * d[1], sn * d[0] + c * d[1]])
            fence, m = self.cfg.geofence, self.cfg.goal_fence_margin_m
            if fence is not None:
                want = np.clip(want, [fence[0] + m, fence[2] + m], [fence[1] - m, fence[3] - m])
        else:
            self.joy_heading = None
            want = goal if goal is not None and np.linalg.norm(goal - xy) < self.cfg.joy_update_m else xy
        if goal is None or np.linalg.norm(want - goal) > self.cfg.joy_update_m:
            self._set_route(xy, want); self.next_field_request = 0.

    def _filter_legs(self, raw):
        """Commanded leg targets (0..11), like _filter_upper: the policy keeps seeing its own unfiltered targets."""
        kind = self.cfg.leg_filter
        if kind == 'none':
            return raw
        u, out = raw[:12].copy(), raw.copy()
        if self.leg_state is None:
            self.leg_state = [u, u, u]
        h = self.leg_state
        if kind == 'avg2':                          # zero at 25 Hz, +10 ms
            out[:12] = 0.5 * (u + h[0])
        elif kind == 'avg4':                        # zeros at 12.5 and 25 Hz, +30 ms
            out[:12] = (u + h[0] + h[1] + h[2]) / 4.0
        else:
            raise Fault('unknown leg_filter %s' % kind)
        self.leg_state = [u, h[0], h[1]]
        return out

    def _filter_upper(self, raw):
        """Commanded waist/arm targets (12..28) from the policy's: the policy keeps seeing its own targets in the
        observation; only the motors get the filtered ones. Legs pass through. State resets when the policy starts."""
        kind, c = self.cfg.upper_filter, self.cfg
        if kind == 'none':
            return raw
        u, st, out = raw[12:].copy(), self.upper_state, raw.copy()
        if st is None:
            st = self.upper_state = dict(raw=[u, u, u], out=[u, u], last=u)
        dt = self.c['control_dt']
        if kind == 'avg2':                          # FIR zero at 25 Hz: cancels a step-to-step flip exactly
            y = 0.5 * (u + st['raw'][0])
        elif kind == 'avg4':                        # avg2 + a zero at 12.5 Hz (period-4 cycle seen on the robot with V7)
            y = (u + st['raw'][0] + st['raw'][1] + st['raw'][2]) / 4.0
        elif kind == 'avg3':
            y = (u + st['raw'][0] + st['raw'][1]) / 3.0
        elif kind == 'median3':                     # keeps steps, drops single-step spikes
            y = np.median(np.stack([u, st['raw'][0], st['raw'][1]]), axis=0)
        elif kind == 'ema':
            y = c.upper_alpha * u + (1 - c.upper_alpha) * st['out'][0]
        elif kind == 'butter2':                     # bilinear 2nd-order Butterworth low-pass
            k = np.tan(np.pi * c.upper_cutoff_hz * dt); n = 1 + np.sqrt(2) * k + k * k
            b0 = k * k / n; a1 = 2 * (k * k - 1) / n; a2 = (1 - np.sqrt(2) * k + k * k) / n
            y = b0 * (u + 2 * st['raw'][0] + st['raw'][1]) - a1 * st['out'][0] - a2 * st['out'][1]
        elif kind == 'rate':                        # tighter slew limit than the training's 2 rad/s
            step = c.upper_rate * dt
            y = st['out'][0] + np.clip(u - st['out'][0], -step, step)
        else:
            raise Fault('unknown upper_filter %s' % kind)
        st['raw'] = [u, st['raw'][0], st['raw'][1]]; st['out'] = [y, st['out'][0]]
        out[12:] = y
        return out


def _finite_state(s):
    """Joint state and IMU usable: finite, and a quaternion that is one (a zero or NaN one gives a NaN tilt)."""
    return bool(np.isfinite(s.q).all() and np.isfinite(s.dq).all() and np.isfinite(s.gyro).all()
                and np.isfinite(s.quat_wxyz).all() and 0.5 < np.linalg.norm(s.quat_wxyz) < 1.5)


def _gravity_z(quat_wxyz):
    w, x, y, z = np.asarray(quat_wxyz, float) / np.linalg.norm(quat_wxyz)
    return 1 - 2 * (x * x + y * y)           # R[2, 2]: cos(tilt)
