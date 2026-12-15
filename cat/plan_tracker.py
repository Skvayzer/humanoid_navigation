"""Plan reference for one robot (numpy): Click-and-Traverse cat_mjlab/tracking.py ReferenceTracker, 'plan' source only,
with the evaluation settings the plan-tracking policies were scored with (commit = True, continuity reanchor 0.5 m,
no fallback / retry / stall rules).

The tracker keeps a guidance path (5 cm polyline along the fields' guidance gf at 0.75 m, the training _track_dir),
the robot's progress s on it, and the executing plan chunk (21 frames every 0.1 s, map frame) with its clock plan_t.
It gives the policy's 41 reference inputs (features), the move flag (go), and the planner requests (request / take).

Differences from training, all because the planner runs in another process with a latency L instead of inside the
simulation step:
  * a request carries the start state of plan time plan_t + L_expected (continuation) or the measured state now
    (restart), and the previous plan 0.1..1.0 s after that start; when the answer arrives, its clock starts at the
    time elapsed since that start (plan_t = now - start time), and the next replan comes `interval` after the start;
  * the reference is dropped (valid = 0: the policy's reactive mode, as for training's 'none' source) while no plan
    has arrived yet, and when the executing plan is older than `stale_s` (the planner stopped answering);
  * the guidance path is sampled from the executor's current fields (they move with the robot and get re-solved),
    not from one static scene field.
"""
import math

import numpy as np

FEATURES = 41
HORIZONS = (0.1, 0.3, 0.6, 1.0)
UPPER_HORIZON = 0.3
H = 0.05
P = 160
LOST = 1.0
NOMINAL_Z = 0.78
PLAN_FRAMES = 21
PLAN_DT = 0.1
PATH_Z = 0.75


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def euler_quat(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll/2), math.sin(roll/2), math.cos(pitch/2), math.sin(pitch/2),
                              math.cos(yaw/2), math.sin(yaw/2))
    return np.array([cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy])


def field_direction(fields):
    """sample_dir for FieldGrid fields: unit horizontal guidance at (x, y, 0.75 m), zero where it vanishes. One point at a
    time with FieldGrid.sample's interpolation (its corner/weight pairing included) without its array overhead: the
    path is extended inside the 50 Hz control step."""
    gf, origin, dx = fields.gf, fields.origin, fields.dx
    top = np.asarray(gf.shape[:3]) - 2
    def sample(xy):
        u = [min(max((v - o)/dx, 0.), t) for v, o, t in zip((xy[0], xy[1], PATH_Z), origin, top)]
        b = [int(math.floor(x)) for x in u]; f = [x - i for x, i in zip(u, b)]
        g = np.zeros(2)
        for i in range(8):                     # corners x-fast, weights z-fast (FieldGrid.sample / training sampler)
            cx, cy, cz = i & 1, (i >> 1) & 1, (i >> 2) & 1
            a, bb, c = i >> 2, (i >> 1) & 1, i & 1
            w = (f[0] if a else 1 - f[0])*(f[1] if bb else 1 - f[1])*(f[2] if c else 1 - f[2])
            g += w*gf[b[0] + cx, b[1] + cy, b[2] + cz, :2]
        m = math.hypot(g[0], g[1])
        return g/m if m > 1e-3 else np.zeros(2)
    return sample


class PlanTracker:
    def __init__(self, nominal_upper, *, horizon=2.0, reanchor=0.5, stale_s=1.3, expected_latency_s=0.0):
        self.nominal_upper = np.asarray(nominal_upper, float).reshape(17)
        self.horizon, self.reanchor = float(horizon), float(reanchor)
        self.stale_s, self.latency = float(stale_s), float(expected_latency_s)
        self.plans = 0; self.drops = 0                  # counters over the tracker's life (diagnostics)
        self.reset(np.zeros(2), None)

    # ------------------------------------------------------------------ plan buffer
    def plan_at(self, t):
        """xy [2], yaw, z, upper [17] at plan time t (linear between frames, clamped to the chunk)."""
        u = min(max(t/PLAN_DT, 0.), PLAN_FRAMES - 1.)
        k0 = min(int(math.floor(u)), PLAN_FRAMES - 2); a = u - k0
        lerp = lambda x: x[k0] + a*(x[k0 + 1] - x[k0])
        y0, y1 = self.plan_yaw[k0], self.plan_yaw[k0 + 1]
        return lerp(self.plan_xy), y0 + a*wrap(y1 - y0), lerp(self.plan_z), lerp(self.plan_upper)

    def _interp(self, x, t):
        u = min(max(t/PLAN_DT, 0.), PLAN_FRAMES - 1.)
        k0 = min(int(math.floor(u)), PLAN_FRAMES - 2); a = u - k0
        return x[k0] + a*(x[k0 + 1] - x[k0])

    def plan_state(self, t):
        """qpos [36], qvel [35] of the plan at plan time t (tracking.plan_state): velocities over the next 0.1 s."""
        t1 = min(t + PLAN_DT, (PLAN_FRAMES - 1)*PLAN_DT)
        t0 = min(t, t1 - 1e-3); dt = max(t1 - t0, 1e-3)
        def at(tt):
            xy, yaw, z, up = self.plan_at(tt)
            return xy, yaw, z, self._interp(self.plan_roll, tt), self._interp(self.plan_pitch, tt), \
                np.concatenate((self._interp(self.plan_legs, tt), up))
        xy0, y0, z0, r0, p0, q0 = at(t0)
        xy1, y1, z1, r1, p1, q1 = at(t1)
        qpos = np.concatenate((xy0, [z0], euler_quat(r0, p0, y0), q0))
        qvel = np.concatenate(((xy1 - xy0)/dt, [(z1 - z0)/dt], [(r1 - r0)/dt, (p1 - p0)/dt, wrap(y1 - y0)/dt], (q1 - q0)/dt))
        return qpos, qvel

    # ------------------------------------------------------------------ guidance path
    def _point(self, s):
        u = min(max(s/H, 0.), max(self.count - 1, 0))
        k0 = int(math.floor(u)); k1 = min(k0 + 1, max(self.count - 1, 0)); a = u - k0
        return self.path[k0] + a*(self.path[k1] - self.path[k0])

    def _tangent(self, s):
        top = max(self.count - 1, 1)
        k0 = min(int(math.floor(max(s/H, 0.))), top - 1)
        d = self.path[k0 + 1] - self.path[k0]
        return math.atan2(d[1], d[0])

    def project(self, xy):
        d = np.linalg.norm(self.path[:self.count] - xy, axis=-1)
        k = int(np.argmin(d))
        return k*H, float(d[k])

    def _extend(self, sample_dir, steps):
        if sample_dir is None:
            return
        for _ in range(int(steps)):
            if self.count >= P:
                return
            last = self.path[self.count - 1]
            d = sample_dir(last)
            if np.linalg.norm(d) <= .5:
                return
            self.path[self.count] = last + H*d; self.count += 1

    def _shift(self):
        drop = max(int(math.floor((self.s - 1.0)/H)), 0)
        if drop <= 0:
            return
        idx = np.minimum(np.arange(P) + drop, P - 1)
        self.path = self.path[idx]; self.count = max(self.count - drop, 1); self.s -= drop*H

    def _restart_path(self, xy, sample_dir):
        # 30 points (1.5 m; training: 50): the farthest goal is 0.6 m/s x 2 s ahead, and step() extends the path by 2
        # points per control step back to 2.5 m. Keeps a restart inside the control step's budget on the Jetson.
        self.path = np.repeat(np.asarray(xy, float)[None, :2], P, 0); self.count = 1; self.s = 0.
        self._extend(sample_dir, 30)

    def rebuild_path(self, xy, sample_dir):
        """New guidance (re-solved fields, new goal): the path again from the robot."""
        self._restart_path(xy, sample_dir)

    # ------------------------------------------------------------------ episode and step
    def reset(self, root_xy, sample_dir, op_speed=0.):
        self._restart_path(root_xy, sample_dir)
        self.route_speed = float(op_speed)
        self.plan_xy = np.zeros((PLAN_FRAMES, 2)); self.plan_yaw = np.zeros(PLAN_FRAMES)
        self.plan_z = np.full(PLAN_FRAMES, NOMINAL_Z); self.plan_upper = np.zeros((PLAN_FRAMES, 17))
        self.plan_roll = np.zeros(PLAN_FRAMES); self.plan_pitch = np.zeros(PLAN_FRAMES); self.plan_legs = np.zeros((PLAN_FRAMES, 12))
        self.plan_t = 0.; self.replan_in = 0.; self.has_plan = False; self.speed = 0.; self.lost = False
        self.pending = None

    @property
    def valid(self):
        return self.has_plan

    def step(self, root_xy, dt, sample_dir, op_speed):
        """One control step (tracking.step for a plan world, commit = True). root_xy: the robot's map xy now."""
        root_xy = np.asarray(root_xy, float)[:2]
        s_robot, _ = self.project(root_xy)
        end = (self.count - 1)*H
        self.route_speed = float(op_speed)
        self.s = min(s_robot, end)
        if self.has_plan:
            here = self.plan_at(self.plan_t)[0]         # before the clock advances, as training
            self.plan_t = min(self.plan_t + dt, (PLAN_FRAMES - 1)*PLAN_DT)
            self.replan_in -= dt
            self.speed = float(np.linalg.norm(self.plan_at(self.plan_t + .3)[0] - here))/.3
            if self.plan_t > self.stale_s:              # the planner stopped answering: reactive mode
                self.has_plan = False; self.drops += 1; self.speed = 0.
        self._shift()
        if (self.count - 1)*H - self.s < 2.5:
            self._extend(sample_dir, 2)
        self.lost = self.has_plan and float(np.linalg.norm(self.plan_at(self.plan_t)[0] - root_xy)) > LOST
        if self.lost:                                   # tracking.reanchor: path from the robot, replan now
            self._restart_path(root_xy, sample_dir); self.replan_in = 0.

    def due(self):
        return self.pending is None and (not self.has_plan or self.replan_in <= 0)

    def request(self, now, qpos, qvel):
        """Planner request at time now: start state (plan continuation at plan_t + L, or the measured qpos [36] /
        qvel [35]), route goal, and the executing plan right after that start (switch penalty)."""
        qpos, qvel = np.asarray(qpos, float), np.asarray(qvel, float)
        t_start = self.plan_t + self.latency
        cont = self.has_plan and float(np.linalg.norm(qpos[:2] - self.plan_at(self.plan_t)[0])) < self.reanchor \
            and t_start + PLAN_DT <= (PLAN_FRAMES - 1)*PLAN_DT
        if cont:
            q0, v0 = self.plan_state(t_start)
            s0 = self.project(q0[:2])[0]
            start_time = now + self.latency
        else:
            q0, v0 = qpos, qvel
            s0 = self.s
            start_time = now
        s_goal = s0 + self.route_speed*self.horizon
        prev_xy = prev_yaw = None
        if self.has_plan:
            ahead = [self.plan_at((t_start if cont else self.plan_t) + .1*k) for k in range(1, 11)]
            prev_xy = np.array([a[0] for a in ahead]); prev_yaw = np.array([a[1] for a in ahead])
        req = dict(time=now, start_time=start_time, qpos=q0, qvel=v0, goal_xy=self._point(s_goal),
                   goal_yaw=self._tangent(s_goal), route_speed=self.route_speed, prev_xy=prev_xy, prev_yaw=prev_yaw,
                   continuing=bool(cont))
        self.pending = req
        return req

    def take(self, now, result):
        """A planner answer (flow_plan.FlowPlan.plan output plus the request it answers)."""
        req = self.pending
        self.pending = None
        if result is None or req is None:
            return False
        elapsed = max(now - req['start_time'], 0.)
        if elapsed > self.stale_s:
            self.drops += 1
            return False
        self.plan_xy, self.plan_yaw, self.plan_z = result['xy'], np.unwrap(result['yaw']), result['z']
        self.plan_upper, self.plan_roll, self.plan_pitch, self.plan_legs = result['upper'], result['roll'], result['pitch'], result['legs']
        self.plan_t = elapsed; self.replan_in = result['interval'] - elapsed; self.has_plan = True; self.plans += 1
        here = self.plan_at(self.plan_t)[0]
        self.speed = float(np.linalg.norm(self.plan_at(self.plan_t + .3)[0] - here))/.3
        return True

    def cancel(self):
        self.pending = None

    # ------------------------------------------------------------------ what the policy sees
    def go(self, root_xy):
        """tracking command's go flag: the plan moves (> 5 cm/s) and its 0.3 s point is more than 5 cm away."""
        if not self.has_plan:
            return False
        target = self.plan_at(self.plan_t + .3)[0]
        return self.speed > .05 and float(np.linalg.norm(target - np.asarray(root_xy, float)[:2])) > .05

    def features(self, est_xy, navi):
        """[41] in the heading frame navi (columns: heading x, y, z in the map), from the held pose est_xy."""
        f = np.zeros(FEATURES, np.float32)
        if not self.has_plan:
            return f
        yaw_now = math.atan2(navi[1, 0], navi[0, 0])
        f[0] = 1.
        for i, tau in enumerate(HORIZONS):
            xy, yaw, z, _ = self.plan_at(self.plan_t + tau)
            d = np.array([xy[0] - est_xy[0], xy[1] - est_xy[1], 0.]) @ navi
            dyaw = wrap(yaw - yaw_now)
            f[1 + 5*i:6 + 5*i] = (d[0], d[1], math.sin(dyaw), math.cos(dyaw), z - NOMINAL_Z)
        f[21] = f[22] = 1.
        f[23:40] = self.plan_at(self.plan_t + UPPER_HORIZON)[3] - self.nominal_upper
        f[40] = 1.
        return f
