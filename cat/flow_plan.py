"""Planner v1 at run time (numpy + ONNX Runtime or TensorRT): one replan of Click-and-Traverse OnlinePlanner.plan_block.

Inputs are the robot's: a start state (MuJoCo-style qpos [36] / qvel [35] in the map frame, floor at z = 0), the
robot-centred scene grid built from the executor's fields (FieldGrid sdf: obstacles only, floor excluded, as the
training bank's), and the route goal `horizon` s ahead. K samples are drawn with classifier-free guidance, scored
with the 497-sphere body cover against the same grid, and the chosen chunk is returned in the map frame with the start
pose prepended (21 frames, 0.1 s apart), as tracking.ReferenceTracker.set_plan takes it.

Files: cat/wholebody/planner_v1/ (cat/tests/ship_planner.py: scene.onnx, vel.onnx, planner.npz, planner.json).
Ported from cat_mjlab/planner/{online,grid,metrics,fk,data,model}.py; ship_planner.py checks one full replan against
the training code.
"""
import json
import math
from pathlib import Path

import numpy as np

CELL = 0.05
X0, NX = -0.50, 40
Y0, NY = -0.80, 32
Z0, NZ = 0.00, 36
SHAPE = (NX, NY, NZ)
SDF_LO, SDF_HI = -0.10, 0.40
H, FRAME_DIM, STATE_DIM, GOAL_DIM = 20, 35, 67, 5


def wrap(a):
    return np.remainder(np.asarray(a) + math.pi, 2*math.pi) - math.pi


def heading_of(q):
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))


def euler_zyx(q):
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
    return roll, pitch, heading_of(q)


def quat_from_euler(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (np.cos(roll/2), np.sin(roll/2), np.cos(pitch/2), np.sin(pitch/2), np.cos(yaw/2), np.sin(yaw/2))
    return np.stack((cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy), -1)


def quat_to_mat(q):
    q = np.asarray(q, float)
    q = q/np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y),
                     2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x),
                     2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)), -1).reshape(*q.shape[:-1], 3, 3)


def planner_state(qpos, qvel):
    """[67]: joints, joint velocities, pelvis z, roll, pitch, world linear velocity in the heading frame, body angular
    velocity (online.planner_state)."""
    roll, pitch, yaw = euler_zyx(qpos[3:7])
    c, s = math.cos(yaw), math.sin(yaw)
    lin = np.array([c*qvel[0] + s*qvel[1], -s*qvel[0] + c*qvel[1], qvel[2]])
    return np.concatenate((qpos[7:36], qvel[6:35], [qpos[2], roll, pitch], lin, qvel[3:6])).astype(np.float32)


def cell_centres():
    xs = X0 + CELL*(np.arange(NX) + .5); ys = Y0 + CELL*(np.arange(NY) + .5); zs = Z0 + CELL*(np.arange(NZ) + .5)
    return np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), -1)


_CENTRES = cell_centres().reshape(-1, 3)


def quantize(sdf):
    return np.round((np.clip(sdf, SDF_LO, SDF_HI) - SDF_LO)/(SDF_HI - SDF_LO)*255).astype(np.uint8)


def dequantize(q):
    return q.astype(np.float32)/255*(SDF_HI - SDF_LO) + SDF_LO


def trilinear(values, origin, dx, points):
    """Standard trilinear sample of a grid of POINT values (origin + i*dx) at world points [N, 3]; points outside read
    the border value (grid.sample_bank_sdf)."""
    shape = np.array(values.shape)
    u = (np.asarray(points, float) - origin)/dx
    u = np.minimum(np.maximum(u, 0.), shape - 1)
    i0 = np.minimum(np.floor(u), shape - 2).astype(int)
    f = u - i0
    out = np.zeros(len(u))
    for cx in (0, 1):
        wx = f[:, 0] if cx else 1 - f[:, 0]
        for cy in (0, 1):
            wy = f[:, 1] if cy else 1 - f[:, 1]
            for cz in (0, 1):
                wz = f[:, 2] if cz else 1 - f[:, 2]
                out += values[i0[:, 0] + cx, i0[:, 1] + cy, i0[:, 2] + cz]*wx*wy*wz
    return out


def scene_grid(fields, origin_xy, yaw):
    """uint8 [40, 32, 36] local grid (chunk frame: origin_xy, x along yaw, z from the floor) from a FieldGrid's sdf."""
    c, s = math.cos(yaw), math.sin(yaw)
    p = _CENTRES
    world = np.stack((c*p[:, 0] - s*p[:, 1] + origin_xy[0], s*p[:, 0] + c*p[:, 1] + origin_xy[1], p[:, 2]), -1)
    return quantize(trilinear(fields.sdf, fields.origin, fields.dx, world)).reshape(SHAPE)


def sample_local_grid(grid, points):
    """grid.sample_local_grid for one dequantized grid [40, 32, 36] at chunk-frame points [N, 3]; outside = SDF_HI."""
    sdf = dequantize(grid) if grid.dtype == np.uint8 else grid
    u = np.stack(((points[:, 0] - X0)/CELL - .5, (points[:, 1] - Y0)/CELL - .5, (points[:, 2] - Z0)/CELL - .5), -1)
    size = np.array(SHAPE, float)
    inside = ((u >= 0) & (u <= size - 1)).all(-1)
    u = np.minimum(np.maximum(u, 0.), size - 1.0001)
    i0 = np.floor(u).astype(int); f = u - i0
    out = np.zeros(len(points), np.float32)
    for cx in (0, 1):
        wx = f[:, 0] if cx else 1 - f[:, 0]
        for cy in (0, 1):
            wy = f[:, 1] if cy else 1 - f[:, 1]
            for cz in (0, 1):
                wz = f[:, 2] if cz else 1 - f[:, 2]
                out += sdf[i0[:, 0] + cx, i0[:, 1] + cy, i0[:, 2] + cz]*wx*wy*wz
    return np.where(inside, out, SDF_HI)


class BodyCover:
    """Forward kinematics of the training MJCF (free root + hinges, fk.TorchFK) and the 497-sphere cover
    (fk.BodySpheres) in numpy, from the table in planner.npz."""

    def __init__(self, table):
        t = table
        self.parent = [int(x) for x in t['body_parent']]
        self.body_pos = np.asarray(t['body_pos'], float); self.body_rot = quat_to_mat(t['body_quat'])
        self.jtype, self.jadr = np.asarray(t['joint_type']), np.asarray(t['joint_qposadr'])
        self.jaxis = np.asarray(t['joint_axis'], float); self.janchor = np.asarray(t['joint_anchor'], float)
        self.jq0 = np.asarray(t['joint_q0'], float)
        self.bodies = np.asarray(t['sphere_body']); self.local = np.asarray(t['sphere_local'], float)
        self.radius = np.asarray(t['sphere_radius'], np.float32); self.hand = np.asarray(t['sphere_hand'], bool)

    def fk(self, qpos):
        """qpos [N, 36] -> xpos [N, nbody, 3], xmat [N, nbody, 3, 3]."""
        n = len(qpos); nb = len(self.parent)
        pos = np.zeros((n, nb, 3)); rot = np.zeros((n, nb, 3, 3)); rot[:, 0] = np.eye(3)
        for b in range(1, nb):
            if self.jtype[b] == 0:                          # mjJNT_FREE
                a = self.jadr[b]
                pos[:, b] = qpos[:, a:a + 3]; rot[:, b] = quat_to_mat(qpos[:, a + 3:a + 7]); continue
            p, r = pos[:, self.parent[b]], rot[:, self.parent[b]]
            x = p + r @ self.body_pos[b]
            m = r @ self.body_rot[b]
            if self.jtype[b] == 3:                          # mjJNT_HINGE
                axis = self.jaxis[b]/max(np.linalg.norm(self.jaxis[b]), 1e-12)
                k = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
                ang = qpos[:, self.jadr[b]] - self.jq0[b]
                rodrigues = np.eye(3) + np.sin(ang)[:, None, None]*k + (1 - np.cos(ang))[:, None, None]*(k @ k)
                xanchor = x + m @ self.janchor[b]
                m = m @ rodrigues
                x = xanchor - m @ self.janchor[b]
            elif self.jtype[b] != -1:
                raise ValueError('unsupported joint type')
            pos[:, b] = x; rot[:, b] = m
        return pos, rot

    def centres(self, qpos):
        """qpos [..., 36] -> sphere centres [..., 497, 3]."""
        q = np.asarray(qpos, float); shape = q.shape[:-1]
        pos, rot = self.fk(q.reshape(-1, q.shape[-1]))
        c = pos[:, self.bodies] + np.einsum('nsij,sj->nsi', rot[:, self.bodies], self.local)
        return c.reshape(*shape, len(self.radius), 3)


def chunk_qpos(chunk):
    """Chunk frames [..., 35] -> chunk-frame qpos [..., 36] (data.chunk_qpos)."""
    quat = quat_from_euler(chunk[..., 4], chunk[..., 5], chunk[..., 3])
    return np.concatenate((chunk[..., 0:3], quat, chunk[..., 6:]), -1)


def heading_offsets(samples):
    return [0.]*samples if samples < 3 else [0.]*(samples - 2) + [math.pi/2, -math.pi/2]


class OnnxNets:
    def __init__(self, folder, providers=('CPUExecutionProvider',), threads=None):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        if threads:
            opt.intra_op_num_threads = int(threads)
        self.scene = ort.InferenceSession(str(Path(folder)/'scene.onnx'), opt, providers=list(providers))
        self.vel = ort.InferenceSession(str(Path(folder)/'vel.onnx'), opt, providers=list(providers))

    def tokens(self, grid_f):
        return self.scene.run(None, {'grid': grid_f})[0]

    def velocity(self, x, t, state, goal, tokens):
        return self.vel.run(None, {'x': x, 't': t, 'state': state, 'goal': goal, 'tokens': tokens})[0]


class FlowPlan:
    """One replan (online.OnlinePlanner.plan_block for one robot, select = 'clear')."""

    def __init__(self, folder, backend='onnx', samples=4, steps=6, guidance=2.0, horizon=2.0, interval=(0.3, 1.0),
                 clear_cap=0.10, side_penalty=0.02, switch_penalty=0.10, seed=0, threads=None, nets=None):
        folder = Path(folder)
        t = np.load(folder/'planner.npz')
        self.info = json.loads((folder/'planner.json').read_text()) if (folder/'planner.json').exists() else {}
        self.state_mean, self.state_std = t['state_mean'], t['state_std']
        self.goal_mean, self.goal_std = t['goal_mean'], t['goal_std']
        self.chunk_mean, self.chunk_std = t['chunk_mean'], t['chunk_std']
        self.null = t['null_tokens'].astype(np.float32)
        self.cover = BodyCover(t)
        if nets is not None:
            self.nets = nets
        elif backend == 'onnx':
            self.nets = OnnxNets(folder, threads=threads)
        elif backend == 'trt':
            from trt_nets import TrtNets           # robot only (TensorRT engines built on the Jetson)
            self.nets = TrtNets(folder)
        else:
            raise ValueError('unknown planner backend ' + str(backend))
        self.samples, self.steps, self.guidance = int(samples), int(steps), float(guidance)
        self.horizon, self.interval = float(horizon), tuple(map(float, interval))
        self.clear_cap, self.side_penalty, self.switch_penalty = float(clear_cap), float(side_penalty), float(switch_penalty)
        self.offsets = np.array(heading_offsets(self.samples))
        self.rng = np.random.default_rng(seed)

    def sample(self, state, goals, grid, noise=None):
        """Denormalised chunks [K, 20, 35] for state [67], goals [K, 5], grid uint8 [40, 32, 36]."""
        k = len(goals)
        st = np.repeat(((state - self.state_mean)/self.state_std)[None], k, 0).astype(np.float32)
        gl = ((goals - self.goal_mean)/self.goal_std).astype(np.float32)
        sdf = dequantize(grid)
        grid_f = ((sdf - (SDF_LO + SDF_HI)/2)/((SDF_HI - SDF_LO)/2)).transpose(2, 0, 1)[None].astype(np.float32)
        tokens = self.nets.tokens(grid_f)                                       # [1, 20, W]
        cond = np.concatenate((np.repeat(tokens, k, 0), np.repeat(self.null[None], k, 0))).astype(np.float32)
        x = (self.rng.standard_normal((k, H, FRAME_DIM)) if noise is None else noise).astype(np.float32)
        st2, gl2 = np.concatenate((st, st)), np.concatenate((gl, gl))
        for i in range(self.steps):
            t = np.full(2*k, i/self.steps, np.float32)
            v = self.nets.velocity(np.concatenate((x, x)), t, st2, gl2, cond)
            vs, v0 = v[:k], v[k:]
            x = x + (v0 + self.guidance*(vs - v0))/self.steps
        return x*self.chunk_std + self.chunk_mean

    def plan(self, qpos, qvel, grid, goal_xy, goal_yaw, route_speed, still=False, prev_xy=None, prev_yaw=None, noise=None):
        """qpos [36] / qvel [35] start state (map frame), grid uint8 (scene_grid at this start pose), goal (map),
        prev_xy [10, 2] / prev_yaw [10]: the executing plan 0.1..1.0 s ahead (None: no plan to stay close to).
        Returns dict: xy [21, 2], yaw, z [21], upper [21, 17], roll, pitch [21], legs [21, 12], interval, clear [K],
        score [K], best, chunks [K, 20, 35], goal [K, 5], origin, yaw0."""
        qpos, qvel = np.asarray(qpos, float), np.asarray(qvel, float)
        k = self.samples
        origin, yaw0 = qpos[:2].copy(), float(heading_of(qpos[3:7]))
        c, s = math.cos(yaw0), math.sin(yaw0)
        local = lambda d: np.stack((c*d[..., 0] + s*d[..., 1], -s*d[..., 0] + c*d[..., 1]), -1)
        state = planner_state(qpos, qvel)
        still = bool(still) or route_speed < .05
        end = np.zeros(2) if still else local(np.asarray(goal_xy, float) - origin)
        heading = 0. if still else float(wrap(goal_yaw - yaw0))
        offset = self.offsets*(not still)
        h = heading + offset
        speed = float(np.linalg.norm(end))/self.horizon
        goals = np.stack((np.full(k, end[0]), np.full(k, end[1]), np.sin(h), np.cos(h), np.full(k, speed)), -1)
        chunks = self.sample(state, goals, grid, noise)
        centres = self.cover.centres(chunk_qpos(chunks))                       # [K, 20, 497, 3]
        sdf = sample_local_grid(grid, centres.reshape(-1, 3)).reshape(centres.shape[:-1])
        clear = (sdf - self.cover.radius).reshape(k, -1).min(-1)
        score = np.minimum(clear, self.clear_cap) - self.side_penalty*np.abs(np.sin(offset))
        if prev_xy is not None:
            old = local(np.asarray(prev_xy, float) - origin)                     # [10, 2]
            gap = np.linalg.norm(chunks[:, :10, :2] - old[None], axis=-1).mean(-1)
            if prev_yaw is not None:
                gap = gap + .2*np.abs(wrap(yaw0 + chunks[:, :10, 3] - np.asarray(prev_yaw)[None])).mean(-1)
            score = score - self.switch_penalty*gap
        best = int(np.argmax(score))
        pick = chunks[best]
        xy = origin + np.stack((c*pick[:, 0] - s*pick[:, 1], s*pick[:, 0] + c*pick[:, 1]), -1)
        roll0, pitch0, _ = euler_zyx(qpos[3:7])
        lo, hi = self.interval
        return dict(xy=np.concatenate((origin[None], xy)), yaw=np.concatenate(([yaw0], yaw0 + pick[:, 3])),
                    z=np.concatenate(([qpos[2]], pick[:, 2])), upper=np.concatenate((qpos[None, 19:36], pick[:, 18:35])),
                    roll=np.concatenate(([roll0], pick[:, 4])), pitch=np.concatenate(([pitch0], pick[:, 5])),
                    legs=np.concatenate((qpos[None, 7:19], pick[:, 6:18])), interval=float(lo + (hi - lo)*self.rng.random()),
                    clear=clear, score=score, best=best, chunks=chunks, goal=goals, origin=origin, yaw0=yaw0)
