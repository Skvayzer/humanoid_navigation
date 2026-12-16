"""Real obstacles for the policy's fields in two layers, so that nothing slow runs while the robot walks.

  static   a prebuilt map of the room (map_builder's <name>.pcd): one signed distance field for the whole room, made
           offline (build_static, below) with the same skfmm sdf as training; at run time a window is just a crop.
  dynamic  the lidar points of the last ~0.5 s (cloud_relay /g1_slam/obstacles) minus the robot's own body and the
           gantry rope, minus what the static layer already explains: usually a few hundred voxels (a person, a
           moved chair). Their distance is stamped from a precomputed ball, truncated at DYN_RADIUS_M (the policy
           clips the sdf it observes at 0.5 m), ~10-20 ms instead of a 1-2 s FMM of the whole window.

  sdf = min(base, dynamic): base = static crop (and/or the virtual boxes); the window's guidance keeps the slow
  geodesic to the goal (fields.FieldWorker re-solves it ~1 Hz) and only its blending at walls is redone with the
  fresh sdf (wholebody_fields.mix_guidance), so obstacles reach the policy at the lidar rate.

  python -m g1_wholebody.esdf_layers <map.pcd> <out.npz> [--path <name>_path.csv] [--extent XMIN XMAX YMIN YMAX]
"""
import argparse
import math
from pathlib import Path

import numpy as np

from wholebody_sim import DX, WINDOW

REAL_Z = (0.25, 1.40)          # real obstacles (lidar and static map): above the floor and low clutter, below the window
                               # top. 0.25 since 2026-11-18; training's robot_perception keeps 0.10 (virtual scenes only)
DYN_RADIUS_M = 0.52            # dynamic distance truncation (just above the policy's 0.5 m sdf clip)
STATIC_MATCH_M = 0.08          # a lidar voxel this close to the base layer's surface is the base layer (localisation error)
BODY_RADIUS_M = 0.12           # around each limb segment / field site
TRUNK_RADIUS_M = 0.20          # pelvis-torso segment
ROPE_RADIUS_M = 0.20           # gantry rope: a vertical column of this radius up from the head (executor --rope-radius)
HEAD_RADIUS_M = 0.15           # and a ball round the head where it leaves the harness. Since 2026-12-16; it was a 0.5 m
                               # column above 1.0-1.2 m round the pelvis axis, which also took a ball or a person at
                               # the hands (bag 4) and, as a capsule, reached down to 0.7 m with its round end
ROPE_CONE_SLOPE = 1.0          # and, behind the head (away from the goal), a cone: radius ROPE_RADIUS_M + slope * height
ROPE_CONE_BELOW_M = 0.10       # above (head - this). The crane lags, so the rope trails back from the harness at up to
                               # ~45 deg, at 1.3-1.4 m: inside the obstacle band, outside the column; it was an obstacle
                               # behind the robot that pushed it forward (16 Dec 2026, real walls). Only behind: a beam
                               # ahead of or over the head stays an obstacle
ROPE_LOW_M = 0.20              # the head ball, the column and the cone sit this much lower (16 Dec 2026, from the viewer: the rope
                               # leaves the harness on the back, below the head site)
STAMP_MAX_VOXELS = 3000        # more dynamic voxels than this are stamped from 8 cm centres (marked occupied at 4 cm)
FREE_SDF = float(np.linalg.norm(np.array(WINDOW) * DX))     # training's sdf of an empty window


def fmm_sdf(blocked, dx=DX):
    """The training sdf of an occupancy (wholebody_fields.training_fields)."""
    import skfmm
    if not blocked.any():
        return np.full(blocked.shape, FREE_SDF, np.float32)
    return skfmm.distance(np.where(blocked, -1., 1.), dx=dx).astype(np.float32)


# ------------------------------------------------------------------------------------------------ static layer
def read_pcd(path):
    """x, y, z of a binary or ascii PCD with float32 x y z first (map_builder / FAST-LIO)."""
    raw = open(path, 'rb').read(); end = raw.index(b'DATA ') ; line_end = raw.index(b'\n', end)
    header = raw[:end].decode('ascii', 'replace').split('\n'); kind = raw[end + 5:line_end].strip()
    h = {ln.split()[0]: ln.split()[1:] for ln in header if ln.strip() and not ln.startswith('#')}
    fields, sizes, n = h['FIELDS'], [int(s) for s in h['SIZE']], int(h['POINTS'][0])
    if fields[:3] != ['x', 'y', 'z'] or set(h['TYPE'][:3]) != {'F'} or sizes[:3] != [4, 4, 4]:
        raise ValueError('%s: expected float32 x y z first' % path)
    if kind == b'binary':
        return np.frombuffer(raw[line_end + 1:line_end + 1 + n * sum(sizes)], np.uint8).reshape(n, sum(sizes))[:, :12].copy().view('<f4')
    if kind == b'ascii':
        return np.loadtxt(raw[line_end + 1:].decode().splitlines(), dtype=np.float32, ndmin=2)[:, :3]
    raise ValueError('%s: unsupported PCD data %s' % (path, kind))


def read_path_xy(path):
    """Trajectory csv (map_builder <name>_path.csv: t,x,y,z,..., or record_traj with map_x/map_y) -> map xy."""
    with open(path) as f:
        head = f.readline().strip().split(',')
    data = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    cols = (head.index('map_x'), head.index('map_y')) if 'map_x' in head else (1, 2)
    xy = data[:, cols]
    return xy[np.isfinite(xy).all(1)]


def build_static(points, extent, path_xy=None, clear_radius=0.35, z_range=REAL_Z, dx=DX):
    """Map points (map frame, floor at z = 0) -> dict(sdf [X, Y, Z] float32, first = centre of voxel 0, dx).
    The grid is on the windows' lattice (centres at (k + 1/2) dx, z from dx/2, WINDOW[2] layers), so a window is an
    exact crop. Points within clear_radius of the mapping path are dropped: the robot stood there, anything seen
    there is its own body or the gantry rope."""
    x0, x1, y0, y1 = extent
    first = np.array([(math.floor(x0 / dx) + .5) * dx, (math.floor(y0 / dx) + .5) * dx, dx / 2])
    shape = (int(math.ceil((x1 - first[0]) / dx)) + 1, int(math.ceil((y1 - first[1]) / dx)) + 1, WINDOW[2])
    p = np.asarray(points, float)
    p = p[(p[:, 2] > z_range[0]) & (p[:, 2] < z_range[1])]
    if path_xy is not None and len(path_xy):
        from scipy.spatial import cKDTree
        near, _ = cKDTree(np.asarray(path_xy)[:, :2]).query(p[:, :2], distance_upper_bound=clear_radius)
        p = p[~np.isfinite(near)]
    idx = np.floor((p - (first - dx / 2)) / dx).astype(int)
    idx = idx[(idx >= 0).all(1) & (idx < np.array(shape)).all(1)]
    occ = np.zeros(shape, bool); occ[tuple(idx.T)] = True
    return dict(sdf=fmm_sdf(occ, dx), first=first, dx=np.float64(dx), occupied=np.int64(occ.sum()),
                z_range=np.asarray(z_range, float))


class StaticEsdf:
    """A prebuilt static sdf (build_static's npz); crop() is a window of it, free (FREE_SDF) outside the map."""

    def __init__(self, path):
        d = np.load(path)
        self.sdf, self.first, self.dx = d['sdf'].astype(np.float32), d['first'].astype(float), float(d['dx'])
        if abs(self.dx - DX) > 1e-9 or self.sdf.shape[2] != WINDOW[2] or abs(self.first[2] - DX / 2) > 1e-6:
            raise ValueError('%s: not on the window lattice (dx %.3f, %d layers)' % (path, self.dx, self.sdf.shape[2]))
        # the band it was built for must be the lidar layer's: a map from before the band changed would load silently
        # with obstacles the lidar layer no longer sees (files without the entry: built with 0.10-1.40)
        self.z_range = tuple(float(v) for v in d['z_range']) if 'z_range' in d.files else (0.10, 1.40)
        if not np.allclose(self.z_range, REAL_Z, atol=1e-6):
            raise ValueError('%s was built for the band %.2f-%.2f m, the lidar layer uses %.2f-%.2f m: rebuild it '
                             '(g1.sh static-esdf <map>)' % (path, *self.z_range, *REAL_Z))
        self.path = str(path)

    def crop(self, first, shape):
        out = np.full(shape, FREE_SDF, np.float32)
        off = np.round((np.asarray(first, float)[:2] - self.first[:2]) / DX).astype(int)
        lo = np.maximum(off, 0); hi = np.minimum(off + np.array(shape[:2]), self.sdf.shape[:2])
        if (hi > lo).all():
            out[lo[0] - off[0]:hi[0] - off[0], lo[1] - off[1]:hi[1] - off[1]] = self.sdf[lo[0]:hi[0], lo[1]:hi[1]]
        return out


# ------------------------------------------------------------------------------------------------ the robot itself
def body_capsules(kin, q, pos, quat, rope_radius=ROPE_RADIUS_M):
    """Segments (a, b) and radii covering the robot (limb segments between body origins, the field sites) and the
    gantry rope above it, in the map frame: lidar points inside them are not obstacles."""
    from wholebody_core import quat_matrix
    bodies, sites, _ = kin.frames(q)
    base = np.eye(4); base[:3, :3] = quat_matrix(quat); base[:3, 3] = pos
    at = lambda t: (base @ t)[:3, 3]
    a, b, r = [], [], []
    for name, info in kin.bodies.items():
        if info['parent'] is not None:
            a.append(at(bodies[info['parent']])); b.append(at(bodies[name]))
            trunk = any(k in name for k in ('pelvis', 'torso', 'waist'))
            r.append(TRUNK_RADIUS_M if trunk else BODY_RADIUS_M)
    for t in sites.values():
        p = at(t); a.append(p); b.append(p); r.append(BODY_RADIUS_M)
    head = at(sites['head'])
    low = head - [0., 0., ROPE_LOW_M]                                                    # as rope_mask
    a.append(low); b.append(low); r.append(HEAD_RADIUS_M)                                # the head ball
    a.append(low + [0., 0., rope_radius]); b.append(np.r_[head[:2], 5.]); r.append(rope_radius)   # the rope: from the
    return np.array(a), np.array(b), np.array(r)                                         # head up (round end at its height)


def head_point(kin, q, pos, quat):
    """The model's head site in the map frame: where the gantry rope leaves the robot."""
    from wholebody_core import quat_matrix
    _, sites, _ = kin.frames(np.asarray(q, float))
    return quat_matrix(quat) @ sites['head'][:3, 3] + np.asarray(pos, float)


def rope_mask(points, head, rope_radius=ROPE_RADIUS_M, head_radius=HEAD_RADIUS_M, back=None,
              slope=ROPE_CONE_SLOPE, below=ROPE_CONE_BELOW_M, low=ROPE_LOW_M):
    """Points that are the gantry rope: within head_radius of the head, or above it within rope_radius of the vertical
    through it, or (back: horizontal unit vector away from the goal) behind the head in the cone that widens by
    `slope` per metre of height from `below` under the head. The ball, the column and the cone are `low` lower than the head."""
    p = np.asarray(points)[:, :3]; h = np.asarray(head, float); hl = h - [0., 0., low]
    horiz = np.linalg.norm(p[:, :2] - h[:2], axis=1)
    mask = (np.linalg.norm(p - hl, axis=1) < head_radius) | ((p[:, 2] >= hl[2]) & (horiz < rope_radius))
    if back is not None:
        dz = p[:, 2] - (hl[2] - below)
        mask |= (dz >= 0) & ((p[:, :2] - h[:2]) @ np.asarray(back, float)[:2] >= 0) & (horiz < rope_radius + slope * dz)
    return mask


def rope_back(head, goal_xy, quat_wxyz, near_m=0.3):
    """Where the rope trails: away from the goal (the crane follows the robot), or behind the pelvis heading at the goal."""
    v = np.asarray(head, float)[:2] - np.asarray(goal_xy, float)[:2] if goal_xy is not None else np.zeros(2)
    if np.linalg.norm(v) < near_m:
        from wholebody_core import quat_matrix
        v = -quat_matrix(quat_wxyz)[:2, 0]
    return v / max(np.linalg.norm(v), 1e-9)


SURFACE_MARGIN_M = 0.06       # a lidar point this close to the robot's mesh surface is the robot (lidar noise ~2 cm; 6 cm
                              # since 2026-12-16: walking bag 32 -> 4 false points, tools/self_filter_replay.py)
SCAN_SWEEP_S = 0.05           # a lidar point's time = its scan's centre +- half a scan (10 Hz): see BodySurface.inside
# tools/make_body_points.py; the Dex3 fingers curled as on the robot (tools/curl_body_points.py; the training model has
# them open, 7.5 cm longer, and the real thumbs stood out of the filter)
BODY_POINTS = Path(__file__).with_name('body_points_dex3.npz')


class BodySurface:
    """The robot's own surface (visual meshes of the training model, ~1 cm points per body) for the lidar self-filter.
    inside() tests each lidar point against the body posed at that point's own time (the nearest snapshot of the
    history), so a moving arm leaves no trail; grip_radius > 0 also drops everything that close to a palm (an object
    held in the hand: treated as part of the robot)."""

    REACH_M = 1.2                 # no part of the robot is farther from its pelvis (arms stretched: ~0.9 m)
    TIME_STEP_S = 0.05            # point times are grouped to this step (one posed body per group): the sweep's step

    def __init__(self, kin, path=BODY_POINTS, margin=SURFACE_MARGIN_M):
        from scipy.spatial import cKDTree
        d = np.load(path); names = [str(n) for n in d['names']]; pts, body = d['points'], d['body']
        known = set(kin.frames(np.zeros(29))[0])
        self.kin, self.margin, self.bodies = kin, float(margin), []
        for i, n in enumerate(names):
            if n not in known:
                continue
            p = pts[body == i].astype(float); c = p.mean(0)
            self.bodies.append((n, cKDTree(p), c, float(np.linalg.norm(p - c, axis=1).max()) + margin))
        self.palms = [n for n in kin.site_names if 'palm' in n]
        self.radii2 = np.array([r * r for _, _, _, r in self.bodies])
        self._memo = {}

    def posed(self, q, pos, quat):
        from wholebody_core import quat_matrix
        bodies, sites, _ = self.kin.frames(np.asarray(q, float))
        base = np.eye(4); base[:3, :3] = quat_matrix(quat); base[:3, 3] = pos
        return {n: base @ t for n, t in bodies.items()}, [(base @ sites[n])[:3, 3] for n in self.palms]

    def inside(self, points, history, grip_radius=0., sweep=0.):
        """points [N, 3] (or [N, 4] with the point's time in the history's clock); history: dict t [K], q [K, 29],
        pos [K, 3], quat [K, 4]. Returns a bool mask of the points that are the robot. sweep > 0: a point's time is only
        known to +-sweep s (on the robot: its scan's), so it is tested against the body at t - sweep, t, t + sweep
        (joints and pelvis interpolated between the history's snapshots): the volume the body swept meanwhile."""
        p = np.asarray(points, float); out = np.zeros(len(p), bool)
        if len(p) == 0:
            return out
        # only points near the robot can be the robot: within REACH_M (horizontally) of any recent pelvis position
        pel = np.asarray(history['pos'], float)[:, :2]; reach = self.REACH_M + max(grip_radius, 0.)
        lo, hi = pel.min(0) - reach, pel.max(0) + reach                 # a box round the recent pelvis positions
        near = np.flatnonzero(((p[:, :2] >= lo) & (p[:, :2] <= hi)).all(1))
        if len(near) == 0:
            return out
        q = p[near]; t = np.asarray(history['t'], float)
        if q.shape[1] > 3 and len(t) > 1:
            # a point whose time interval the history fully covers keeps its answer: cache it (a refresh brings ~one new
            # scan in five, so most points were judged by the previous one); key: 1 cm cell, 1 ms, grip, sweep
            keys = [(int(a), int(b), int(c), int(d), grip_radius, sweep) for a, b, c, d in
                    np.column_stack([np.floor(q[:, :3] * 100.), np.round(q[:, 3] * 1000.)])]
            hit = np.array([self._memo.get(k, -1) for k in keys], np.int8)
            todo = np.flatnonzero(hit < 0)
            if len(todo):
                offsets = (-sweep, 0., sweep) if sweep > 0 else (0.,)
                rep = len(offsets)                                         # all shifted copies at once: one pose per key
                stacked = self._inside_at(np.tile(q[todo, :3], (rep, 1)),
                                          np.concatenate([q[todo, 3] + dt for dt in offsets]), history, grip_radius)
                res = stacked.reshape(rep, len(todo)).any(0); hit[todo] = res
                final = q[todo, 3] + sweep <= t[-1]
                for i in np.flatnonzero(final):
                    self._memo[keys[todo[i]]] = bool(res[i])
                if len(self._memo) > 200000:                               # old scans leave the window: forget them
                    horizon = int(round((t[-1] - 2.) * 1000.))
                    self._memo = {k: v for k, v in self._memo.items() if k[3] > horizon}
            hit = hit.astype(bool)
        else:
            hit = self._inside_at(q[:, :3], None, history, grip_radius)
        out[near] = hit
        return out

    def _inside_at(self, xyz_all, times, history, grip_radius):
        """Each point against the body interpolated at its time (None: the newest snapshot); times are grouped to
        TIME_STEP_S (one posed body per group)."""
        t = np.asarray(history['t'], float); out = np.zeros(len(xyz_all), bool)
        if times is None or len(t) < 2:
            keys = np.full(len(xyz_all), t[-1])
        else:
            keys = np.round(np.clip(times, t[0], t[-1]) / self.TIME_STEP_S) * self.TIME_STEP_S
        for key in np.unique(keys):
            idx = np.flatnonzero(keys == key); xyz = xyz_all[idx]
            j = int(np.clip(np.searchsorted(t, key), 1, len(t) - 1)) if len(t) > 1 else 0
            a = 0. if len(t) < 2 else float(np.clip((key - t[j - 1]) / max(t[j] - t[j - 1], 1e-9), 0., 1.))
            i0 = j - 1 if len(t) > 1 else 0
            mix = lambda v: (1 - a) * np.asarray(v[i0], float) + a * np.asarray(v[j], float)
            qa, qb = np.asarray(history['quat'][i0], float), np.asarray(history['quat'][j], float)
            if qa @ qb < 0:                             # q and -q are one rotation (matrix_quat keeps w >= 0): unaligned,
                qb = -qb                                # headings either side of +-180 deg blend to a pose half a turn off
            quat = (1 - a) * qa + a * qb; quat /= np.linalg.norm(quat)
            frames, palms = self.posed(mix(history['q']), mix(history['pos']), quat)
            hit = np.zeros(len(idx), bool)
            centres = np.array([frames[n][:3, :3] @ c + frames[n][:3, 3] for n, _, c, _ in self.bodies])
            diff = xyz[:, None, :] - centres[None]
            close = np.einsum('pbk,pbk->pb', diff, diff) < self.radii2[None]        # [points, bodies]
            for b in np.flatnonzero(close.any(0)):
                name, tree, c, r = self.bodies[b]; near = np.flatnonzero(close[:, b] & ~hit)
                if len(near) == 0:
                    continue
                T = frames[name]; local = (xyz[near] - T[:3, 3]) @ T[:3, :3]
                d, _ = tree.query(local, distance_upper_bound=self.margin)
                hit[near[np.isfinite(d)]] = True
            if grip_radius > 0:
                for palm in palms:
                    hit |= np.linalg.norm(xyz - palm, axis=1) < grip_radius
            out[idx] = hit
        return out


_SURFACE = {}


def body_surface():
    """One BodySurface per process (the solver workers build it on first use)."""
    if 'surface' not in _SURFACE:
        from wholebody_core import load_contract
        from .kinematics import FastKinematics
        _SURFACE['surface'] = BodySurface(FastKinematics(load_contract()))
    return _SURFACE['surface']


def band(points, z_range=REAL_Z):
    """Points in the obstacle height band (cheap; first, so that the body test sees no floor)."""
    if points is None or len(points) == 0:
        return points
    p = np.asarray(points)
    return p[(p[:, 2] > z_range[0]) & (p[:, 2] < z_range[1])]


def remove_body(points, body):
    """Drop the robot's own points. body: capsules (a, b, r) from body_capsules (the legacy filter), or a dict from the
    executor's pose history: dict(t, q, pos, quat, grip, rope = the head point) -> the mesh filter at each point's own
    time (BodySurface), plus the gantry rope (rope_mask). points [N, 3] or [N, 4] (x, y, z, time); the time column is kept."""
    if points is None or len(points) == 0 or body is None:
        return points
    if isinstance(body, dict):
        p = np.asarray(points)
        keep = ~body_surface().inside(p, body, body.get('grip', 0.), body.get('sweep', SCAN_SWEEP_S))
        rope = body.get('rope')
        if rope is not None:                                                  # gantry rope: head ball + column above it
            keep &= ~rope_mask(p, rope, body.get('rope_radius', ROPE_RADIUS_M), back=body.get('rope_back'))
        p = p[keep]
        if body.get('capsules') is not None:                                  # 'both': the capsules on top (generous)
            p = remove_body(p, body['capsules'])
        return p
    a, b, r = body
    p = np.asarray(points)
    lo = np.minimum(a, b).min(0) - r.max(); hi = np.maximum(a, b).max(0) + r.max()
    near = np.flatnonzero(((p[:, :3] >= lo) & (p[:, :3] <= hi)).all(1))
    if len(near):
        q = p[near, :3].astype(np.float32)
        ab = (b - a).astype(np.float32); L2 = np.maximum((ab * ab).sum(1), 1e-12)
        t = np.clip(((q[:, None, :] - a[None]) * ab[None]).sum(-1) / L2, 0., 1.)
        d = np.linalg.norm(q[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=-1)
        keep = np.ones(len(p), bool); keep[near[(d < r[None]).any(1)]] = False
        p = p[keep]
    return p


# ------------------------------------------------------------------------------------------------ dynamic layer
def dynamic_voxels(points, first, shape, base_sdf=None, static_match=STATIC_MATCH_M, z_range=REAL_Z, min_block=2):
    """Window voxel indices [M, 3] of the points that the base layer does not explain."""
    if points is None or len(points) == 0:
        return np.zeros((0, 3), int)
    p = np.asarray(points, float)[:, :3]
    p = p[(p[:, 2] > z_range[0]) & (p[:, 2] < z_range[1])]
    idx = np.floor((p - (np.asarray(first) - DX / 2)) / DX).astype(int)
    idx = idx[(idx >= 0).all(1) & (idx < np.asarray(shape)).all(1)]
    if len(idx) == 0:
        return idx.reshape(0, 3)
    idx = np.unique(idx, axis=0)
    if base_sdf is not None:
        idx = idx[base_sdf[tuple(idx.T)] > static_match]
    if min_block > 1 and len(idx):                      # speckle: a lone voxel in its 12 cm block is lidar noise
        _, inv, cnt = np.unique(idx // 3, axis=0, return_inverse=True, return_counts=True)
        idx = idx[cnt[inv.ravel()] >= min_block]
    return idx


_KERNELS = {}


def _kernel(radius, dx):
    key = (round(radius, 4), round(dx, 6))
    if key not in _KERNELS:
        n = int(math.ceil(radius / dx)); o = np.arange(-n, n + 1)
        d = np.sqrt(o[:, None, None] ** 2 + o[None, :, None] ** 2 + o[None, None, :] ** 2) * dx - dx / 2
        _KERNELS[key] = (n, np.where(d <= radius, d, np.inf).astype(np.float32))
    return _KERNELS[key]


def stamp_sdf(idx, shape, dx=DX, radius=DYN_RADIUS_M):
    """Signed distance of the voxels idx, truncated: +inf farther than `radius`, -dx/2 in an occupied voxel (the
    zero level on voxel faces, as skfmm on a voxel occupancy)."""
    out = np.full(shape, np.inf, np.float32)
    if len(idx) == 0:
        return out
    centres = idx
    if len(idx) > STAMP_MAX_VOXELS:                                     # 8 cm centres: <= 2.8 cm extra error
        _, first = np.unique(idx // 2, axis=0, return_index=True); centres = idx[first]
    n, k = _kernel(radius, dx); S = np.asarray(shape)
    for c in centres:
        lo = c - n; hi = c + n + 1
        a = np.maximum(lo, 0); b = np.minimum(hi, S)
        dst = out[a[0]:b[0], a[1]:b[1], a[2]:b[2]]
        np.minimum(dst, k[a[0] - lo[0]:b[0] - lo[0], a[1] - lo[1]:b[1] - lo[1], a[2] - lo[2]:b[2] - lo[2]], out=dst)
    out[tuple(idx.T)] = -dx / 2
    return out


def combine(base_sdf, idx, dx=DX):
    """Window sdf = min(base, dynamic) and its occupancy."""
    sdf = base_sdf if len(idx) == 0 else np.minimum(base_sdf, stamp_sdf(idx, base_sdf.shape, dx))
    return sdf, sdf < 0


def influence_box(idx, shape, radius=DYN_RADIUS_M, dx=DX):
    """[lo, hi) voxel box outside which the dynamic voxels change nothing (stamp radius + the gradient stencil), or None."""
    if len(idx) == 0:
        return None
    m = int(math.ceil(radius / dx)) + 2
    return np.maximum(idx.min(0) - m, 0), np.minimum(idx.max(0) + 1 + m, np.asarray(shape))


def union_box(*boxes):
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    return np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)


def main():
    ap = argparse.ArgumentParser(description='static ESDF layer from a map')
    ap.add_argument('pcd'); ap.add_argument('out')
    ap.add_argument('--path', help="mapping trajectory csv: points near it are cleared (robot body, gantry rope)")
    ap.add_argument('--extent', type=float, nargs=4, metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX'),
                    help='default: the trajectory (or the origin) +- 7 m')
    ap.add_argument('--clear-radius', type=float, default=.35)
    a = ap.parse_args()
    import time
    pts = read_pcd(a.pcd); path_xy = read_path_xy(a.path) if a.path else None
    if a.extent:
        extent = a.extent
    else:
        c = path_xy if path_xy is not None and len(path_xy) else np.zeros((1, 2))
        extent = (c[:, 0].min() - 7, c[:, 0].max() + 7, c[:, 1].min() - 7, c[:, 1].max() + 7)
    t = time.time()
    s = build_static(pts, extent, path_xy, a.clear_radius)
    np.savez_compressed(a.out, sdf=s['sdf'], first=s['first'], dx=s['dx'], z_range=s['z_range'])
    print('%s: %d map points, grid %s at %.0f cm over x %.1f..%.1f y %.1f..%.1f, %d occupied voxels, %.1f s'
          % (a.out, len(pts), s['sdf'].shape, DX * 100, *extent, s['occupied'], time.time() - t))


if __name__ == '__main__':
    main()
