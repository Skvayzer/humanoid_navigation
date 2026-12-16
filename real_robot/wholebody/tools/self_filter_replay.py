"""Offline replay of the executor's lidar self-filter on a bag: the same pose history (SLAM pose through the mount and
the waist, tilt from the pelvis IMU, 10 Hz), the same /g1_slam/obstacles clouds (map frame, each point's scan time),
the same esdf_layers code (height band, mesh surface over the scan time, gantry-rope column, capsules), with the
filter's parameters as variables. Each kept point gets its distance to the posed body (meshes at its own time), so a
kept point close to the body is a self-filter miss (in a bag without objects near the robot: a false obstacle).

  python tools/self_filter_replay.py BAG [--variant name=value ...] [--every N] [--export OUT.npz]

Variant keys: points (open: the filter's model, dex3: fingers curled), mount (frames.MOUNTS name), margin (m, mesh surface), sweep (s), capsules (0/1), body_r, trunk_r (capsule
radii, m), rope_r (m, column up from the head), head_r (m, ball round the head). Defaults = the executor's defaults.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2] / 'cat')]
from rosbags.highlevel import AnyReader                                     # noqa: E402

import mount_fit as mf                                                      # noqa: E402  (typestore of unitree_hg)
from g1_wholebody import esdf_layers as el                                  # noqa: E402
from g1_wholebody.frames import PelvisChain, pose_matrix                    # noqa: E402
from g1_wholebody.kinematics import FastKinematics                          # noqa: E402
from g1_wholebody.lowlevel import decode_lowstate                           # noqa: E402
from wholebody_core import load_contract                                    # noqa: E402

DEX3_POINTS = el.BODY_POINTS.with_name('body_points_dex3.npz')
OPEN_POINTS = el.BODY_POINTS.with_name('body_points.npz')     # tools/curl_body_points.py: the fingers curled
DEFAULT = dict(points='dex3', mount='fit_2026_12_16', margin=el.SURFACE_MARGIN_M, sweep=0.15, capsules=1, body_r=el.BODY_RADIUS_M,
               trunk_r=el.TRUNK_RADIUS_M, rope_r=el.ROPE_RADIUS_M, head_r=el.HEAD_RADIUS_M)
HISTORY_LEN, HISTORY_DT = 12, 0.1      # the executor's deque(maxlen=12) at 10 Hz
NEAR_M = 1.5                           # points this far (horizontally) from the pelvis are not evaluated / exported
KEPT, MESH, ROPE, CAPSULE = 0, 1, 2, 3


def tmat(tr):
    r, t = tr.transform.rotation, tr.transform.translation
    return pose_matrix([t.x, t.y, t.z], [r.w, r.x, r.y, r.z])


def read(bag):
    """tf (static and dynamic), lowstate (100 Hz), obstacle clouds, dex3 (for the record)."""
    static, dyn, low, clouds = {}, {}, [], []
    with AnyReader([Path(bag)], default_typestore=mf.typestore()) as r:
        conns = [c for c in r.connections if c.topic in ('/tf', '/tf_static', '/lowstate', '/g1_slam/obstacles')]
        n = 0
        for c, t, raw in r.messages(connections=conns):
            if c.topic == '/lowstate':
                n += 1
                if n % 5 == 0:
                    s = decode_lowstate(raw); low.append((t * 1e-9, s.q.copy(), s.quat_wxyz.copy()))
                continue
            m = r.deserialize(raw, c.msgtype)
            if c.topic == '/g1_slam/obstacles':
                off = {f.name: f.offset for f in m.fields}
                a = np.frombuffer(bytes(m.data), np.uint8).reshape(-1, m.point_step)
                col = lambda k: a[:, off[k]:off[k] + 4].copy().view('<f4')[:, 0].astype(float)
                stamp = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
                clouds.append((t * 1e-9, np.column_stack([col('x'), col('y'), col('z'), stamp + col('t')])))
                continue
            for tr in m.transforms:
                key = (tr.header.frame_id, tr.child_frame_id)
                if c.topic == '/tf_static':
                    static[key] = tmat(tr)
                else:
                    dyn.setdefault(key, []).append((t * 1e-9, tmat(tr)))
    return static, dyn, low, clouds


def latest(seq, t):
    """The newest (time, ...) entry at or before t (seq sorted), or None."""
    i = np.searchsorted([x[0] for x in seq], t, side='right') - 1
    return seq[i] if i >= 0 else None


class Replay:
    def __init__(self, bag):
        self.static, self.dyn, self.low, self.clouds = read(bag)
        self.kin = FastKinematics(load_contract())
        st = self.static
        self.t_map_init = st[('map', 'slam_map')] @ st[('slam_map', 'slam_init')]
        self.init_cam = self.dyn.get(('slam_init', 'camera_init'))
        self.cam_body = self.dyn[('camera_init', 'body')]
        self._surfaces = {}

    def t_map_body(self, t):
        a, b = latest(self.init_cam, t), latest(self.cam_body, t)
        if a is None or b is None:
            return None
        return self.t_map_init @ a[1] @ b[1]

    def history(self, mount):
        """[(t, q, pos, quat)] at 10 Hz on the bag clock, as the executor's self-filter history."""
        chain = PelvisChain(self.kin, mount); out = []
        t0, t1 = self.low[0][0], self.low[-1][0]
        for t in np.arange(t0, t1, HISTORY_DT):
            s, tb = latest(self.low, t), self.t_map_body(t)
            if s is None or tb is None:
                continue
            pos, quat, _ = chain.pelvis_pose(tb, s[1], s[2])
            out.append((t, s[1], pos, quat))
        return out

    def surface(self, margin, points='open'):
        key = (margin, points)
        if key not in self._surfaces:
            self._surfaces[key] = el.BodySurface(self.kin, path=OPEN_POINTS if points == 'open' else DEX3_POINTS, margin=margin)
        return self._surfaces[key]

    def body_distance(self, xyz, times, hist):
        """Distance of each point to the body meshes posed at the point's time (interpolated history)."""
        surf = self.surface(0.0, 'dex3'); t = np.array([h[0] for h in hist]); out = np.full(len(xyz), np.inf)   # the real hands
        keys = np.round(np.clip(times, t[0], t[-1]) / 0.05) * 0.05
        for key in np.unique(keys):
            idx = np.flatnonzero(keys == key)
            j = int(np.clip(np.searchsorted(t, key), 1, len(t) - 1)); a = float(np.clip((key - t[j - 1]) / (t[j] - t[j - 1]), 0, 1))
            mix = lambda k: (1 - a) * np.asarray(hist[j - 1][k], float) + a * np.asarray(hist[j][k], float)
            quat = mix(3); quat /= np.linalg.norm(quat)
            frames, _ = surf.posed(mix(1), mix(2), quat)
            for name, tree, _, _ in surf.bodies:
                T = frames[name]; local = (xyz[idx] - T[:3, 3]) @ T[:3, :3]
                d, _ = tree.query(local, distance_upper_bound=0.6)
                out[idx] = np.minimum(out[idx], d)
        return out

    def run(self, variant, every=1, export=False):
        """Per cloud: band points near the robot with their label (KEPT / MESH / ROPE / CAPSULE) and, for the kept ones,
        their distance to the body. Returns a list of dicts."""
        v = dict(DEFAULT, **variant)
        hist = self.history(v['mount'])
        ht = np.array([h[0] for h in hist])
        el.BODY_RADIUS_M, el.TRUNK_RADIUS_M, el.HEAD_RADIUS_M = v['body_r'], v['trunk_r'], v['head_r']
        surf = self.surface(v['margin'], v['points']); frames = []
        for k, (tb, pts) in enumerate(self.clouds):
            if k % every:
                continue
            j = np.searchsorted(ht, tb, side='right')
            if j < 2:
                continue
            h = hist[max(0, j - HISTORY_LEN):j]
            body = dict(t=np.array([x[0] for x in h]), q=np.array([x[1] for x in h]), pos=np.array([x[2] for x in h]),
                        quat=np.array([x[3] for x in h]))
            pel = h[-1][2]
            a = latest(self.init_cam, tb)                   # camera_init -> map, as the executor's obstacle_points
            T = self.t_map_init @ a[1]
            pts = np.column_stack([pts[:, :3] @ T[:3, :3].T + T[:3, 3], pts[:, 3]])
            p = el.band(pts)
            p = p[np.linalg.norm(p[:, :2] - pel[:2], axis=1) < NEAR_M]
            label = np.full(len(p), KEPT, np.int8)
            label[surf.inside(p, body, 0., v['sweep'])] = MESH
            head = el.head_point(self.kin, h[-1][1], h[-1][2], h[-1][3])
            rope = el.rope_mask(p, head, v['rope_r'], v['head_r'])
            label[(label == KEPT) & rope] = ROPE
            caps = None
            if v['capsules']:
                a, b, r = caps = el.body_capsules(self.kin, h[-1][1], h[-1][2], h[-1][3], v['rope_r'])
                kept = np.flatnonzero(label == KEPT)
                left = el.remove_body(p[kept], (a, b, r))
                gone = np.ones(len(kept), bool)
                if len(left):
                    # remove_body returns the survivors; find them back by exact coordinates (no duplicates per cloud)
                    gone = ~np.isin(p[kept][:, :4].view([('', float)] * 4).ravel(), left[:, :4].view([('', float)] * 4).ravel())
                label[kept[gone]] = CAPSULE
            dist = np.full(len(p), np.inf)
            kept = label == KEPT
            dist[kept] = self.body_distance(p[kept, :3], p[kept, 3], h)
            f = dict(t=tb, pelvis=pel, quat=h[-1][3], q=h[-1][1], label=label, dist=dist)
            if export:
                f['xyz'] = p[:, :3].astype(np.float32); f['caps'] = caps; f['hist'] = h
                f['lidar'] = self.t_map_body(tb)
                rest = pts[(np.linalg.norm(pts[:, :2] - pel[:2], axis=1) < NEAR_M) & ~np.isin(np.arange(len(pts)), [])]
                f['context'] = rest[(rest[:, 2] <= el.REAL_Z[0]) | (rest[:, 2] >= el.REAL_Z[1]), :3].astype(np.float32)
            frames.append(f)
        return frames


STATIC_VOXEL = 0.08
FP_DIST_M = 0.15        # a kept point this close to the body that the world does not explain: a false obstacle


def static_world(frames):
    """8 cm voxels (map frame) of kept points seen while > 0.6 m from the body: the room, the chair, the crane's
    legs where they stood. A kept point near the body in such a voxel (or a neighbour) is the world, not the robot."""
    vox = set()
    for f in frames:
        far = (f['label'] == KEPT) & ~np.isfinite(f['dist'])
        for v in np.floor(f['xyz'][far] / STATIC_VOXEL).astype(int):
            vox.add(tuple(v))
    return vox


def false_obstacles(frames, vox=None):
    """Per frame: bool mask of the kept points that are false obstacles (near the body, not the static world)."""
    vox = static_world(frames) if vox is None else vox
    nb = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    out = []
    for f in frames:
        fp = np.zeros(len(f['label']), bool)
        cand = np.flatnonzero((f['label'] == KEPT) & (f['dist'] < FP_DIST_M))
        for i in cand:
            v = np.floor(f['xyz'][i] / STATIC_VOXEL).astype(int)
            fp[i] = not any(tuple(v + d) in vox for d in nb)
        out.append(fp)
    return out


def summary(frames, near=(0.10, 0.20, 0.30)):
    kept = [f['dist'][f['label'] == KEPT] for f in frames]
    row = dict(frames=len(frames))
    for d in near:
        c = np.array([(k < d).sum() for k in kept])
        row['kept<%dcm' % (100 * d)] = int(c.sum()); row['frames_with<%dcm' % (100 * d)] = int((c > 0).sum())
    if frames and 'xyz' in frames[0]:
        fp = false_obstacles(frames)
        row['false_pts'] = int(sum(x.sum() for x in fp)); row['false_frames'] = int(sum(x.any() for x in fp))
    for name, lab in (('mesh', MESH), ('rope', ROPE), ('capsule', CAPSULE)):
        row['removed_' + name] = int(sum((f['label'] == lab).sum() for f in frames))
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('bag'); p.add_argument('--variant', nargs='*', default=[]); p.add_argument('--every', type=int, default=1)
    p.add_argument('--export')
    a = p.parse_args()
    var = {k: (v if k in ('mount', 'points') else float(v)) for k, v in (x.split('=') for x in a.variant)}
    rep = Replay(a.bag)
    frames = rep.run(var, a.every, export=bool(a.export))
    print(dict(DEFAULT, **var)); print(summary(frames))
    if a.export:
        np.savez_compressed(a.export, frames=np.array(frames, dtype=object), allow_pickle=True)


if __name__ == '__main__':
    main()
