"""Geometric LiDAR-mount check from a bag: the head Mid-360 sees the robot's own arms, hands and legs; fit the
torso -> lidar transform that puts those points on the robot model (G1 + Dex3, posed by /lowstate and, when in the
bag, /dex3/*/state). Independent of every IMU: compare with the IMU-based start-up calibration (the executor log).

usage: uv run --no-project --with rosbags --with mujoco --with scipy --with numpy python mount_fit.py BAG_DIR
"""
import sys
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / 'cat')]
from g1_wholebody.frames import MOUNTS, rpy_matrix, transform   # noqa: E402
from g1_wholebody.lowlevel import decode_lowstate               # noqa: E402

XML = HERE.parents[4] / 'data/third_party/unitree_ros/robots/g1_description/g1_29dof_with_hand_rev_1_0.xml'
NEAR_SENSOR_M = 0.15       # head shell and cable: not the body we fit to
GATE_M = (0.15, 0.08, 0.05)  # trimmed ICP: points within this of the model count, tightening per round


def model_points(model, data, q29, hands=None):
    """Mesh vertices of every body but the torso (its own shell / head) in the torso frame, and their body names."""
    adr = [model.jnt_qposadr[j] for j in range(model.njnt) if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    names = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    body29 = [n for n in names if 'hand' not in n]
    data.qpos[:] = 0; data.qpos[3] = 1
    for i, n in enumerate(body29[:29]):
        data.qpos[adr[names.index(n)]] = q29[i]
    if hands is not None:
        for n, v in hands.items():
            if n in names:
                data.qpos[adr[names.index(n)]] = v
    mujoco.mj_kinematics(model, data)
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'torso_link')
    r_wt, p_wt = data.xmat[torso].reshape(3, 3), data.xpos[torso]
    pts, labels = [], []
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        b = model.geom_bodyid[g]
        if b == torso or model.body(b).name in ('world', 'pelvis'):
            continue
        m = model.geom_dataid[g]
        if m not in _MESH_CACHE:
            # mesh vertices repeat a lot (456k -> 62k at 2 mm): duplicates make the KD-tree degenerate and every
            # query slow; deduplicated once per mesh, in its own frame
            v = model.mesh_vert[model.mesh_vertadr[m]: model.mesh_vertadr[m] + model.mesh_vertnum[m]]
            _, keep = np.unique(np.round(v / 0.002).astype(np.int64), axis=0, return_index=True)
            _MESH_CACHE[m] = v[keep]
        v = _MESH_CACHE[m]
        w = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        pts.append((w - p_wt) @ r_wt); labels += [model.body(b).name] * len(w)
    return np.concatenate(pts), np.array(labels)


_MESH_CACHE = {}


MSG_DIR = HERE.parents[1] / 'ros/unitree_hg/msg'
DEX3 = ['thumb_0', 'thumb_1', 'thumb_2', 'middle_0', 'middle_1', 'index_0', 'index_1']   # HandState motor order


def typestore():
    ts = get_typestore(Stores.ROS2_FOXY)
    types = {}
    for f in MSG_DIR.glob('*.msg'):
        types.update(get_types_from_msg(f.read_text(), 'unitree_hg/msg/%s' % f.stem))
    ts.register(types)
    return ts


def read_bag(path):
    scans, lows, hands = [], [], {}
    with AnyReader([Path(path)], default_typestore=typestore()) as reader:
        conns = [c for c in reader.connections if c.topic in ('/livox/lidar', '/lowstate', '/dex3/left/state', '/dex3/right/state')]
        seen = {}
        for conn, t, raw in reader.messages(connections=conns):
            seen[conn.topic] = seen.get(conn.topic, 0) + 1
            if conn.topic != '/livox/lidar' and seen[conn.topic] % 10:     # joints / hands: every 10th (50 Hz) is plenty
                continue
            if conn.topic == '/lowstate':
                lows.append((t, decode_lowstate(raw).q))
            elif conn.topic.startswith('/dex3/'):
                side = conn.topic.split('/')[2]
                msg = reader.deserialize(raw, conn.msgtype)
                hands.setdefault(side, []).append((t, [m.q for m in msg.motor_state[:7]]))
            elif conn.topic == '/livox/lidar':
                msg = reader.deserialize(raw, conn.msgtype)
                off = {f.name: f.offset for f in msg.fields}
                a = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(-1, msg.point_step)
                xyz = np.stack([a[:, off[k]:off[k] + 4].copy().view('<f4')[:, 0] for k in 'xyz'], 1).astype(float)
                scans.append((t, xyz[np.isfinite(xyz).all(1)]))
    return scans, lows, hands


MAX_JOINT_SPEED = 0.10     # rad/s, any joint: a Livox scan takes 100 ms, a moving arm smears it
MAX_SCANS = 60


def lidar_cloud(xyz):
    xyz = xyz[(np.linalg.norm(xyz, axis=1) > NEAR_SENSOR_M) & (np.linalg.norm(xyz, axis=1) < 1.6)]   # the robot is within 1.6 m
    _, keep = np.unique(np.floor(xyz / 0.005).astype(np.int64), axis=0, return_index=True)            # 5 mm voxels
    return xyz[keep]


def main(bag):
    import time; t0 = time.time()
    scans, lows, hands_log = read_bag(bag)
    print('read in %.1f s: %d scans, %d lowstate, dex3 %s' % (time.time() - t0, len(scans), len(lows), {k: len(v) for k, v in hands_log.items()}))
    lt = np.array([t for t, _ in lows]); lq = np.array([q for _, q in lows])
    speed = np.r_[0., np.abs(np.diff(lq[:, :29], axis=0)).max(1) / np.diff(lt / 1e9).clip(1e-3)]
    hl = {side: (np.array([t for t, _ in rows]), np.array([q for _, q in rows])) for side, rows in hands_log.items()}
    # every scan whose 100 ms has no joint faster than MAX_JOINT_SPEED; at most MAX_SCANS, spread over the bag
    good = []
    for k, (ts, xyz) in enumerate(scans):
        w = (lt >= ts - 0.1e9) & (lt <= ts + 0.1e9)
        if w.any() and speed[w].max() < MAX_JOINT_SPEED:
            good.append(k)
    pick = [good[i] for i in np.linspace(0, len(good) - 1, min(MAX_SCANS, len(good))).round().astype(int)] if good else []
    print('still scans (all joints < %.2f rad/s over the scan): %d of %d, using %d' % (MAX_JOINT_SPEED, len(good), len(scans), len(pick)))
    if not pick:
        return
    model = mujoco.MjModel.from_xml_path(str(XML)); data = mujoco.MjData(model)
    frames = []                                       # (cloud in the lidar frame, model tree, labels) per scan
    for k in pick:
        ts, xyz = scans[k]
        q = lq[np.abs(lt - ts).argmin()]
        hands = {}
        for side, (ht, hq) in hl.items():
            hands.update({'%s_hand_%s_joint' % (side, n): float(v) for n, v in zip(DEX3, hq[np.abs(ht - ts).argmin()])})
        body, labels = model_points(model, data, q, hands or None)
        frames.append((lidar_cloud(xyz), cKDTree(body), labels))
    print('scans posed in %.1f s; lidar points within 1.6 m per scan: median %d' % (time.time() - t0, np.median([len(f[0]) for f in frames])))

    def t_torso_lidar(x, base):
        spec = MOUNTS[base]
        r0 = rpy_matrix(*spec['rpy'])
        dr = Rotation.from_euler('xyz', x[:3]).as_matrix()            # rotation about the torso axes
        return transform(dr @ r0, np.asarray(spec['xyz']) + x[3:])

    def nearest(x, base, clouds, bound):
        t = t_torso_lidar(x, base)
        return [f[1].query(c @ t[:3, :3].T + t[:3, 3], distance_upper_bound=bound) for c, f in zip(clouds, frames)]

    for base in ('robot_xml', 'unitree_urdf'):
        x = np.zeros(6)
        for gate in GATE_M:
            # bounded queries: almost all points are the surroundings, an unbounded nearest-neighbour search for them
            # walks most of the tree (one query of a whole cloud took > 80 s instead of 0.2 s)
            sel = [f[0][d < gate] for f, (d, _) in zip(frames, nearest(x, base, [f[0] for f in frames], gate))]

            def res(xx, sel=sel, gate=gate):
                return np.minimum(np.concatenate([d for d, _ in nearest(xx, base, sel, 2 * gate)]), 2 * gate)
            x = least_squares(res, x, loss='huber', f_scale=0.01, x_scale=[0.01] * 3 + [0.005] * 3).x
        d_all, parts, rng = [], {}, []
        for f, (d, idx) in zip(frames, nearest(x, base, [f[0] for f in frames], 0.03)):
            on = d < 0.03; d_all.append(d[on]); rng.append(np.linalg.norm(f[0][on], axis=1))
            for name in f[2][idx[on]]:
                parts[name] = parts.get(name, 0) + 1
        d_all, rng = np.concatenate(d_all), np.concatenate(rng)
        t = t_torso_lidar(x, base)
        r = Rotation.from_matrix(t[:3, :3] @ rpy_matrix(*MOUNTS['robot_xml']['rpy']).T).as_euler('xyz', degrees=True)
        print('\nstart %-13s -> mount = robot_xml rotated by roll %+.2f pitch %+.2f yaw %+.2f deg, shift %s cm'
              % (base, r[0], r[1], r[2], np.round(100 * (t[:3, 3] - MOUNTS['robot_xml']['xyz']), 1)))
        print('  %d points on the body (< 3 cm) over %d scans, median distance %.1f mm, %.2f-%.2f m from the sensor'
              % (len(d_all), len(frames), 1000 * np.median(d_all), rng.min(), rng.max()))
        print('  parts: %s' % ', '.join('%s %d' % kv for kv in sorted(parts.items(), key=lambda kv: -kv[1])[:10]))


if __name__ == '__main__':
    main(sys.argv[1])
