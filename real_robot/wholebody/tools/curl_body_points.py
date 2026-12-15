"""body_points.npz with the Dex3 fingers in a given pose: the self-filter's model (cat/wholebody/robot.xml) has the
fingers fixed open, the robot's hands are curled (arm_sdk and the policy never move them). Each finger link's points
are moved so that, posed by the open model, they land where the curled finger is (Unitree's Dex3 model gives the
finger joints).

  python tools/curl_body_points.py [OUT.npz]      (default: g1_wholebody/body_points_dex3.npz, pose = arm_preview.DEX3)
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2] / 'cat')]
import arm_preview as ap                                                  # noqa: E402  (Dex3 XML, measured finger pose)
from g1_wholebody.esdf_layers import BODY_POINTS as _BP                    # noqa: E402
BODY_POINTS = _BP.with_name('body_points.npz')                              # the open-hand source


def wrist_frames(model, data, fingers):
    """{body: 4x4 in its wrist_yaw_link frame} with the finger joints at `fingers` (dict joint -> rad)."""
    data.qpos[:] = 0; data.qpos[3] = 1
    for n, v in fingers.items():
        data.qpos[model.jnt_qposadr[model.joint(n).id]] = v
    mujoco.mj_kinematics(model, data)
    T = lambda b: np.r_[np.c_[data.xmat[b].reshape(3, 3), data.xpos[b]], [[0, 0, 0, 1]]]
    out = {}
    for b in range(model.nbody):
        name = model.body(b).name
        if '_hand_' in name:
            side = name.split('_')[0]
            out[name] = np.linalg.inv(T(model.body('%s_wrist_yaw_link' % side).id)) @ T(b)
    return out


def main(out=None):
    out = Path(out) if out else BODY_POINTS.with_name('body_points_dex3.npz')
    model = mujoco.MjModel.from_xml_path(str(ap.XML)); data = mujoco.MjData(model)
    curled = {}
    for side in ('left', 'right'):
        for f, v in zip(ap.FINGERS, ap.DEX3[side]):
            n = '%s_hand_%s_joint' % (side, f); lo, hi = model.jnt_range[model.joint(n).id]
            curled[n] = float(np.clip(v, lo, hi))
    bent = wrist_frames(model, data, curled)
    # where the filter's own kinematics puts each finger link (robot.xml's thumb is turned 60 deg from Unitree's zero)
    from g1_wholebody.kinematics import FastKinematics
    from wholebody_core import load_contract
    fb, _, _ = FastKinematics(load_contract()).frames(np.zeros(29))
    open_ = {n: np.linalg.inv(fb[n.split('_hand')[0] + '_wrist_yaw_link']) @ fb[n] for n in bent if n in fb}
    d = np.load(BODY_POINTS); names = [str(n) for n in d['names']]; pts = d['points'].astype(float).copy()
    moved = 0
    for i, n in enumerate(names):
        if n in open_:
            sel = d['body'] == i
            C = np.linalg.inv(open_[n]) @ bent[n]          # point in the link frame: open-model pose -> curled place
            pts[sel] = pts[sel] @ C[:3, :3].T + C[:3, 3]; moved += sel.sum()
    np.savez_compressed(out, names=d['names'], points=pts.astype(d['points'].dtype), body=d['body'])
    print('%d finger points moved to the curled pose -> %s' % (moved, out))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
