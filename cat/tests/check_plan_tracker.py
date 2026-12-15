"""Offline developer check: plan_tracker.PlanTracker against the training ReferenceTracker (plan source, commit,
continuity 0.5 m) on random plans and robot motion: features, go/speed, plan_state, route goal, lost.

  tmp/env_cat/bin/python cat/tests/check_plan_tracker.py --training-repo ../../tmp/Click-and-Traverse
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--training-repo', type=Path, required=True); a = p.parse_args()
    sys.path.insert(0, str(a.training_repo.resolve())); sys.path.insert(0, str(HERE))
    import torch
    from cat_mjlab.tracking import ReferenceTracker
    from plan_tracker import PlanTracker
    from wholebody_core import navi_rotation, quat_matrix
    rng = np.random.default_rng(1)
    nominal = np.array([0, 0, 0, .2, .3, 0, 1.28, 0, 0, 0, .2, -.3, 0, 1.28, 0, 0, 0.])
    ref = ReferenceTracker(1, 'cpu', mix=(('plan', 1.),), nominal_upper=nominal, commit=True, continuity={'reanchor': .5})
    mine = PlanTracker(nominal)
    heading = .3
    direction = lambda xy: np.array([np.cos(heading), np.sin(heading)])
    tdir = lambda xy, ids: torch.tensor(direction(None), dtype=torch.float32)[None].expand(len(ids), 2)
    xy = np.array([.2, -.1]); ids = torch.tensor([0])
    ref.reset(ids, torch.tensor(xy[None], dtype=torch.float32), torch.tensor([heading]), sample_dir=tdir, op_speed=torch.tensor([.3]))
    mine.reset(xy, direction, .3)
    worst = {}
    def note(k, v):
        worst[k] = max(worst.get(k, 0.), float(np.max(np.abs(v))))
    t = 0.
    for it in range(4):
        # a plan: 21 frames ahead along the heading with wiggles
        f = np.arange(21)*.1
        pxy = xy + np.stack((np.cos(heading)*.3*f, np.sin(heading)*.3*f), -1) + rng.normal(0, .01, (21, 2))
        pyaw = heading + rng.normal(0, .05, 21); pz = .78 + rng.normal(0, .01, 21)
        pup = nominal + rng.normal(0, .1, (21, 17)); roll = rng.normal(0, .02, 21); pitch = rng.normal(0, .02, 21)
        legs = rng.normal(0, .3, (21, 12)); interval = .5
        T = lambda x: torch.tensor(x[None], dtype=torch.float32)
        ref.set_plan(ids, T(pxy), T(pyaw), T(pz), T(pup), torch.tensor([interval]), roll=T(roll), pitch=T(pitch), legs=T(legs))
        mine.pending = dict(start_time=t, time=t)
        mine.take(t, dict(xy=pxy, yaw=pyaw, z=pz, upper=pup, roll=roll, pitch=pitch, legs=legs, interval=interval))
        for k in range(20):
            xy = xy + .02*.28*np.array([np.cos(heading), np.sin(heading)]) + rng.normal(0, .002, 2)
            ref.step(torch.tensor(xy[None], dtype=torch.float32), .02, sample_dir=tdir, op_speed=torch.tensor([.3]))
            mine.step(xy, .02, direction, .3); t += .02
            yaw = heading + rng.normal(0, .05)
            navi = navi_rotation(quat_matrix([np.cos(yaw/2), 0, 0, np.sin(yaw/2)]))
            est = xy + rng.normal(0, .01, 2)
            fr = ref.features(ids, torch.tensor(est[None], dtype=torch.float32), torch.tensor([np.arctan2(navi[1, 0], navi[0, 0])], dtype=torch.float32),
                              torch.tensor(navi[None], dtype=torch.float32))[0].numpy()
            note('features', fr - mine.features(est, navi))
            note('speed', ref.speed[0].item() - mine.speed)
            note('plan_t', ref.plan_t[0].item() - mine.plan_t)
            note('s', ref.s[0].item() - mine.s)
            qr, vr = ref.plan_state(ids); qm, vm = mine.plan_state(mine.plan_t)
            note('plan_state_qpos', qr[0].numpy() - qm); note('plan_state_qvel', vr[0].numpy() - vm)
            gr, yr = ref.route_goal(ids, 2.0)
            note('route_goal', gr[0].numpy() - mine._point(mine.s + mine.route_speed*2.0))
    print({k: '%.2e' % v for k, v in worst.items()})
    ok = all(v < 1e-4 for v in worst.values())
    print('OK' if ok else 'FAILED'); sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
