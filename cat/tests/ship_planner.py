"""Offline developer utility: ship planner v1 (Click-and-Traverse cat_mjlab/planner) for the plan-tracking policies.

Reads the planner checkpoint with the training repository on sys.path and writes cat/wholebody/<name>/:
  scene.onnx      scene encoder: grid_input(uint8 grid) [1, 36, 40, 32] -> 20 scene tokens [1, 20, 256]
  vel.onnx        flow velocity net (x [B, 20, 35], t [B], state [B, 67], goal [B, 5], tokens [B, 20, 256]) -> v
  planner.npz     normaliser (state / goal / chunk mean and std), the learned "no scene" tokens, and the body table
                  of the training MJCF (tree, joints, qpos0) with the 497-sphere cover (cat_mjlab/reactive.BodyEnvelope)
  planner.json    file hashes, configuration, and the checks below

Checks (all must pass): ONNX vs torch for both nets; numpy FK + spheres (flow_plan.BodyCover) vs the training
BodySpheres on random chunk poses; one full sample+score+select step of flow_plan.FlowPlan vs the training
OnlinePlanner.plan_block on the same grid, state, goals and noise (fp32 on CPU).

  tmp/env_cat/bin/python cat/tests/ship_planner.py --training-repo ../../tmp/Click-and-Traverse \
      --planner ../../data/checkpoints_20261215/planner_first_stage.pt --name planner_v1
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--training-repo', type=Path, required=True)
    p.add_argument('--planner', type=Path, required=True)
    p.add_argument('--name', default='planner_v1')
    a = p.parse_args()
    sys.path.insert(0, str(a.training_repo.resolve()))
    sys.path.insert(0, str(HERE))
    import torch
    from cat_mjlab.model import assemble_training_xml
    from cat_mjlab.planner.model import FlowPlanner, Normalizer, grid_input
    from cat_mjlab.planner.data import STATE_DIM, GOAL_DIM, FRAME_DIM, H, chunk_qpos
    from cat_mjlab.planner.grid import SHAPE
    from cat_mjlab.planner.fk import BodySpheres
    import mujoco

    out = HERE/'wholebody'/a.name
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.planner, map_location='cpu', weights_only=True)
    model = FlowPlanner(**ck['config']).eval(); model.load_state_dict(ck['model'])
    norm = Normalizer(np.zeros((2, STATE_DIM)), np.zeros((2, GOAL_DIM)), np.zeros((2, H, FRAME_DIM)))
    norm.load_state_dict(ck['norm'])

    class Scene(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m

        def forward(self, grid_f):
            return self.m.scene.net(grid_f).flatten(2).transpose(1, 2) + self.m.scene.pos

    class Vel(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m

        def forward(self, x, t, state, goal, tokens):
            return self.m(x, t, state, goal, tokens)

    torch.backends.mha.set_fastpath_enabled(False)     # the fused encoder op has no ONNX export
    B = 8                                              # K = 4 samples x 2 (classifier-free guidance)
    g = torch.randint(0, 255, (1, *SHAPE), dtype=torch.uint8)
    gf = grid_input(g)
    x, t = torch.randn(B, H, FRAME_DIM), torch.rand(B)
    st, gl, tok = torch.randn(B, STATE_DIM), torch.randn(B, GOAL_DIM), torch.randn(B, 20, model.width)
    with torch.no_grad():
        # opset 16: TensorRT 8.5 (JetPack 5.1) has no LayerNormalization op; 16 exports it as primitive ops
        torch.onnx.export(Scene(model), (gf,), out/'scene.onnx', opset_version=16, dynamo=False,
                          input_names=['grid'], output_names=['tokens'])
        torch.onnx.export(Vel(model), (x, t, st, gl, tok), out/'vel.onnx', opset_version=16, dynamo=False,
                          input_names=['x', 't', 'state', 'goal', 'tokens'], output_names=['v'])
        ref_s, ref_v = Scene(model)(gf).numpy(), Vel(model)(x, t, st, gl, tok).numpy()
    import onnxruntime as ort
    s1 = ort.InferenceSession(str(out/'scene.onnx'), providers=['CPUExecutionProvider'])
    s2 = ort.InferenceSession(str(out/'vel.onnx'), providers=['CPUExecutionProvider'])
    e_scene = float(abs(s1.run(None, {'grid': gf.numpy()})[0] - ref_s).max())
    e_vel = float(abs(s2.run(None, {'x': x.numpy(), 't': t.numpy(), 'state': st.numpy(), 'goal': gl.numpy(),
                                     'tokens': tok.numpy()})[0] - ref_v).max())

    # body table of the training MJCF + sphere cover
    mj = mujoco.MjModel.from_xml_string(assemble_training_xml())
    spheres = BodySpheres(mj, 'cpu')
    jtype = np.full(mj.nbody, -1); jadr = np.zeros(mj.nbody, int); jaxis = np.zeros((mj.nbody, 3)); janchor = np.zeros((mj.nbody, 3))
    jq0 = np.zeros(mj.nbody)
    for b in range(mj.nbody):
        n = int(mj.body_jntnum[b])
        if n == 0:
            continue
        if n > 1:
            raise SystemExit(f'body {b} has {n} joints')
        j = int(mj.body_jntadr[b]); jtype[b] = int(mj.jnt_type[j]); jadr[b] = int(mj.jnt_qposadr[j])
        jaxis[b], janchor[b] = mj.jnt_axis[j], mj.jnt_pos[j]; jq0[b] = float(mj.qpos0[jadr[b]])
    names = [mj.body(i).name for i in range(mj.nbody)]
    np.savez(out/'planner.npz',
             state_mean=norm.state_mean.numpy(), state_std=norm.state_std.numpy(),
             goal_mean=norm.goal_mean.numpy(), goal_std=norm.goal_std.numpy(),
             chunk_mean=norm.chunk_mean.numpy(), chunk_std=norm.chunk_std.numpy(),
             null_tokens=model.null_scene.detach().numpy()[0],
             body_parent=np.asarray(mj.body_parentid), body_pos=np.asarray(mj.body_pos), body_quat=np.asarray(mj.body_quat),
             joint_type=jtype, joint_qposadr=jadr, joint_axis=jaxis, joint_anchor=janchor, joint_q0=jq0,
             body_names=np.array(names),
             sphere_body=spheres.bodies.numpy(), sphere_local=spheres.local.numpy(), sphere_radius=spheres.radii.numpy(),
             sphere_hand=spheres.hand_mask.numpy())

    # numpy cover vs training
    from flow_plan import BodyCover, FlowPlan
    cover = BodyCover(np.load(out/'planner.npz'))
    rng = np.random.default_rng(0)
    norm_np = np.load(out/'planner.npz')
    ch = (rng.standard_normal((2, 20, 35))*norm_np['chunk_std'] + norm_np['chunk_mean']).astype(np.float32)
    q = chunk_qpos(torch.as_tensor(ch))
    e_fk = float(abs(cover.centres(q.numpy()) - spheres(q).numpy()).max())

    # one planning step: numpy/ORT runtime vs training OnlinePlanner.plan_block (fp32 CPU, same noise)
    from cat_mjlab.planner.online import OnlinePlanner
    import cat_mjlab.planner.online as online
    op = OnlinePlanner(a.planner, mj, 'cpu', bf16=False)
    fp = FlowPlan(out, backend='onnx')
    qpos = np.zeros(36); qpos[2] = .78; qpos[3] = 1.; qpos[7:] = np.asarray(mj.qpos0[7:36])
    qpos[:2] = (0.3, -0.2); yaw = .4; qpos[3:7] = (np.cos(yaw/2), 0., 0., np.sin(yaw/2))
    qvel = np.zeros(35); qvel[0] = .2
    grid_q = np.clip(rng.integers(150, 256, SHAPE), 0, 255).astype(np.uint8)
    grid_q[25:30, 18:32, :30] = 0                       # an obstacle ahead on the left
    goal_xy = qpos[:2] + .6*np.array([np.cos(yaw), np.sin(yaw)]); goal_yaw = yaw
    noise = rng.standard_normal((4, H, FRAME_DIM)).astype(np.float32)

    class FakeGrid:
        pass
    online.scene_grid = lambda bank, ids, origin, yaw0, chunk=256: torch.as_tensor(grid_q)[None]
    gen = torch.Generator().manual_seed(0)
    real_randn = torch.randn
    torch.randn = lambda *s, **k: torch.as_tensor(noise) if tuple(s[0]) == (4, H, FRAME_DIM) else real_randn(*s, **k)
    try:
        xy, yw, zz, up, _, stats = op.plan_block(torch.as_tensor(qpos[None], dtype=torch.float32), torch.as_tensor(qvel[None], dtype=torch.float32),
                                                 torch.zeros(1, dtype=torch.long), FakeGrid(), torch.as_tensor(goal_xy[None], dtype=torch.float32),
                                                 torch.tensor([goal_yaw], dtype=torch.float32), torch.tensor([.3]), torch.tensor([False]))
    finally:
        torch.randn = real_randn
    res = fp.plan(qpos, qvel, grid_q, goal_xy, goal_yaw, .3, noise=noise)
    e_plan = float(max(abs(res['xy'] - xy[0].numpy()).max(), abs(res['z'] - zz[0].numpy()).max(),
                       abs(res['upper'] - up[0].numpy()).max()))
    e_clear = float(abs(res['clear'][res['best']] - stats['min_clear'][0].item()))
    report = dict(planner=dict(file=a.planner.name, sha256=sha256(a.planner), step=int(ck.get('step', -1)), config=ck['config']),
                  files={f: sha256(out/f) for f in ('scene.onnx', 'vel.onnx', 'planner.npz')},
                  grid=dict(shape=list(SHAPE), cell=.05, x0=-.5, y0=-.8, z0=0., sdf_range=[-.1, .4]),
                  spheres=int(len(cover.radius)), bodies=int(mj.nbody),
                  checks=dict(onnx_scene_max_abs=e_scene, onnx_vel_max_abs=e_vel, fk_spheres_max_abs_m=e_fk,
                              plan_vs_training_max_abs=e_plan, plan_clear_diff_m=e_clear,
                              best_training=int(np.argmax(stats.get('score', [0])) if 'score' in stats else -1),
                              best_runtime=int(res['best'])))
    (out/'planner.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report['checks'], indent=1))
    ok = e_scene < 1e-3 and e_vel < 1e-3 and e_fk < 1e-4 and e_plan < 2e-3 and e_clear < 1e-3
    print('OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
