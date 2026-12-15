"""Offline developer utility: ship a plan-tracking whole-body policy (the 226 reactive inputs + the 41 reference
inputs of Click-and-Traverse cat_mjlab/tracking.py, e.g. COMBO_FIX) next to the existing variants.

Unlike ship_wholebody_variant.py it needs no deploy bundle (that exporter needs the cluster's scene banks and knows only
226 inputs). It reads the training checkpoint directly, with the training repository on sys.path:
  * exports the actor as export_deploy_bundle.py does (obs [B, N] -> tanh(mean), mean; policy id 0; opset 17),
  * checks that the runtime part of the checkpoint's environment_config equals what the base contract encodes
    (action scales, upper-body target rate/filter, timing, gait, operator speed, goal seed, observation flags),
  * checks the first 226 feature names against the base contract (training calls the four rate features
    pf.{hands,elbows}.dfrate.*, the contract sdf_rate.*: same values, same order),
  * writes cat/wholebody/<name>/{policy.onnx, policy_contract.json, reference_actions.npz}. The reference observations
    are the base variant's (226 recorded inputs) plus 41 reference inputs: half of the rows with valid = 0 (no plan, as
    the robot runs without one) and half with plausible plan values; the actions are the torch actor's.

  tmp/env_cat/bin/python cat/tests/ship_tracker_variant.py --training-repo ../../tmp/Click-and-Traverse \
      --checkpoint ../../data/checkpoints_20261215/planner_reflex_COMBO_FIX_seed0_u150.pt --name combo_fix_seed0_u150 \
      --base dynamic_V7r_u400 --planner ../../data/checkpoints_20261215/planner_first_stage.pt --marked '...' --parent '...'
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
TRACKER_FEATURES = 41


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plausible_reference(rng, n):
    """[n, 41] reference inputs in the layout of tracking.features(): valid, 4 x (dx, dy, sin dyaw, cos dyaw, dz),
    mask_heading, mask_height, 17 upper-body offsets, mask_upper."""
    f = np.zeros((n, TRACKER_FEATURES), np.float32)
    f[:, 0] = 1.
    speed = rng.uniform(0., .6, n)
    for k, tau in enumerate((.1, .3, .6, 1.)):
        dyaw = rng.normal(0., .3, n) * tau
        f[:, 1 + 5*k] = speed*tau + rng.normal(0., .03, n)
        f[:, 2 + 5*k] = rng.normal(0., .05, n) * tau
        f[:, 3 + 5*k], f[:, 4 + 5*k] = np.sin(dyaw), np.cos(dyaw)
        f[:, 5 + 5*k] = rng.normal(0., .05, n)
    f[:, 21] = f[:, 22] = 1.
    f[:, 23:40] = rng.normal(0., .2, (n, 17))
    f[:, 40] = 1.
    return f


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--training-repo', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--base', default='dynamic_V7r_u400', help='deployed variant whose runtime contract this one shares')
    p.add_argument('--planner', type=Path, required=True, help='the planner checkpoint the policy was trained with')
    p.add_argument('--marked', required=True)
    p.add_argument('--parent', required=True)
    args = p.parse_args()

    out = HERE/'wholebody'/args.name
    if out.exists():
        raise SystemExit(f'{out} exists: variants are never replaced, pick a new name')
    repo = args.training_repo.resolve()
    sys.path.insert(0, str(repo)); sys.path.insert(0, str(repo/'scripts'))
    import torch
    from record_mjlab_rollout import load_policy
    from export_deploy_bundle import Actor
    from cat_mjlab.observation_contract import observation_contract

    learner, saved = load_policy(args.checkpoint, device='cpu', policy_id=0)
    env = saved['contract']['environment_config']
    oc = observation_contract(bool(env.get('sdf_rate_obs')), bool(env.get('tracker')), bool(env.get('cadence')))
    names = list(oc['actor_features'] if isinstance(oc, dict) else oc.actor_features)
    n_obs = learner.config.actor_obs
    base = json.loads((HERE/'wholebody'/args.base/'policy_contract.json').read_text())
    n_base = base['obs_dim']
    if len(names) != n_obs or n_obs != n_base + TRACKER_FEATURES:
        raise SystemExit(f'{n_obs} actor inputs, {len(names)} names; expected {n_base} + {TRACKER_FEATURES}')
    renamed = {'pf.hands.dfrate.0': 'sdf_rate.left_hand', 'pf.hands.dfrate.1': 'sdf_rate.right_hand',
               'pf.elbows.dfrate.0': 'sdf_rate.left_elbow', 'pf.elbows.dfrate.1': 'sdf_rate.right_elbow'}
    if [renamed.get(n, n) for n in names[:n_base]] != base['feature_names']:
        raise SystemExit('the first inputs differ from the base contract')
    if not all(n.startswith('ref.') for n in names[n_base:]):
        raise SystemExit('the extra inputs are not the tracker reference block')

    # runtime part of the training environment vs the base contract
    checks = {
        'action_scale': (env['action_scale'], base['action_scale']),
        'upper_action_scale': ([env['upper_action_scale']] * 17 if not env.get('upper_action_scales') else None,
                               [round(x, 6) for x in base['upper_action_scales']]),
        'upper_target_rate': (env['upper_target_rate'], base['upper_target_rate']),
        'upper_gravity_compensation': (env['upper_gravity_compensation'], base['upper_gravity_compensation']),
        'upper_filter': ('avg2' if env.get('upper_target_average') else 'none', base['upper_filter']),
        'control_dt': (env['ctrl_dt'], base['control_dt']),
        'physics_dt': (env['sim_dt'], base['physics_dt']),
        'gait_bound': (env['gait_config']['gait_bound'], base['gait_bound']),
        'foot_height': (env['gait_config']['foot_height_range'][0], base['foot_height']),
        'frequency_range': (env['gait_config']['freq_range'], base['frequency_range']),
        'goal_seed': (env['goal_seed']['mode'], base['goal_seed']),
        'operator_speed': ([env['operator_speed']['min'], env['operator_speed']['max'], env['operator_speed']['nominal'],
                            env['operator_speed']['cutout']],
                           base['command']['trained_speed_m_s'] + [base['command']['nominal_m_s'], base['command']['cutout_m_s']]),
    }
    bad = {k: v for k, v in checks.items() if json.dumps(v[0]) != json.dumps(v[1]) and
           not (isinstance(v[0], list) and np.allclose(np.array(v[0], float), np.array(v[1], float)))}
    if bad:
        raise SystemExit(f'runtime differs from {args.base}: {bad}')

    out.mkdir(parents=True)
    actor = Actor(learner.model).eval()
    torch.onnx.export(actor, torch.zeros(1, n_obs), str(out/'policy.onnx'), input_names=['obs'], output_names=['action', 'mean'],
                      dynamic_axes={'obs': {0: 'batch'}, 'action': {0: 'batch'}, 'mean': {0: 'batch'}}, opset_version=17, dynamo=False)
    rng = np.random.default_rng(0)
    obs226 = np.load(HERE/'wholebody'/args.base/'reference_actions.npz')['obs'].astype(np.float32)
    ref = np.zeros((len(obs226), TRACKER_FEATURES), np.float32)
    half = len(obs226) // 2
    ref[half:] = plausible_reference(rng, len(obs226) - half)
    obs = np.concatenate((obs226, ref), 1)
    with torch.no_grad():
        action, mean = actor(torch.from_numpy(obs))
    np.savez(out/'reference_actions.npz', obs=obs, action=action.numpy(), mean=mean.numpy())
    import onnxruntime
    got = onnxruntime.InferenceSession(str(out/'policy.onnx'), providers=['CPUExecutionProvider']).run(None, {'obs': obs})[0]
    err = float(np.abs(got - action.numpy()).max())
    if err > 1e-5:
        shutil.rmtree(out)
        raise SystemExit(f'ONNX Runtime differs from torch by {err:.2e}')

    contract = dict(base)
    contract.update(
        name=args.name, checkpoint_sha256=sha256(args.checkpoint), obs_dim=n_obs, feature_names=base['feature_names'] + names[n_base:],
        policy_onnx=dict(file='policy.onnx', sha256=sha256(out/'policy.onnx'), size=(out/'policy.onnx').stat().st_size,
                         inputs=f'obs float32 [B, {n_obs}]', outputs='action = tanh(mean) float32 [B, 29], mean float32 [B, 29]',
                         exported_from=f'{args.checkpoint.name} (policy id 0, cat/tests/ship_tracker_variant.py)',
                         onnx_vs_torch_max_abs=err),
        robustness=dict(base['robustness'], marked=args.marked, parent=args.parent),
        tracker=dict(features=TRACKER_FEATURES, first_index=n_base, environment_config=env['tracker'],
                     planner=dict(file=args.planner.name, sha256=sha256(args.planner)),
                     layout='valid; for tau in (0.1, 0.3, 0.6, 1.0) s: dx, dy (heading frame), sin dyaw, cos dyaw, dz (pelvis '
                            'height - 0.78); mask_heading, mask_height; 17 upper-body targets - nominal at 0.3 s; mask_upper '
                            '(Click-and-Traverse cat_mjlab/tracking.py ReferenceTracker.features)',
                     no_plan='all 41 inputs 0 (valid = 0): the reactive policy'),
        source=base['source'] + '; reference block: cat_mjlab/tracking.py, planner: cat_mjlab/planner/online.py',
    )
    (out/'policy_contract.json').write_text(json.dumps(contract, indent=1) + '\n')
    print(f'{out}: {n_obs} inputs, ONNX vs torch {err:.2e} on {len(obs)} rows ({half} without a plan)')


if __name__ == '__main__':
    main()
