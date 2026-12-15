"""Preview of arm_motions.py on the G1 with Dex3 hands (Unitree's g1_29dof_with_hand_rev_1_0.xml): a video and a
contact sheet of the keyframes, plus a self-collision check (arm / hand geoms against the rest of the body).

usage: python arm_preview.py OUT_DIR      (MuJoCo, offscreen EGL; legs in a standing pose, base fixed in the air)
       python arm_preview.py --check [29 measured joints, deg]   (the safety check alone, ~20 s)
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

import arm_motions as am

ROOT = Path(__file__).resolve().parents[5]
XML = ROOT / 'data/third_party/unitree_ros/robots/g1_description/g1_29dof_with_hand_rev_1_0.xml'
LEGS = dict(hip_pitch=-0.20, knee=0.42, ankle_pitch=-0.23)     # a standing crouch like Unitree's balance stand
FPS, W, H = 15, 640, 720
# Dex3 fingers as measured on the robot (bag 01_static_mount, HandState order thumb 0-2, middle 0-1, index 0-1):
# curled, and arm_sdk does not move them, so the preview and the check use them (clipped to the model's ranges)
DEX3 = dict(left=[-0.02, 0.94, 1.57, -1.57, -1.70, -1.37, -1.85], right=[-0.03, -1.02, -1.70, 1.56, 1.69, 1.56, 1.71])
FINGERS = ['thumb_0', 'thumb_1', 'thumb_2', 'middle_0', 'middle_1', 'index_0', 'index_1']
# the shoulder joint housings sit this close by design (Unitree's own arm motions do the same): listed, not counted
HOUSING = {('left_shoulder_roll_link', 'torso_link'), ('right_shoulder_roll_link', 'torso_link')}


CLEARANCE_M = 0.03       # closer than this counts: arm vs body AND left arm vs right arm


def check_clearance(model, data, arm, segs, arm_bodies, step=0.02):
    """{(body a, body b): (closest distance m, first t, last t)} for every pair closer than CLEARANCE_M: an arm or
    hand against the rest of the body, and the left arm / hand against the right one."""
    model.geom_margin[:] = CLEARANCE_M                      # contacts are reported from this distance on
    side = lambda b: 'L' if model.body(b).name.startswith('left') else 'R'
    hits = {}
    for t in np.arange(0, am.duration(segs), step):
        data.qpos[arm] = am.arms_at(segs, t); mujoco.mj_forward(model, data)
        for c in data.contact[:data.ncon]:
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            a1, a2 = b1 in arm_bodies, b2 in arm_bodies
            if (a1 != a2 or (a1 and a2 and side(b1) != side(b2))) and c.dist < CLEARANCE_M:
                key = tuple(sorted((model.body(b1).name, model.body(b2).name)))
                d, t0, _ = hits.get(key, (1., t, t)); hits[key] = (min(d, c.dist), t0, t)
    model.geom_margin[:] = 0.
    return hits


def report(hits):
    """prints the pairs; returns how many count (shoulder housings excluded)."""
    bad = {k: v for k, v in hits.items() if k not in HOUSING}
    print('clearance < %.0f cm (arm vs body, left vs right arm): %s' % (100 * CLEARANCE_M, 'none' if not bad else ''))
    for (a, b), (d, t0, t1) in sorted(hits.items(), key=lambda x: x[1][1]):
        print('  %5.1f-%5.1f s  %-26s / %-26s %-16s %s' % (t0, t1, a, b, 'COLLIDES %.1f cm' % (-100 * d) if d < 0 else 'gap %.1f cm' % (100 * d),
              '(shoulder housing, by design)' if (a, b) in HOUSING else am.label_at(am.KEYFRAMES, t0)))
    return len(bad)


def setup(q29=None):
    """model, data, arm qpos addresses, arm / hand body ids; legs in the standing crouch (or legs and waist from q29,
    the robot's 29 measured joints, rad), Dex3 fingers curled."""
    model = mujoco.MjModel.from_xml_path(str(XML)); data = mujoco.MjData(model)
    jid = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    adr = lambda name: model.jnt_qposadr[jid(name)]
    arm = [adr('%s_%s_joint' % (s_, j)) for s_ in ('left', 'right') for j in am.ARM_JOINTS]
    data.qpos[:3] = [0, 0, 0.76]; data.qpos[3:7] = [1, 0, 0, 0]
    for s_ in ('left', 'right'):
        for j, v in LEGS.items():
            data.qpos[adr('%s_%s_joint' % (s_, j))] = v
        for f, v in zip(FINGERS, DEX3[s_]):
            name = '%s_hand_%s_joint' % (s_, f)
            data.qpos[adr(name)] = np.clip(v, *model.jnt_range[jid(name)])
    if q29 is not None:                        # G1 29-DoF order = the model's non-hand joints in order
        body29 = [j for j in range(model.njnt) if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE and 'hand' not in model.joint(j).name]
        for j, v in zip(body29[:15], q29[:15]):     # legs and waist; the arms come from the plan
            data.qpos[model.jnt_qposadr[j]] = v
    arm_bodies = {b for b in range(model.nbody) if any(k in model.body(b).name for k in ('shoulder', 'elbow', 'wrist', 'hand'))}
    return model, data, arm, arm_bodies


def quick_check(segs=None, q29=None):
    """The safety check alone (no rendering, a few seconds): returns the hits."""
    model, data, arm, arm_bodies = setup(q29)
    return check_clearance(model, data, arm, segs or am.plan(), arm_bodies)


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    model, data, arm, arm_bodies = setup()
    model.vis.global_.offwidth, model.vis.global_.offheight = max(W, 640), max(H, 720)
    segs = am.plan(); total = am.duration(segs)
    speed, margin = am.check(segs)

    hits = check_clearance(model, data, arm, segs, arm_bodies)

    renderer = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0, 0, 0.95]; cam.distance = 2.3; cam.elevation = -12; cam.azimuth = 150
    frames = out / 'frames'; frames.mkdir(exist_ok=True)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
    except OSError:
        font = ImageFont.load_default()
    n = int(total * FPS) + 1
    for i in range(n):
        t = i / FPS
        data.qpos[arm] = am.arms_at(segs, t); mujoco.mj_forward(model, data)
        renderer.update_scene(data, cam); img = Image.fromarray(renderer.render())
        d = ImageDraw.Draw(img); d.rectangle([0, 0, W, 34], fill=(255, 255, 255))
        d.text((10, 6), '%4.1f s  %s' % (t, am.label_at(am.KEYFRAMES, t)), fill=(20, 20, 20), font=font)
        img.save(frames / ('%04d.png' % i))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', str(frames / '%04d.png'),
                    '-pix_fmt', 'yuv420p', '-vf', 'scale=640:-2', str(out / 'arm_motion_preview.mp4')], check=True)

    # contact sheet: each keyframe, front and side
    tiles, t = [], 0.
    for k in am.KEYFRAMES:
        t += k['seconds']
        data.qpos[arm] = am.arms_at(segs, t + 0.01); mujoco.mj_forward(model, data)
        row = []
        for az in (180, 110):
            cam.azimuth = az; renderer.update_scene(data, cam); row.append(Image.fromarray(renderer.render()).resize((320, 360)))
        tile = Image.new('RGB', (640, 400), 'white'); tile.paste(row[0], (0, 40)); tile.paste(row[1], (320, 40))
        ImageDraw.Draw(tile).text((10, 8), '%.1f s  %s' % (t, k['name']), fill=(20, 20, 20), font=font)
        tiles.append(tile); t += k['hold']
    cols = 3; rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new('RGB', (640 * cols, 400 * rows), 'white')
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * 640, (i // cols) * 400))
    sheet.save(out / 'arm_motion_keyframes.png')
    print('duration %.1f s, peak joint speed %.2f rad/s, joint-limit margin %.2f rad' % (total, speed, margin))
    report(hits)
    print(out / 'arm_motion_preview.mp4'); print(out / 'arm_motion_keyframes.png')


if __name__ == '__main__':
    if sys.argv[1] == '--check':          # --check [29 measured joints, deg]: the plan the robot runs from them
        args = sys.argv[2:]; hold = None
        if args[:1] == ['--hold']:                    # --check --hold POSE SECONDS [29 joints]: the walking hold
            hold, secs, args = args[1], float(args[2]), args[3:]
        q29 = np.radians([float(v) for v in args]) if args else None
        arms0 = np.r_[q29[am.LEFT_ARM], q29[am.RIGHT_ARM]] if q29 is not None else np.r_[am.KEYFRAMES[0]['left'], am.KEYFRAMES[0]['right']]
        segs = am.hold_plan(arms0, hold, secs)[0] if hold else am.robot_plan(arms0) if q29 is not None else am.plan()
        sp, mg = am.check(segs)
        print('duration %.1f s, peak %.2f rad/s, limit margin %.2f rad' % (am.duration(segs), sp, mg)); report(quick_check(segs, q29))
    else:
        main(sys.argv[1])
