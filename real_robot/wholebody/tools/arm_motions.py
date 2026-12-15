"""Arm motion for the self-filter bag (bag 2): ~26 s of varied arm poses while the robot stands on the floor under
Unitree's own balance controller; the arms are driven through /arm_sdk (arm_sdk_play.py), the preview is rendered
from the same keyframes (arm_preview.py), so what is shown is what the robot does.

Joints per arm (G1 29-DoF order): shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist roll, wrist pitch, wrist
yaw. Keyframes are for the LEFT arm in radians; the right arm mirrors them (roll and yaw signs flipped) unless a
keyframe gives it explicitly. Between keyframes: minimum-jerk interpolation; each keyframe is held briefly.
G1 signs: shoulder pitch < 0 = arm forward / up; left shoulder roll > 0 = arm out to the side; elbow > 0 = bent.
"""
import numpy as np

ARM_JOINTS = ['shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw']
MIRROR = np.array([1, -1, -1, 1, -1, 1, -1], float)          # left -> right
# G1 motor indices (LowCmd / LowState order)
LEFT_ARM = list(range(15, 22))
RIGHT_ARM = list(range(22, 29))
# joint limits of the G1 29-DoF arm (rad), left arm; from g1_29dof_rev_1_0.xml
LIMITS = np.array([[-3.0892, 2.6704], [-1.5882, 2.2515], [-2.618, 2.618], [-1.0472, 2.0944],
                   [-1.9722, 1.9722], [-1.6144, 1.6144], [-1.6144, 1.6144]])
MAX_SPEED = 1.2      # rad/s, any joint: the arm_sdk player refuses a faster plan

REST = [0.30, 0.45, 0.0, 0.90, 0.0, 0.0, 0.0]               # close to Unitree's standing arms (the start pose is measured)


PACE = 1.3          # every move takes this much longer than listed: peak joint speed under MAX_SPEED


def kf(name, seconds, left, right=None, hold=0.4):
    seconds = seconds * PACE
    left = np.asarray(left, float)
    right = MIRROR * left if right is None else np.asarray(right, float)
    return dict(name=name, seconds=float(seconds), left=left, right=right, hold=hold)


# (label, seconds to reach it, left arm[, right arm]). The G1 elbow is at 90 deg at 0 and straight at about +1.5.
KEYFRAMES = [
    kf('rest', 0.0, REST),
    kf('arms straight forward, chest height', 2.2, [-1.40, 0.35, 0.0, 1.45, 0.0, 0.0, 0.0]),
    kf('arms straight out to the sides', 2.2, [-0.05, 1.40, 0.0, 1.45, 0.0, 0.0, 0.0]),
    kf('arms straight down, away from the legs', 2.2, [0.10, 0.55, 0.0, 1.40, 0.0, 0.0, 0.0]),
    kf('forearms forward at the belly, hands apart', 2.2, [-0.30, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0]),
    kf('left straight up, right forward-low', 3.0, [-2.40, 0.45, 0.0, 1.45, 0.0, 0.0, 0.0],
       [-0.70, -0.35, 0.0, 1.30, 0.0, 0.0, 0.0]),
    kf('hands forward-down in front of the thighs', 2.6, [-0.50, 0.35, 0.0, 1.45, 0.0, 0.5, 0.0]),
    kf('elbows bent, hands up at the chest', 2.9, [-0.35, 0.40, 0.0, -0.70, 0.0, 0.0, 0.0]),
    kf('rest', 2.0, REST, hold=0.0),
]


def _min_jerk(s):
    return s * s * s * (10 - 15 * s + 6 * s * s)


def plan(keyframes=KEYFRAMES, start=None):
    """[(t0, t1, q0 (14,), q1 (14,))] segments, left 7 then right 7. start (the measured arms) is put before the first
    keyframe (rest): the arms go to rest first, whatever pose they start from."""
    poses = [np.r_[k['left'], k['right']] for k in keyframes]
    if start is not None:
        poses.insert(0, np.asarray(start, float)); keyframes = [keyframes[0]] + list(keyframes)
    segs, t = [], 0.
    for i in range(1, len(keyframes)):
        # stretched when the poses are far apart (the measured start can be anywhere): peak speed <= 0.95 MAX_SPEED
        dur = max(keyframes[i]['seconds'], 1.875 * np.abs(poses[i] - poses[i - 1]).max() / (0.95 * MAX_SPEED))
        segs.append((t, t + dur, poses[i - 1], poses[i])); t += dur
        if keyframes[i]['hold'] > 0:
            segs.append((t, t + keyframes[i]['hold'], poses[i], poses[i])); t += keyframes[i]['hold']
    return segs


def robot_plan(arms0):
    """What arm_sdk_play.py runs: measured arms -> rest -> the keyframes -> rest -> back to the measured arms."""
    back = dict(KEYFRAMES[-1], name='back to the start pose', left=np.asarray(arms0[:7], float),
                right=np.asarray(arms0[7:], float), seconds=2.0 * PACE, hold=0.0)
    return plan(list(KEYFRAMES) + [back], start=arms0)


HOLD_POSES = {    # left arm; right mirrored. Held while the robot walks under Unitree's controller (bag 3)
    'forward': [-1.40, 0.35, 0.0, 1.45, 0.0, 0.0, 0.0],      # = 'arms straight forward, chest height' above
    # 30 deg out to the side and ~30 deg forward, elbows a little bent: the hands at ~45 deg below the head, inside the
    # Mid-360's view (it sees down to ~52 deg; Unitree's standing arms are at 60-70 deg, out of view)
    'side30': [-0.50, 0.52, 0.0, 1.10, 0.0, 0.0, 0.0],
}


def hold_plan(arms0, pose='forward', seconds=60.):
    """measured arms -> rest -> pose, held `seconds` -> rest -> measured arms. Returns segs and the hold window (t0, t1)."""
    back = dict(KEYFRAMES[-1], name='back to the start pose', left=np.asarray(arms0[:7], float),
                right=np.asarray(arms0[7:], float), seconds=2.0 * PACE, hold=0.0)
    kfs = [KEYFRAMES[0], kf('hold: arms %s' % pose, 2.2, HOLD_POSES[pose], hold=seconds), kf('rest', 2.0, REST, hold=0.0), back]
    segs = plan(kfs, start=arms0)
    hold = next((t0, t1) for t0, t1, a, b in segs if t1 - t0 == seconds and np.array_equal(a, b))
    return segs, hold


def duration(segs):
    return segs[-1][1]


def arms_at(segs, t):
    """(14,) arm angles at time t."""
    for t0, t1, a, b in segs:
        if t <= t1:
            s = 0. if t1 <= t0 else np.clip((t - t0) / (t1 - t0), 0., 1.)
            return a + (b - a) * _min_jerk(s)
    return segs[-1][3].copy()


def label_at(keyframes, t):
    t0 = 0.
    for k in keyframes[1:]:
        t0 += k['seconds']
        if t <= t0 + k['hold']:
            return k['name']
        t0 += k['hold']
    return keyframes[-1]['name']


def check(segs):
    """Peak joint speed (rad/s) and the worst limit margin (rad): refuse a plan outside the limits or too fast."""
    lim = np.r_[LIMITS, LIMITS * MIRROR[:, None]]
    lim = np.sort(lim, axis=1)
    ts = np.arange(0., duration(segs), 0.01)
    q = np.array([arms_at(segs, t) for t in ts])
    speed = np.abs(np.diff(q, axis=0)).max() / 0.01
    margin = np.min(np.minimum(q - lim[:, 0], lim[:, 1] - q))
    return speed, margin
