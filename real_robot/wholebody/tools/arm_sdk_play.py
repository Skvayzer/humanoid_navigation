"""Play arm_motions.py on the real G1 through /arm_sdk while Unitree's own controller keeps the robot standing.

The same scheme as unitree_sdk2_python/example/g1/high_level/g1_arm7_sdk_dds_example.py: motor_cmd[29].q is the
arm_sdk weight (1 = our arm targets, 0 = Unitree's); our command covers the 14 arm joints and holds the waist where it
was. Phases: weight 0 -> 1 over RAMP_IN_S holding the measured arms; the trajectory from the measured arms through the
keyframes back to them; weight 1 -> 0 over RAMP_OUT_S. L2+B (or R2, or Ctrl+C) at any time: release at once
(weight -> 0 over 0.5 s). Never touches the legs. Runs inside g1-rr-wholebody (rclpy, unitree_hg messages).

usage: python3 arm_sdk_play.py [--dry-run] [--kp 60] [--kd 1.5]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import arm_motions as am                                                       # noqa: E402
from g1_wholebody.lowlevel import LowCmd, decode_lowstate, remote_buttons     # noqa: E402

RATE_HZ = 50
RAMP_IN_S, RAMP_OUT_S, ABORT_S = 1.5, 1.5, 0.5
WAIST = [12, 13, 14]
WEIGHT_SLOT = 29


def main():
    p = argparse.ArgumentParser(); p.add_argument('--dry-run', action='store_true')
    p.add_argument('--kp', type=float, default=60.); p.add_argument('--kd', type=float, default=1.5)
    p.add_argument('--hold', choices=sorted(am.HOLD_POSES), help='hold this pose instead of the keyframes (walking)')
    p.add_argument('--seconds', type=float, default=60., help='with --hold: how long; R2 ends the hold early')
    args = p.parse_args()

    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from unitree_hg.msg import LowCmd as LowCmdMsg, LowState as LowStateMsg
    rclpy.init(); node = rclpy.create_node('g1_arm_sdk_play')
    latest = {}
    node.create_subscription(LowStateMsg, '/lowstate', lambda raw: latest.update(raw=raw),
                             QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT), raw=True)
    pub = None if args.dry_run else node.create_publisher(LowCmdMsg, '/arm_sdk', QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))

    t_end = time.monotonic() + 3.
    while 'raw' not in latest and time.monotonic() < t_end:
        rclpy.spin_once(node, timeout_sec=0.05)
    if 'raw' not in latest:
        print('no /lowstate: is the robot on?'); return 1
    st = decode_lowstate(latest['raw'])
    arms0 = np.r_[st.q[am.LEFT_ARM], st.q[am.RIGHT_ARM]]; waist0 = st.q[WAIST].copy()
    if args.hold:                                     # R2 during the hold: skip to the way back (smooth, not a drop)
        segs, hold = am.hold_plan(arms0, args.hold, args.seconds)
    else:
        segs, hold = am.robot_plan(arms0), None       # via rest at both ends, back to where it started
    speed, margin = am.check(segs)
    total = am.duration(segs)
    print('start arms (deg): L %s  R %s' % (np.round(np.degrees(arms0[:7])), np.round(np.degrees(arms0[7:]))))
    print('check it on the laptop first: python arm_preview.py --check %s' % ' '.join('%.1f' % v for v in np.degrees(st.q[:29])))
    print('plan: %.1f s + ramps %.1f/%.1f s, peak %.2f rad/s, limit margin %.2f rad' % (total, RAMP_IN_S, RAMP_OUT_S, speed, margin))
    if speed > am.MAX_SPEED + 0.05 or margin < 0.05:
        print('refused: plan too fast or at a joint limit'); return 1
    if args.dry_run:
        print('dry run: nothing published'); return 0

    def send(weight, arms, mode_machine):
        cmd = LowCmd(mode_machine)
        for idx, q in zip(am.LEFT_ARM + am.RIGHT_ARM, arms):
            cmd.mode[idx] = 1; cmd.q[idx] = q; cmd.kp[idx] = args.kp; cmd.kd[idx] = args.kd
        for idx, q in zip(WAIST, waist0):
            cmd.mode[idx] = 1; cmd.q[idx] = q; cmd.kp[idx] = args.kp; cmd.kd[idx] = args.kd
        cmd.q[WEIGHT_SLOT] = float(np.clip(weight, 0., 1.))
        cmd.finalize()
        m = LowCmdMsg(); m.mode_pr = cmd.mode_pr; m.mode_machine = cmd.mode_machine
        for i in range(len(m.motor_cmd)):
            mc = m.motor_cmd[i]
            mc.mode = int(cmd.mode[i]); mc.q = float(cmd.q[i]); mc.dq = 0.; mc.tau = 0.
            mc.kp = float(cmd.kp[i]); mc.kd = float(cmd.kd[i]); mc.reserve = 0
        m.crc = int(cmd.crc)
        pub.publish(m)

    t0 = time.monotonic(); phase, weight, arms, release_from, skip = 'in', 0., arms0.copy(), None, 0.
    print('running: L2+B / Ctrl+C releases the arms%s' % (' (R2: ends the hold smoothly)' if hold else ', R2 too'))
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.)
            st = decode_lowstate(latest['raw'])
            pressed = remote_buttons(st.remote)
            now = time.monotonic() - t0
            tp = now - RAMP_IN_S + skip                  # time on the plan
            if hold and 'R2' in pressed and hold[0] <= tp < hold[1]:
                skip += hold[1] - tp; tp = hold[1]; print('remote R2: ending the hold, arms back')
            elif release_from is None and ({'L2', 'B'} <= pressed or ('R2' in pressed and not (hold and tp < hold[1] + 1.))):
                release_from = (now, weight); print('remote: releasing')
            if release_from is not None:
                weight = release_from[1] * max(0., 1. - (now - release_from[0]) / ABORT_S)
                phase = 'abort'
            elif tp < 0.:
                weight = now / RAMP_IN_S
            elif tp < total:
                weight = 1.; arms = am.arms_at(segs, max(tp, 0.)); phase = 'motion'
            else:
                weight = max(0., 1. - (tp - total) / RAMP_OUT_S); arms = am.arms_at(segs, total)
                phase = 'complete'
            send(weight, arms, st.mode_machine)
            if weight <= 0. and now > RAMP_IN_S:
                break
            time.sleep(max(0., t0 + (int(now * RATE_HZ) + 1) / RATE_HZ - time.monotonic()))
    except KeyboardInterrupt:
        print('Ctrl+C: releasing')
        start = time.monotonic(); w0 = weight
        while time.monotonic() - start < ABORT_S:
            st = decode_lowstate(latest['raw'])
            send(w0 * (1. - (time.monotonic() - start) / ABORT_S), arms, st.mode_machine); time.sleep(1. / RATE_HZ)
    send(0., arms, decode_lowstate(latest['raw']).mode_machine)
    print('done (%s)' % phase)
    node.destroy_node(); rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
