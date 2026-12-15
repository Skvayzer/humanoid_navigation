"""Plan-tracking runtime: PlanTracker (reference inputs, move flag, stale plans), flow_plan grid, PlanWorker over the
FieldWorker's shared memory. Parity with the training code: cat/tests/check_plan_tracker.py, cat/tests/ship_planner.py."""
import math
import time
import unittest

import numpy as np

from wholebody_core import WHOLEBODY, load_contract, navi_rotation, quat_matrix
from plan_tracker import PlanTracker, FEATURES, NOMINAL_Z
import flow_plan as fp
from g1_wholebody import fields as fl

NOMINAL_UPPER = [0, 0, 0, .2, .3, 0, 1.28, 0, 0, 0, .2, -.3, 0, 1.28, 0, 0, 0.]
PLANNER = WHOLEBODY / 'planner_v1'


def straight(heading):
    return lambda xy: np.array([math.cos(heading), math.sin(heading)])


def answer(start_xy, heading, speed=.3, interval=.5):
    f = np.arange(21)*.1
    xy = np.asarray(start_xy) + np.stack((math.cos(heading)*speed*f, math.sin(heading)*speed*f), -1)
    return dict(xy=xy, yaw=np.full(21, heading), z=np.full(21, NOMINAL_Z), upper=np.tile(NOMINAL_UPPER, (21, 1)),
                roll=np.zeros(21), pitch=np.zeros(21), legs=np.zeros((21, 12)), interval=interval)


class TrackerTest(unittest.TestCase):
    def test_no_plan_is_reactive(self):
        tr = PlanTracker(NOMINAL_UPPER)
        tr.reset(np.zeros(2), straight(0.), .3)
        self.assertFalse(tr.valid)
        np.testing.assert_array_equal(tr.features(np.zeros(2), np.eye(3)), np.zeros(FEATURES))
        self.assertFalse(tr.go(np.zeros(2)))
        self.assertTrue(tr.due())

    def test_request_take_and_features(self):
        tr = PlanTracker(NOMINAL_UPPER, expected_latency_s=0.)
        tr.reset(np.zeros(2), straight(0.), .3)
        q = np.zeros(36); q[2] = .78; q[3] = 1.
        req = tr.request(0., q, np.zeros(35))
        self.assertFalse(req['continuing'])
        np.testing.assert_allclose(req['goal_xy'], [.6, 0.], atol=1e-9)        # 0.3 m/s x 2 s along the path
        self.assertFalse(tr.due())                                             # one request at a time
        self.assertTrue(tr.take(.1, answer([0., 0.], 0.)))
        self.assertAlmostEqual(tr.plan_t, .1)                                  # its clock started at the request
        f = tr.features(np.zeros(2), np.eye(3))
        self.assertEqual(f[0], 1.)
        self.assertAlmostEqual(f[1], .3*(.1 + .1), places=6)                   # dx at tau 0.1: plan point at t = 0.2 s
        self.assertAlmostEqual(f[4], 1., places=6)                             # cos dyaw
        np.testing.assert_allclose(f[23:40], 0., atol=1e-9)                    # upper targets = nominal
        self.assertEqual(f[40], 1.)
        self.assertTrue(tr.go(np.zeros(2)))
        # heading frame: a robot turned by 90 deg sees the plan to its right
        yaw = math.pi/2; navi = navi_rotation(quat_matrix([math.cos(yaw/2), 0, 0, math.sin(yaw/2)]))
        f = tr.features(np.zeros(2), navi)
        self.assertLess(f[2], -0.05); self.assertAlmostEqual(f[1], 0., places=6)

    def test_continuation_and_stale_plan(self):
        tr = PlanTracker(NOMINAL_UPPER, expected_latency_s=.08, stale_s=1.3)
        tr.reset(np.zeros(2), straight(0.), .3)
        q = np.zeros(36); q[2] = .78; q[3] = 1.
        tr.request(0., q, np.zeros(35)); tr.take(0., answer([0., 0.], 0.))
        for _ in range(25):
            tr.step(np.array([.3*tr.plan_t, 0.]), .02, straight(0.), .3)
        self.assertTrue(tr.due())
        req = tr.request(.5, q, np.zeros(35))
        self.assertTrue(req['continuing'])
        self.assertAlmostEqual(req['qpos'][0], .3*(.5 + .08), places=6)       # plan state at plan_t + latency
        self.assertEqual(len(req['prev_xy']), 10)
        tr.cancel()
        for _ in range(60):                                                    # the planner stops answering
            tr.step(np.array([.3*min(tr.plan_t, 1.3), 0.]), .02, straight(0.), .3)
        self.assertFalse(tr.valid)
        self.assertEqual(tr.drops, 1)

    def test_lost_restarts_path(self):
        tr = PlanTracker(NOMINAL_UPPER)
        tr.reset(np.zeros(2), straight(0.), .3)
        tr.request(0., np.r_[0., 0., .78, 1., np.zeros(32)], np.zeros(35)); tr.take(0., answer([0., 0.], 0.))
        tr.step(np.array([0., 1.5]), .02, straight(0.), .3)
        self.assertTrue(tr.lost)
        np.testing.assert_allclose(tr.path[0], [0., 1.5])
        self.assertLessEqual(tr.replan_in, 0.)


class GridTest(unittest.TestCase):
    def test_scene_grid_reads_obstacles_in_the_chunk_frame(self):
        scene = fl.VirtualScene('gap_044_exact', anchor=(0., 0., 0.))
        fields, _ = fl.solve_fields(scene.start, scene.waypoints()[0], scene.occupancy)
        # straight samples of the field sdf at a few cell centres, standard trilinear (not the policy's sampler)
        yaw = .3; origin = np.asarray(scene.start, float)
        grid = fp.scene_grid(fields, origin, yaw)
        self.assertEqual(grid.shape, fp.SHAPE); self.assertEqual(grid.dtype, np.uint8)
        c, s = math.cos(yaw), math.sin(yaw)
        for i, j, k in ((0, 0, 0), (20, 16, 15), (39, 31, 28), (10, 5, 20)):   # inside the 1.5 m field window
            p = np.array([fp.X0 + .05*(i + .5), fp.Y0 + .05*(j + .5), fp.Z0 + .05*(k + .5)])
            w = np.array([origin[0] + c*p[0] - s*p[1], origin[1] + s*p[0] + c*p[1], p[2]])
            u = (w - fields.origin)/fields.dx; i0 = np.floor(u).astype(int); f = u - i0
            v = sum(fields.sdf[i0[0] + a, i0[1] + b, i0[2] + d]*(f[0] if a else 1 - f[0])*(f[1] if b else 1 - f[1])*(f[2] if d else 1 - f[2])
                    for a in (0, 1) for b in (0, 1) for d in (0, 1))
            self.assertLessEqual(abs(fp.dequantize(grid[i, j, k]) - np.clip(v, -.1, .4)), .002)


@unittest.skipUnless((PLANNER / 'vel.onnx').exists(), 'planner_v1 not shipped')
class WorkerTest(unittest.TestCase):
    def test_worker_plans_from_shared_fields(self):
        contract = load_contract(WHOLEBODY / 'combo_fix_seed0_u150' / 'policy_contract.json')
        cfg = {k: v for k, v in contract['tracker']['environment_config']['planner'].items() if k != 'path'}
        scene = fl.VirtualScene('flat_walk_4m', anchor=(0., 0., 0.))
        fields_worker = fl.FieldWorker(scene)
        from g1_wholebody.plan_worker import PlanWorker
        plans = PlanWorker(fields_worker, PLANNER, cfg, backend='onnx')
        try:
            self.assertTrue(fields_worker.request(scene.start, scene.waypoints()[0]))
            fields = None
            for _ in range(600):
                got = fields_worker.poll()
                if got is not None:
                    fields = got[0]; break
                time.sleep(.05)
            self.assertIsNotNone(fields)
            tr = PlanTracker(contract['nominal'][12:])
            from plan_tracker import field_direction
            tr.reset(np.asarray(scene.start, float), field_direction(fields), .3)
            q = np.zeros(36); q[:2] = scene.start; q[2] = .78; q[3] = 1.; q[7:] = contract['nominal']
            req = tr.request(0., q, np.zeros(35)); req['id'] = 1
            for _ in range(400):
                if plans.request(req, fields):
                    break
                time.sleep(.05)
            self.assertIs(plans.holding, fields)                      # its slot must stay untouched meanwhile
            res = None
            for _ in range(600):
                res = plans.poll()
                if res is not None:
                    break
                time.sleep(.05)
            self.assertIsNotNone(res, plans.last_error)
            self.assertIsNone(plans.holding)
            self.assertEqual(res['xy'].shape, (21, 2))
            self.assertGreater(res['xy'][-1, 0] - res['xy'][0, 0], .2)  # walks toward the goal (+x) on a flat floor
            self.assertGreater(float(res['clear'][res['best']]), 0.)
        finally:
            plans.close(); fields_worker.close()


if __name__ == '__main__':
    unittest.main()
