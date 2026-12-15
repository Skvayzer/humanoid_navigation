"""Planner v1 in its own process (the executor's planner source for plan-tracking policies, e.g. COMBO_FIX).

The 50 Hz control step never waits for a plan: request() hands the start state, route goal and previous plan to the
process and returns; poll() takes the answer when it is there. The process builds the robot-centred scene grid itself
from the fields the request was made on -- read from the FieldWorker's shared memory slot, which the executor holds
(no field solve may overwrite it) until the answer is back -- then samples, scores and selects (flow_plan.FlowPlan).

Backends: 'trt' (TensorRT engines on the Jetson GPU, cat/trt_nets.py; about 13 ms of network time per replan), 'onnx'
(ONNX Runtime on the CPU: about 0.3 s on a laptop, too slow for the Jetson's 6 cores next to the executor).
"""
import multiprocessing as mp
import queue
import time
import traceback
from pathlib import Path

import numpy as np


def _main(requests, results, block_names, folder, cfg, backend, seed, threads):
    from multiprocessing import shared_memory
    from flow_plan import FlowPlan, heading_of, scene_grid
    from wholebody_core import FieldGrid
    from .fields import _views
    blocks = [shared_memory.SharedMemory(name=n) for n in block_names]
    views = [_views(b.buf) for b in blocks]
    try:
        fp = FlowPlan(folder, backend=backend, seed=seed, threads=threads, **cfg)
        results.put(('ready', None, None, 0., None))
    except Exception:
        results.put(('ready', None, None, 0., traceback.format_exc()))
        return
    while True:
        req = requests.get()
        if req is None:
            break
        t = time.monotonic()
        try:
            if req.get('slot') is not None:
                sdf = views[req['slot']][0]
            else:
                sdf = req['sdf']
            fields = FieldGrid.__new__(FieldGrid)
            fields.sdf, fields.origin, fields.dx = sdf, np.asarray(req['origin'], float), float(req['dx'])
            q = req['qpos']
            grid = scene_grid(fields, q[:2], float(heading_of(q[3:7])))
            res = fp.plan(q, req['qvel'], grid, req['goal_xy'], req['goal_yaw'], req['route_speed'],
                          prev_xy=req['prev_xy'], prev_yaw=req['prev_yaw'])
            res['id'] = req['id']
            results.put(('plan', req['id'], res, time.monotonic() - t, None))
        except Exception:
            results.put(('plan', req['id'], None, time.monotonic() - t, traceback.format_exc()))
    for b in blocks:
        b.close()


class PlanWorker:
    KEYS = ('id', 'qpos', 'qvel', 'goal_xy', 'goal_yaw', 'route_speed', 'prev_xy', 'prev_yaw')

    def __init__(self, field_worker, folder, cfg, backend='trt', seed=0, threads=2):
        ctx = mp.get_context('spawn')                   # no fork of a process that has DDS threads
        self.requests, self.results = ctx.Queue(), ctx.Queue()
        names = [b.name for b in getattr(field_worker, 'blocks', [])]
        self.process = ctx.Process(target=_main, daemon=True,
                                   args=(self.requests, self.results, names, str(Path(folder)), dict(cfg), backend, seed, threads))
        self.process.start()
        self.busy = None; self.holding = None; self.ready = False
        self.last_error = None; self.last_compute_s = None; self.answers = 0
        self.last = None                                 # the newest answer (viewer)

    def request(self, req, fields):
        if self.busy is not None or not self.ready:
            self._drain()
            if self.busy is not None or not self.ready:
                return False
        msg = {k: req[k] for k in self.KEYS}
        slot = getattr(fields, 'slot', None)
        msg.update(slot=slot, origin=list(map(float, fields.origin)), dx=float(fields.dx))
        if slot is None:
            msg['sdf'] = np.asarray(fields.sdf, np.float32)
        self.holding = fields if slot is not None else None
        self.busy = req['id']
        self.requests.put(msg)
        return True

    def _drain(self):
        out = None
        while True:
            try:
                kind, rid, res, seconds, error = self.results.get_nowait()
            except queue.Empty:
                return out
            if kind == 'ready':
                self.ready = error is None; self.last_error = error
                continue
            self.busy = None; self.holding = None
            self.last_compute_s, self.last_error = seconds, error
            if res is not None:
                self.answers += 1; self.last = res; out = res

    def poll(self):
        return self._drain()

    def alive(self):
        return self.process.is_alive()

    def close(self):
        try:
            self.requests.put(None); self.process.join(timeout=5)
        finally:
            if self.process.is_alive():
                self.process.terminate()
