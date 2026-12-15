"""Planner v1 networks on the Jetson GPU: TensorRT 8.5 engines (JetPack 5.1) with CUDA memory through ctypes (no
pycuda). Same interface as flow_plan.OnnxNets.

Engines are device-specific: build them on the robot from the shipped ONNX files (fp16 measured on the G1's Orin NX:
scene 0.16 ms + velocity net 2.07 ms per call, about 13 ms per replan; 0.25 % of the output rms from fp32):
  trtexec --onnx=scene.onnx --saveEngine=scene_fp16.engine --fp16
  trtexec --onnx=vel.onnx --saveEngine=vel_fp16.engine --fp16
Engine folder: G1_PLANNER_ENGINES, else the planner folder itself.
"""
import ctypes
import os
from pathlib import Path

import numpy as np

H2D, D2H = 1, 2


class _Cuda:
    def __init__(self):
        for name in ('libcudart.so', 'libcudart.so.11.0', 'libcudart.so.12'):
            try:
                self.lib = ctypes.CDLL(name); break
            except OSError:
                continue
        else:
            raise OSError('no CUDA runtime library (libcudart)')
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]

    def check(self, code, what):
        if code != 0:
            raise RuntimeError('%s failed: CUDA error %d' % (what, code))

    def malloc(self, nbytes):
        p = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(p), nbytes), 'cudaMalloc')
        return p.value

    def put(self, dev, host):
        self.check(self.lib.cudaMemcpy(dev, host.ctypes.data, host.nbytes, H2D), 'cudaMemcpy H2D')

    def get(self, host, dev):
        self.check(self.lib.cudaMemcpy(host.ctypes.data, dev, host.nbytes, D2H), 'cudaMemcpy D2H')

    def free(self, dev):
        self.lib.cudaFree(dev)


def _dtype(trt, t):
    """trt.nptype without its np.bool (gone in numpy 1.24, the executor image's)."""
    table = {trt.float32: np.float32, trt.float16: np.float16, trt.int32: np.int32, trt.int8: np.int8, trt.bool: np.bool_}
    return np.dtype(table[t])


class _Engine:
    def __init__(self, trt, runtime, cuda, path):
        self.cuda = cuda
        self.engine = runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError('cannot load TensorRT engine %s (built for another TensorRT / GPU?)' % path)
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs, self.pointers = {}, {}, []
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = tuple(self.engine.get_binding_shape(i)); dtype = _dtype(trt, self.engine.get_binding_dtype(i))
            host = np.zeros(shape, dtype)
            dev = cuda.malloc(host.nbytes)
            (self.inputs if self.engine.binding_is_input(i) else self.outputs)[name] = (host, dev)
            self.pointers.append(int(dev))

    def __call__(self, **arrays):
        for name, (host, dev) in self.inputs.items():
            a = np.ascontiguousarray(arrays[name], dtype=host.dtype)
            if a.shape != host.shape:
                raise ValueError('%s: shape %s, engine wants %s' % (name, a.shape, host.shape))
            self.cuda.put(dev, a)
        if not self.context.execute_v2(self.pointers):
            raise RuntimeError('TensorRT execution failed')
        out = {}
        for name, (host, dev) in self.outputs.items():
            self.cuda.get(host, dev); out[name] = host.astype(np.float32, copy=True)
        return out


class TrtNets:
    def __init__(self, folder):
        import tensorrt as trt
        folder = Path(os.environ.get('G1_PLANNER_ENGINES') or folder)
        self.cuda = _Cuda()
        self.logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(self.logger)
        self.scene = _Engine(trt, runtime, self.cuda, folder/'scene_fp16.engine')
        self.vel = _Engine(trt, runtime, self.cuda, folder/'vel_fp16.engine')

    def tokens(self, grid_f):
        return self.scene(grid=grid_f)['tokens']

    def velocity(self, x, t, state, goal, tokens):
        return self.vel(x=x, t=t, state=state, goal=goal, tokens=tokens)['v']
