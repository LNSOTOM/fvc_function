"""Minimal TensorRT inference wrapper for Jetson.

Loads a serialized .engine file, allocates host+device buffers for the
declared I/O tensors, and runs inference on numpy arrays.

Uses NVIDIA's official `cuda-python` bindings (works on Jetson aarch64
without compiling against CUDA headers, unlike pycuda).

Designed for the FVC segmentation models (single input "input", single
output "logits") but works for any single-input/single-output engine.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorrt as trt

try:
    from cuda.bindings import runtime as cudart
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "cuda-python (12.x) is required: pip install 'cuda-python>=12.0,<13'"
    ) from exc


TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
_TRT_TO_NP = {
    trt.float32: np.float32,
    trt.float16: np.float16,
    trt.int8: np.int8,
    trt.int32: np.int32,
    trt.bool: np.bool_,
}


def _check(err, msg: str = "") -> None:
    if int(err) != 0:
        name = getattr(err, "name", str(err))
        raise RuntimeError(f"CUDA error{(' ('+msg+')') if msg else ''}: {name}")


class TRTRunner:
    def __init__(self, engine_path: Path | str):
        runtime = trt.Runtime(TRT_LOGGER)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to load engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        err, self.stream = cudart.cudaStreamCreate()
        _check(err, "cudaStreamCreate")

        self.input_names: list[str] = []
        self.output_names: list[str] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

    def __del__(self):
        try:
            cudart.cudaStreamDestroy(self.stream)
        except Exception:
            pass

    def _dtype(self, name: str) -> np.dtype:
        return np.dtype(_TRT_TO_NP[self.engine.get_tensor_dtype(name)])

    def infer(self, x: np.ndarray) -> np.ndarray:
        if len(self.input_names) != 1 or len(self.output_names) != 1:
            raise NotImplementedError("TRTRunner.infer expects single-input/single-output engines")
        in_name = self.input_names[0]
        out_name = self.output_names[0]

        self.context.set_input_shape(in_name, tuple(x.shape))
        out_shape = tuple(self.context.get_tensor_shape(out_name))

        in_dtype = self._dtype(in_name)
        out_dtype = self._dtype(out_name)
        x = np.ascontiguousarray(x, dtype=in_dtype)
        y = np.empty(out_shape, dtype=out_dtype)

        err, d_in = cudart.cudaMalloc(x.nbytes);  _check(err, "cudaMalloc in")
        err, d_out = cudart.cudaMalloc(y.nbytes); _check(err, "cudaMalloc out")
        try:
            self.context.set_tensor_address(in_name, int(d_in))
            self.context.set_tensor_address(out_name, int(d_out))
            err, = cudart.cudaMemcpyAsync(
                d_in, x.ctypes.data, x.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream)
            _check(err, "H2D")
            if not self.context.execute_async_v3(int(self.stream)):
                raise RuntimeError("execute_async_v3 returned False")
            err, = cudart.cudaMemcpyAsync(
                y.ctypes.data, d_out, y.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream)
            _check(err, "D2H")
            err, = cudart.cudaStreamSynchronize(self.stream); _check(err, "sync")
        finally:
            cudart.cudaFree(d_in)
            cudart.cudaFree(d_out)
        return y

    def io_summary(self) -> str:
        rows = []
        for name in self.input_names + self.output_names:
            mode = "in" if name in self.input_names else "out"
            rows.append(f"  [{mode}] {name}: {self._dtype(name)} {tuple(self.engine.get_tensor_shape(name))}")
        return "\n".join(rows)
