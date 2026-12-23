# Copyright 2026 Digital Holography Foundation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Symbolic graph construction and generic runtime orchestration."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
from numbers import Complex, Integral, Real
from threading import Lock
from types import MappingProxyType
from typing import Any, Callable

from . import _native
from ._diagnostics import Artifacts

# Tensor operators, hf.* and hf.numpy.* share the same tracing entry point. Leave
# sources, queues, sinks and operations without a NumPy implementation untouched.
_NUMPY_OPERATIONS = MappingProxyType({
    "Arange": "numpy.arange", "Exp": "numpy.exp",
    "AsArray": "numpy.scalar", "ArrayLiteral": "numpy.array", "Conversion": "numpy.astype",
    "Copy": "numpy.copy", "Reshape": "numpy.reshape", "Slice": "numpy.slice",
    "Transpose": "numpy.transpose", "Concatenate": "numpy.concatenate", "Pad": "numpy.pad",
    "Add": "numpy.add", "Abs": "numpy.abs", "Square": "numpy.square", "Conj": "numpy.conj",
    "Multiply": "numpy.multiply", "Divide": "numpy.divide", "Sum": "numpy.sum",
    "Subtract": "numpy.subtract", "Isfinite": "numpy.isfinite", "Where": "numpy.where",
    "Min": "numpy.min", "Max": "numpy.max", "Matmul": "numpy.matmul",
    "FFT": "numpy.fft.fft", "FFT2": "numpy.fft.fft2", "FFTShiftNp": "numpy.fft.fftshift",
    "RFFT2": "numpy.fft.rfft2", "IRFFT2": "numpy.fft.irfft2", "Eigh": "numpy.linalg.eigh",
    "Correlate1d": "scipy.ndimage.correlate1d",
})
_operation_names = ContextVar("holoflow_operation_names", default=_NUMPY_OPERATIONS)
_active: ContextVar[_native.Builder | None] = ContextVar("holoflow_builder", default=None)
_labels: ContextVar[dict[int, str] | None] = ContextVar("holoflow_stage_labels", default=None)
_scope: ContextVar[str | None] = ContextVar("holoflow_stage", default=None)


@contextmanager
def _stage(name):
    """Name an application stage for diagnostics without changing the trace."""
    token = _scope.set(name)
    try:
        yield
    finally:
        _scope.reset(token)


@contextmanager
def _legacy_operations():
    """Trace the original factory names for legacy graph and fusion regression tests."""
    token = _operation_names.set({})
    try:
        yield
    finally:
        _operation_names.reset(token)


@dataclass(frozen=True)
class Tensor:
    """Immutable tensor metadata and producer provenance, without data storage."""

    _builder: Any
    _vertex: int
    _port: int
    _desc: Any

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._desc.shape)

    @property
    def dtype(self) -> _native.DType:
        return self._desc.dtype

    @property
    def device(self) -> str:
        return self._desc.device

    @property
    def strides(self) -> tuple[int, ...]:
        return tuple(self._desc.strides)

    @property
    def offset(self) -> int:
        return self._desc.offset

    def _require_forward_strides(self, consumer: str) -> None:
        # Check before a wrapper casts or packs the input on behalf of a native consumer.
        if any(stride < 0 for stride in self.strides):
            raise ValueError(f"{consumer} does not support negative strides on input 0. "
                             "Use hnp.copy(x) to materialize a contiguous tensor.")

    def to(self, device: str, *, node_id: str | None = None) -> Tensor:
        if device not in ("host", "device"):
            raise ValueError("device must be 'host' or 'device'")
        return operation("Memcpy", (self,), {"target": device.title()}, node_id)

    def astype(self, dtype: _native.DType, strategy: str = "real",
               *, node_id: str | None = None) -> Tensor:
        targets = {_native.DType.uint8: "U8", _native.DType.uint16: "U16",
                   _native.DType.float16: "F16", _native.DType.complex32: "CF16",
                   _native.DType.float32: "F32", _native.DType.complex64: "CF32"}
        strategies = {s.lower(): s for s in ("Real", "Scaled", "Modulus", "Argument")}
        if dtype not in targets or strategy not in strategies:
            raise ValueError("Unsupported conversion dtype or strategy")
        return operation("Conversion", (self,),
                         {"target": targets[dtype], "strategy": strategies[strategy]}, node_id)

    def reshape(self, shape: tuple[int, ...], copy: bool | None = None,
                *, node_id: str | None = None) -> Tensor:
        return operation("Reshape", (self,), {"shape": list(shape), "copy": copy}, node_id)

    def __getitem__(self, key):
        keys = key if isinstance(key, tuple) else (key,)
        items = []
        for item in keys:
            if isinstance(item, slice):
                items.append({"start": item.start, "stop": item.stop,
                              "step": 1 if item.step is None else item.step})
            elif isinstance(item, int):
                items.append(item)
            else:
                raise TypeError("Symbolic slicing supports integer indices and slices")
        return operation("Slice", (self,), {"slices": items})

    def _binary(self, other, kind, *, reflected=False):
        if isinstance(other, Tensor):
            left, right = (other, self) if reflected else (self, other)
            return operation(kind, (left, right), {})
        if not isinstance(other, (int, float, complex)):
            return NotImplemented

        from ._ops import asarray

        tensor, scalar = self, asarray(other)
        if kind == "Add" and tensor.dtype != scalar.dtype:
            dtype = (
                _native.DType.complex64
                if _native.DType.complex64 in (tensor.dtype, scalar.dtype)
                else _native.DType.float32
            )
            if tensor.dtype != dtype:
                tensor = tensor.astype(dtype)
            if scalar.dtype != dtype:
                scalar = scalar.astype(dtype)
        left, right = (scalar, tensor) if reflected else (tensor, scalar)
        return operation(kind, (left, right), {})

    def __add__(self, other):
        return self._binary(other, "Add")

    def __radd__(self, other):
        return self._binary(other, "Add", reflected=True)

    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            return NotImplemented
        from ._ops import matmul

        return matmul(self, other)

    def transpose(self, *axes, node_id=None):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = axes[0]
        if not axes:
            axes = tuple(reversed(range(len(self.shape))))
        return operation("Transpose", (self,), {"axes": list(axes)}, node_id)

    @property
    def T(self):
        return self.transpose()

    def __mul__(self, other):
        return self._binary(other, "Multiply")

    def __rmul__(self, other):
        return self._binary(other, "Multiply", reflected=True)

    def __sub__(self, other):
        if not isinstance(other, (Tensor, int, float)):
            return NotImplemented
        from ._ops import subtract

        return subtract(self, other)

    def __rsub__(self, other):
        if not isinstance(other, (Tensor, int, float)):
            return NotImplemented
        from ._ops import subtract

        return subtract(other, self)

    def __truediv__(self, other):
        if not isinstance(other, (Tensor, int, float)):
            return NotImplemented
        from ._ops import divide

        return divide(self, other)

    def __rtruediv__(self, other):
        if not isinstance(other, (Tensor, int, float)):
            return NotImplemented
        from ._ops import divide

        return divide(other, self)

    def __mod__(self, other):
        if not isinstance(other, (Tensor, int, float)):
            return NotImplemented
        from ._ops import remainder

        return remainder(self, other)

    def __rmod__(self, other):
        if not isinstance(other, (Tensor, int, float)):
            return NotImplemented
        from ._ops import remainder

        return remainder(other, self)

    def __bool__(self) -> bool:
        raise TypeError("Symbolic tensor values are unavailable during tracing")

    def __array__(self, dtype=None, copy=None):
        raise TypeError("Symbolic tensors cannot be converted to arrays")

    def item(self):
        raise TypeError("Symbolic tensor values are unavailable during tracing")


def _factory_name(kind, inputs, settings):
    """Keep native variants outside the NumPy CUDA factories' supported domains."""
    name = _operation_names.get().get(kind, kind)
    if name != _NUMPY_OPERATIONS.get(kind):
        return name  # Native streaming task or an explicit tracing override.
    if kind == "Arange" and settings.get("device") == "Host":
        return kind
    dtype = _native.DType
    if any(x.device == "host" or x.dtype in (dtype.float16, dtype.complex32) for x in inputs):
        return kind
    if kind in ("Square", "Abs", "Conj", "Add", "Multiply", "Where"):
        # A uint8 condition is supported even when both value branches are floating point.
        values = inputs[1:] if kind == "Where" else inputs
        if any(x.dtype in (dtype.uint8, dtype.uint16) for x in values):
            return kind
    if kind in ("Min", "Max") and inputs[0].dtype != dtype.float32:
        return kind
    if kind == "Conversion":
        target = settings["target"]
        if settings.get("strategy", "Real") != "Real":
            return kind
        if target not in ("F32", "CF32") and not (target == "U8" and inputs[0].dtype == dtype.float32):
            return kind
    # Explicit native load/projection signatures accept several operands or
    # a real projection. The public NumPy transform has one tensor input.
    if kind == "FFT2" and (len(inputs) != 1 or settings.get("prefer_fp16")
                           or "load" in settings or "projection" in settings):
        return kind
    if kind == "Matmul" and settings.get("math_mode") == "fast_f16":
        return kind
    if kind == "Divide" and "positive_only" in settings:
        return kind
    if kind in ("Matmul", "Eigh") and any(len(x.shape) > 2 for x in inputs):
        return kind
    return name


def _add(builder, kind, inputs, settings, node_id):
    if not _operation_names.get():
        result = builder.add(kind, inputs, settings, node_id, True)
    else:
        result = builder.add(kind, inputs, settings, node_id)
    labels = _labels.get()
    if labels is not None and (name := _scope.get()):
        labels[result[0]] = name
    return result


def operation(kind: str, inputs: tuple[Tensor, ...], settings: dict,
              node_id: str | None = None):
    builder = _active.get()
    if builder is None:
        raise RuntimeError("Holoflow operations require hf.trace()")
    if node_id is not None and (not isinstance(node_id, str) or not node_id):
        raise ValueError("node_id must be a nonempty string")
    for tensor in inputs:
        if not isinstance(tensor, Tensor) or tensor._builder is not builder:
            raise ValueError("Inputs must be symbolic tensors from the active trace")
    vertex, outputs = _add(
        builder, _factory_name(kind, inputs, settings), [(t._vertex, t._port) for t in inputs],
        json.dumps(settings, allow_nan=False), node_id,
    )
    tensors = tuple(Tensor(builder, vertex, i, desc) for i, desc in enumerate(outputs))
    if not tensors:
        return None
    return tensors[0] if len(tensors) == 1 else tensors


class CancelledError(RuntimeError):
    """Execution stopped before the graph reached normal EOF."""


@dataclass(frozen=True)
class ArrayResult:
    """Symbolic collection output, resolved by Executable.result()."""

    _builder: Any
    _vertex: int


def _map_results(value, resolve):
    if isinstance(value, ArrayResult):
        return resolve(value)
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(_map_results(v, resolve) for v in value)
    if isinstance(value, list):
        return [_map_results(v, resolve) for v in value]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {k: _map_results(v, resolve) for k, v in value.items()}
    raise TypeError("Traced returns must be ArrayResult handles, None, or tuples/lists/string-keyed dictionaries of them")


@dataclass(frozen=True)
class Event:
    node_id: str
    data: dict[str, Any]


def _parameter_value(value):
    """Preserve integers and encode complex components explicitly in graph JSON."""
    if isinstance(value, bool):
        raise TypeError("Expected a numeric scalar")
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    if isinstance(value, Complex):
        return [float(value.real), float(value.imag)]
    raise TypeError("Expected a numeric scalar")


class Executable:
    """Own a native executable. Lifecycle mutations must not overlap."""

    def __init__(self, native, outputs=None, artifacts=None):
        self._native = native
        self.cooperative_paths = native.cooperative_paths
        self.cooperative_stages = native.cooperative_stages
        self.artifacts = artifacts
        self._outputs = outputs
        self._arrays = {}
        self._lifecycle = Lock()
        self._started = False
        self._joined = False

    def _get(self):
        if self._native is None:
            raise RuntimeError("Executable is closed")
        return self._native

    def _acquire(self):
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("Another executable lifecycle operation is in progress")

    def start(self) -> None:
        self._acquire()
        try:
            native = self._get()
            native.check_failure()
            if self._started:
                raise RuntimeError("Compile a fresh executable to run again")
            native.start()
            self._started = True
        finally:
            self._lifecycle.release()

    def stop(self) -> None:
        self._get().stop()

    def wait(self) -> None:
        self._acquire()
        try:
            native = self._get()
            if self._started and not self._joined:
                try:
                    native.wait()
                finally:
                    self._joined = True
            native.check_failure()
        finally:
            self._lifecycle.release()

    def close(self, *, _finalize_diagnostics=True) -> None:
        self._acquire()
        try:
            if self._native is None:
                return
            native = self._native
            try:
                native.close(_finalize_diagnostics)
            finally:
                self._joined = True
                self._native = None
        finally:
            self._lifecycle.release()

    def result(self):
        """Wait for the entire graph and resolve the traced collector return structure."""
        self._acquire()
        try:
            native = self._get()
            if not self._started:
                raise RuntimeError("Executable has not been started")
            if not self._joined:
                try:
                    native.wait()
                finally:
                    self._joined = True
            native.check_failure()
            if not native.completed():
                raise CancelledError("Execution stopped before normal EOF")
            def resolve(handle):
                if handle._vertex not in self._arrays:
                    self._arrays[handle._vertex] = native.array_result(handle._vertex)
                return self._arrays[handle._vertex]
            return _map_results(self._outputs, resolve)
        finally:
            self._lifecycle.release()

    def _read_array_batch(self, node_id):
        self._acquire()
        try:
            if not self._started:
                raise RuntimeError("Executable has not been started")
            return self._get()._read_array_batch(node_id)
        finally:
            self._lifecycle.release()

    def set_parameter(self, key: str, value: int | float | complex) -> None:
        """Publish one edit for the next eligible packet."""
        self.set_parameters({key: value})

    def set_parameters(self, values: Mapping[str, int | float | complex]) -> None:
        """Validate all edits and publish them as one snapshot, or reject them all."""
        if not isinstance(values, Mapping) or not all(isinstance(k, str) for k in values):
            raise TypeError("Expected a mapping from parameter names to scalar values")
        edits = {k: _parameter_value(v) for k, v in values.items()}
        self._get().set_parameters(json.dumps(edits, allow_nan=False))

    def send_event(self, node_id: str, data: dict[str, Any]) -> bool:
        if not isinstance(data, dict):
            raise TypeError("Event data must be a JSON object")
        return self._get().send_event(node_id, json.dumps(data, allow_nan=False))

    def receive_event(self) -> Event | None:
        event = self._get().receive_event()
        return None if event is None else Event(event[0], json.loads(event[1]))

    def completed(self) -> bool:
        """Return whether the finite graph reached normal EOF."""
        return self._get().completed()

    def metrics(self) -> dict:
        return json.loads(self._get().metrics())

    def latency(self, node_id: str) -> dict:
        """Return cumulative latency statistics for the named output probe."""
        return json.loads(self._get().latency(node_id))

    def progress(self) -> dict:
        """Cumulative successful emissions and a native monotonic timestamp."""
        return json.loads(self._get().progress())

    def __enter__(self) -> Executable:
        self._get()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            self.close()
        except Exception:
            if exc_type is None:
                raise

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class Graph:
    def __init__(self, native, outputs=None):
        # Deserialized regression fixtures have no trace provenance. Only an
        # explicit legacy context can opt those imports into the old passes.
        if not _operation_names.get():
            native = native._legacy_import() or native
        self._native = native
        self._outputs = outputs
        self._stages = {}

    def to_json(self) -> dict:
        return json.loads(self._native.to_json())

    def to_dot(self) -> str:
        return self._native.to_dot()

    def compile(self, log_dir=None, *, capture=True, fuse_tasks=True,
                cooperative_fusion=None, fuse_specialized_fft=True, fuse_specialized_tasks=True,
                algebraic_simplification=None) -> Executable:
        """Compile with algebraic simplification and cooperative fusion enabled by default.

        cooperative_fusion=None enables fusion except on explicit legacy traces.
        algebraic_simplification defaults to fuse_tasks and cooperative_fusion.
        Explicit True enables value simplification even when fusion is disabled.
        fuse_tasks=False disables every fusion pass. The fuse_specialized_tasks and
        fuse_specialized_fft controls apply only to explicit legacy regression traces.
        cooperative_paths records the implementation built for each cooperative replacement.
        cooperative_stages lists its original graph nodes in evaluation order.
        """
        if algebraic_simplification is not None and type(algebraic_simplification) is not bool:
            raise TypeError("algebraic_simplification must be a bool or None")
        artifacts = None if log_dir is None else Artifacts.create(log_dir)
        return self._compile(artifacts, capture=capture, fuse_tasks=fuse_tasks,
                             cooperative_fusion=cooperative_fusion, fuse_specialized_fft=fuse_specialized_fft,
                             fuse_specialized_tasks=fuse_specialized_tasks, algebraic_simplification=algebraic_simplification)

    def _compile(self, artifacts=None, *, capture=True, previous=None, fuse_tasks=True,
                 cooperative_fusion=None, fuse_specialized_fft=True, fuse_specialized_tasks=True,
                 algebraic_simplification=None):
        if artifacts is not None:
            artifacts.descriptor_json.write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")
            artifacts.descriptor_dot.write_text(self.to_dot(), encoding="utf-8")
            if self._stages:
                artifacts.stages_dot.write_text(self._native._stages_dot(self._stages), encoding="utf-8")
        try:
            log_dir = "" if artifacts is None else str(artifacts.directory)
            if previous is None:
                native = self._native.compile(log_dir, capture, fuse_tasks=fuse_tasks,
                                              cooperative_fusion=cooperative_fusion, fuse_specialized_fft=fuse_specialized_fft,
                                              fuse_specialized_tasks=fuse_specialized_tasks, algebraic_simplification=algebraic_simplification)
            else:
                previous._acquire()
                try:
                    old = previous._get()
                    if not previous._joined or not old.completed():
                        raise ValueError("Graph update requires a completed and joined finite run")
                    try:
                        native = self._native.compile(log_dir, capture, old, fuse_tasks, cooperative_fusion,
                                                      fuse_specialized_fft, fuse_specialized_tasks, algebraic_simplification)
                    finally:
                        previous._native = None
                finally:
                    previous._lifecycle.release()
            run = Executable(native, self._outputs, artifacts)
            if artifacts is not None and self._stages and run.cooperative_stages:
                summary = self._native._stages_dot(self._stages, native._stage_regions,
                                                   run.cooperative_paths)
                artifacts.stages_dot.write_text(summary, encoding="utf-8")
            return run
        except BaseException as error:
            if artifacts is not None:
                error.add_note(f"Holoflow diagnostics: {artifacts.directory}")
                try:
                    _native.flush_diagnostics()
                except Exception as cleanup_error:
                    error.add_note(f"Diagnostic finalization failed: {cleanup_error}")
            raise


def trace(fn: Callable, *args, **kwargs) -> Graph:
    """Run fn once to record native tasks; ordinary Python side effects run once."""
    if _active.get() is not None:
        raise RuntimeError("Nested hf.trace() calls are not supported")
    builder = _native.Builder()
    token = _active.set(builder)
    labels = {}
    stage_token = _labels.set(labels)
    try:
        outputs = fn(*args, **kwargs)
        def validate(handle):
            if handle._builder is not builder:
                raise ValueError("Returned collector must belong to the active trace")
            return handle
        _map_results(outputs, validate)
        graph = Graph(builder.finalize(), outputs)
        graph._stages = labels
        return graph
    finally:
        _labels.reset(stage_token)
        _active.reset(token)
