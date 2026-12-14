# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""NumPy-style operations on Holoflow device tensors."""

from contextlib import contextmanager
from operator import index
from math import prod

from . import fft, linalg
from ._graph import Tensor, operation, _operation_names
from ._native import DType
from ._ops import (abs, add, arange, argmax, asarray, concatenate, conj, copy, divide, exp,
                   matmul, max, mean, meshgrid, min, multiply, real, remainder, roll, square,
                   subtract, sum, take, take_along_axis, transpose, where)

float32 = DType.float32
complex64 = DType.complex64
uint8 = DType.uint8
uint16 = DType.uint16
uint32 = DType.uint32


def scale(x, bounds=None, *, node_id=None):
    """Map one float32 image to rounded float32 levels in [0, 255].

    Omit bounds to use the finite extrema. Nonfinite samples and constant
    auto-scaled images become zero. Use .astype(uint8) for byte storage.
    """
    settings = {} if bounds is None else {"range": list(bounds)}
    return operation("numpy.scale", (x,), settings, node_id)


def divide_or_zero(x, denominator, *, node_id=None):
    """Divide device tensors, returning zero wherever the float32 denominator is zero."""
    return operation("numpy.divide_or_zero", (x, denominator), {}, node_id)


def sqrt(x):
    return operation("Sqrt", (x,), {})


def log(x):
    return operation("Log", (x,), {})


def angle(z, deg=False):
    result = operation("Angle", (z,), {})
    return result * (180 / 3.141592653589793) if deg else result


def isfinite(x):
    return operation("Isfinite", (x,), {})


def maximum(x1, x2):
    return _minmax("Maximum", x1, x2)


def minimum(x1, x2):
    return _minmax("Minimum", x1, x2)


def _minmax(kind, a, b):
    a = a if isinstance(a, Tensor) else asarray(a)
    b = b if isinstance(b, Tensor) else asarray(b)
    if not a.shape and b.shape:
        a = a + b * 0.0
    elif a.shape and not b.shape:
        b = a * 0.0 + b
    if b.shape != a.shape and prod(b.shape) == 1:
        b = a * 0.0 + b
    elif a.shape != b.shape and prod(a.shape) == 1:
        a = b * 0.0 + a
    return operation(kind, (a, b), {})


def quantile(a, q, axis=None, *, keepdims=False):
    """Compute one linearly interpolated quantile per reduction."""
    return operation("Quantile", (a,), {"axis": axis, "q": float(q), "keepdims": keepdims})


def percentile(a, q, axis=None, *, keepdims=False):
    return quantile(a, q / 100, axis=axis, keepdims=keepdims)


def std(a, axis=None, *, ddof=0, keepdims=False):
    return operation("Std", (a,), {"axis": axis, "ddof": index(ddof), "keepdims": keepdims})


def pad(array, pad_width, mode="constant", *, constant_values=0, node_id=None):
    """Pad a device tensor with uniform scalar fill or index-based boundary handling."""
    if isinstance(pad_width, int):
        pad_width = [(pad_width, pad_width)] * len(array.shape)
    elif len(pad_width) == 2 and all(isinstance(value, int) for value in pad_width):
        pad_width = [pad_width] * len(array.shape)
    return operation("Pad", (array,), {"pad_width": pad_width, "mode": mode,
                                      "constant_values": float(constant_values)}, node_id)


@contextmanager
def target():
    'Trace supported operations with qualified NumPy CUDA factories.'
    names = {"Arange": "numpy.arange", "Exp": "numpy.exp",
             "AsArray": "numpy.scalar", "ArrayLiteral": "numpy.array", "Conversion": "numpy.astype",
             "Copy": "numpy.copy", "Reshape": "numpy.reshape", "Slice": "numpy.slice",
             "Transpose": "numpy.transpose", "Concatenate": "numpy.concatenate", "Add": "numpy.add",
             "Abs": "numpy.abs", "Square": "numpy.square", "Conj": "numpy.conj",
             "Multiply": "numpy.multiply", "Divide": "numpy.divide", "Sum": "numpy.sum",
             "Matmul": "numpy.matmul", "Correlate1d": "scipy.ndimage.correlate1d",
             "FFT": "numpy.fft.fft", "FFT2": "numpy.fft.fft2", "FFTShiftNp": "numpy.fft.fftshift",
             "Eigh": "numpy.linalg.eigh"}
    token = _operation_names.set(names)
    try:
        yield
    finally:
        _operation_names.reset(token)
