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

"""NumPy-style FFT operations on symbolic device tensors."""

from operator import index

from . import _native
from ._graph import operation
from ._ops import arange, concatenate, copy, fftshift as _fftshift

__all__ = ["fft", "ifft", "fftfreq", "fft2", "ifft2", "fftshift", "rfft2", "irfft2"]


def fft(a, n=None, axis=-1, norm=None, *, node_id=None):
    """Apply a one-dimensional Fourier transform to a device tensor."""
    return _fft(a, n, axis, norm, False, node_id)


def ifft(a, n=None, axis=-1, norm=None, *, node_id=None):
    """Apply an inverse one-dimensional Fourier transform to a device tensor."""
    return _fft(a, n, axis, norm, True, node_id)


def fftfreq(n, d=1.0, *, device=None):
    """Return signed DFT bin frequencies as a symbolic float32 constant."""
    n = index(n)
    if n <= 0 or device not in (None, "device"):
        raise ValueError("fftfreq needs a positive length and a device result")
    spacing = 1.0 / float(n * d)
    step = spacing or 1.0
    split = (n + 1) // 2
    # End halfway between bins to keep the counts stable for fractional steps.
    frequencies = arange(0.0 * step, (split - 0.5) * step, step)
    if split < n:
        negative = arange((split - n) * step, -0.5 * step, step)
        frequencies = concatenate((frequencies, negative))
    return frequencies if spacing else frequencies * spacing


def _fft(a, n, axis, norm, inverse, node_id):
    a._require_forward_strides("numpy.fft.ifft" if inverse else "numpy.fft.fft")
    axis = index(axis)
    if not -len(a.shape) <= axis < len(a.shape):
        raise ValueError("FFT axis out of range")
    axis %= len(a.shape)
    dtype = _native.DType
    if a.dtype not in (dtype.float32, dtype.complex64) or (inverse and a.dtype != dtype.complex64):
        a = a.astype(dtype.complex64 if inverse else dtype.float32)
    if n is not None:
        n = index(n)
        if n <= 0:
            raise ValueError("FFT length must be positive")
        if n < a.shape[axis]:
            slices = [slice(None)] * len(a.shape)
            slices[axis] = slice(0, n)
            a = a[tuple(slices)]
        elif n > a.shape[axis]:
            from .numpy import pad

            widths = [(0, 0)] * len(a.shape)
            widths[axis] = (0, n - a.shape[axis])
            a = pad(a, widths)
    stride = 8 if a.dtype == dtype.complex64 else 4
    compact = True
    for dim, actual in zip(reversed(a.shape), reversed(a.strides)):
        compact &= actual == stride
        stride *= dim
    if not compact:
        a = copy(a)
    norm = "backward" if norm is None else norm
    if norm not in ("backward", "forward", "ortho"):
        raise ValueError("Invalid FFT norm")
    return operation("FFT", (a,), {"axis": axis, "norm": norm, "inverse": inverse}, node_id)


def fft2(a, *, axes=(-2, -1), norm=None, prefer_fp16=False, allow_atomic_sum=None, node_id=None):
    """Transform the last two axes.

    The ordinary transform uses single precision. The prefer_fp16 hint
    applies only to the legacy specialized FFT path.

    By default a leading sum retains its normal reduction order. Set
    allow_atomic_sum=True to permit an unordered FFT store reduction where
    supported. This may change rounding or overflow near the float32 limit.
    """
    return _complex_fft(a, axes, norm, False, prefer_fp16, node_id, allow_atomic_sum)


def ifft2(a, *, axes=(-2, -1), norm=None, node_id=None):
    """Invert the complex transform over the last two axes."""
    return _complex_fft(a, axes, norm, True, False, node_id)


def _complex_fft(a, axes, norm, inverse, prefer_fp16, node_id, allow_atomic_sum=None):
    if allow_atomic_sum is not None and type(allow_atomic_sum) is not bool:
        raise TypeError("allow_atomic_sum must be a bool or None")
    a._require_forward_strides("numpy.fft.ifft2" if inverse else "numpy.fft.fft2")
    rank = len(a.shape)
    axes = range(rank) if axes is None else axes
    axes = tuple(i + rank if i < 0 else i for i in map(index, axes))
    if rank < 2 or sorted(axes) != [rank - 2, rank - 1]:
        raise ValueError("fft2 supports only the last two axes")
    if norm is None:
        norm = "backward"
    if norm not in ("backward", "forward", "ortho"):
        raise ValueError("norm must be None, 'backward', 'forward', or 'ortho'")
    if a.dtype != _native.DType.complex64:
        a = a.astype(_native.DType.complex64)
    return operation(
        "FFT2", (a,), {"axes": [-2, -1], "inverse": inverse, "norm": norm,
                        **({"allow_atomic_sum": allow_atomic_sum} if allow_atomic_sum is not None else {}),
                        **({"prefer_fp16": True} if prefer_fp16 else {})}, node_id
    )


def fftshift(x, axes=None, *, node_id=None):
    """Shift zero frequency to the center along the selected axes."""
    if axes is None:
        return _fftshift(x, axes=(), node_id=node_id)
    axes = tuple(map(index, axes)) if hasattr(axes, "__iter__") else (index(axes),)
    if not axes:
        return x
    return _fftshift(x, axes=axes, node_id=node_id)

def _real_fft(kind, a, axes, norm, shape, node_id):
    rank = len(a.shape)
    axes = tuple(i + rank if i < 0 else i for i in map(index, axes))
    if rank < 2 or axes != (rank - 2, rank - 1):
        raise ValueError("real 2-D FFTs support only the last two axes")
    norm = "backward" if norm is None else norm
    if norm not in ("backward", "forward", "ortho"):
        raise ValueError("norm must be None, 'backward', 'forward', or 'ortho'")
    params = {"axes": [-2, -1], "norm": norm}
    if shape is not None:
        params["s"] = list(map(index, shape))
        if len(params["s"]) != 2 or min(params["s"]) <= 0:
            raise ValueError("s must contain two positive dimensions")
    return operation(kind, (a,), params, node_id)


def rfft2(a, *, axes=(-2, -1), norm=None, node_id=None):
    """Transform a device float32 tensor to its packed complex spectrum."""
    return _real_fft("RFFT2", a, axes, norm, None, node_id)


def irfft2(a, s=None, *, axes=(-2, -1), norm=None, node_id=None):
    """Invert a packed spectrum, optionally specifying its matching spatial shape."""
    return _real_fft("IRFFT2", a, axes, norm, s, node_id)
