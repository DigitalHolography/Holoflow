# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Separable filters and boundary conventions used by the demo."""

from functools import lru_cache
from math import comb, exp, factorial, isfinite
from operator import index

from .._graph import Tensor, operation, _operation_names
from .._native import DType
from .._ops import arange, asarray, copy, exp as array_exp, square, sum as array_sum

_PAD_MODES = {"reflect": "symmetric", "constant": "constant", "nearest": "edge",
              "mirror": "reflect", "wrap": "wrap", "grid-mirror": "symmetric",
              "grid-constant": "constant", "grid-wrap": "wrap"}


def _per_axis(value, count):
    if isinstance(value, str) or not hasattr(value, "__iter__"):
        return (value,) * count
    result = tuple(value)
    if len(result) != count:
        raise ValueError("Element count must match the filtered axes")
    return result


def correlate1d(input, weights, axis=-1, output=None, mode="reflect", cval=0.0, origin=0):
    """Correlate along one axis with sequence or symbolic device weights."""
    if mode not in _PAD_MODES:
        raise ValueError(f"Unsupported filter boundary: {mode}")
    if output is not None:
        raise ValueError("Filters return a new array")
    axis, origin = index(axis), index(origin)
    if not -len(input.shape) <= axis < len(input.shape):
        raise ValueError("Filter axis out of range")
    axis %= len(input.shape)
    weight_tensor = isinstance(weights, Tensor)
    if weight_tensor:
        if not isinstance(input, Tensor) or len(weights.shape) != 1:
            raise ValueError("Symbolic weights require a symbolic input and a 1-D weight tensor")
        count = weights.shape[0]
    else:
        weights = tuple(map(float, weights))
        count = len(weights)
    left = count // 2 + origin
    right = count - 1 - left
    if min(left, right) < 0:
        raise ValueError("Filter origin out of range")
    mode = _PAD_MODES[mode]
    if isinstance(input, Tensor):
        input._require_forward_strides("scipy.ndimage.correlate1d")
        stride = 4
        compact = True
        for dim, current in zip(reversed(input.shape), reversed(input.strides)):
            compact &= current == stride
            stride *= dim
        if input.dtype != DType.float32:
            input = input.astype(DType.float32)
        elif not compact:
            input = copy(input)
        settings = {"axis": axis, "mode": mode, "cval": float(cval), "origin": origin}
        if not weight_tensor and "Correlate1d" in _operation_names.get():
            return operation("Correlate1d", (input, asarray(weights)), settings)
        if weight_tensor:
            return operation("Correlate1d", (input, weights), settings)
        return operation("Correlate1d", (input,), {**settings, "weights": weights})
    import numpy as np

    pad_width = [(0, 0)] * len(input.shape)
    pad_width[axis] = (left, right)
    padded = np.pad(input, pad_width, mode=mode,
                    **({"constant_values": cval} if mode == "constant" else {}))
    windows = np.lib.stride_tricks.sliding_window_view(padded, len(weights), axis=axis)
    return np.einsum("...k,k->...", windows, weights).astype(input.dtype, copy=False)


def gaussian_filter(input, sigma, order=0, output=None, mode="reflect", cval=0.0,
                    truncate=4.0, *, radius=None, axes=None):
    """Apply a finite separable Gaussian with the half-sample symmetric default."""
    if output is not None:
        raise ValueError("Filters return a new array")
    axes = tuple(range(len(input.shape)) if axes is None else axes)
    sigmas, orders, modes, radii = (_per_axis(value, len(axes)) for value in (sigma, order, mode, radius))
    kernels = {}
    result = input
    for axis, width, derivative, boundary, half_size in zip(axes, sigmas, orders, modes, radii):
        if derivative != 0:
            raise ValueError("Gaussian derivatives are unsupported")
        if not isfinite(width) or width < 0:
            raise ValueError("Sigma must be finite and nonnegative")
        if width <= 1e-15:
            continue
        half_size = int(truncate * width + 0.5) if half_size is None else index(half_size)
        if half_size < 0:
            raise ValueError("Radius must be nonnegative")
        key = (width, half_size)
        if key not in kernels:
            if isinstance(input, Tensor):
                offsets = arange(-half_size, half_size + 1)
                weights = array_exp(square(offsets * (1.0 / width)) * -0.5)
                kernels[key] = weights / array_sum(weights, axis=0, keepdims=True)
            else:
                weights = [exp(-0.5 * (offset / width) ** 2) for offset in range(-half_size, half_size + 1)]
                total = sum(weights)
                kernels[key] = [value / total for value in weights]
        result = correlate1d(result, kernels[key], axis, mode=boundary, cval=cval)
    return result


def uniform_filter(input, size=3, output=None, mode="reflect", cval=0.0, origin=0, *, axes=None):
    """Average each rectangular neighborhood along the selected axes."""
    if output is not None:
        raise ValueError("Filters return a new array")
    axes = tuple(range(len(input.shape)) if axes is None else axes)
    sizes, modes, origins = (_per_axis(value, len(axes)) for value in (size, mode, origin))
    result = input
    for axis, width, boundary, shift in zip(axes, sizes, modes, origins):
        width = index(width)
        if width > 1:
            result = correlate1d(result, [1 / width] * width, axis, mode=boundary, cval=cval, origin=shift)
    return result


def _mirror(indices, length):
    import numpy as np

    if length <= 1:
        return np.zeros_like(indices)
    period = 2 * (length - 1)
    folded = indices % period
    return np.minimum(folded, period - folded)


def _spline_weights(distance, order):
    import numpy as np

    distance = np.asarray(distance, dtype=np.float64)
    weight = sum((-1)**k * comb(order + 1, k) * np.maximum(distance + (order + 1) / 2 - k, 0)**order
                 for k in range(order + 2)) / factorial(order)
    return np.where(np.abs(distance) < (order + 1) / 2, np.maximum(weight, 0), 0)


@lru_cache(maxsize=32)
def _spline_prefilter(length, order):
    import numpy as np

    offset = np.arange(-(order // 2), order // 2 + 1)
    mode_indices = _mirror(np.arange(length)[:, None] + offset, length)
    values = np.broadcast_to(_spline_weights(offset, order), mode_indices.shape)
    matrix = np.zeros((length, length))
    np.add.at(matrix, (np.arange(length)[:, None], mode_indices), values)
    return matrix


def zoom(input, zoom, output=None, order=3, mode="constant", cval=0.0, prefilter=True, *, grid_mode=False):
    """Resample a NumPy array with endpoint-aligned spline interpolation."""
    import numpy as np

    if output is not None or grid_mode or mode != "constant" or cval != 0:
        raise ValueError("zoom supports endpoint-aligned, zero-border output to a new array")
    order = index(order)
    if not 0 <= order <= 5:
        raise ValueError("Spline order must be between zero and five")
    result = np.asarray(input)
    for axis, scale in enumerate(_per_axis(zoom, result.ndim)):
        length = result.shape[axis]
        size = round(length * scale)
        if size == length:
            continue
        if size <= 0 or length == 0:
            raise ValueError("zoom requires positive input and output dimensions")
        values = np.moveaxis(result, axis, 0)
        coord = np.linspace(0, length - 1, size)
        if order == 0:
            interpolated = values[np.floor(coord + 0.5).astype(int)]
        elif order == 1:
            lo = np.floor(coord).astype(int)
            hi = np.minimum(lo + 1, length - 1)
            alpha = (coord - lo).reshape((-1,) + (1,) * (values.ndim - 1))
            interpolated = values[lo] * (1 - alpha) + values[hi] * alpha
        else:
            if prefilter:
                values = np.linalg.solve(_spline_prefilter(length, order), values.reshape(length, -1)).reshape(values.shape)
            base = np.floor(coord + (0.5 if order % 2 == 0 else 0)).astype(int) - order // 2
            sample = base[:, None] + np.arange(order + 1)[None]
            weights = _spline_weights(coord[:, None] - sample, order)
            interpolated = np.einsum("ik,ik...->i...", weights, values[_mirror(sample, length)])
        result = np.moveaxis(interpolated, 0, axis)
    return result.astype(input.dtype, copy=False)
