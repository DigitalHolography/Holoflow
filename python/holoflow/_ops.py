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

"""Typed wrappers mapping Python settings to native factory settings."""

import json
from dataclasses import dataclass
from operator import index
from struct import pack, unpack

from ._graph import Tensor, _parameter_value, operation


def _slope_recipe(kind, x, settings, node_id):
    from . import _native

    recipe = json.loads(_native._slope_recipe(kind, x._desc, json.dumps(settings, allow_nan=False)))
    primary = recipe["outputs"][0]
    tensors = [x]
    for slot, (op, inputs, params) in enumerate(recipe["steps"], start=1):
        tensors.append(operation(op, tuple(tensors[i] for i in inputs), params,
                                 node_id if slot == primary else None))
    anchor = tensors[primary]
    anchor._builder._group_slope_recipe(anchor._vertex, [t._vertex for t in tensors[1:]])
    outputs = tuple(tensors[i] for i in recipe["outputs"])
    return outputs[0] if len(outputs) == 1 else outputs


def _slope_constants(kind, x, params):
    from . import _native

    return json.loads(_native._slope_constants(kind, x._desc, json.dumps(params, allow_nan=False)))


def _finish_slope_recipe(kind, params, constants, first, outputs, *, node_id=None):
    """Mark the boundary of a primitive graph for compiler verification."""
    terminals = tuple(
        operation("Reshape", (value,), {
            "shape": list(shape), "copy": False,
            "_slope_recipe": {"kind": kind, "params": params,
                              "input_desc": constants["input_desc"], "output": i},
        }, node_id if i == 0 else None)
        for i, (value, shape) in enumerate(outputs)
    )
    anchor = terminals[0]
    anchor._builder._group_slope_recipe(
        anchor._vertex, list(range(first._vertex, terminals[-1]._vertex + 1)))
    return anchor if len(terminals) == 1 else terminals


def batch_queue(x: Tensor, target_capacity: int, output_size: int,
                output_stride: int, *, tail: str = "error", node_id: str | None = None) -> Tensor:
    return operation("BatchQueue", (x,), {
        "target_capacity": target_capacity, "output_size": output_size,
        "output_stride": output_stride, "tail": tail,
    }, node_id)


def multi_reader_batch_queue(x, target_capacity, output_size, output_stride, reader_count,
                             *, tail="error", node_id=None):
    readers = operation("MultiReaderBatchQueue", (x,), {
        "target_capacity": target_capacity, "output_size": output_size,
        "output_stride": output_stride, "reader_count": reader_count, "tail": tail,
    }, node_id)
    return readers if isinstance(readers, tuple) else (readers,)


def pca_covariance(x, *, node_id=None):
    return operation("PcaCovariance", (x,), {}, node_id)


def symmetric_eigendecomposition(c, *, node_id=None):
    return operation("SymmetricEigendecomposition", (c,), {}, node_id)


def matmul(a: Tensor, b: Tensor, *, math_mode="default", node_id=None):
    """Multiply device matrices or batches of matrices with matching batch shapes."""
    return operation("Matmul", (a, b), {"math_mode": math_mode}, node_id)


def pca(x: Tensor, begin: int, end: int, *, node_id: str | None = None) -> Tensor:
    return operation("Pca", (x,), {"begin": begin, "end": end}, node_id)


def pca_decomposition_queue(x: Tensor, batch_size: int, slot_count: int, *,
                            use_fused_f16: bool = False, node_id: str | None = None):
    """Queue PCA windows and return the grouped input and eigenvectors."""
    return operation("PcaDecompositionQueue", (x,), {
        "batch_size": batch_size, "slot_count": slot_count, "use_fused_f16": use_fused_f16,
    }, node_id)


def pca_projection(x: Tensor, eigenvectors: Tensor, begin: int, end: int, *,
                   use_fused_f16: bool = False, node_id: str | None = None) -> Tensor:
    """Project grouped windows using eigenvectors from the decomposition queue."""
    return operation("PcaProjection", (x, eigenvectors), {
        "begin": begin, "end": end, "use_fused_f16": use_fused_f16,
        "output_dtype": "F16" if use_fused_f16 else "F32",
    }, node_id)


@dataclass(frozen=True)
class _SemiConstant(Tensor):
    initial: int | float | complex


def _distance_inputs(x, z):
    if not isinstance(z, Tensor):
        return (x,), z
    from . import _native
    if not isinstance(z, _SemiConstant) or z.device != "host" or z.dtype != _native.DType.float32:
        raise ValueError("Native propagation requires a host float32 semi-constant")
    return (x, z), float(z.initial)


def fresnel_diffraction(x: Tensor, wavelength: float, dx: float, dy: float,
                        z: float | Tensor, axes=(-2, -1), output_magnitude: bool = False,
                        skip_phase_shift: bool = True,
                        *, use_fused_f16: bool = False, reduce_magnitude: bool = False,
                        node_id: str | None = None) -> Tensor:
    inputs, z = _distance_inputs(x, z)
    return operation("FresnelDiffraction", inputs, {
        "lambda": wavelength, "dx": dx, "dy": dy, "z": z, "axes": list(axes),
        "output_magnitude": output_magnitude, "skip_phase_shift": skip_phase_shift,
        **({"use_fused_f16": True} if use_fused_f16 else {}),
        **({"reduce_magnitude": True} if reduce_magnitude else {}),
    }, node_id)


def mean(x: Tensor, axis=(), keepdims: bool = False,
         *, node_id: str | None = None) -> Tensor:
    axes = [axis] if isinstance(axis, int) else list(axis)
    return operation("Mean", (x,), {"axis": axes, "keepdims": keepdims}, node_id)


def _extrema(kind, x, axis, keepdims, node_id, where, initial):
    axes = tuple(range(len(x.shape))) if axis is None else (
        tuple(map(index, axis)) if isinstance(axis, tuple) else (index(axis),)
    )
    if not axes:
        return x
    if any(-len(x.shape) <= a < len(x.shape) and x.shape[a] == 0 for a in axes):
        raise ValueError(f"{kind} cannot reduce a zero-length axis")
    settings = {"axis": list(axes), "keepdims": keepdims}
    if where is not None and initial is None:
        raise ValueError("A masked minimum or maximum requires initial")
    if initial is not None:
        settings["initial"] = float(initial)
        kind = "numpy." + kind.lower()
    return operation(kind, (x,) if where is None else (x, where), settings, node_id)


def min(x, axis=None, keepdims=False, *, where=None, initial=None, node_id=None):
    """Reduce the minimum along the given axes of a device tensor."""
    return _extrema("Min", x, axis, keepdims, node_id, where, initial)


def max(x, axis=None, keepdims=False, *, where=None, initial=None, node_id=None):
    """Reduce the maximum along the given axes of a device tensor."""
    return _extrema("Max", x, axis, keepdims, node_id, where, initial)


def sliding_average(x: Tensor, target_capacity: int, window_size: int,
                    discard_first: int = 0, *, node_id: str | None = None) -> Tensor:
    return operation("SlidingAverage", (x,), {
        "target_capacity": target_capacity, "window_size": window_size,
        "discard_first": discard_first,
    }, node_id)


def dual_reader_batch_queue(x, target_capacity, window_size, *, node_id=None):
    return operation("DualReaderBatchQueue", (x,), dict(target_capacity=target_capacity, window_size=window_size), node_id)


def arange(start, stop, step=1, *, dtype=None, device="device", node_id=None):
    from . import _native
    if dtype not in (None, _native.DType.float32):
        raise ValueError("arange currently supports float32")
    if device not in ("host", "device"):
        raise ValueError("device must be host or device")
    return operation("Arange", (), dict(start=start, stop=stop, step=step, dtype="F32", device=device.title()), node_id)


def semi_constant(key, initial, dtype=None, *, device="device", positive=False, nonzero=False,
                  units="", node_id=None):
    """Trace a named scalar tensor. The default dtype is float32."""
    from . import _native

    if not isinstance(key, str) or not key:
        raise ValueError("A semi-constant requires a nonempty key")
    types = {_native.DType.uint8: "U8", _native.DType.uint16: "U16", _native.DType.uint32: "U32",
             _native.DType.float16: "F16", _native.DType.float32: "F32",
             _native.DType.complex32: "CF16", _native.DType.complex64: "CF32"}
    dtype = _native.DType.float32 if dtype is None else dtype
    if dtype not in types:
        raise TypeError("Expected a Holoflow scalar dtype")
    if device not in ("host", "device"):
        raise ValueError("Expected host or device placement")
    spec = dict(key=key, initial=_parameter_value(initial), dtype=types[dtype], mem_loc=device.title(),
                positive=positive, nonzero=nonzero, units=units)
    z = operation("semi_constant", (), spec, node_id)
    return _SemiConstant(z._builder, z._vertex, z._port, z._desc, initial)


def asarray(value, dtype=None, *, node_id=None):
    """Create a symbolic device constant from a scalar or a rectangular array."""
    from . import _native

    if isinstance(value, Tensor):
        return value if dtype is None or value.dtype == dtype else value.astype(dtype, node_id=node_id)
    array_shape = None
    if hasattr(value, "tolist"):
        array_shape = getattr(value, "shape", None)
        value = value.tolist()
    if isinstance(value, (list, tuple)) or dtype is not None:
        types = {_native.DType.float32: "F32", _native.DType.uint8: "U8",
                 _native.DType.uint32: "U32"}
        dtype = _native.DType.float32 if dtype is None else dtype
        if dtype not in types:
            raise ValueError("Array constants support float32, uint8 and uint32")
        limit = 255 if dtype == _native.DType.uint8 else (1 << 32) - 1
        values = []

        def append(item):
            if not isinstance(item, (list, tuple)):
                if dtype == _native.DType.float32:
                    values.append(float(item))
                else:
                    integer = index(item)
                    if not 0 <= integer <= limit:
                        raise ValueError("Array constant is outside the dtype range")
                    values.append(integer)
                return ()
            shapes = [append(child) for child in item]
            if shapes and any(shape != shapes[0] for shape in shapes):
                raise ValueError("Array constants must be rectangular")
            return (len(item), *(shapes[0] if shapes else ()))

        inferred_shape = append(value)
        shape = inferred_shape if array_shape is None else array_shape
        return operation("ArrayLiteral", (), dict(shape=list(shape), dtype=types[dtype],
                                                  values=values), node_id)
    value = complex(value)
    settings = dict(value=value.real, dtype="CF32" if value.imag else "F32", device="Device")
    if value.imag:
        settings["imag"] = value.imag
    return operation("AsArray", (), settings, node_id)


def conj(x):
    return operation("Conj", (x,), {})


def real(x):
    return operation("Real", (x,), {})


def greater(x, value):
    """Compare a float32 tensor with a real scalar."""
    value, = unpack("f", pack("f", value))
    return operation("Greater", (x,), {"value": value})


def where(condition, x, y, *, node_id=None):
    return operation("Where", (condition, asarray(x), asarray(y)), {}, node_id)


def argmax(x, axis, keepdims=False):
    return operation("Argmax", (x,), dict(axis=index(axis), keepdims=keepdims, wide_indices=True))


def take(x, indices, axis=0):
    if axis is None:
        return operation("Take", (x, indices), {"axis": None})
    if axis != 0:
        raise ValueError("take supports axis 0 or None")
    return operation("Take", (x, indices), {})


def take_along_axis(x, indices, axis):
    if axis not in (-1, 1):
        raise ValueError("take_along_axis supports the last axis of a matrix")
    return operation("TakeAlongAxis", (x, indices), {})


def roll(x, shift, axis):
    if tuple(axis) != (-2, -1):
        raise ValueError("roll supports the last two axes of a stack of planes")
    dy, dx = map(index, shift)
    return operation("Roll", (x,), dict(shift_y=dy, shift_x=dx))


def concatenate(arrays, axis=0):
    return operation("Concatenate", tuple(arrays), dict(axis=index(axis)))


def add_at(x, indices, values):
    """Return a copy with values added to the indexed rows, including repeated rows."""
    return operation("AddAt", (x, indices, values), {})


def meshgrid(x, y, *, indexing="xy", node_id=None):
    return operation("Meshgrid", (x, y), dict(indexing=indexing), node_id)


def fft2(x, *, axes=(-2, -1), node_id=None):
    return operation("FFT2", (x,), dict(axes=list(axes), inverse=False, norm="backward"), node_id)


def fftshift(x, *, axes=(-2, -1), node_id=None):
    return operation("FFTShiftNp", (x,), dict(axes=list(axes), inverse=False), node_id)


def square(x, *, node_id=None):
    return operation("Square", (x,), {}, node_id)


def exp(x, *, node_id=None):
    return operation("Exp", (x,), {}, node_id)


def abs(x, *, node_id=None):
    return operation("Abs", (x,), {}, node_id)


def add(x, y, *, node_id=None):
    return operation("Add", (x, y), {}, node_id)


def multiply(x, y, *, node_id=None):
    return operation("Multiply", (x, y), {}, node_id)


def _float_binary(kind, x, y, node_id):
    from itertools import zip_longest
    from ._native import DType

    if isinstance(x, (int, float)):
        x = asarray(x)
    if isinstance(y, (int, float)):
        y = asarray(y)
    if not (isinstance(x, Tensor) and isinstance(y, Tensor) and y.dtype == DType.float32
            and (x.dtype == DType.float32 or (kind == "Divide" and x.dtype == DType.complex64))):
        allowed = "float32 operands or a complex64 numerator with a float32 denominator"
        raise TypeError(f"{kind} requires {allowed if kind == 'Divide' else 'float32 operands'}")
    for a, b in zip_longest(reversed(x.shape), reversed(y.shape), fillvalue=1):
        if a != b and (a == 0 or b == 0 or (a != 1 and b != 1)):
            raise ValueError(f"{kind} input shapes are not broadcastable")
    return operation(kind, (x, y), {}, node_id)


def subtract(x, y, *, node_id=None):
    return _float_binary("Subtract", x, y, node_id)


def divide(x, y, *, node_id=None):
    return _float_binary("Divide", x, y, node_id)


def remainder(x, y, *, node_id=None):
    """Return the elementwise remainder with the divisor's sign."""
    if isinstance(x, (int, float)):
        x = asarray(x)
    if isinstance(y, (int, float)):
        y = asarray(y)
    return operation("Remainder", (x, y), {}, node_id)


def filter2d(x: Tensor, r_inner: int, r_outer: int, s_inner: int = 0,
             s_outer: int = 1, *, use_fused_f16: bool = False, normalize: bool = False,
             node_id: str | None = None) -> Tensor:
    """Radial spatial-frequency filter; radii and transition widths are in bins."""
    settings = dict(r_inner=r_inner, r_outer=r_outer, s_inner=s_inner, s_outer=s_outer)
    if use_fused_f16:
        settings["use_fused_f16"] = True
    if normalize:
        settings["normalize"] = True
    return operation("Filter2D", (x,), settings, node_id)


def _filter2d_response(x, r_inner, r_outer, s_inner, s_outer, *, normalize, use_fused_f16):
    from . import _native

    params = dict(r_inner=index(r_inner), r_outer=index(r_outer), s_inner=index(s_inner),
                  s_outer=index(s_outer), normalize=normalize, use_fused_f16=use_fused_f16)
    return params, json.loads(_native._filter2d_response(x._desc, json.dumps(params)))


def _filter2d_mask(response):
    rows, columns = response["shape"]
    values = response["values"]
    return asarray([values[i * columns:(i + 1) * columns] for i in range(rows)])


def filter2d_decomposed(x: Tensor, r_inner: int, r_outer: int, s_inner: int = 0,
                         s_outer: int = 1, *, use_fused_f16: bool = False,
                         normalize: bool = False, node_id: str | None = None) -> Tensor:
    """Apply the legacy radial filter through array FFTs and a spectral multiply."""
    from . import fft, _native

    params, response = _filter2d_response(x, r_inner, r_outer, s_inner, s_outer,
                                            normalize=normalize, use_fused_f16=use_fused_f16)
    half = x.dtype == _native.DType.float16
    complex_input = x.dtype == _native.DType.complex64
    field = x.astype(_native.DType.float32) if half else x
    spectrum = fft.fft2(field) if complex_input else fft.rfft2(field)
    mask = _filter2d_mask(response)
    norm = "backward" if normalize else "forward"
    if complex_input:
        result = fft.ifft2(spectrum * (mask * (1 + 1j)), norm=norm)
    else:
        result = fft.irfft2(spectrum * mask, s=x.shape[-2:], norm=norm)
    if half:
        result = result.astype(_native.DType.float16)
    return _finish_slope_recipe("Filter2D", params, response, field if half else spectrum,
                                [(result, x.shape)], node_id=node_id)


def pct_clip(x: Tensor, min_pct: float, max_pct: float, *, roi_radius: float | None = 0.9,
             node_id: str | None = None) -> Tensor:
    """Clip within an ellipse, or interpolate percentiles over the full input with roi_radius=None."""
    radius = 0.9 if roi_radius is None else roi_radius
    return operation("PctClip", (x,), {
        "min_pct": min_pct, "max_pct": max_pct,
        "roi": {"cx": 0.5, "cy": 0.5, "rx": radius, "ry": radius, "angle": 0.0},
        **({"whole_image": True} if roi_radius is None else {}),
    }, node_id)


def flatfield(x: Tensor, sigma_y: float, sigma_x: float,
              *, z=None, node_id: str | None = None) -> Tensor:
    """Subtract a Gaussian background. With live z, sigmas refer to its initial distance."""
    settings = dict(sigma_y=sigma_y, sigma_x=sigma_x)
    if z is None:
        return operation("Flatfield", (x,), settings, node_id)
    inputs, initial = _distance_inputs(x, z)
    if len(inputs) != 2:
        raise TypeError("Live flatfield requires a named distance tensor")
    # Normalize geometry so sigma(z) = sigma(initial) * |initial| / |z|.
    settings["focus_geometry"] = dict(wavelength=1., extent_y=sigma_y, extent_x=sigma_x,
                                      sigma_m=initial if initial > 0 else -initial)
    return operation("Flatfield", inputs, settings, node_id)


def short_time_fresnel_diffraction(x, wavelength, dx, dy, z, win_h, win_w,
                                   stride_y, stride_x, *, phase_ref="GLOBAL",
                                   axes=(-2, -1), output_magnitude=True,
                                   skip_phase_shift=True, node_id=None):
    inputs, z = _distance_inputs(x, z)
    return operation("ShortTimeFresnelDiffraction", inputs, {
        "lambda": wavelength, "dx": dx, "dy": dy, "z": z,
        "win_h": win_h, "win_w": win_w, "stride_y": stride_y, "stride_x": stride_x,
        "phase_ref": phase_ref, "axes": list(axes), "output_magnitude": output_magnitude,
        "skip_phase_shift": skip_phase_shift}, node_id)


def causal_sliding_average(x, window_size, *, node_id=None):
    return operation("CausalSlidingAverage", (x,), {"window_size": window_size}, node_id)


def hold_first(x, *, node_id=None):
    """Replay the first device tensor for every emission of a changing stream."""
    return operation("HoldFirst", (x,), {}, node_id)


def correlation_peak(x, *, subpixel=True, node_id=None):
    """Measure the signed peak offset of a periodic correlation surface."""
    return operation("CorrelationPeak", (x,), {"subpixel": subpixel}, node_id)


def shack_hartmann_slopes(x, wavelength, dx, dy, z, subaperture_height,
                          subaperture_width, stride_y, stride_x, *,
                          mode="full_pairwise", correlation_roi=None,
                          skip_subapertures_outside_pupil=True,
                          output_xcorr_maps=False, pair_batch_size=256, output_pair_shifts=False,
                          node_id=None):
    """Estimate slopes; output_pair_shifts also returns calibrated (1, edges, 2)
    measurements for active subaperture pairs i < j in lexicographic order.
    """
    roi = dict(angle=0.0, cx=0.5, cy=0.5, rx=0.9, ry=0.9) if correlation_roi is None else correlation_roi
    return _slope_recipe("ShackHartmannSlopes", x, {
        "lambda": wavelength, "dx": dx, "dy": dy, "z": z,
        "subaperture_height": subaperture_height, "subaperture_width": subaperture_width,
        "stride_y": stride_y, "stride_x": stride_x, "mode": mode,
        "correlation_roi": roi, "skip_subapertures_outside_pupil": skip_subapertures_outside_pupil,
        "output_xcorr_maps": output_xcorr_maps, "pair_batch_size": pair_batch_size,
        "output_pair_shifts": output_pair_shifts}, node_id)


def zernike_from_slopes(x, indexes, wavelength, dx, dy, subaperture_height,
                         subaperture_width, stride_y, stride_x, *, ny=1, nx=1,
                         skip_subapertures_outside_pupil=True, node_id=None):
    return _slope_recipe("ZernikeFromSlopes", x, {
        "indexes": list(indexes), "lambda": wavelength, "dx": dx, "dy": dy,
        "subaperture_height": subaperture_height, "subaperture_width": subaperture_width,
        "stride_y": stride_y, "stride_x": stride_x, "ny": ny, "nx": nx,
        "skip_subapertures_outside_pupil": skip_subapertures_outside_pupil}, node_id)


def zernike_phase(coefficients, indexes, ny, nx, dx, dy, *, device="device", node_id=None):
    """Synthesize phase using positive sensor column (dx) and row (dy) pitches in metres."""
    if device not in ("host", "device"):
        raise ValueError("device must be host or device")
    return operation("ZernikePhase", (coefficients,), {
        "indexes": list(indexes), "ny": ny, "nx": nx, "dx": dx, "dy": dy,
        "output": device.title()}, node_id)


def correct_phase(x, phase, *, output_cf16=False, node_id=None):
    settings = {"output_cf16": True} if output_cf16 else {}
    return operation("CorrectPhase", (x, phase), settings, node_id)


def normalize(x, axes=(-2, -1), lo=0.0, hi=255.0, *, node_id=None):
    return operation("Normalize", (x,), {"axes": list(axes), "lo": lo, "hi": hi}, node_id)


def transpose(x, axes, *, node_id=None):
    return operation("Transpose", (x,), {"axes": list(axes)}, node_id)


def copy(x, *, node_id=None):
    return operation("Copy", (x,), {}, node_id)


def wrap2pi(x, *, node_id=None):
    return operation("Wrap2Pi", (x,), {}, node_id)

def pad(x, pad_width, mode="edge", *, node_id=None):
    """Edge-pad a device float32 tensor with a (before, after) pair per axis."""
    return operation("Pad", (x,), {"pad_width": [list(pair) for pair in pad_width],
                                   "mode": mode}, node_id)


def sliding_window_view(x, window_shape, *, axis, node_id=None):
    """Make a read-only view with a single window dimension appended."""
    return operation("SlidingWindowView", (x,), {"window_shape": index(window_shape),
                                                 "axis": index(axis)}, node_id)


def sum(x, axis=None, keepdims=False, *, node_id=None):
    """Sum along the specified axes of a device float32 tensor."""
    axes = [] if axis is None else list(axis) if isinstance(axis, tuple) else [index(axis)]
    if axis == ():
        return x
    return operation("Sum", (x,), {"axis": axes, "keepdims": keepdims}, node_id)
