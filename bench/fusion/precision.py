# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Independent wide evaluation and per-export accuracy on the exact resident inputs."""

import math

import numpy as np

from inventory import stages
from workload import mismatch


def wide(value):
    if value.dtype.kind == "c":
        return value.astype(np.complex128, copy=False)
    if value.dtype.kind == "f":
        return value.astype(np.float64, copy=False)
    return value


def evaluate_wide(case, data, *, round_ports=False):
    """Evaluate the ordered primitive graph, releasing intermediates at their final uses."""
    graph, x = stages(case), case["x"]
    values = {key: wide(v) for key, v in data.items()}
    last = {key: i for i, stage in enumerate(graph) for key in stage["inputs"]}
    operations = {
        "abs": np.absolute, "square": np.square, "add": np.add, "multiply": np.multiply,
        "subtract": np.subtract, "conj": np.conjugate, "copy": np.copy, "where": np.where,
        "greater": lambda a, b: (a > b).astype(np.uint8),
        "matmul": lambda a, b: np.einsum("...ik,...kj->...ij", a, b, optimize=False),
    }
    for i, stage in enumerate(graph):
        key, kind = stage["name"], stage["kind"].removeprefix("numpy.")
        opts = stage["settings"]
        args = [values[a] for a in stage["inputs"]]
        if kind == "sum":
            value = np.sum(args[0], axis=tuple(opts["axis"]) or None, keepdims=opts["keepdims"])
        elif kind == "transpose":
            value = np.transpose(args[0], axes=opts["axes"])
        elif kind == "reshape":
            value = args[0].reshape(opts["shape"])
        elif kind == "slice":
            value = args[0][tuple(slice(s["start"], s["stop"], s["step"]) for s in opts["slices"])]
        elif kind == "fft.fft":
            fn = np.fft.ifft if opts["inverse"] else np.fft.fft
            value = fn(args[0], axis=opts["axis"], norm=opts["norm"])
        elif kind == "fft.fft2":
            fn = np.fft.ifft2 if opts["inverse"] else np.fft.fft2
            value = fn(args[0], axes=opts["axes"], norm=opts["norm"])
        elif kind == "astype" and opts["target"] == "F32" and opts["strategy"] == "Real":
            value = args[0].real.astype(np.float64)
        else:
            value = operations[kind](*args)
        if value.dtype not in (np.float64, np.complex128, np.uint8):
            raise ValueError(f"{key} lost FP64 precision before rounding")
        if round_ports and value.dtype.kind in "fc":
            value = wide(value.astype(np.complex64 if value.dtype.kind == "c" else np.float32))
        values[key] = value
        for parent in set(stage["inputs"]):
            if last[parent] == i and parent not in x["outputs"]:
                del values[parent]
    return {name: values[name] for name in x["outputs"]}


def references(case, data):
    full = evaluate_wide(case, data)
    # Exact maps must round once per FP32 primitive. Check that interpretation
    # independently, and also measure error against the unrounded computation.
    checked = evaluate_wide(case, data, round_ports=True) if case["family"] == "map" else full
    for name in full:
        for ref in (full[name], checked[name]):
            if not ref.size or (case["lineage"] != "exhaustive-map" and not np.isfinite(ref).all()):
                raise ValueError(f"Invalid wide reference for {name}")
    return checked, full


def error_metrics(actual, target):
    """Bias is observed minus reference. L2 is undefined for a zero reference norm."""
    if actual.shape != target.shape or not actual.size:
        raise ValueError("Missing or incompatible FP64 export")
    finite = 0
    peak = maximum = energy = residual = 0.
    bias = 0j
    dtype = np.complex128 if np.iscomplexobj(target) else np.float64
    # Avoid an output-sized error tensor on full-resolution recordings.
    chunks = np.nditer([actual, target], flags=["external_loop", "buffered"], order="C",
                       op_dtypes=[dtype, dtype], casting="safe", buffersize=1 << 18)
    for observed, expected in chunks:
        valid = np.isfinite(expected)
        if not valid.all():
            if not np.array_equal(observed[~valid], expected[~valid], equal_nan=True):
                raise ValueError("Nonfinite classifications differ")
            observed, expected = observed[valid], expected[valid]
        if not np.isfinite(observed).all():
            raise ValueError("A finite reference became nonfinite")
        finite += expected.size
        diff = observed - expected
        bias += complex(diff.sum())
        absolute, magnitude = np.abs(diff), np.abs(expected)
        maximum = max(maximum, float(absolute.max(initial=0)))
        peak = max(peak, float(magnitude.max(initial=0)))
        residual += float(np.einsum("i,i->", absolute, absolute))
        energy += float(np.einsum("i,i->", magnitude, magnitude))
    if not finite:
        raise ValueError("FP64 comparison has no finite samples")
    return dict(count=actual.size, finite=finite, peak=peak, max_abs=maximum,
                bias_real=bias.real/finite, bias_imag=bias.imag/finite,
                rmse=math.sqrt(residual/finite),
                relative_l2=math.sqrt(residual/energy) if energy else None)


def valid_metrics(errors, outputs):
    if not isinstance(errors, dict) or set(errors) != set(outputs):
        return False
    for m in errors.values():
        if (type(m["count"]) is not int or type(m["finite"]) is not int
                or not 0 < m["finite"] <= m["count"]
                or not all(math.isfinite(m[k]) for k in ("bias_real", "bias_imag"))
                or not all(math.isfinite(m[k]) and m[k] >= 0 for k in ("peak", "max_abs", "rmse"))
                or (m["relative_l2"] is None) != (m["peak"] == 0)
                or (m["peak"] and (not math.isfinite(m["relative_l2"]) or m["relative_l2"] < 0))):
            return False
    return True


def validate(case, actual, expected, high, primitive):
    x = case["x"]
    if list(actual) != x["outputs"]:
        return dict(error="Export order or count mismatch"), None
    signed = case["family"] == "map"
    for src, reference in (("numpy", expected), ("primitive", primitive)):
        if reference is not None:
            failure = mismatch(actual, reference, x["accuracy"], signed)
            if failure:
                return dict(failure, reference=src), None
    checked, full = high
    errors = {}
    for name, value in actual.items():
        observed = wide(value)
        failure = mismatch({name: observed}, {name: checked[name]}, x["accuracy"], signed)
        if failure:
            return dict(failure, reference="fp64-rounded-at-ports" if signed else "fp64"), None
        if value.dtype.kind == "u" and not np.array_equal(value, full[name]):
            return dict(output=name, error="Mask mismatch", reference="fp64"), None
        try:
            errors[name] = error_metrics(observed, full[name])
        except ValueError as exc:
            return dict(output=name, error=str(exc), reference="fp64"), None
    return None, errors
