# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Render runnable NumPy decompositions for the offline report."""
import ast
from functools import lru_cache
from graphlib import TopologicalSorter
from pathlib import Path
from textwrap import indent


@lru_cache
def function_sources(filename):
    source = Path(__file__).with_name(filename).read_text(encoding="utf-8").splitlines()
    return {f.name: "\n".join(source[f.lineno - 1:f.end_lineno])
            for f in ast.parse("\n".join(source)).body if isinstance(f, ast.FunctionDef)}


def scaled_u8(image):
    import numpy as np
    low, high = image.min(), image.max()
    span = high - low
    if not span:
        return np.zeros(image.shape, np.uint8)
    return np.clip((image - low) * (np.float32(255) / span) + 0.5, 0, 255).astype(np.uint8)


def ellipse_clip(image, low, high, roi):
    import numpy as np
    h, w = image.shape[-2:]
    y, x = np.ogrid[:h, :w]
    dx, dy = (x + 0.5) / w - roi["cx"], (y + 0.5) / h - roi["cy"]
    theta = np.deg2rad(roi["angle"])
    u = np.cos(theta) * dx + np.sin(theta) * dy
    v = -np.sin(theta) * dx + np.cos(theta) * dy
    mask = (u / roi["rx"])**2 + (v / roi["ry"])**2 <= 1
    ordered = np.sort(image[:, mask].ravel())
    ranks = np.array([low, high], dtype="f4") / 100 * (ordered.size - 1)
    lower, upper = ordered[ranks.astype(int)]
    lower_clamped = np.maximum(image, lower)
    return np.minimum(lower_clamped, upper).astype(np.float32)


def expression(kind, p, args, helpers):
    a = args[0]
    simple = {"Abs": "abs", "Sqrt": "sqrt", "Square": "square", "Real": "real", "Conj": "conj",
              "Maximum": "fmax", "Multiply": "multiply", "Add": "add", "Subtract": "subtract", "Matmul": "matmul"}
    if kind in simple:
        return f"np.{simple[kind]}({', '.join(args)})"
    if kind in ("Mean", "Sum", "Min", "Max"):
        return f"np.{kind.lower()}({a}, axis={tuple(p['axis'])}, keepdims={p['keepdims']})"
    if kind == "Conversion":
        if p.get("strategy") == "Scaled" and p["target"] == "U8":
            helpers.add("scaled_u8")
            return f"scaled_u8({a})"
        dtype = {"U8":"uint8", "U16":"uint16", "U32":"uint32", "F16":"float16", "F32":"float32", "CF32":"complex64"}
        return f"{a}.astype(np.{dtype[p['target']]})"
    if kind == "PctClip":
        low, high = p["min_pct"], p["max_pct"]
        if p.get("whole_image"):
            return f"np.clip({a}, *np.percentile({a}, [{low}, {high}])).astype(np.float32)"
        helpers.add("ellipse_clip")
        return f"ellipse_clip({a}, {low}, {high}, {p['roi']!r})"
    if kind == "Transpose":
        return f"np.transpose({a}, axes={p['axes']})"
    if kind == "FFT":
        return f"np.fft.fft({a}, axis={p['axis']}, norm={p['norm']!r}).astype(np.complex64)"
    if kind == "FFT2":
        op = "ifft2" if p["inverse"] else "fft2"
        return f"np.fft.{op}({a}, axes={p['axes']}, norm={p['norm']!r}).astype(np.complex64)"
    if kind == "Slice":
        slices = ", ".join(f"slice({s['start']}, {s['stop']}, {s['step']})" for s in p["slices"])
        return f"{a}[{slices}]"
    if kind == "Concatenate":
        return f"np.concatenate([{', '.join(args)}], axis={p['axis']})"
    raise ValueError(f"No Python decomposition for {kind}")


def python_decomposition(x):
    header = "import numpy as np\n\n"
    if "doppler" in x:
        sources = function_sources("doppler_reference.py")
        name = x["doppler"].replace("-", "_")
        formula = sources[name]
        args = ["x"] + (["sy", "sx"] if name == "weighted_rows" else [])
        if "variant" in formula.splitlines()[0]:
            args.append(repr(x["variant"]))
        helpers = [sources["gaussian_background"]] if "gaussian_background(" in formula else []
        # The reference returns the named output arrays in graph port order.
        outputs = ", ".join(x["outputs"])
        targets = outputs + ("," if len(x["outputs"]) == 1 else "")
        wrapper = (f"def decomposed({', '.join(x['inputs'])}):\n"
                   f"    {targets} = {name}({', '.join(args)})\n    return {outputs}")
        return header + "\n\n".join([formula, *helpers, wrapper])

    nodes = x["graph"]["nodes"]
    args = {n: [] for n in nodes}
    for edge in sorted(x["graph"]["edges"], key=lambda e: e["in"]):
        args[edge["to"]].append(edge["from"])
    helpers = set()
    lines = []
    for n in TopologicalSorter(args).static_order():
        if n in nodes:
            value = expression(nodes[n]["type"], nodes[n]["params"], args[n], helpers)
            lines.append(f"{n} = {value}")
    lines.append("return " + ", ".join(x["outputs"]))
    formula = f"def decomposed({', '.join(x['inputs'])}):\n" + indent("\n".join(lines), "    ")
    sources = function_sources("python_decomposition.py")
    return header + "\n\n".join([formula, *(sources[h] for h in sorted(helpers))])

def box_passes(image, weights, boundary):
    import numpy as np
    radius = len(weights) // 2
    for axis in (0, 1):
        padding = [(radius, radius) if i == axis else (0, 0) for i in range(2)]
        padded = np.pad(image, padding, mode=boundary)
        windows = np.lib.stride_tricks.sliding_window_view(padded, len(weights), axis=axis)
        image = np.sum(windows * weights, axis=-1, dtype=np.float32)
    return image


def clipped_contrast(frames):
    import numpy as np
    image = frames.astype(np.float32)
    weights = np.ones(5, np.float32)
    count = len(frames) * box_passes(np.ones(image.shape[1:], np.float32), weights, "constant")
    mean = box_passes(image.sum(axis=0), weights, "constant") / count
    second = box_passes(np.square(image).sum(axis=0), weights, "constant") / count
    std = np.sqrt(np.maximum(second - np.square(mean), 0))
    return np.divide(std, mean, out=np.zeros_like(std), where=mean > 0)


def shipping_lsci(frames):
    import numpy as np
    offset = frames.mean(axis=0).mean(axis=0).mean()
    shifted = frames - offset
    weights = np.full(5, 0.2, np.float32)
    centered_mean = box_passes(shifted.mean(axis=0), weights, "symmetric")
    second = box_passes(np.square(shifted).mean(axis=0), weights, "symmetric")
    std = np.sqrt(np.maximum(second - np.square(centered_mean), 0))
    mean = centered_mean + offset
    ratio = std / np.maximum(mean, 1e-6)
    return std, mean, np.clip(ratio, *np.percentile(ratio, [1, 99])).astype(np.float32)


def residual_rms(image, export_image):
    import numpy as np
    smooth = box_passes(image, np.full(5, 0.2, np.float32), "symmetric")
    residual = np.abs(image - smooth)
    energy = np.square(residual).mean(axis=1, keepdims=True).mean(axis=0, keepdims=True)
    rms = np.sqrt(energy)
    return (rms, residual) if export_image else rms


def stencil_decomposition(workload):
    sources = function_sources("python_decomposition.py")
    name = {"clipped": "clipped_contrast", "shipping": "shipping_lsci", "rms": "residual_rms",
            "rms-observed": "residual_rms"}[workload]
    call = (f"residual_rms(image, export_image={workload == 'rms-observed'})"
            if workload.startswith("rms") else f"{name}(frames)")
    argument = "image" if workload.startswith("rms") else "frames"
    return "\n\n".join([sources[name], sources["box_passes"], f"def decomposed({argument}):\n    return {call}"])
