# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Resident reduction/stencil comparisons using production planner offers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from corpus import Graph
from study import load_gpu
from workload import download, operands, region_schedule, topological


def fixture(graph, outputs):
    return {"graph": {"nodes": graph.nodes, "edges": graph.edges},
            "inputs": graph.inputs, "outputs": outputs}


def box(g, name, source, width, mode, weight):
    for axis, suffix in enumerate(("y", "x")):
        source = g.op(name + suffix, "Correlate1d", source, axis=axis, origin=0,
                      mode=mode, cval=0., weights=[weight] * width)
    return source


def clipped(frames, width=5, observe=False):
    depth, height, cols = frames.shape
    g = Graph()
    raw = g.input("raw", frames.shape, "U8", "camera")
    counts = g.input("counts", (height, cols), "F32", "valid_count")
    zero = g.input("zero", (height, cols), "F32", "zero")
    field = g.op("field", "Conversion", raw, target="F32", strategy="Real")
    power = g.op("power", "Square", field)
    totals = [g.op(n, "Sum", src, axis=[0], keepdims=False)
              for n, src in (("first", field), ("second", power))]
    sums = [box(g, n, src, width, "constant", 1.) for n, src in zip(("s", "q"), totals)]
    mean, second = [g.op(n, "Divide", src, counts) for n, src in zip(("mean", "mean_sq"), sums)]
    var = g.op("variance", "Subtract", second, g.op("mean2", "Square", mean))
    std = g.op("std", "Sqrt", g.op("clamp", "Maximum", var, zero))
    ratio = g.op("contrast", "Divide", std, mean, positive_only=True)
    # This operand depends only on the static shape. Include it in every graph lowering.
    def extent(n):
        pos = np.arange(n)
        return np.minimum(n, pos + width//2 + 1) - np.maximum(0, pos-width//2)
    count = (depth * extent(height)[:, None] * extent(cols)).astype("f4")
    return fixture(g, [ratio, *reversed(totals)] if observe else [ratio]), {
        raw: frames, counts: count, zero: np.zeros_like(count)}


def residual(image, width=5, observe=False):
    g = Graph()
    a = g.input("image", image.shape, "F32", "residual")
    avg = box(g, "box", a, width, "symmetric", 1/width)
    u = g.op("residual", "Abs", g.op("delta", "Subtract", a, avg))
    v = g.op("energy", "Square", u)
    r = g.op("rms", "Sqrt", g.op("mean", "Mean", v, axis=[0, 1], keepdims=True))
    return fixture(g, [r, u] if observe else [r]), {a: image}


def shipping(frames):
    """Trace the shipping function. Bind its source and scalar literals outside replay."""
    import holoflow as hf
    from holoflow._graph import _legacy_operations
    examples = str(Path(__file__).resolve().parents[2] / "example/python")
    if examples not in sys.path:
        sys.path.insert(0, examples)
    from holography_demo.scientific import _lsci

    def trace():
        field = hf.arange(0, frames.size).reshape(frames.shape, copy=False, node_id="resident")
        products = _lsci(field, SimpleNamespace(lsci=SimpleNamespace(pixel_window=5, boundary="reflect", cval=0)))
        return {k: hf.sinks.numpy(v, length=frames.shape[1], node_id=k) for k, v in products.items()}

    with _legacy_operations():
        graph = hf.trace(trace).to_json()
    x = {"graph": graph}
    g, inputs, outputs = Graph(), {}, {}
    clip = None
    aliases = {}
    for name in topological({**x, "inputs": {}}):
        node = graph["nodes"][name]
        kind, params = node["type"], node["params"]
        args = [aliases.get(k, k) for k in operands(x, name)]
        if kind == "Arange":
            continue
        if name == "resident" or kind == "AsArray":
            array = frames if name == "resident" else np.array([params["value"]], dtype="f4")
            g.input(name, array.shape, "F32", "resident")
            inputs[name] = array
        elif kind in ("Reshape", "Memcpy", "PctClip", "ArrayCollector"):
            if kind == "PctClip":
                clip = params
            if kind == "ArrayCollector":
                outputs[name] = args[0]
            aliases[name] = args[0]
        else:
            g.op(name, kind, *args, **params)
    return fixture(g, [outputs[k] for k in ("STD", "MEAN", "RATIO")]), inputs, (outputs["RATIO"], clip)


def offers(gpu, x):
    return json.loads(gpu.host_offers(json.dumps(x), list(topological(x))))


def regions_for(rows, mode):
    if mode == "primitive":
        return []
    if mode == "fused":
        return [r for r in rows if r["selected"]]
    # Materialize both temporal outputs, then run the largest matched spatial epilogue.
    legal = [r for r in rows if not r["rejection"] and r["recipe"]["host"] == "tile"]
    if mode == "tiled":
        candidates = [r for r in legal if {"temporal", "horizontal"} <= {s["phase"] for s in r["recipe"]["stages"]}
                      or {"global", "horizontal"} <= {s["phase"] for s in r["recipe"]["stages"]}]
        return [max(candidates, key=lambda r: len(r["recipe"]["stages"]))]
    partials = [r for r in legal if {s["phase"] for s in r["recipe"]["stages"]} == {"pixel", "global", "finish"}]
    pick = partials[:1]
    taken = {n for r in pick for n in r["recipe"]["absorbed"]}
    for r in sorted(legal, key=lambda r: -len(r["recipe"]["stages"])):
        phases = {s["phase"] for s in r["recipe"]["stages"]}
        members = set(r["recipe"]["absorbed"])
        if ("temporal" in phases and "vertical" in phases) or "global" in phases or members & taken:
            continue
        pick.append(r)
        taken |= members
    return pick


def prepare(gpu, x, arrays, rows, clip=None, staged_mean=False):
    program = gpu.Program()
    buffers = {k: gpu.upload(list(v.shape), x["inputs"][k]["dtype"], v.tobytes()) for k, v in arrays.items()}
    inputs = buffers.copy()
    regions = []
    by_group = {}
    paths = []
    for row in rows:
        rec = row["recipe"]
        names = rec["absorbed"]
        regions.append({"nodes": names, "outputs": [names[i] for i in rec["exports"]]})
        by_group[tuple(names)] = row
    for group, exports in region_schedule(x, regions):
        if row := by_group.get(tuple(group)):
            result = program.host(json.dumps(row["recipe"]), [buffers[k] for k in row["inputs"]])
            buffers.update(zip(exports, result, strict=True))
            paths.append(program.observed_host)
        else:
            name, = group
            node = x["graph"]["nodes"][name]
            if staged_mean and node["type"] == "Mean" and node["params"]["axis"] == [0, 1]:
                # The single-thread F32 sum across the full image loses precision.
                value = buffers[operands(x, name)[0]]
                for axis in (1, 0):
                    value = program.task("Mean", json.dumps(dict(axis=[axis], keepdims=True)), [value])
                buffers[name] = value
                continue
            buffers[name] = program.task(node["type"], json.dumps(node["params"]),
                                         [buffers[k] for k in operands(x, name)])
    if clip:
        name, params = clip
        buffers[name] = program.task("PctClipImage", json.dumps(params), [buffers[name]])
    program.prepare()
    return program, {k: buffers[k] for k in x["outputs"]}, paths, inputs


def box_sum(image, width, symmetric):
    r = width//2
    padded = np.pad(image, r, mode="symmetric" if symmetric else "constant")
    integral = np.pad(padded.cumsum(0, dtype=np.float64).cumsum(1), ((1, 0), (1, 0)))
    return integral[width:, width:] - integral[:-width, width:] - integral[width:, :-width] + integral[:-width, :-width]


def reference(frames, width, mode):
    if mode == "rms":
        a = frames.astype(np.float64)
        u = np.abs(a - box_sum(a, width, True)/width**2)
        return [np.sqrt(np.mean(u**2, keepdims=True)), u]
    # Keep peak host memory bounded for 4K. Integer U8 column moments are exact in F64.
    total = frames.sum(axis=0, dtype=np.float64)
    squares = sum(np.square(frame, dtype=np.float64) for frame in frames)
    symmetric = mode == "shipping"
    n = len(frames) * box_sum(np.ones_like(total), width, symmetric)
    mean = box_sum(total, width, symmetric)/n
    variance = np.maximum(0, box_sum(squares, width, symmetric)/n - mean**2)
    std = np.sqrt(variance)
    if symmetric:
        ratio = std / np.maximum(mean, 1e-6)
        return [std, mean, np.clip(ratio, *np.percentile(ratio, (1, 99)))]
    ratio = np.divide(std, mean, out=np.zeros_like(std), where=mean > 0)
    return [ratio, squares, total]


def measure(gpu, workload, shape, repeats):
    depth, h, w = shape
    rng = np.random.default_rng(42)
    clip = None
    if workload.startswith("rms"):
        frames = rng.standard_normal((h, w), dtype="f4")
        x, arrays = residual(frames, observe=workload.endswith("observed"))
        expected = reference(frames, 5, "rms")
    elif workload == "shipping":
        frames = rng.integers(0, 256, shape, dtype="u1").astype("f4")
        x, arrays, clip = shipping(frames)
        expected = reference(frames, 5, "shipping")
    else:
        frames = rng.integers(0, 256, shape, dtype="u1")
        x, arrays = clipped(frames)
        expected = reference(frames, 5, "clipped")

    rows = offers(gpu, x)
    programs, results = {}, {}
    modes = ["primitive", "materialized", "tiled"]
    if workload == "clipped":
        modes.append("direct")
    for mode in modes:
        if mode == "direct":
            p = gpu.Program()
            field = gpu.upload(list(shape), "U8", frames.tobytes())
            out = {x["outputs"][0]: p.direct_contrast(field, 5)}
            paths = ["direct-3d87195eb124"]
            p.prepare()
        else:
            p, out, paths, _ = prepare(gpu, x, arrays, regions_for(rows, mode), clip,
                                       staged_mean=mode == "primitive" and workload.startswith("rms"))
        if mode in ("tiled", "materialized"):
            if workload.startswith("rms"):
                required = ["cuda-box-partials"] if mode == "tiled" else ["cuda-box", "cuda-image-partials"]
            else:
                required = ["cuda-temporal-box"] if mode == "tiled" else ["cuda-paired-reduction", "cuda-box"]
            if paths != required:
                raise RuntimeError(f"{workload}/{mode} expected {required}, got {paths}")
        errors = {}
        for (name, buf), ref in zip(out.items(), expected[:len(out)], strict=True):
            actual = download(buf)
            if clip and name == clip[0]:
                actual = actual.squeeze(axis=0)  # Final [1,H,W] → [H,W] view in _lsci.
            if actual.shape != ref.shape or actual.dtype != np.dtype("f4"):
                raise ValueError(f"{name} has unexpected descriptor {actual.shape} {actual.dtype}")
            np.testing.assert_allclose(actual, ref, rtol=2e-5, atol=2e-5)
            absolute = np.abs(actual - ref)
            relative = absolute / np.maximum(np.abs(ref), 1e-6)
            errors[name] = dict(max_abs=float(absolute.max()), p99_abs=float(np.percentile(absolute, 99)),
                                max_rel=float(relative.max()))
        programs[mode] = p
        results[mode] = {"paths": paths, "errors": errors, "samples_us": []}
        p.sample_mode(3, False, None)
    for _ in range(repeats):
        for mode in rng.permutation(list(programs)):
            ms, _ = programs[mode].sample_mode(1, False, None)
            results[mode]["samples_us"].append(ms*1000)
    for row in results.values():
        samples = row["samples_us"]
        row.update(median_us=float(np.median(samples)), p95_us=float(np.percentile(samples, 95)))
    selected = {tuple(r["recipe"]["absorbed"]) for r in regions_for(rows, "fused")}
    choices = [mode for mode in ("tiled", "materialized")
               if selected == {tuple(r["recipe"]["absorbed"]) for r in regions_for(rows, mode)}]
    if len(choices) != 1:
        raise RuntimeError(f"Unmeasured compiler selection: {selected}")
    return {"workload": workload, "shape": shape, "compiler": choices[0], "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-dir", type=Path, default=Path("build/msvc-multi/bench/fusion/Release"))
    parser.add_argument("--repeats", type=int, default=41)
    parser.add_argument("--out", type=Path, help="Write JSONL measurements to this file")
    args = parser.parse_args()
    gpu = load_gpu(args.binary_dir)
    if args.out:
        sys.stdout = args.out.open("w", encoding="utf-8")
    print(json.dumps({"revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      "modified_checkout": bool(subprocess.check_output(["git", "status", "--porcelain"])),
                      "target": gpu.target(), "replays": args.repeats}, default=str), flush=True)
    for workload, shape in (("clipped", (16,1080,1920)), ("clipped", (16,2160,3840)),
                            ("shipping", (32,1080,1920)), ("rms", (1,1080,1920)),
                            ("rms-observed", (1,1080,1920))):
        print(json.dumps(measure(gpu, workload, shape, args.repeats)), flush=True)
