# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Axis and whole-input reduction samples for the resident GPU study."""

from math import prod

from corpus import Graph, candidate

EXPRESSIONS = {
    "min": "Min(x)",
    "max": "Max(x)",
    "mean": "Mean(x)",
    "abs-max": "Max(Abs(x))",
    "mean-square": "Square(Mean(x))",
    "min-max-mean": "Min(x), Max(x), Mean(x)",
    "range": "Max(x) − Min(x)",
    "center": "x − Mean(x)",
}
PATTERNS = tuple(EXPRESSIONS)


def seeds():
    for pattern in PATTERNS:
        yield dict(
            name="reduce-" + pattern,
            family="reduction",
            recipe=pattern,
            reduction_sample=True,
            host_study=True,
            source="Holoflow reduction study",
            provenance=dict(
                source="Synthetic experiment",
                relation="Controlled fixture",
                note="Contiguous F32 data with explicit reduction axes and observable outputs.",
            ),
        )
    for name, site in [
        ("lsci", "scientific.py::_lsci"),
        ("display", "postprocessing.py::postprocess_image"),
    ]:
        site = "example/python/holography_demo/" + site
        yield dict(
            name="pctclip-" + name,
            family="reduction",
            recipe=name,
            reduction_sample=True,
            source=site,
            pipeline_sites=[site],
            provenance=dict(
                source="Holoflow",
                relation="Pipeline fragment",
                note="Starts at the resident F32 input to PctClip.",
            ),
        )


def sample_case(seed, variant):
    g = Graph()
    pattern = seed["recipe"]
    if pattern in ("lsci", "display"):
        whole = pattern == "lsci"
        x = g.input("x", variant.get("shape", [1 if whole else 3, 73, 125]), "F32", "clip_samples")
        clip = g.op(
            "clipped",
            "PctClip",
            x,
            min_pct=1.0 if whole else 0.02,
            max_pct=99.0 if whole else 99.98,
            whole_image=whole,
            roi=dict(cx=0.5, cy=0.5, rx=0.45, ry=0.45, angle=0.0),
        )
        outputs = [clip]
        if not whole:
            outputs.append(g.op("display", "Conversion", clip, target="U8", strategy="Scaled"))
            if variant.get("display_only"):
                outputs = ["display"]
        variants = [candidate(g, outputs, "primitive", [[n] for n in g.nodes])]
        if not whole:
            for backend in ("pctclip-decomposed", "pctclip-fused-u8", "pctclip-tail-u8"):
                row = candidate(g, outputs, backend, [list(g.nodes)], exports=[outputs])
                row["fusion_kinds"] = ["Decomposed reference" if backend == "pctclip-decomposed"
                                       else "Percentile bounds and U8 conversion"]
                variants.append(row)
        return g, outputs, variants

    x = g.input("x", [16, 37, 67], "F32", "finite_signed")
    axes = variant["axis"]
    # The production Square and Subtract epilogues need addressable tensor
    # descriptors. Keep a 1×1×1 result for those two whole-input samples.
    keep = pattern == "center" or (len(axes) > 1 and pattern in ("mean-square", "range"))
    settings = dict(axis=axes, keepdims=keep)
    source = g.op("absolute", "Abs", x) if pattern == "abs-max" else x
    kinds = {
        "min": ["Min"],
        "max": ["Max"],
        "mean": ["Mean"],
        "abs-max": ["Max"],
        "mean-square": ["Mean"],
        "min-max-mean": ["Min", "Max", "Mean"],
        "range": ["Min", "Max"],
        "center": ["Mean"],
    }[pattern]
    stats = {kind: g.op(kind.lower(), kind, source, **settings) for kind in kinds}
    if pattern == "mean-square":
        outputs = [g.op("squared", "Square", stats["Mean"])]
    elif pattern == "range":
        outputs = [g.op("range", "Subtract", stats["Max"], stats["Min"])]
    elif pattern == "center":
        outputs = [g.op("centered", "Subtract", x, stats["Mean"])]
    else:
        outputs = list(stats.values())
    singles = [[n] for n in g.nodes]
    variants = [candidate(g, outputs, "primitive", singles)]
    if len(singles) > 1:
        fused = candidate(
            g, outputs, "study-reduction", [list(g.nodes)], exports=[outputs], pattern=pattern
        )
        fused["fusion_kinds"] = {
            "abs-max": ["Reduction input fusion"],
            "mean-square": ["Reduction output fusion"],
            "min-max-mean": ["Combined reductions"],
            "range": ["Combined reductions", "Reduction output fusion"],
            "center": ["Reduction with broadcast"],
        }[pattern]
        variants.append(fused)
    if pattern == "abs-max":
        block = candidate(g, outputs, "study-block-abs-max", [list(g.nodes)], exports=[outputs])
        block["fusion_kinds"] = ["Reduction input fusion"]
        variants.append(block)
        if len(axes) == len(g.inputs["x"]["shape"]):
            for backend in ("cub-transform-reduce", "cub-transform-iterator-max"):
                device = candidate(g, outputs, backend, [list(g.nodes)], exports=[outputs])
                device["fusion_kinds"] = ["Reduction input fusion"]
                variants.append(device)
    if pattern == "min-max-mean":
        variants.append(candidate(g, outputs, "study-separate-reductions", singles))
        groups = [[stats["Min"], stats["Max"]], [stats["Mean"]]]
        hybrid = candidate(g, outputs, "study-minmax-separate-mean", groups, exports=groups)
        hybrid["fusion_kinds"] = ["Combined reductions"]
        variants.append(hybrid)
        if len(axes) == len(g.inputs["x"]["shape"]):
            device = candidate(g, outputs, "cub-min-max-mean", [list(g.nodes)], exports=[outputs])
            device["fusion_kinds"] = ["Combined reductions"]
            variants.append(device)
    return g, outputs, variants


def block_abs_max(gpu, program, source, axes, output_shape):
    """Reduce finite F32 magnitudes with one 256-thread block per output."""
    shape = source.shape
    axis = axes[0] % len(shape)
    extent = shape[axis] if len(axes) == 1 else prod(shape)
    stride = prod(shape[axis + 1:]) if len(axes) == 1 else 1
    code = f"""extern "C" __global__ void map_kernel(const float *x, float *out) {{
        const unsigned output = blockIdx.x;
        const unsigned start = (output / {stride}) * {extent * stride} + output % {stride};
        const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        float best = 0.0f;
        for (unsigned j = threadIdx.x; j < {extent}; j += blockDim.x)
            best = fmaxf(best, fabsf(x[start + j * {stride}]));
        for (int step = 16; step; step /= 2)
            best = fmaxf(best, __shfl_down_sync(0xffffffff, best, step));
        __shared__ float warp_max[8];
        if (lane == 0) warp_max[warp] = best;
        __syncthreads();
        if (warp == 0) {{
            best = lane < 8 ? warp_max[lane] : 0.0f;
            for (int step = 4; step; step /= 2)
                best = fmaxf(best, __shfl_down_sync(0xffffffff, best, step));
            if (lane == 0) out[output] = best;
        }}
    }}"""
    count = prod(output_shape)
    output = gpu.upload(list(output_shape), "F32", bytes(count * 4))
    program.map_into(code, [source], [output], count * 256)
    return output


def specialized(program, x, group, exports, source, oracle, pattern):
    """One thread owns one reduction slice of the contiguous input."""
    shape = x["inputs"]["x"]["shape"]
    nodes = x["graph"]["nodes"]
    reductions = [n for n in group if nodes[n]["type"] in ("Min", "Max", "Mean")]
    axes = nodes[reductions[0]]["params"]["axis"]
    axis = axes[0] % len(shape)
    stride = prod(shape[axis + 1 :]) if len(axes) == 1 else 1
    extent = shape[axis] if len(axes) == 1 else prod(shape)
    count = prod(shape) // extent
    declarations, updates, values = [], [], {}
    initial_max = "fabsf(x[start])" if pattern == "abs-max" else "x[start]"
    accumulators = {
        "Min": ("minimum", "x[start]", "fminf(minimum, v)"),
        "Max": ("maximum", initial_max, "fmaxf(maximum, v)"),
        "Mean": ("sum", "0.0f", "sum + v"),
    }
    for name in reductions:
        kind = nodes[name]["type"]
        var, initial, update = accumulators[kind]
        declarations.append(f"float {var} = {initial};")
        updates.append(f"{var} = {update};")
        values[name] = f"(sum / {extent}.0f)" if kind == "Mean" else var
    if pattern == "mean-square":
        values["squared"] = f"{values['mean']} * {values['mean']}"
    if pattern == "range":
        values["range"] = "maximum - minimum"
    if pattern == "center":
        stores = f"for (int j=0; j<{extent}; ++j) {{ int p=start+j*{stride}; out0[p]=x[p]-{values['mean']}; }}"
    else:
        stores = "\n".join(f"out{i}[i] = {values[n]};" for i, n in enumerate(exports))
    ports = ", ".join(f"float *out{i}" for i in range(len(exports)))
    code = f"""extern "C" __global__ void map_kernel(const float *x, {ports}) {{
        unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= {count}) return;
        unsigned start = (i / {stride}) * {extent * stride} + i % {stride};
        {' '.join(declarations)}
        for (int j=0; j<{extent}; ++j) {{
            float v = x[start + j * {stride}];
            {'v=fabsf(v);' if pattern == 'abs-max' else ''}
            {' '.join(updates)}
        }}
        {stores}
    }}"""
    out = program.map_outputs(
        code, [source], list(oracle[exports[0]].shape), ["F32"] * len(exports)
    )
    return dict(zip(exports, out, strict=True))
