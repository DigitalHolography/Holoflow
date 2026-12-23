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

"""Interpret primitive cases with NumPy and materialize their candidate implementations."""

import json
from graphlib import TopologicalSorter
from math import prod

import numpy as np

from python_decomposition import ellipse_clip, scaled_u8

NP = {"U8": np.uint8, "U16": np.uint16, "U32": np.uint32, "F32": np.float32, "F16": np.float16, "CF32": np.complex64}
CUDA = {"U8": "unsigned char", "U16": "unsigned short", "F32": "float", "F16": "__half", "CF32": "float2"}


def inputs_for(x):
    if "doppler" in x:
        from doppler_reference import inputs
        arrays = inputs(x)
        return arrays, arrays.copy()
    rng = np.random.default_rng(x["input_seed"])
    physical, logical = {}, {}
    for name, desc in sorted(x["inputs"].items()):
        dtype = NP[desc["dtype"]]
        shape = desc["shape"]
        stride = desc["strides"][-1] // np.dtype(dtype).itemsize
        n = prod(shape) * stride
        if desc["values"] == "camera":
            pixels = rng.integers(0, 256, n, dtype=np.uint8)
            if dtype == np.uint16:
                values = pixels.astype(dtype) * 257
            elif dtype == np.float16:
                values = (pixels.astype(np.float32) * 0.1).astype(dtype)
            elif dtype == np.float32:
                values = pixels.astype(dtype) * 0.5
            elif dtype == np.complex64:
                values = pixels.astype(dtype) * np.complex64(0.5 + 0.25j) - np.complex64(32j)
            else:
                values = pixels
        elif desc["values"] == "quadratic_lens":
            optics = desc["optics"]
            h, w = shape
            span = max(h, w)

            def coordinates(n, pitch):
                center_offset = (span - n) // 2 - span / 2
                return (np.arange(n, dtype=np.float32) + center_offset) * np.float32(pitch)

            u = coordinates(w, optics["dx"])
            v = coordinates(h, optics["dy"])
            phase = np.float32(np.pi) / (np.float32(optics["lambda"]) * np.float32(optics["z"]))
            values = np.exp(1j * phase * (u * u + (v * v)[:, None])).astype(dtype)
        elif desc["values"] == "ellipse":
            h, w = shape
            y, u = np.ogrid[:h, :w]
            values = (((u - w/2)/(0.4*w))**2 + ((y - h/2)/(0.4*h))**2 <= 1).astype(dtype)
        elif desc["values"] == "roi_mean":
            values = np.zeros(shape, dtype)  # Filled from this frame below.
        elif desc["values"] == "translation_ramp":
            h, w = shape
            dy, dx = rng.uniform(-3, 3, 2)
            cycles = dy * np.fft.fftfreq(h)[:, None] + dx * np.fft.fftfreq(w)[None, :]
            values = np.exp(2j * np.pi * cycles).astype(dtype)
        elif desc["values"] == "angular_transfer":
            optics = desc["optics"]
            h, w = shape
            # The task accepts float32 settings. Preserve those quantized
            # inputs, then evaluate the optical path in double precision.
            dx, dy, wavelength, z = (float(np.float32(optics[k])) for k in ("dx", "dy", "lambda", "z"))
            u, v = np.fft.fftfreq(w, d=dx), np.fft.fftfreq(h, d=dy)
            root = np.sqrt(np.maximum(0., 1 - (u * wavelength)**2 - (v[:, None] * wavelength)**2))
            phase = 2*np.pi * (z / wavelength) * root
            values = np.exp(1j * phase).astype(dtype)
        elif desc["values"] in ("frequency_m1", "frequency_m2"):
            # Same ordering as build_freq_weights for T=32 and bins [2,10).
            pos = np.arange(2, 10, dtype=dtype) * (37000 / 32)
            values = np.concatenate((pos, pos - 37000))
            if desc["values"] == "frequency_m2":
                values = np.square(values)
        elif desc["values"] == "hann_periodic":
            values = np.hanning(shape[0] + 1)[:-1].astype(dtype)
        elif desc["values"] == "clip_samples":
            values = rng.uniform(0, 4, shape).astype(dtype)
            values[:, ::7, ::9] = 1.5
            values[:, 0, 0], values[:, -1, -1] = -100, 100
        elif desc["values"] == "zero":
            values = np.zeros(n, dtype)
        elif desc["values"] == "unit_phase":
            values = np.exp(1j * rng.uniform(-np.pi, np.pi, n)).astype(dtype)
        else:
            values = rng.uniform(-1, 1, n)
            if dtype == np.complex64:
                values = values + 1j * rng.uniform(-1, 1, n)
            values = values.astype(dtype)
        if (
            name == "x"
            and desc["values"] == "signed"
            and all(
                node["type"] not in ("FFT", "FFT2")
                for node in x["graph"]["nodes"].values()
            )
        ):
            values[: 5 * stride : stride] = [1 + 2**-12, -0.0, 0.0, np.nan, -1.5]
        physical[name] = values.reshape(shape) if stride == 1 else values
        logical[name] = values[::stride].reshape(shape)
    if "roi_mean" in logical and x["inputs"]["roi_mean"]["values"] == "roi_mean":
        physical["roi_mean"][...] = logical["x"][logical["roi"] != 0].mean()
    return physical, logical


def operands(x, name):
    return [
        edge["from"]
        for edge in sorted(x["graph"]["edges"], key=lambda e: e["in"])
        if edge["to"] == name
    ]


def topological(x):
    nodes = x["graph"]["nodes"]
    ready = set(x["inputs"])
    while remaining := nodes.keys() - ready:
        batch = sorted(
            name for name in remaining if ready.issuperset(operands(x, name))
        )
        if not batch:
            raise ValueError("Cycle or missing input")
        yield from batch
        ready.update(batch)


def reference(x, inputs, *, exports_only=False):
    if "doppler" in x:
        from doppler_reference import reference as doppler_reference
        return doppler_reference(x, inputs)
    values = inputs.copy()
    unary = {"Abs": np.abs, "Sqrt": np.sqrt, "Square": np.square, "Real": np.real,
             "Conj": np.conj, "Copy": np.copy}
    binary = {"Maximum": np.fmax, "Multiply": np.multiply, "Add": np.add,
              "Subtract": np.subtract, "Matmul": np.matmul}
    last = {key: n for n in topological(x) for key in operands(x, n)} if exports_only else {}
    for name in topological(x):
        node = x["graph"]["nodes"][name]
        kind, p = node["type"], node["params"]
        args = [values[key] for key in operands(x, name)]
        if kind in unary:
            v = unary[kind](args[0])
        elif kind in binary:
            v = binary[kind](*args)
        elif kind == "Greater":
            v = np.greater(*args).astype(np.uint8)
        elif kind == "Where":
            v = np.where(*args)
        elif kind == "Transpose":
            v = args[0].transpose(p["axes"])
        elif kind == "Reshape":
            v = args[0].reshape(p["shape"])
        elif kind == "Conversion":
            if p.get("strategy") == "Scaled" and p["target"] == "U8":
                v = scaled_u8(args[0])
            else:
                v = args[0].astype(NP[p["target"]])
        elif kind == "PctClip":
            a = args[0]
            if p.get("whole_image"):
                bounds = np.percentile(a, [p["min_pct"], p["max_pct"]])
                v = np.clip(a, *bounds).astype(np.float32)
            else:
                v = ellipse_clip(a, p["min_pct"], p["max_pct"], p["roi"])
        elif kind in ("Min", "Max", "Mean", "Sum"):
            reduce = {"Min": np.min, "Max": np.max, "Mean": np.mean, "Sum": np.sum}[
                kind
            ]
            v = reduce(args[0], axis=tuple(p["axis"]), keepdims=p["keepdims"])
        elif kind == "FFT":
            v = np.fft.fft(args[0], axis=p["axis"], norm=p["norm"]).astype(np.complex64)
        elif kind == "FFT2":
            fft = np.fft.ifft2 if p["inverse"] else np.fft.fft2
            v = fft(args[0], axes=p["axes"], norm=p["norm"]).astype(np.complex64)
        elif kind == "Slice":
            v = args[0][
                tuple(slice(s["start"], s["stop"], s["step"]) for s in p["slices"])
            ]
        elif kind == "Concatenate":
            v = np.concatenate(args, axis=p["axis"])
        else:
            raise ValueError(kind)
        values[name] = v
        if exports_only:
            for key in set(operands(x, name)):
                if last[key] == name and key not in x["outputs"]:
                    del values[key]
    return values


def map_kernel(program, x, group, exports, buffers, oracle, options, facts):
    """Emit one typed statement per primitive, including each explicit rounding boundary."""
    args = list(
        dict.fromkeys(
            source
            for name in group
            for source in operands(x, name)
            if source not in group
        )
    )
    shape = tuple(facts[exports[0]]["shape"])
    names, signature, code = {}, [], []
    for i, key in enumerate(args):
        buf = buffers[key]
        signature.append(f"const {CUDA[buf.dtype]} *a{i}")
        stride = 1
        if key in x["inputs"]:
            desc = x["inputs"][key]
            stride = desc["strides"][-1] // np.dtype(NP[buf.dtype]).itemsize
        index = "0" if oracle[key].size == 1 else f"i*{stride}"
        names[key] = f"a{i}[{index}]"
    functions = []
    for i, key in enumerate(group):
        sources = operands(x, key)
        scalar = facts[key]
        if "unknown" in scalar:
            raise ValueError(f"No pointwise lowering for {key}: {scalar['unknown']}")
        args_list = ", ".join(names[n] for n in sources)
        if (
            options.get("elide_half")
            and x["graph"]["nodes"][key]["type"] == "Conversion"
        ):
            expr = names[sources[0]]
        else:
            functions.append(f"namespace op{i} {{ {scalar['device_source']} }}")
            expr = f"op{i}::{scalar['entry']}({args_list})"
        names[key] = f"v{i}"
        code.append(f"const auto v{i} = {expr};")
    types = []
    for i, key in enumerate(exports):
        if tuple(facts[key]["shape"]) != shape:
            raise ValueError("Map exports must share an iteration domain")
        kind = facts[key]["output"]
        types.append(kind)
        signature.append(f"{CUDA[kind]} *out{i}")
        code.append(f"out{i}[i] = {names[key]};")
    source = (
        "#include <cuda_fp16.h>\n#include <cuComplex.h>\n"
        + "\n".join(functions)
        + '\nextern "C" __global__ void map_kernel('
        + ", ".join(signature)
        + f") {{ unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= {prod(shape)}) return;\n"
        + "\n".join(code)
        + "\n}"
    )
    inputs = [buffers[a] for a in args]
    if len(exports) == 1:
        return {exports[0]: program.map(source, inputs, list(shape), types[0])}
    return dict(
        zip(
            exports,
            program.map_outputs(source, inputs, list(shape), types),
            strict=True,
        )
    )


def fft_region(program, x, group, buffers, backend):
    nodes = x["graph"]["nodes"]
    first, last = group[0], group[-1]
    args = [buffers[key] for key in operands(x, first)]
    if nodes[first]["type"] == "Multiply":
        kind = "FresnelDx" if backend == "cufftdx" else "FresnelCallback"
        return program.task(kind, "{}", args)
    kind = nodes[first]["type"]
    params = nodes[first]["params"].copy()
    if kind == "FFT2":
        params["projection"] = {"Real": "real", "Abs": "abs"}[nodes[last]["type"]]
    elif kind == "FFT":
        params["power"] = True
        if nodes[last]["type"] == "Concatenate":
            params["power_bands"] = band_bounds(x, last)
    else:
        raise ValueError(f"Unknown FFT region starting at {first}")
    return program.task(kind, json.dumps(params), args)


def band_bounds(x, concat):
    axis = x["graph"]["nodes"][concat]["params"]["axis"]
    slices = [
        x["graph"]["nodes"][s]["params"]["slices"][axis] for s in operands(x, concat)
    ]
    return [(s["start"], s["stop"]) for s in slices]


def region_schedule(x, regions):
    """Topologically order replacement units, including nodes outside all regions."""
    owners = {n: tuple(r["nodes"]) for r in regions for n in r["nodes"]}
    exports = {tuple(r["nodes"]): r["outputs"] for r in regions}
    dependencies = {}
    for node in topological(x):
        unit = owners.get(node, (node,))
        deps = dependencies.setdefault(unit, set())
        for source in operands(x, node):
            parent = owners.get(source, (source,))
            if source not in x["inputs"] and parent != unit:
                deps.add(parent)
    for unit in TopologicalSorter(dependencies).static_order():
        yield unit, exports.get(unit, list(unit))


def reduction_kernel(program, x, group, exports, buffers, oracle, backend):
    (source_name,) = operands(x, group[0])
    shape = oracle[source_name].shape
    (axis,) = x["graph"]["nodes"][group[-1]]["params"]["axis"]
    axis %= len(shape)
    out_shape = shape[:axis] + shape[axis + 1 :]
    stride = prod(shape[axis + 1 :])
    extent = shape[axis]
    if backend == "cuda-minmax":
        if any(
            operands(x, n) != [source_name]
            or x["graph"]["nodes"][n]["params"]["axis"][0] % len(shape) != axis
            for n in group
        ):
            raise ValueError("Min and Max require the same input and reduction axis")
        init = "float low = x[start], high = x[start];"
        step = "low = fminf(low, v); high = fmaxf(high, v);"
        values = {
            n: {"Min": "low", "Max": "high"}[x["graph"]["nodes"][n]["type"]]
            for n in group
        }
    else:
        init, step = "float sum = 0;", "sum += v * v;"
        values = {group[-1]: f"sum / {extent}.0f"}
    outputs = [f"float *out{i}" for i in range(len(exports))]
    stores = " ".join(f"out{i}[i] = {values[n]};" for i, n in enumerate(exports))
    code = f"""extern "C" __global__ void map_kernel(const float *x, {", ".join(outputs)}) {{
        unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= {prod(out_shape)}) return;
        unsigned start = (i / {stride}) * {extent * stride} + i % {stride};
        {init}
        for (unsigned j = 0; j < {extent}; ++j) {{
            float v = x[start + j * {stride}];
            {step}
        }}
        {stores}
    }}"""
    outputs = program.map_outputs(
        code, [buffers[source_name]], list(out_shape), ["F32"] * len(exports)
    )
    return dict(zip(exports, outputs, strict=True))


def paired_counterexample(x, candidate, oracle):
    """Replay the proposed bindings or compare the one-traversal result with NumPy."""
    bound = set(x["inputs"])
    for group, exports in region_schedule(x, candidate["regions"]):
        for node in group:
            for source in operands(x, node):
                if source not in group and source not in bound:
                    return dict(missing=source, consumer=node)
        bound.update(exports)
    for name in x["outputs"]:
        if name not in bound:
            return dict(missing=name, consumer="graph output")
    if candidate["backend"] == "cuda-minmax":
        names = {
            x["graph"]["nodes"][n]["type"]: n for n in candidate["regions"][0]["nodes"]
        }
        low, high = names["Min"], names["Max"]
        axis = tuple(x["graph"]["nodes"][low]["params"]["axis"])
        (source,) = operands(x, low)
        actual = np.max(oracle[source], axis=axis)
        return mismatch({high: actual}, {high: oracle[high]}, x["accuracy"], False)
    return None


def prepare(gpu, case, candidate, inputs, oracle):
    x = case["x"]
    nodes = x["graph"]["nodes"]
    program = gpu.Program()
    if "doppler" in x:
        from doppler_kernels import execute
        outputs = execute(gpu, program, x, inputs, candidate["backend"])
        program.prepare()
        return program, outputs
    buffers = inputs.copy()
    for group, exports in region_schedule(x, candidate["regions"]):
        key = group[-1]
        node = nodes[key]
        sources = operands(x, key)
        backend = candidate["backend"]
        if backend in ("pctclip-decomposed", "pctclip-fused-u8", "pctclip-tail-u8"):
            from pctclip_display import display_outputs
            buffers.update(display_outputs(gpu, program, inputs["x"], nodes["clipped"]["params"],
                                           exports, backend))
        elif backend in ("cub-transform-reduce", "cub-transform-iterator-max"):
            buffers[key] = program.cub_abs_max(inputs["x"], backend == "cub-transform-iterator-max")
        elif backend == "cub-min-max-mean":
            buffers.update(zip(("min", "max", "mean"), program.cub_min_max_mean(inputs["x"]), strict=True))
        elif backend == "study-block-abs-max":
            from reduction_samples import block_abs_max
            buffers[key] = block_abs_max(gpu, program, inputs["x"], node["params"]["axis"], oracle[key].shape)
        elif backend in ("study-reduction", "study-separate-reductions", "study-minmax-separate-mean"):
            from reduction_samples import specialized
            buffers.update(specialized(program, x, group, exports, inputs["x"], oracle,
                                       candidate["options"].get("pattern")))
        elif backend == "study-separate-moments":
            recipe = candidate["options"]["recipe"]
            port = recipe["absorbed"].index(exports[0])
            (buffers[exports[0]],) = program.host(json.dumps({**recipe, "exports": [port]}), [inputs["x"]])
        elif len(group) > 1 and "host_offer" in candidate:
            sources = candidate["host_offer"]["inputs"]
            recipe = candidate["host_offer"]["recipe"]
            result = program.host(json.dumps(recipe), [buffers[n] for n in sources])
            buffers.update(zip(exports, result, strict=True))
        elif len(group) > 1 and backend in ("cuda-minmax", "cuda-transform-mean"):
            buffers.update(
                reduction_kernel(program, x, group, exports, buffers, oracle, backend)
            )
        elif len(group) > 1 and backend.startswith("task-"):
            options = candidate["options"]
            buffers[key] = program.task(backend.removeprefix("task-"), json.dumps(options["settings"]),
                                        [buffers[n] for n in options["bindings"]])
        elif len(group) > 1 and backend == "fresnel-compiled":
            field = operands(x, group[0])[0]
            buffers[key] = program.task("FresnelCallback", "{}", [buffers[field], buffers["lens"]])
        elif len(group) > 1 and backend == "fresnel-manual":
            field, lens = operands(x, group[0])
            params = {**x["inputs"][lens]["optics"], "output_magnitude": True}
            buffers[key] = program.task("FresnelDiffraction", json.dumps(params), [buffers[field]])
        elif len(group) > 1 and backend in ("cufft-callback", "cufftdx"):
            buffers[key] = fft_region(program, x, group, buffers, backend)
        elif len(group) > 1 or (
            case["family"] == "map" and "unknown" not in case["pointwise"][key]
        ):
            buffers.update(
                map_kernel(
                    program,
                    x,
                    group,
                    exports,
                    buffers,
                    oracle,
                    candidate["options"],
                    case["pointwise"],
                )
            )
        elif node["type"] in ("Slice", "Transpose"):
            # These zero-copy views are bound by the consuming task below.
            continue
        elif node["type"] == "Matmul" and nodes.get(sources[1], {}).get("type") == "Transpose":
            transpose = nodes[sources[1]]["params"]["axes"]
            if transpose != [0, 2, 1]:
                raise ValueError(f"Unsupported right-hand matrix view {transpose}")
            (right,) = operands(x, sources[1])
            buffers[key] = program.task("MatmulTransposedRight", json.dumps(node["params"]),
                                        [buffers[sources[0]], buffers[right]])
        elif node["type"] == "Concatenate":
            (parent,) = {operands(x, s)[0] for s in sources}
            buffers[key] = program.pack(buffers[parent], band_bounds(x, key), node["params"]["axis"])
        else:
            buffers[key] = program.task(
                node["type"], json.dumps(node["params"]), [buffers[a] for a in sources]
            )
    program.prepare()
    return program, {name: buffers[name] for name in x["outputs"]}


def decode(buffer, data, kind=None):
    if kind == "F64" and buffer.dtype == "CF32":
        return np.frombuffer(data, dtype=np.float64).reshape(buffer.shape)
    if kind is not None and kind != buffer.dtype:
        raise ValueError(f"Expected {kind} output, received {buffer.dtype}")
    return np.frombuffer(data, dtype=NP[buffer.dtype]).reshape(buffer.shape)


def download(buffer, kind=None):
    return decode(buffer, buffer.download(), kind)


def mismatch(actual, expected, accuracy, signed_zero):
    for name, ref in expected.items():
        got = actual.get(name)
        if got is None or got.shape != ref.shape or got.dtype != ref.dtype:
            return dict(output=name, error="missing output or different descriptor")
        # Identical bit patterns also preserve signed zero and NaN. Chunk the
        # tolerant comparison so large fixtures do not allocate full-size masks.
        ref, got = ref.reshape(-1), got.reshape(-1)
        if (
            ref.flags.c_contiguous
            and got.flags.c_contiguous
            and np.array_equal(ref.view(np.uint8), got.view(np.uint8))
        ):
            continue
        chunk = 1 << 20
        atol = 0.0
        if accuracy["peak_atol"]:
            for start in range(0, ref.size, chunk):
                part = ref[start : start + chunk]
                peak = float(np.abs(part[np.isfinite(part)]).max(initial=0))
                atol = max(atol, accuracy["peak_atol"] * peak)
        for start in range(0, ref.size, chunk):
            part, observed = ref[start : start + chunk], got[start : start + chunk]
            ok = np.isclose(
                observed, part, rtol=accuracy["rtol"], atol=atol, equal_nan=True
            )
            if signed_zero and ref.dtype.kind == "f":
                ok &= (part != 0) | (np.signbit(observed) == np.signbit(part))
            if not ok.all():
                index = start + int(np.flatnonzero(~ok)[0])
                return dict(
                    output=name,
                    index=index,
                    expected=str(ref[index]),
                    actual=str(got[index]),
                )
    return None
