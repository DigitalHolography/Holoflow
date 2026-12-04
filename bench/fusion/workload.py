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
from math import prod

import numpy as np

NP = {"F32": np.float32, "F16": np.float16, "CF32": np.complex64}
CUDA = {"F32": "float", "F16": "__half", "CF32": "float2"}


def inputs_for(x):
    rng = np.random.default_rng(x["input_seed"])
    physical, logical = {}, {}
    for name, desc in sorted(x["inputs"].items()):
        dtype = NP[desc["dtype"]]
        shape = desc["shape"]
        stride = desc["strides"][-1] // np.dtype(dtype).itemsize
        n = prod(shape) * stride
        if desc["values"] == "zero":
            values = np.zeros(n, dtype)
        elif desc["values"] == "unit_phase":
            values = np.exp(1j * rng.uniform(-np.pi, np.pi, n)).astype(dtype)
        else:
            values = rng.uniform(-1, 1, n)
            if dtype == np.complex64:
                values = values + 1j * rng.uniform(-1, 1, n)
            values = values.astype(dtype)
        if name == "x" and all(
            node["type"] not in ("FFT", "FFT2") for node in x["graph"]["nodes"].values()
        ):
            values[: 5 * stride : stride] = [1 + 2**-12, -0.0, 0.0, np.nan, -1.5]
        physical[name] = values.reshape(shape) if stride == 1 else values
        logical[name] = values[::stride].reshape(shape)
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


def reference(x, inputs):
    values = inputs.copy()
    unary = {"Abs": np.abs, "Sqrt": np.sqrt, "Square": np.square, "Real": np.real}
    binary = {"Maximum": np.fmax, "Multiply": np.multiply, "Add": np.add}
    for name in topological(x):
        node = x["graph"]["nodes"][name]
        kind, p = node["type"], node["params"]
        args = [values[key] for key in operands(x, name)]
        if kind in unary:
            v = unary[kind](args[0])
        elif kind in binary:
            v = binary[kind](*args)
        elif kind == "Conversion":
            v = args[0].astype(NP[p["target"]])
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
    return values


def map_kernel(program, x, group, buffers, oracle, options):
    """Emit one typed statement per primitive, including each explicit rounding boundary."""
    args = list(
        dict.fromkeys(
            source
            for name in group
            for source in operands(x, name)
            if source not in group
        )
    )
    shape = oracle[group[-1]].shape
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
    for i, key in enumerate(group):
        node = x["graph"]["nodes"][key]
        kind = node["type"]
        sources = operands(x, key)
        a = names[sources[0]]
        b = names[sources[1]] if len(sources) == 2 else None
        if kind == "Abs" and np.iscomplexobj(oracle[sources[0]]):
            expr = f"sqrtf({a}.x*{a}.x + {a}.y*{a}.y)"
        elif kind == "Conversion":
            convert = {"F16": "__float2half_rn", "F32": "__half2float"}[
                node["params"]["target"]
            ]
            expr = a if options.get("elide_half") else f"{convert}({a})"
        else:
            expr = {
                "Square": f"({a}*{a})",
                "Abs": f"fabsf({a})",
                "Maximum": f"fmaxf({a},{b})",
                "Add": f"({a}+{b})",
                "Sqrt": f"sqrtf({a})",
            }[kind]
        names[key] = f"v{i}"
        code.append(f"const auto v{i} = {expr};")
    out_type = next(k for k, v in NP.items() if v == oracle[group[-1]].dtype)
    signature.append(f"{CUDA[out_type]} *out")
    source = (
        '#include <cuda_fp16.h>\nextern "C" __global__ void map_kernel('
        + ", ".join(signature)
        + f") {{ unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= {prod(shape)}) return;\n"
        + "\n".join(code)
        + f"\nout[i] = {names[group[-1]]}; }}"
    )
    return program.map(source, [buffers[a] for a in args], list(shape), out_type)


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
    slices = [
        x["graph"]["nodes"][s]["params"]["slices"][0] for s in operands(x, concat)
    ]
    return [(s["start"], s["stop"]) for s in slices]


def prepare(gpu, case, candidate, inputs, oracle):
    x = case["x"]
    nodes = x["graph"]["nodes"]
    program = gpu.Program()
    buffers = inputs.copy()
    regions = {r["nodes"][-1]: r["nodes"] for r in candidate["regions"]}
    hidden = {name for group in regions.values() for name in group[:-1]}
    for key in topological(x):
        if key in hidden:
            continue
        group = regions.get(key, [key])
        node = nodes[key]
        sources = operands(x, key)
        backend = candidate["backend"]
        if len(group) > 1 and backend in ("cufft-callback", "cufftdx"):
            buffers[key] = fft_region(program, x, group, buffers, backend)
        elif case["family"] == "map" or len(group) > 1:
            buffers[key] = map_kernel(
                program, x, group, buffers, oracle, candidate["options"]
            )
        elif node["type"] == "Slice":
            # A leading-axis slice is a view. Concatenate consumes its source and row bounds.
            continue
        elif node["type"] == "Concatenate":
            (parent,) = {operands(x, s)[0] for s in sources}
            buffers[key] = program.pack(buffers[parent], band_bounds(x, key))
        else:
            buffers[key] = program.task(
                node["type"], json.dumps(node["params"]), [buffers[a] for a in sources]
            )
    program.prepare()
    return program, {name: buffers[name] for name in x["outputs"]}


def download(buffer):
    return np.frombuffer(buffer.download(), dtype=NP[buffer.dtype]).reshape(
        buffer.shape
    )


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
