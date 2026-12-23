# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Explicit CUDA schedules for the sealed inventory, independent of optimizer decisions."""

from hashlib import sha256
from math import prod, sqrt

import numpy as np

from cooperative import flat_layout
from corpus import SIZES, canonical
from workload import CUDA, NP, operands, topological


class Unsupported(ValueError):
    """No known schedule with a safe shape, dtype and indexing contract."""


def require(condition, reason):
    if not condition:
        raise Unsupported(reason)


# No factory or optimizer supplies any of the scalar operations. compile_map
# uses --fmad=false. Only the projection loop explicitly requests fused FMA.
SCALARS = r"""
__device__ float mag(float a) { return fabsf(a); }
__device__ float mag(float2 a) { return hypotf(a.x, a.y); }
__device__ float cj(float a) { return a; }
__device__ float2 cj(float2 a) { return make_float2(a.x, -a.y); }
__device__ float add(float a, float b) { return __fadd_rn(a, b); }
__device__ float2 add(float2 a, float2 b) { return make_float2(a.x+b.x, a.y+b.y); }
__device__ float2 add(float2 a, float b) { return make_float2(a.x+b, a.y); }
__device__ float2 add(float a, float2 b) { return add(b, a); }
__device__ float sub(float a, float b) { return __fsub_rn(a, b); }
__device__ float2 sub(float2 a, float2 b) { return make_float2(a.x-b.x, a.y-b.y); }
__device__ float2 sub(float2 a, float b) { return make_float2(a.x-b, a.y); }
__device__ float2 sub(float a, float2 b) { return make_float2(a-b.x, -b.y); }
__device__ float mul(float a, float b) { return __fmul_rn(a, b); }
__device__ float2 mul(float2 a, float2 b) {
    return make_float2(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
}
__device__ float2 mul(float2 a, float b) { return make_float2(a.x*b, a.y*b); }
__device__ float2 mul(float a, float2 b) { return mul(b, a); }
"""


def scalar(op, *args):
    if op in ("Add", "Subtract", "Multiply") and len(args) == 2:
        fn = {"Add": "add", "Subtract": "sub", "Multiply": "mul"}[op]
        return f"{fn}({args[0]}, {args[1]})"
    if op == "Greater" and len(args) == 2:
        return f"static_cast<unsigned char>({args[0]} > {args[1]})"
    if op == "Where" and len(args) == 3:
        return f"({args[0]} ? {args[1]} : {args[2]})"
    if len(args) == 1 and op in ("Abs", "Square", "Conj", "Copy"):
        a = args[0]
        return {"Abs": f"mag({a})", "Square": f"mul({a}, {a})", "Conj": f"cj({a})", "Copy": a}[op]
    raise Unsupported(f"No handwritten scalar for {op} with {len(args)} operands")


def index(shape, output):
    """C-order flat index after NumPy trailing-axis broadcasting."""
    if shape == output:
        return "i"
    require(len(shape) <= len(output), "Input rank exceeds the map iteration domain")
    terms = []
    for k, extent in enumerate(shape):
        j = k + len(output) - len(shape)
        require(extent in (1, output[j]), f"Cannot broadcast {shape} to {output}")
        if extent != 1:
            terms.append(f"((i/{prod(output[j+1:])}u)%{extent}u)*{prod(shape[k+1:])}u")
    return " + ".join(terms) or "0"


class Plan:
    """Only flat, non-aliasing dense I/O. Record the exact source and launch arguments."""
    def __init__(self, case):
        x = self.x = case["x"]
        self.ops = {n: node["type"] for n, node in x["graph"]["nodes"].items()}
        self.lineage = case["lineage"]
        self.buffers = {}
        self.steps = []
        for name, d in x["inputs"].items():
            require(flat_layout(d) and d["dtype"] in ("U8", "F32", "CF32")
                    and d["strides"][-1] == SIZES[d["dtype"]], "Only contiguous U8/F32/CF32 inputs")
            self.describe(name, d["shape"], d["dtype"])

    def describe(self, name, shape, dtype):
        require(name not in self.buffers and all(n > 0 for n in shape) and 0 < prod(shape) < 2**31,
                f"Invalid or duplicate buffer {name}")
        self.buffers[name] = (tuple(shape), dtype)

    def cuda(self, inputs, outputs, work, body, *, shared=""):
        require(0 < work < 2**31, "Flat launch count out of range")
        for name, (shape, dtype) in outputs.items():
            self.describe(name, shape, dtype)
        params = [f"const {CUDA[self.buffers[n][1]]} *__restrict__ a{i}" for i, n in enumerate(inputs)]
        params += [f"{CUDA[t]} *__restrict__ o{i}" for i, (_, t) in enumerate(outputs.values())]
        source = SCALARS + f"""
extern "C" __global__ void map_kernel({", ".join(params)}) {{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    {shared}
    if (i >= {work}u) return;
    {body}
}}
"""
        self.steps.append(dict(kind="map_into", inputs=list(inputs), outputs=list(outputs),
                               threads=work, block=256, source=source,
                               sha256=sha256(source.encode()).hexdigest()))

    def fft(self, key, src, *, inverse=False):
        node = self.x["graph"]["nodes"][key]
        kind, params = node["type"], node["params"]
        shape, dtype = self.buffers[src]
        require(len(shape) == 3 and params["norm"] == "ortho" and not params["inverse"],
                "Only forward orthonormal volume transforms")
        if kind == "FFT":
            require(params["axis"] == 0 and dtype == "F32", "Expected a real temporal FFT")
            settings = params
        else:
            require(kind == "FFT2" and params["axes"] == [-2, -1] and dtype == "CF32",
                    "Expected a spatial complex FFT2")
            # Move the final scale into the map so the intermediate need not be
            # read and written an extra time. An inverse cuFFT is unnormalized
            # with norm=forward, just as a forward one is with norm=backward.
            settings = dict(params, inverse=inverse, norm="forward" if inverse else "backward")
        self.describe(key, shape, "CF32")
        self.steps.append(dict(kind=kind, settings=settings, inputs=[src], outputs=[key]))

    def evidence(self):
        return dict(schedule=self.lineage, buffers=self.buffers, steps=self.steps, exports=self.x["outputs"])

    def build(self, gpu, program, inputs, expected):
        for name, array in expected.items():
            shape, dtype = self.buffers[name]
            require(shape == array.shape and NP[dtype] == array.dtype, f"Output descriptor mismatch for {name}")
        buffers = dict(inputs)
        for step in self.steps:
            ins = [buffers[k] for k in step["inputs"]]
            if step["kind"] == "map_into":
                # Initialize with non-finite sentinels. Missing stores must fail validation.
                for key in step["outputs"]:
                    shape, dtype = self.buffers[key]
                    buffers[key] = gpu.upload(shape, dtype, b"\xff" * (prod(shape) * SIZES[dtype]))
                program.map_into(step["source"], ins, [buffers[k] for k in step["outputs"]], step["threads"])
            else:
                key, = step["outputs"]
                buffers[key] = program.task(step["kind"], canonical(step["settings"]), ins)
                shape, dtype = self.buffers[key]
                require(tuple(buffers[key].shape) == shape and buffers[key].dtype == dtype,
                        f"Unexpected cuFFT output descriptor for {key}")
        return {key: buffers[key] for key in self.x["outputs"]}


def maps(p):
    # Compute each DAG value once per element. A separate launch per distinct
    # export domain prevents multiple writers when one export is broadcast.
    x = p.x
    descriptors = p.buffers.copy()
    ordered = list(topological(x))
    for name in ordered:
        op = p.ops[name]
        parents = [descriptors[key] for key in operands(x, name)]
        shape = np.broadcast_shapes(*(s for s, _ in parents))
        types = [t for _, t in parents]
        if op == "Greater":
            require(types == ["F32", "F32"], "Expected real comparison operands")
            dtype = "U8"
        elif op == "Where":
            require(types[0] == "U8" and types[1] == types[2], "Where branches need equal types")
            dtype = types[1]
        else:
            require(set(types) <= {"F32", "CF32"}, "Mask used as a numeric operand")
            dtype = "CF32" if "CF32" in types and op != "Abs" else "F32"
        descriptors[name] = tuple(map(int, shape)), dtype
    for domain in dict.fromkeys(descriptors[n][0] for n in x["outputs"]):
        exports = {n: descriptors[n] for n in x["outputs"] if descriptors[n][0] == domain}
        needed = set(exports)
        for name in reversed(ordered):
            if name in needed:
                needed.update(operands(x, name))
        args = [n for n in x["inputs"] if n in needed]
        names = {n: f"a{k}[{index(descriptors[n][0], domain)}]" for k, n in enumerate(args)}
        statements = []
        for k, n in enumerate(ordered):
            if n in needed:
                expr = scalar(p.ops[n], *(names[key] for key in operands(x, n)))
                names[n] = f"v{k}"
                statements.append(f"const auto v{k} = {expr};")
        statements += [f"o{k}[i] = {names[n]};" for k, n in enumerate(exports)]
        p.cuda(args, exports, prod(domain), "\n    ".join(statements))


def reductions(p):
    # One lane per spatial pixel. Accumulate all requested moments on the same
    # traversal. Only a post-reduction broadcast needs a second depth loop.
    x, ops = p.x, p.ops
    shape, dtype = p.buffers["x"]
    depth, height, width = shape
    plane = height * width
    require(depth <= 32, "Reduction depth exceeds register budget")
    for name, op in ops.items():
        if op == "Sum":
            require(x["graph"]["nodes"][name]["params"]["axis"] == [0], "Expected depth reduction")
    args = ["x"]
    pre = "float total = 0.0f;"
    head = f"const unsigned off = j * {plane}u + i;"
    tail = ""
    if p.lineage == "weighted-reduction":
        args.append("weights")
        require(dtype == "CF32" and p.buffers["weights"] == ((depth, 1, 1), "F32"), "Wrong weighted inputs")
        values = scalar(ops["values"], "s", "a1[j]")
        step = f"const float s = {scalar(ops['samples'], 'mag(a0[off])')}; total += {values};"
        out = {"result": (shape[1:], "F32")}
        tail = f"o0[i] = {scalar(ops['result'], 'total')};"
        if "samples" in x["outputs"]:
            out["samples"] = (shape, "F32")
            step += " o1[off] = s;"
        else:
            out["total"] = (shape[1:], "F32")
            tail += " o1[i] = total;"
    elif p.lineage == "shared-moments":
        args.append("weights")
        require(dtype == "F32" and p.buffers["weights"] == ((depth, 1, 1), "F32"), "Wrong moment inputs")
        pre += " float weighted = 0.0f;"
        step = f"const float s = {scalar(ops['samples'], 'a0[off]')}; total += s; weighted += s*a1[j];"
        image = scalar(ops["image"], scalar(ops["combined"], "total", "weighted"))
        out = {k: ((1, height, width), "F32") for k in ("second", "first", "image")}
        tail = f"o0[i] = weighted; o1[i] = total; o2[i] = {image};"
        if "samples" in x["outputs"]:
            out["samples"] = (shape, "F32")
            step += " o3[off] = s;"
    elif p.lineage == "masked-broadcast":
        args.append("zero")
        require(dtype == "F32" and p.buffers["zero"] == ((1,), "F32"), "Wrong masked inputs")
        pre += f" float selected[{depth}];"
        sources = {"x": "a0[off]", "zero": "a1[0]"}
        mask = scalar("Greater", *(sources[n] for n in operands(x, "mask")))
        step = f"const auto m = {mask}; selected[j] = {scalar('Where', 'm', 'a0[off]', 'a1[0]')};"
        step += f" total += {scalar(ops['samples'], 'selected[j]')};"
        out = {"result": (shape, "F32")}
        if "mask" in x["outputs"]:
            out["mask"] = (shape, "U8")
            step += " o1[off] = m;"
        else:
            out["total"] = ((1, height, width), "F32")
            tail = "o1[i] = total;"
        result = scalar(ops["result"], scalar(ops["shifted"], "total", "selected[j]"))
        tail += f"\n#pragma unroll\n    for (unsigned j=0; j<{depth}; ++j) o0[j*{plane}u+i] = {result};"
    else:
        raise Unsupported("Unrecognized reduction lineage")
    p.cuda(args, out, plane, f"""{pre}
#pragma unroll
    for (unsigned j=0; j<{depth}; ++j) {{ {head} {step} }}
    {tail}""")


def projection(p):
    """Adapt projection_reference.cu to the actual packed basis and exported fields."""
    x, ops = p.x, p.ops
    (depth, rows), dtype = p.buffers["x"]
    modes = depth // 2
    require(dtype == "CF32" and p.buffers["basis"] == ((depth, modes), "CF32")
            and 1 <= modes <= 16, "Expected a packed complex basis with at most 16 columns")
    require(x["graph"]["nodes"]["pixels"]["params"]["axes"] == [1, 0],
            "Expected transposed pixels")
    # All threads, including lanes beyond the pixel tail, fill the basis tile
    # and reach the barrier before the common bounds check in Plan.cuda.
    shared = f"""
    constexpr unsigned D={depth}, C={modes}, N={rows};
    __shared__ float2 basis[D*C];
    for (unsigned j=threadIdx.x; j<D*C; j+=blockDim.x)
        basis[j] = a1[j];
    __syncthreads();"""
    paired = p.lineage == "paired-projection"
    require(paired or p.lineage == "projection", "Unrecognized projection lineage")
    left = "cj(a0[k*N+i])" if "left" in ops else "a0[k*N+i]"
    right = "cj(basis[k*C+j])" if "right" in ops and not paired else "basis[k*C+j]"
    post = "cj(first[j])" if "field" in ops else "first[j]"
    extra = ""
    if paired:
        # A basis column and its conjugate share both reads. Four dot products
        # suffice to form both outputs, with opposite signs in the final sums.
        init = "float2 u[C] = {}, v[C] = {};"
        dot = """
            u[j].x = fmaf(a.x, b.x, u[j].x);
            u[j].y = fmaf(a.y, b.x, u[j].y);
            v[j].x = fmaf(a.y, b.y, v[j].x);
            v[j].y = fmaf(a.x, b.y, v[j].y);"""
        first = "make_float2(u[j].x-v[j].x, u[j].y+v[j].y)"
        second = "make_float2(u[j].x+v[j].x, u[j].y-v[j].y)"
        field = "cj(f)" if "field" in ops else "f"
        result = scalar(ops["values"], scalar(ops["combined"], field, "s"))
        aux = x["outputs"][1]
        require(aux in ("first", "second"), "Unknown paired tap")
        tap = "f" if aux == "first" else "s"
        out = {"values": ((rows, modes), "F32" if ops["values"] == "Abs" else "CF32"),
               aux: ((rows, modes), "CF32")}
        finish = f"""
        const float2 f = {first}, s = {second};
        o0[i*C+j] = {result};
        o1[i*C+j] = {tap};"""
    else:
        init = "float2 first[C] = {}; float total = 0.0f;"
        dot = """
            first[j].x = fmaf(a.x, b.x, first[j].x);
            first[j].y = fmaf(a.y, b.x, first[j].y);
            first[j].x = fmaf(-a.y, b.y, first[j].x);
            first[j].y = fmaf(a.x, b.y, first[j].y);"""
        value = "mul(m, m)" if "power" in ops else "m"
        out = {"result": ((rows,), "F32")}
        finish = f"const auto f = {post}; const float m = mag(f); total += {value};"
        if len(x["outputs"]) > 1:
            out[x["outputs"][1]] = ((rows, modes), "CF32")
            finish += " o1[i*C+j] = f;"
        extra = "o0[i] = total;"
    p.cuda(["x", "basis"], out, rows, f"""{init}
#pragma unroll 4
    for (unsigned k=0; k<D; ++k) {{
        const float2 a = {left};
#pragma unroll
        for (unsigned j=0; j<C; ++j) {{
            const float2 b = {right};
            {dot}
        }}
    }}
#pragma unroll
    for (unsigned j=0; j<C; ++j) {{
        {finish}
    }}
    {extra}""", shared=shared)


def spectrum(p):
    """Explicit cuFFT tasks and CUDA maps. No cooperative compiler calls."""
    x, ops = p.x, p.ops
    shape, dtype = p.buffers["x"]
    require(dtype == "F32" and len(shape) == 3, "Expected real 3D FFT input")
    count = prod(shape)
    area = prod(shape[1:])
    scale = f"{1/sqrt(area):.17e}f"
    if p.lineage == "temporal-spatial":
        p.cuda(["x"], {"samples": (shape, "F32")}, count,
               f"o0[i] = {scalar(ops['samples'], 'a0[i]')};")
        p.fft("spectrum", "samples")
        # |F(conj(z))| = |inverse_unnormalized(z)|. The optional final
        # conjugate is also unobservable after magnitude, including the tap.
        p.fft("spatial", "spectrum", inverse="source" in ops)
        value = "mul(m, m)" if "power" in ops else "m"
        p.cuda(["spatial"], {x["outputs"][0]: (shape, "F32")}, count,
               f"const float m = mag(mul(a0[i], {scale})); o0[i] = {value};")
    elif p.lineage == "shared-spectrum":
        require(p.buffers["lens"] == (shape[1:], "CF32"), "Expected complex spatial lens")
        p.fft("spectrum", "x")
        p.cuda(["spectrum", "lens"], {"field": (shape, "CF32")}, count,
               f"o0[i] = mul(a0[i], a1[i%{area}u]);")
        p.fft("spatial", "field")
        power, side = scalar(ops["power"], "v"), scalar(ops["side"], "a1[i]")
        combined = scalar(ops["combined"], "p", "s")
        complex_result = ops["power"] == "Square" or ops["side"] == "Square"
        out = {"combined": (shape, "CF32" if complex_result else "F32")}
        body = f"""const auto v = mul(a0[i], {scale});
    const auto p = {power};
    const auto s = {side};
    o0[i] = {combined};"""
        if "side" in x["outputs"]:
            out["side"] = (shape, "CF32" if ops["side"] == "Square" else "F32")
            body += " o1[i] = s;"
        p.cuda(["spatial", "spectrum"], out, count, body)
    else:
        raise Unsupported("Unrecognized spectral lineage")


def make_plan(case):
    p = Plan(case)
    schedule = {"map": maps, "reduction": reductions, "matmul": projection, "fft": spectrum}.get(case["family"])
    require(schedule is not None, "No independent schedule for this operation family")
    schedule(p)
    require(set(p.x["outputs"]).issubset(p.buffers), "A published output is unavailable")
    return p
