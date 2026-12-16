# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Resident regions from HoloDoppler's fast PCA graph."""
import json


def op(name, kind, *inputs, **settings):
    return dict(name=name, kind="numpy." + kind, inputs=list(inputs), settings=settings)


def candidates(*schedules):
    return [dict(id=key, label=label, role=role, source="bench/fusion_v2/numpy_pca.py")
            for key, label, role in [("decomposed", "NumPy primitives", "reference"),
                                     *((key, label, "local") for key, label in schedules),
                                     ("cooperative", "Cooperative compiler", "compiler")]]


def explicit(program, inputs, stages, constants=()):
    out, evidence = program.compiled_graph(inputs, json.dumps(stages), False, set(constants))
    info = json.loads(evidence)
    info["backend"] = info["stages"][-1]["backend"]
    return out, info


class Fresnel:
    ID = "numpy-fresnel"
    INPUT_DTYPE, OUTPUT_DTYPE = "uint8", "complex64"
    FREQUENCIES, IMAGES = (32,), ((320, 512),)
    CONSTANT_INPUTS = {"lens"}
    METADATA = dict(peak_atol=2e-5, description="Resident Qin, uint8 frames and orthonormal FFT2.")
    STAGES = [op("converted", "astype", "input", target="F32", strategy="Real"),
              op("weighted", "multiply", "converted", "lens"),
              op("field", "fft.fft2", "weighted", axes=[-2, -1], inverse=False, norm="ortho")]
    CANDIDATES = candidates(("pre-map", "Fused cast and lens before cuFFT"))

    @staticmethod
    def prepare_inputs(shape):
        import numpy as np
        h, w = shape[-2:]
        y = (np.arange(h, dtype=np.float32) - round(h / 2)) * np.float32(20e-6)
        x = (np.arange(w, dtype=np.float32) - round(w / 2)) * np.float32(20e-6)
        phase = np.complex64(1j * np.pi / (852e-9 * 0.486))
        return dict(lens=np.exp((y[:, None] ** 2 + x ** 2) * phase))

    @staticmethod
    def python_reference(x, lens):
        import numpy as np
        return np.fft.fft2(x.astype(np.float32) * lens, norm="ortho").astype(np.complex64)

    def local_program(self, program, field, params):
        cast, scale, fft = self.STAGES
        recipe = dict(host=fft["kind"], anchor=2, exports=[2],
                      absorbed=[s["name"] for s in self.STAGES],
                      stages=[cast, dict(scale, side_port=1),
                              dict(fft, settings=dict(fft["settings"], allow_store_callback=False))])
        step = dict(name="field", kind="CooperativeFusion", inputs=["input", "lens"], settings=recipe)
        return explicit(program, dict(input=field, **params), [step], self.CONSTANT_INPUTS)


class Gram:
    ID = "numpy-pca-gram"
    OUTPUT_DTYPE = "complex64"
    FREQUENCIES, IMAGES = (1,), ((32, 320 * 512),)
    AXES = ("frames", "pixels")
    # Off-diagonal dot products can nearly cancel. Do not scale their tolerance
    # by the much larger diagonal energy.
    METADATA = dict(matrix_input=True)
    ATOL = 5e-3
    STAGES = [op("transposed", "transpose", "input", axes=[1, 0]),
              op("conjugated", "conj", "input"),
              op("gram", "matmul", "conjugated", "transposed", math_mode="default")]
    CANDIDATES = candidates(("conjugate-output", "Explicit cuBLAS conjugation and output correction"))

    @staticmethod
    def python_reference(x):
        import numpy as np
        samples = x.astype(np.complex128)
        return (samples.conj() @ samples.T).astype(np.complex64)

    def local_program(self, program, field, params):
        view, conj, product = self.STAGES
        recipe = dict(host="algebra", exports=[1], absorbed=["conjugated", "gram"],
                      stages=[dict(conj, args=[-1]), dict(product, args=[0, -2])])
        step = dict(name="gram", kind="CooperativeFusion", inputs=["input", "transposed"], settings=recipe)
        return explicit(program, dict(input=field), [view, step])


class MagnitudeSum:
    ID = "numpy-pca-abs-sum"
    FREQUENCIES, IMAGES = (1,), tuple((320 * 512, k) for k in (8, 16, 32))
    AXES = ("pixels", "components")
    METADATA = dict(matrix_input=True)
    STAGES = [op("magnitude", "abs", "input"),
              op("total", "sum", "magnitude", axis=[1], keepdims=False)]
    CANDIDATES = candidates(("serial", "One thread per row"), ("warp", "One warp per row"),
                            ("subgroup", "Eight lanes per row"))

    @staticmethod
    def python_reference(x):
        import numpy as np
        return np.abs(x).sum(axis=1)

    @staticmethod
    def local_kernel(program, source, output, schedule):
        rows, terms = source.shape
        lanes = {"serial": 1, "warp": 32, "subgroup": 8}[schedule]
        code = f'''extern "C" __global__ void map_kernel(const float2 *x, float *out) {{
    constexpr int lanes = {lanes}, terms = {terms};
    int i = blockIdx.x * blockDim.x + threadIdx.x, row = i / lanes, lane = i % lanes;
    float sum = 0;
    if (row < {rows}) {{
        for (int j = lane; j < terms; j += lanes) {{
            float2 v = x[row * terms + j];
            sum += hypotf(v.x, v.y);
        }}
    }}
    for (int d = lanes / 2; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d, lanes);
    if (row < {rows} && !lane) out[row] = sum;
}}'''
        program.map_into(code, [source], [output], rows * lanes)
        return code


class MatmulReduction:
    """One representative signature for the generated row reduction."""
    FREQUENCIES = (1,)
    AXES = ("inner", "rows")
    CONSTANT_INPUTS = set()

    def __init__(self, dtype, inner, width, transforms, reduction, padding=0):
        self.INPUT_DTYPE = dtype
        self.IMAGES = ((inner, 320 * 512),)
        self.width, self.padding = width, padding
        self.transforms, self.reduction = transforms, reduction
        self.ID = "-".join(("numpy-matmul", dtype, f"{inner}x{width}", *transforms, reduction))
        self.METADATA = dict(matrix_input=True, description=f"{dtype} matrix product, {width} columns, "
                             f"row stride {width + padding}, followed by " + " and ".join((*transforms, reduction)))
        self.STAGES = [op("left", "transpose", "input", axes=[1, 0]),
                       op("right", "slice", "vectors", slices=[{}, dict(start=0, stop=width)]),
                       op("product", "matmul", "left", "right", math_mode="default")]
        for transform in transforms:
            self.STAGES.append(op(transform, transform, self.STAGES[-1]["name"]))
        last = op("result", "sum", self.STAGES[-1]["name"], axis=[-1], keepdims=False)
        if reduction == "mean":
            last["kind"] = "Mean"  # NumPy tracing uses the shared mean factory.
        self.STAGES.append(last)
        self.CANDIDATES = candidates(("cublas-transform", "cuBLAS + transform reduction")) if transforms else candidates()

    def prepare_inputs(self, shape):
        import numpy as np
        rng = np.random.default_rng(42)
        basis = rng.normal(size=(shape[0], self.width + self.padding))
        if self.INPUT_DTYPE == "complex64":
            basis = basis + 1j * rng.normal(size=basis.shape)
        return dict(vectors=(basis / np.linalg.norm(basis, axis=0)).astype(self.INPUT_DTYPE))

    def python_reference(self, x, vectors):
        import numpy as np
        dtype = np.complex128 if np.iscomplexobj(x) else np.float64
        y = x.astype(dtype).T @ vectors[:, :self.width].astype(dtype)
        for transform in self.transforms:
            y = getattr(np, transform)(y)
        return getattr(np, self.reduction)(y, axis=1).astype(np.float32)

    def local_candidate(self, program, field, inputs, key):
        tail = self.STAGES[3:]
        recipe = dict(host=tail[-1]["kind"], anchor=len(tail)-1, exports=[len(tail)-1],
                      absorbed=[s["name"] for s in tail], stages=tail)
        step = dict(name="result", kind="CooperativeFusion", inputs=["product"], settings=recipe)
        return explicit(program, dict(input=field, vectors=inputs["vectors"]), [*self.STAGES[:3], step])

    def execution_evidence(self, key, shape, info):
        stages = info["stages"]
        fused = stages[-1].get("backend") == "cuda-matmul-transform-reduce"
        expected = [s["name"] for s in self.STAGES[2:]]
        if info["algebraic_pass_calls"] and self.transforms[:2] == ("conj", "abs"):
            expected.remove("conj")  # abs(conj(product)) simplifies before fusion.
        if fused and (key != "cooperative" or stages[-1]["settings"]["absorbed"] != expected):
            raise RuntimeError("Unexpected fused matrix reduction boundary")
        if not fused and not any(s["kind"] == "numpy.matmul" for s in stages):
            raise RuntimeError("Missing matrix product")
        # Transpose and slice are views. Sum materialized outputs before the final reduction.
        compute = [s for s in stages if s["kind"] not in ("numpy.transpose", "numpy.slice")]
        size = 8 if self.INPUT_DTYPE == "complex64" else 4
        item_bytes = 0 if fused else size + 4 * (len(compute) - 2)
        return dict(expected_kernel_count=len(compute), intermediate_bytes=shape[1] * self.width * item_bytes)


MATMUL_CASES = (
    MatmulReduction("float32", 16, 4, (), "sum"),
    MatmulReduction("float32", 32, 16, ("square",), "mean", 16),
    MatmulReduction("complex64", 16, 8, ("abs",), "mean"),
    MatmulReduction("complex64", 32, 16, ("abs", "square"), "sum", 16),
    MatmulReduction("complex64", 64, 32, ("abs",), "sum", 32),
)


class Projection:
    """Compare the two fusion boundaries for HoloDoppler nodes 22–24."""
    ID = "numpy-pca-projection"
    FREQUENCIES, IMAGES = (1,), ((32, 320 * 512),)
    AXES = ("frames", "pixels")
    CONSTANT_INPUTS = set()  # The eigenvectors are runtime data in HoloDoppler.
    METADATA = dict(matrix_input=True, description="Project 32 complex frames onto the first 16 "
                    "columns of a 32 × 32 eigenvector matrix and sum magnitudes per pixel.")
    STAGES = [op("pixels", "transpose", "input", axes=[1, 0]),
              op("selected", "slice", "vectors", slices=[{}, dict(start=0, stop=16)]),
              op("projection", "matmul", "pixels", "selected", math_mode="default"),
              op("magnitude", "abs", "projection"),
              op("total", "sum", "magnitude", axis=[1], keepdims=False)]
    CANDIDATES = candidates(("handwritten", "Previous compiled 32 x 16 CUDA kernel"),
                            ("cublas-row8", "cuBLAS + eight-lane magnitude sum"),
                            ("projection-abs", "Projection + abs, then float32 sum"),
                            ("projection-abs-sum", "Projection + abs + sum in registers"))

    @staticmethod
    def prepare_inputs(shape):
        import numpy as np
        if shape[0] != 32:
            raise ValueError("PCA projection requires 32 frames")
        rng = np.random.default_rng(42)
        basis, _ = np.linalg.qr(rng.normal(size=(32, 32)) + 1j * rng.normal(size=(32, 32)))
        return dict(vectors=np.ascontiguousarray(basis, dtype=np.complex64))

    @staticmethod
    def python_reference(x, vectors):
        import numpy as np
        projected = x.astype(np.complex128).T @ vectors[:, :16].astype(np.complex128)
        return np.abs(projected).sum(axis=1).astype(np.float32)

    @staticmethod
    def execution_evidence(key, shape, info):
        if key == "cublas-row8":
            stages = info["stages"]
            if (not any(s["kind"] == "numpy.matmul" for s in stages) or
                    stages[-1].get("backend") != "cuda-transform-sum-row8" or
                    stages[-1]["settings"]["absorbed"] != ["magnitude", "total"]):
                raise RuntimeError("Expected cuBLAS projection followed by the eight-lane magnitude sum")
        if key == "cooperative":
            last = info["stages"][-1]
            if (last.get("backend") != "cuda-matmul-transform-reduce" or
                    last["settings"]["absorbed"] != ["projection", "magnitude", "total"]):
                raise RuntimeError("Expected the cooperative matrix product with a magnitude-sum epilogue")
        # Count materialized matrices only. View nodes and library workspaces are excluded.
        launches, item_bytes = {"decomposed": (3, 8 + 4), "cublas-row8": (2, 8), "cooperative": (1, 0),
                                "projection-abs": (2, 4), "projection-abs-sum": (1, 0), "handwritten": (1, 0)}[key]
        return dict(expected_kernel_count=launches, intermediate_bytes=shape[1] * 16 * item_bytes)

    def local_candidate(self, program, field, inputs, key):
        from _fusion_gpu import upload
        if key == "handwritten":
            return program.projection_reference(field, inputs["vectors"]), dict(backend="matmul_abs_sum")
        if key == "cublas-row8":
            # Keep the former compiler choice measurable after the larger region is selected.
            recipe = dict(host="numpy.sum", anchor=1, exports=[1], absorbed=["magnitude", "total"],
                          stages=self.STAGES[-2:])
            step = dict(name="total", kind="CooperativeFusion", inputs=["projection"], settings=recipe)
            return explicit(program, dict(input=field, vectors=inputs["vectors"]), [*self.STAGES[:3], step])
        pixels = field.shape[1]
        fused = key == "projection-abs-sum"
        code = f"#define PIXELS {pixels}\n#define FUSED {int(fused)}\n" + PROJECTION
        operands = [field, inputs["vectors"]]
        if fused:
            output = program.map(code, operands, [pixels], "F32")
        else:
            magnitudes = upload([pixels, 16], "F32", bytes(pixels * 16 * 4))
            program.map_into(code, operands, [magnitudes], pixels)
            reduction = f"#define PIXELS {pixels}\n" + SUM16
            output = upload([pixels], "F32", bytes(pixels * 4))
            program.map_into(reduction, [magnitudes], [output], pixels * 4)
        return output, dict(backend=key, cuda_source=code, reduction_source=None if fused else reduction)


# Each block projects 256 adjacent pixels. Each lane owns all 16 complex dot
# products for one pixel, so the final sum needs no inter-thread communication.
PROJECTION = r'''
extern "C" __global__ void map_kernel(const float2 *__restrict__ field,
                                    const float2 *__restrict__ vectors, float *out) {
    __shared__ float2 basis[32][16];
    int t = threadIdx.x, p = blockIdx.x * 256 + t;
    for (int k = t / 16; k < 32; k += 16)
        basis[k][t % 16] = vectors[k * 32 + t % 16];
    __syncthreads();
    float2 acc[16] = {};
    #pragma unroll 4
    for (int k = 0; k < 32; ++k) {
        float2 x = p < PIXELS ? field[k * PIXELS + p] : make_float2(0, 0);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float2 v = basis[k][j];
            acc[j].x = fmaf(x.x, v.x, acc[j].x);
            acc[j].y = fmaf(x.y, v.x, acc[j].y);
            acc[j].x = fmaf(-x.y, v.y, acc[j].x);
            acc[j].y = fmaf(x.x, v.y, acc[j].y);
        }
    }
#if FUSED
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        sum += hypotf(acc[j].x, acc[j].y);
    if (p < PIXELS) out[p] = sum;
#else
    // Pad the shared rows to avoid bank conflicts, then write contiguous magnitudes.
    __shared__ float tile[256][17];
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        tile[t][j] = hypotf(acc[j].x, acc[j].y);
    __syncthreads();
    for (int i = t; i < 256 * 16; i += 256) {
        int index = blockIdx.x * 256 * 16 + i;
        if (index < PIXELS * 16) out[index] = tile[i / 16][i % 16];
    }
#endif
}'''


SUM16 = r'''
extern "C" __global__ void map_kernel(const float4 *magnitude, float *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float sum = 0;
    if (i < PIXELS * 4) {
        float4 v = magnitude[i];
        sum = (v.x + v.y) + (v.z + v.w);
    }
    sum += __shfl_down_sync(0xffffffff, sum, 2, 4);
    sum += __shfl_down_sync(0xffffffff, sum, 1, 4);
    if (i < PIXELS * 4 && i % 4 == 0) out[i / 4] = sum;
}'''
