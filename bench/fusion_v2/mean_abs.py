# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Frequency-axis mean of complex magnitude in a volume."""

ID = "mean-abs-frequency"
STAGES = [
    dict(name="magnitude", kind="Abs", settings={}),
    dict(name="moment", kind="Mean", settings=dict(axis=[0], keepdims=True)),
]
KERNEL = "bench/fusion/abs_reduction_profile.py::mean_kernel"
CANDIDATES = [
    dict(id="decomposed", label="Holonp Abs + Mean", role="reference",
         source="src/holonp/src/abs.cu + src/holonp/src/mean.cu"),
    dict(id="pixel", label="One thread per pixel", role="local", source=KERNEL),
    dict(id="tile-32", label="32 pixels × 8 frequency groups", role="local", source=KERNEL),
    dict(id="tile-16", label="16 pixels × 16 frequency groups", role="local", source=KERNEL),
    dict(id="pair", label="Two pixels per thread", role="local",
         source="bench/fusion_v2/mean_abs.py::paired_kernel"),
    dict(id="pair-z4", label="Two pixels per lane, four depth groups", role="local",
         source="bench/fusion_v2/mean_abs.py::paired_kernel"),
    dict(id="cooperative", label="Holoflow cooperative compiler", role="compiler",
         source="holoflow::runtime::cooperative::lower"),
]


def python_reference(x):
    import numpy as np
    magnitude = np.abs(x)
    return np.mean(magnitude, axis=0, keepdims=True)


def local_kernel(program, source, output, schedule):
    if schedule in ("pair", "pair-z4"):
        return paired_kernel(program, source, output, 1 if schedule == "pair" else 4)
    from abs_reduction_profile import mean_kernel
    return mean_kernel(program, source, output, schedule)


def paired_kernel(program, source, output, groups):
    depth, height, width = source.shape
    pixels = height * width
    lanes = 32 // groups
    code = f'''extern "C" __global__ void map_kernel(const float2 *x, float *out) {{
    constexpr int depth = {depth}, pixels = {pixels}, lanes = {lanes}, groups = {groups};
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixel = 2 * ((thread / 32) * lanes + thread % lanes);
    const int group = (thread % 32) / lanes;
    float a = 0, b = 0;
    if (pixel < pixels) {{
        #pragma unroll
        for (int z = group; z < depth; z += groups) {{
            const int pos = z * pixels + pixel;
            if (pixels % 2 == 0) {{
                const float4 v = reinterpret_cast<const float4 *>(x)[pos / 2];
                a += sqrtf(v.x * v.x + v.y * v.y);
                b += sqrtf(v.z * v.z + v.w * v.w);
            }} else {{
                const float2 v = x[pos];
                a += sqrtf(v.x * v.x + v.y * v.y);
                if (pixel + 1 < pixels) {{
                    const float2 w = x[pos + 1];
                    b += sqrtf(w.x * w.x + w.y * w.y);
                }}
            }}
        }}
    }}
    #pragma unroll
    for (int distance = 16; distance >= lanes; distance /= 2) {{
        a += __shfl_xor_sync(0xffffffff, a, distance);
        b += __shfl_xor_sync(0xffffffff, b, distance);
    }}
    if (group == 0 && pixel < pixels) {{
        if (pixels % 2 == 0)
            reinterpret_cast<float2 *>(out)[pixel / 2] = make_float2(a / depth, b / depth);
        else {{
            out[pixel] = a / depth;
            if (pixel + 1 < pixels) out[pixel + 1] = b / depth;
        }}
    }}
}}'''
    warps = (pixels + 2 * lanes - 1) // (2 * lanes)
    program.map_into(code, [source], [output], 32 * warps)
    return code
