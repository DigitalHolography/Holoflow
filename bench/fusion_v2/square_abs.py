# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Elementwise squared magnitude of a complex64 volume."""

from math import prod


ID = "square-abs"
STAGES = [
    dict(name="magnitude", kind="Abs", settings={}),
    dict(name="power", kind="Square", settings={}),
]
LOCAL_SOURCE = "bench/fusion_v2/square_abs.py::local_kernel"
CANDIDATES = [
    dict(id="decomposed", label="Holonp Abs + Square", role="reference",
         source="src/holonp/src/abs.cu + src/holonp/src/square.cu"),
    dict(id="magnitude-square", label="Fused magnitude then square", role="local", source=LOCAL_SOURCE),
    dict(id="norm-squared", label="Direct re² + im²", role="local", source=LOCAL_SOURCE),
    dict(id="cooperative", label="Holoflow cooperative compiler", role="compiler",
         source="holoflow::runtime::cooperative::lower"),
]


def python_reference(x):
    import numpy as np
    magnitude = np.abs(x)
    return np.square(magnitude)


def local_kernel(program, source, output, schedule):
    body = {
        "magnitude-square": "const float mag = sqrtf(v.x * v.x + v.y * v.y);\n    out[i] = mag * mag;",
        "norm-squared": "out[i] = v.x * v.x + v.y * v.y;",
    }[schedule]
    count = prod(source.shape)
    code = f'''extern "C" __global__ void map_kernel(const float2 *x, float *out) {{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {count}) return;
    const float2 v = x[i];
    {body}
}}'''
    program.map_into(code, [source], [output], count)
    return code
