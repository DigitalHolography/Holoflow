# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Complex Fresnel propagation with one freshly generated spatial lens per volume."""

from fresnel import COMPILER, OPTICS, PROPAGATION, callback, coordinates


ID = "fresnel-recomputed-lens"
OUTPUT_DTYPE = "complex64"
STAGES = [
    dict(name="x_squared", kind="Square", settings={}, inputs=["x_m"]),
    dict(name="y_squared", kind="Square", settings={}, inputs=["y_m"]),
    dict(name="radius_squared", kind="Add", settings={}, inputs=["x_squared", "y_squared"]),
    dict(name="phase", kind="Multiply", settings={}, inputs=["radius_squared", "phase_scale"]),
    dict(name="lens", kind="Exp", settings={}, inputs=["phase"]),
    *PROPAGATION,
]
CONSTANT_INPUTS = {"phase_scale"}
METADATA = dict(optics=OPTICS, lens_policy="coordinates resident, quadratic lens generated once per graph replay",
                peak_atol=2e-5)
prepare_inputs = coordinates
CANDIDATES = [
    dict(id="decomposed", label="Holonp lens primitives → Multiply → FFT2", role="reference",
         source="src/holonp/src/{square,add,multiply,exp,fft2}.cu"),
    dict(id="lens-map-callback", label="Fused lens generation and cuFFT lens load", role="local",
         source="bench/fusion_v2/fresnel_recomputed.py::local_program"),
    COMPILER,
]


def python_reference(field, x_m, y_m, phase_scale):
    import numpy as np

    radius_squared = np.square(x_m) + np.square(y_m)
    lens = np.exp(radius_squared * phase_scale)
    return np.fft.fft2(field * lens, axes=(-2, -1)).astype(np.complex64)


def generate_lens(program, field, inputs):
    height, width = field.shape[-2:]
    code = f'''extern "C" __global__ void map_kernel(
        const float *x, const float *y, const float2 *scale, float2 *lens) {{
        unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= {height * width}) return;
        float u = x[i % {width}], v = y[i / {width}];
        float phase = (u*u + v*v) * scale[0].y;
        float s, c;
        sincosf(phase, &s, &c);
        lens[i] = make_float2(c, s);
    }}'''
    lens = program.map(code, [inputs["x_m"], inputs["y_m"], inputs["phase_scale"]], [height, width], "CF32")
    return lens, code


def local_program(program, field, inputs):
    lens, code = generate_lens(program, field, inputs)
    output = callback(program, field, lens)
    return output, dict(cuda_source=code, backend=program.observed_host, fallback=program.fallback)
