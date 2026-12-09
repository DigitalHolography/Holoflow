# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""A twelve-stage float32 map for thresholding a signal and mapping it to display intensity."""

from math import log, prod


ID = "map-display-12"
INPUT_DTYPE = OUTPUT_DTYPE = "float32"
PARAMETERS = dict(dark=0.125, floor=0.35, gain=2.5, one=1.0, log_white=log(4.0))
CONSTANT_INPUTS = set(PARAMETERS)
STAGES = [
    dict(name="centered", kind="Subtract", settings={}, inputs=["input", "dark"]),
    dict(name="amplitude", kind="Abs", settings={}),
    dict(name="root_amplitude", kind="Sqrt", settings={}),
    dict(name="above_floor", kind="Subtract", settings={}, inputs=["root_amplitude", "floor"]),
    dict(name="limited", kind="Clip", settings=dict(min=0, max=2)),
    dict(name="signal", kind="Square", settings={}),
    dict(name="amplified", kind="Multiply", settings={}, inputs=["signal", "gain"]),
    dict(name="positive", kind="Add", settings={}, inputs=["amplified", "one"]),
    dict(name="compressed", kind="Log", settings={}),
    dict(name="normalized", kind="Divide", settings={}, inputs=["compressed", "log_white"]),
    dict(name="gamma", kind="Sqrt", settings={}),
    dict(name="display", kind="Clip", settings=dict(min=0, max=1)),
]
CANDIDATES = [
    dict(id="decomposed", label="Twelve Holonp pointwise tasks", role="reference",
         source="bench/fusion_v2/map_display.py::STAGES"),
    dict(id="single-pass", label="Single CUDA map", role="local",
         source="bench/fusion_v2/map_display.py::local_program"),
    dict(id="cooperative", label="Holoflow cooperative compiler", role="compiler",
         source="holoflow::runtime::cooperative::lower"),
]


def prepare_inputs(shape):
    import numpy as np

    return {name: np.array([value], dtype=np.float32) for name, value in PARAMETERS.items()}


def python_reference(x, dark, floor, gain, one, log_white):
    import numpy as np

    centered = x - dark
    amplitude = np.abs(centered)
    root_amplitude = np.sqrt(amplitude)
    above_floor = root_amplitude - floor
    limited = np.clip(above_floor, 0, 2)
    signal = np.square(limited)
    amplified = signal * gain
    positive = amplified + one
    compressed = np.log(positive)
    normalized = compressed / log_white
    gamma = np.sqrt(normalized)
    return np.clip(gamma, 0, 1)


def local_program(program, field, params):
    code = f'''extern "C" __global__ void map_kernel(
        const float *x, const float *dark, const float *floor, const float *gain,
        const float *one, const float *log_white, float *out) {{
        unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= {prod(field.shape)}) return;
        float centered = x[i] - dark[0];
        float above_floor = sqrtf(fabsf(centered)) - floor[0];
        float limited = fminf(2.f, fmaxf(0.f, above_floor));
        float signal = limited * limited;
        float amplified = signal * gain[0];
        // Match the rounded Multiply output consumed by the decomposed Add.
        float positive = __fadd_rn(amplified, one[0]);
        float gamma = sqrtf(logf(positive) / log_white[0]);
        out[i] = fminf(1.f, fmaxf(0.f, gamma));
    }}'''
    inputs = [field, *(params[k] for k in ("dark", "floor", "gain", "one", "log_white"))]
    output = program.map(code, inputs, field.shape, "F32")
    return output, dict(backend="single CUDA map", cuda_source=code)
