# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Complex Fresnel propagation with a resident, precomputed quadratic lens."""

from fresnel import COMPILER, OPTICS, PROPAGATION, callback, coordinates


ID = "fresnel-constant-lens"
OUTPUT_DTYPE = "complex64"
STAGES = PROPAGATION
CONSTANT_INPUTS = {"lens"}
METADATA = dict(optics=OPTICS, lens_policy="precomputed once, resident across graph replays", peak_atol=2e-5)
CANDIDATES = [
    dict(id="decomposed", label="Holonp Multiply → FFT2", role="reference",
         source="src/holonp/src/{multiply,fft2}.cu"),
    dict(id="callback", label="cuFFT lens load callback", role="local",
         source="bench/fusion_v2/fresnel.py::callback"),
    COMPILER,
]


def prepare_inputs(shape):
    import numpy as np

    args = coordinates(shape)
    radius2 = np.square(args["x_m"]) + np.square(args["y_m"])
    return dict(lens=np.exp(radius2 * args["phase_scale"]))


def python_reference(field, lens):
    import numpy as np

    return np.fft.fft2(field * lens, axes=(-2, -1)).astype(np.complex64)


def local_program(program, field, inputs):
    output = callback(program, field, inputs["lens"])
    return output, dict(backend=program.observed_host, implementation="cuFFT lens load callback", fallback=program.fallback)
