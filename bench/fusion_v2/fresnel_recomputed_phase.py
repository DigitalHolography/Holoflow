# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Complex Fresnel propagation with an output-plane quadratic phase."""

import fresnel_recomputed as base
from fresnel_recomputed import CONSTANT_INPUTS, OUTPUT_DTYPE, prepare_inputs
from fresnel import COMPILER, OUTPUT_PHASE, callback


ID = base.ID + "-phase-offset"
STAGES = [*base.STAGES, OUTPUT_PHASE]
METADATA = dict(base.METADATA, output_phase=True)
CANDIDATES = [
    dict(id="decomposed", label="Holonp lens primitives → Multiply → FFT2 → Multiply", role="reference",
         source=base.CANDIDATES[0]["source"]),
    dict(id="lens-map-callback", label="Fused lens generation, cuFFT lens load + output phase multiply", role="local",
         source="bench/fusion_v2/fresnel_recomputed_phase.py::local_program"),
    COMPILER,
]


def python_reference(field, x_m, y_m, phase_scale):
    import numpy as np

    radius_squared = np.square(x_m) + np.square(y_m)
    lens = np.exp(radius_squared * phase_scale)
    spectrum = np.fft.fft2(field * lens, axes=(-2, -1))
    return (spectrum * lens).astype(np.complex64)


def local_program(program, field, inputs):
    lens, code = base.generate_lens(program, field, inputs)
    spectrum = callback(program, field, lens)
    output = program.task("Multiply", "{}", [spectrum, lens])
    return output, dict(backend=program.observed_host, cuda_source=code, output_phase="Holonp Multiply",
                        fallback=program.fallback)
