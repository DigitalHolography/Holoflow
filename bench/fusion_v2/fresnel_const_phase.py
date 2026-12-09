# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Complex Fresnel propagation with an output-plane quadratic phase."""

import fresnel_const as base
from fresnel_const import CONSTANT_INPUTS, OUTPUT_DTYPE, prepare_inputs
from fresnel import COMPILER, OUTPUT_PHASE, callback


ID = base.ID + "-phase-offset"
STAGES = [*base.STAGES, OUTPUT_PHASE]
METADATA = dict(base.METADATA, output_phase=True)
CANDIDATES = [
    dict(id="decomposed", label="Holonp Multiply → FFT2 → Multiply", role="reference",
         source=base.CANDIDATES[0]["source"]),
    dict(id="callback", label="cuFFT lens load + output phase multiply", role="local",
         source="bench/fusion_v2/fresnel_const_phase.py::local_program"),
    COMPILER,
]


def python_reference(field, lens):
    import numpy as np

    spectrum = np.fft.fft2(field * lens, axes=(-2, -1))
    return (spectrum * lens).astype(np.complex64)


def local_program(program, field, inputs):
    lens = inputs["lens"]
    spectrum = callback(program, field, lens)
    output = program.task("Multiply", "{}", [spectrum, lens])
    return output, dict(backend=program.observed_host, output_phase="Holonp Multiply", fallback=program.fallback)
