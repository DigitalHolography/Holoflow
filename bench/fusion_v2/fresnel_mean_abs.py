# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Depth mean of complex magnitudes after spatial Fresnel propagation."""
import json

from fresnel import COMPILER, PROPAGATION
from fresnel_const import CONSTANT_INPUTS, METADATA as LENS_METADATA, prepare_inputs
from mean_abs import STAGES as ABS_MEAN


ID = "fresnel-mean-abs"
FREQUENCIES = (7, 8, 16, 32, 64)
STAGES = [*PROPAGATION, *ABS_MEAN]
DX_SOURCE = "bench/fusion_v2/fresnel_dx.cu"
METADATA = dict(LENS_METADATA, peak_atol=0, compare_strategies=True)
CANDIDATES = [
    dict(id="decomposed", label="S0 · Holonp Multiply → FFT2 → Abs → Mean", role="reference",
         source="src/holonp/src/{multiply,fft2,abs,mean}.cu"),
    dict(id="s1-compact", label="S1 · cuFFT compact magnitude + Mean", role="local",
         source="bench/fusion_v2/fresnel_mean_abs.py::local_candidate"),
    dict(id="s2-atomic", label="S2 · cuFFT atomic magnitude sum", role="local",
         source="bench/fusion_v2/fresnel_atomic.hh"),
    dict(id="s3-sequential", label="S3 · cuFFTDx sequential depth", role="local", source=DX_SOURCE),
    dict(id="s4-parallel", label="S4 · cuFFTDx four parallel planes", role="local", source=DX_SOURCE),
    dict(id="s5-hybrid", label="S5 · cuFFTDx four parallel × two sequential planes", role="local", source=DX_SOURCE),
    COMPILER,
]


def python_reference(field, lens):
    import numpy as np

    spectrum = np.fft.fft2(field * lens, axes=(-2, -1)).astype(np.complex64)
    return np.mean(np.abs(spectrum), axis=0, keepdims=True)


def local_candidate(program, field, inputs, key):
    lens = inputs["lens"]
    if key == "s1-compact":
        recipe = dict(host="FFT2", anchor=1, absorbed=["weighted", "spectrum", "magnitude"], exports=[2],
                      stages=[dict(kind="Multiply", settings={}, side_port=1),
                              dict(kind="FFT2", settings=PROPAGATION[-1]["settings"]),
                              dict(kind="Abs", settings={})])
        magnitude, = program.host(json.dumps(recipe), [field, lens])
        if program.observed_host != "cufft2-load-store-callbacks":
            raise RuntimeError(f"S1 requires the compact store callback, observed {program.observed_host}")
        output = program.task("Mean", json.dumps(ABS_MEAN[-1]["settings"]), [magnitude])
        return output, dict(backend=program.observed_host, reduction="Holonp Mean(axis=0)")
    strategy = {"s2-atomic": 2, "s3-sequential": 3, "s4-parallel": 4, "s5-hybrid": 5}[key]
    output = program.fresnel_mean(field, lens, strategy)
    if strategy == 2:
        return output, dict(backend="cuFFT load + atomic store callbacks", accumulator="zeroed every replay",
                            normalization="separate FP32 kernel")
    depth = field.shape[0]
    group = {3: depth, 4: 4, 5: 8}[strategy]
    return output, dict(backend="cuFFTDx FP32 row and column FFTs", parallel_planes=1 if strategy == 3 else 4,
                        planes_per_group=group, depth_groups=(depth + group - 1) // group,
                        intermediate="complex64 transposed row FFTs", final_fft="column magnitude + depth reduction")
