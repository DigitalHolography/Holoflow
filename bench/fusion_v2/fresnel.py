# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Shared optics and field propagation stages for the Fresnel experiments."""

import json


OPTICS = dict(wavelength_m=852e-9, pixel_pitch_m=20e-6, distance_m=0.492)
PROPAGATION = [
    dict(name="weighted", kind="Multiply", settings={}, inputs=["input", "lens"]),
    dict(name="spectrum", kind="FFT2", settings=dict(axes=[-2, -1], inverse=False, norm="backward"),
         inputs=["weighted"]),
]
OUTPUT_PHASE = dict(name="shifted", kind="Multiply", settings={}, inputs=["spectrum", "lens"])
COMPILER = dict(id="cooperative", label="Holoflow cooperative compiler", role="compiler",
                source="holoflow::runtime::cooperative::lower")


class Float32Field:
    """Run the same graph, lens and candidates with a real device input."""
    INPUT_DTYPE = "float32"

    def __init__(self, base):
        self.base_experiment = base
        self.ID = base.ID + "-f32"

    def __getattr__(self, name):
        return getattr(self.base_experiment, name)


def coordinates(shape):
    import numpy as np

    height, width = shape[-2:]
    span = max(height, width)

    def axis(n):
        start = (span - n) // 2 - span / 2
        return (np.arange(n, dtype=np.float32) + np.float32(start)) * np.float32(OPTICS["pixel_pitch_m"])

    scale = np.float32(np.pi) / (np.float32(OPTICS["wavelength_m"]) * np.float32(OPTICS["distance_m"]))
    return dict(x_m=axis(width)[None, :], y_m=axis(height)[:, None],
                phase_scale=np.array([1j * scale], dtype=np.complex64))


def callback(program, field, lens):
    recipe = dict(host="FFT2", anchor=1, absorbed=["weighted", "spectrum"], exports=[1],
                  stages=[dict(kind="Multiply", settings={}, side_port=1),
                          dict(kind="FFT2", settings=PROPAGATION[-1]["settings"])])
    return program.host(json.dumps(recipe), [field, lens])[0]
