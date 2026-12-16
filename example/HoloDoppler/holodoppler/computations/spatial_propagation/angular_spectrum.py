# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Angular spectrum propagation in the native spatial frequency grid."""

from math import remainder, tau

from ...runtime.bindings import load_holoflow
from . import filter2d

hnp = load_holoflow().numpy


def propagate(planes, *, pixel_pitch_m, wavelength_m, distance_m, mask=None):
    transfer = pupil_transfer(planes.shape[-2:], pixel_pitch_m, wavelength_m, distance_m, mask)
    return filter2d.apply(planes, transfer)


def pupil_transfer(shape, pixel_pitch_m, wavelength_m, distance_m, mask):
    height, width = shape
    dy, dx = pixel_pitch_m
    fy = hnp.fft.fftfreq(height, d=dy).reshape((height, 1))
    fx = hnp.fft.fftfreq(width, d=dx)
    rho2 = hnp.square(fy * wavelength_m) + hnp.square(fx * wavelength_m)
    rho2 = hnp.minimum(rho2, 1.0)

    # Rationalize sqrt(1-rho²) - 1 to preserve small phase differences in float32.
    kz = tau * distance_m / wavelength_m
    phase = remainder(kz, tau) - (kz * rho2) / (1.0 + hnp.sqrt(1.0 - rho2))
    transfer = hnp.exp(phase * 1j, node_id="angular_spectrum")
    if mask is not None:
        # Combine both spatial transfers once, before broadcasting over the full cube.
        transfer = transfer * mask
    return transfer
