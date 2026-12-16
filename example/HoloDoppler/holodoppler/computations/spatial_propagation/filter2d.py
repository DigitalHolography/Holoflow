# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Hard annular filter in native spatial FFT order."""

from ...runtime.bindings import load_holoflow

hnp = load_holoflow().numpy


def mask(shape, settings):
    height, width = shape
    y = hnp.fft.fftfreq(height, d=1 / height).reshape((height, 1))
    x = hnp.fft.fftfreq(width, d=1 / width)
    radius_squared = hnp.square(y) + hnp.square(x)

    def disc(radius):
        # Both squared radii are integers, so clipping gives exactly r < radius.
        return hnp.clip(radius**2 - radius_squared, 0.0, 1.0)

    return disc(settings.outer_radius) - disc(settings.inner_radius)


def apply(planes, transfer):
    """Apply a shared spatial filter, optionally including the propagation phase."""
    spectrum = hnp.fft.fft2(planes)
    return hnp.fft.ifft2(spectrum * transfer)
