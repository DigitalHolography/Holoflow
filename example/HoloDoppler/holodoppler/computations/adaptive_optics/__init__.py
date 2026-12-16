# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""One-pass computational adaptive optics on selected temporal planes."""

from math import pi, sqrt

from ...runtime.bindings import load_holoflow
from .slopes import fit_coefficients

hf = load_holoflow()
hnp = hf.numpy


def sensor_images(planes, config):
    """Mean tiled Fresnel magnitudes with the HoloVibes global phase reference."""
    count, height, width = planes.shape
    pipeline = config.pipeline
    rows, cols, h, w = pipeline.cao.sensor_shape((height, width))
    dy, dx = config.acquisition.pixel_pitch_m
    size = max(height, width)
    x0 = (size - width) // 2 - size / 2
    y0 = (size - height) // 2 - size / 2
    x = hnp.arange(x0, x0 + width) * dx
    y = hnp.arange(y0, y0 + height).reshape((height, 1)) * dy
    scale = pi / (config.acquisition.wavelength_m * pipeline.propagation.distance_m)
    lens = hnp.exp((hnp.square(x) + hnp.square(y)) * (1j * scale), node_id="cao_lens")

    def tile_view(stack):
        crop = stack[:, :rows*h, :cols*w]
        return crop.reshape((stack.shape[0], rows, h, cols, w), copy=False).transpose(0, 1, 3, 2, 4)

    # Multiply the cropped views to pack the FFT input directly, preserving the global lens origin.
    tiles = tile_view(planes) * tile_view(lens.reshape((1, height, width), copy=False))
    propagated = hnp.fft.fft2(tiles, norm="backward")
    images = hnp.sum(hnp.abs(propagated), axis=0, keepdims=True) / count
    if pipeline.correction_window > 1:
        images = hf.causal_sliding_average(images, pipeline.correction_window, node_id="cao_average")
    return hnp.fft.fftshift(images, axes=(-2, -1))


def zernike_phase(coefficients, modes, shape, *, covered=None, spacing=(1.0, 1.0)):
    """Synthesize the unwrapped phase over the entire sensor, including outside the pupil."""
    height, width = shape
    h, w = covered or shape
    dy, dx = spacing
    x0 = -((width - w) // 2 + (w - 1) / 2)
    y0 = -((height - h) // 2 + (h - 1) / 2)
    radius = min(h * dy, w * dx) / 2
    x = hnp.arange(x0, x0 + width) / (radius / dx)
    y = hnp.arange(y0, y0 + height).reshape((height, 1)) / (radius / dy)
    xx, yy = hnp.square(x), hnp.square(y)

    def basis(mode):
        # Match the orientation and ordering of HoloVibes' Noll polynomials.
        match mode:
            case 2:
                return 2 * x + 0 * y
            case 3:
                return 2 * y + 0 * x
            case 4:
                return sqrt(3) * (2 * (xx + yy) - 1)
            case 5:
                return 2 * sqrt(6) * x * y
            case 6:
                return sqrt(6) * (xx - yy)
            case 7:
                return sqrt(8) * y * (3 * xx - yy)
            case 8:
                return sqrt(8) * y * (3 * xx + 3 * yy - 2)
            case 9:
                return sqrt(8) * x * (3 * xx + 3 * yy - 2)
            case 10:
                return sqrt(8) * x * (xx - 3 * yy)

    phase = basis(modes[0]) * coefficients[:1]
    for i, mode in enumerate(modes[1:], 1):
        phase = phase + basis(mode) * coefficients[i:i+1]
    return phase


def correct(planes, config, *, measure_only=False):
    """Align the rolling sensor measurement with the later center of its packet window."""
    pipeline = config.pipeline
    # The queue delay is in packets, never in frequencies or PCA components.
    packet = hnp.copy(planes.reshape((1, *planes.shape)))
    current, delayed, _ = hf.dual_reader_batch_queue(
        packet, 2, pipeline.correction_window, node_id="cao_packets")
    images = sensor_images(current[0], config)
    coefficients = fit_coefficients(images, config)
    phase = zernike_phase(coefficients, pipeline.cao.zernike_modes, planes.shape[-2:])
    corrected = None if measure_only else delayed[0] * hnp.exp(phase * (-1j * pipeline.cao.correction_gain))
    return corrected, {"cao_coefficients": coefficients, "cao_phase": phase,
                       "cao_shack_hartmann": images[0]}
