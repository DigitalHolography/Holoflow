# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""One angular-spectrum pupil estimate over an unshifted interval of OCT depths."""

import numpy as np

from ..spatial_propagation.angular_spectrum import pupil_transfer
from . import hnp, zernike_phase
from .slopes import fit_coefficients, pair_indices, projection


def _projection(config, shape):
    # In frequency space the pupil sample pitch is 1/(size * pixel pitch).
    # Normalize both axes together. The common scale cancels between the
    # displacement calibration and Zernike projection, avoiding a tiny Gram matrix.
    dy, dx = (1 / (size * pitch) for size, pitch in zip(shape, config.acquisition.pixel_pitch_m))
    scale = max(dx, dy) * max(shape)
    cao = config.pipeline.cao
    return projection(cao, cao.sensor_shape(shape), 1.0, dy / scale, dx / scale)


def diagnostic_layout(config, shape):
    cao = config.pipeline.cao
    sensor = cao.sensor_shape(shape)
    _, active, _ = _projection(config, shape)
    i, j = pair_indices(active, *sensor[:2], cao.slope_mode)
    pairs = np.asarray(active, dtype=np.uint32)[np.stack((i, j), axis=1)]
    modes = (len(cao.zernike_modes),)
    shapes = dict(cao_phase=shape, cao_coefficients=modes, cao_coefficients_unfiltered=modes,
                  cao_shack_hartmann=sensor, cao_shifts=(len(i), 2), cao_correlation_peaks=(len(i),),
                  cao_pair_residuals=(len(i),), cao_pair_retained=(len(i),))
    return shapes, pairs


def measure(pupil, config):
    """Average subaperture image magnitudes over the selected depths before correlation."""
    count, height, width = pupil.shape
    cao = config.pipeline.cao
    rows, cols, h, w = cao.sensor_shape((height, width))
    top, left = (height - rows * h) // 2, (width - cols * w) // 2
    centered = hnp.fft.fftshift(pupil, axes=(-2, -1))
    crop = centered[:, top:top + rows*h, left:left + cols*w]
    tiles = crop.reshape((count, rows, h, cols, w), copy=False).transpose(0, 1, 3, 2, 4)
    images = hnp.mean(hnp.abs(hnp.fft.ifft2(hnp.copy(tiles))), axis=0, keepdims=True)

    calibration = _projection(config, (height, width))
    geometry = calibration[0]
    diagnostics = {"cao_shack_hartmann": images[0]}
    coefficients = fit_coefficients(images, config, pupil=calibration, diagnostics=diagnostics)
    phase = zernike_phase(coefficients, cao.zernike_modes, (height, width), covered=(rows*h, cols*w),
                          spacing=(geometry["dy"], geometry["dx"]))
    diagnostics.update(cao_phase=phase, cao_coefficients=coefficients)
    return diagnostics


def correct_depths(spectrum, config, mask, *, measure_only=False):
    depth, height, width = spectrum.shape
    p, acq = config.pipeline, config.acquisition
    cut = p.cuts.z.interval("z", depth)
    transfer = pupil_transfer((height, width), acq.pixel_pitch_m, acq.wavelength_m, p.propagation.distance_m, mask)
    if measure_only:
        return None, measure(hnp.fft.fft2(spectrum[cut, :, :]) * transfer, config)
    pupil = hnp.fft.fft2(spectrum) * transfer
    selected = pupil[cut, :, :]
    diagnostics = measure(selected, config)

    # Return the centered phase to native FFT order, including for odd sizes.
    phase = diagnostics["cao_phase"].reshape((1, height, width))
    native = hnp.roll(phase, (-(height // 2), -(width // 2)), axis=(-2, -1))
    corrected = selected * hnp.exp(native * (-1j * p.cao.correction_gain))
    parts = []
    if cut.start:
        parts.append(pupil[:cut.start, :, :])
    parts.append(corrected)
    if cut.stop < depth:
        parts.append(pupil[cut.stop:, :, :])
    return hnp.fft.ifft2(hnp.concatenate(parts) if len(parts) > 1 else corrected), diagnostics
