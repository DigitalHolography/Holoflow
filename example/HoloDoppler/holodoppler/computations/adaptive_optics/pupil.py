# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""One angular-spectrum pupil estimate over an unshifted interval of OCT depths."""

from math import ceil, sqrt

import numpy as np

from ..spatial_propagation.angular_spectrum import pupil_transfer
from . import hf, hnp, zernike_phase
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
    if config.pipeline.depth_scan:
        shapes.update(cao_valid=(), cao_feature_fraction=(), cao_retained_fraction=(), cao_coefficients_measured=modes)
    return shapes, pairs


def screen_window(diagnostics, coefficients, scan, mode, tile_shape):
    """Keep the original fit for inspection and zero the applied fit for weak windows."""
    peaks = diagnostics["cao_correlation_peaks"]
    kept = diagnostics["cao_pair_retained"]
    if mode == "single_reference":
        # The odd, symmetric active pupil puts its self-match in the middle.
        n = peaks.shape[0]
        others = hnp.asarray(np.delete(np.arange(n), n // 2), dtype=hnp.uint32)
        peaks, kept = hnp.take(peaks, others), hnp.take(kept, others)
    n = peaks.shape[0]
    h, w = tile_shape
    # For uncorrelated random phases the RMS of normalized correlation is
    # about 1/sqrt(h*w). Cap the cutoff below an ideal isolated peak.
    strong = hnp.greater(peaks, min(0.9, 4.5 / sqrt(h * w))).astype(hnp.float32)
    features = hnp.sum(strong, axis=0, keepdims=True)
    retained = hnp.sum(kept, axis=0, keepdims=True)
    enough_features = hnp.greater(features, ceil(scan.min_feature_fraction * n) - 0.5)
    enough_pairs = hnp.greater(retained, ceil(scan.min_retained_fraction * n) - 0.5)
    valid = enough_features.astype(hnp.float32) * enough_pairs.astype(hnp.float32)
    diagnostics.update(cao_valid=valid, cao_feature_fraction=features / n, cao_retained_fraction=retained / n,
                       cao_coefficients_measured=coefficients)
    return hnp.where(hnp.greater(valid, 0.5), coefficients, 0.0)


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
    if config.pipeline.depth_scan:
        coefficients = screen_window(diagnostics, coefficients, config.pipeline.depth_scan, cao.slope_mode, (h, w))
    phase = zernike_phase(coefficients, cao.zernike_modes, (height, width), covered=(rows*h, cols*w),
                          spacing=(geometry["dy"], geometry["dx"]))
    diagnostics.update(cao_phase=phase, cao_coefficients=coefficients)
    return diagnostics


def apply_phase(selected, phase, gain):
    # Return the centered phase to native FFT order, including for odd sizes.
    height, width = selected.shape[-2:]
    phase = phase.reshape((1, height, width))
    native = hnp.roll(phase, (-(height // 2), -(width // 2)), axis=(-2, -1))
    return selected * hnp.exp(native * (-1j * gain))


def scan_depths(spectrum, config, mask, names):
    """Replay one estimator per depth window and restore the original volume cadence."""
    p, acq = config.pipeline, config.acquisition
    scan = p.depth_scan
    size = scan.window_size
    # Split each FFT independently. Both queue strides divide a complete volume
    # exactly, so the first bins of the next packet cannot enter this estimate.
    selected = spectrum
    if scan.start or scan.stop < spectrum.shape[0]:
        selected = hnp.copy(spectrum[scan.start:scan.stop, :, :])
    window = hf.batch_queue(selected, 2 * selected.shape[0], size, size, node_id="depth_windows")
    transfer = pupil_transfer(window.shape[-2:], acq.pixel_pitch_m, acq.wavelength_m, p.propagation.distance_m, mask)
    pupil = hnp.fft.fft2(window) * transfer
    products = measure(pupil, config)
    if "oct_xy_raw" in names or "oct_xy" in names:
        products["oct_xy_raw"] = hnp.mean(hnp.abs(hnp.fft.ifft2(pupil)), axis=0)
    if "oct_xy" in names:
        corrected = apply_phase(pupil, products["cao_phase"], p.cao.correction_gain)
        xy = hnp.mean(hnp.abs(hnp.fft.ifft2(corrected)), axis=0)
        products["oct_xy"] = hnp.where(hnp.greater(products["cao_valid"], 0.5), xy, products["oct_xy_raw"])

    planes = [products[name].reshape((-1,)) for name in names]
    packed = hnp.concatenate(planes) if len(planes) > 1 else hnp.copy(planes[0])
    volume = hf.batch_queue(packed.reshape((1, 1, -1)), 2 * scan.count, scan.count, scan.count,
                            node_id="depth_volumes")
    return volume.reshape((1, scan.count, -1))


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

    corrected = apply_phase(selected, diagnostics["cao_phase"], p.cao.correction_gain)
    parts = []
    if cut.start:
        parts.append(pupil[:cut.start, :, :])
    parts.append(corrected)
    if cut.stop < depth:
        parts.append(pupil[cut.stop:, :, :])
    return hnp.fft.ifft2(hnp.concatenate(parts) if len(parts) > 1 else corrected), diagnostics
