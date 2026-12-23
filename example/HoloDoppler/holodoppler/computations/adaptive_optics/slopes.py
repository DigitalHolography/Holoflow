# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Phase-correlation displacements and a calibrated, zero-mean slope fit."""

import json

import numpy as np

from ...runtime.bindings import load_holoflow, stage
from .transync import residuals, synchronize

hf = load_holoflow()
hnp = hf.numpy


def _peak_tables(h, w):
    # Gather only five samples per peak instead of rolling four full correlation stacks.
    grid = np.arange(h * w, dtype=np.uint32).reshape(h, w)
    neighbors = np.stack([grid, np.roll(grid, 1, 1), np.roll(grid, -1, 1),
                          np.roll(grid, 1, 0), np.roll(grid, -1, 0)], axis=-1)
    y, x = np.indices((h, w))
    x = np.where(x < (w + 1) // 2, x, x - w)
    y = np.where(y < (h + 1) // 2, y, y - h)
    return (hnp.asarray(neighbors.reshape(-1, 5), dtype=hnp.uint32),
            hnp.asarray(np.stack((x, y), axis=-1).reshape(-1, 2)))


def peak_shifts(maps, tables):
    rows, h, w = maps.shape
    neighbors, coordinates = tables
    flat = maps.reshape((rows, h * w))
    peak = hnp.argmax(flat, axis=1)
    samples = hnp.take_along_axis(flat, hnp.take(neighbors, peak), axis=1)
    minus, plus = samples[:, 1::2], samples[:, 2::2]
    denominator = minus - 2 * samples[:, :1] + plus
    valid = hnp.greater(hnp.abs(denominator), 1e-9)
    delta = (minus - plus) * 0.5 / hnp.where(valid, denominator, 1.0)
    shifts = hnp.take(coordinates, peak) + hnp.where(valid, delta, 0.0)
    return shifts, hnp.copy(samples[:, 0])


def _correlate(moving, reference, tables):
    power = moving * hnp.conj(reference)
    magnitude = hnp.abs(power)
    valid = hnp.greater(magnitude, 1e-12)
    normalized = power / hnp.where(valid, magnitude, 1.0)
    maps = hnp.fft.ifft2(hnp.where(valid, normalized, 0.0)).astype(hnp.float32)
    return peak_shifts(maps, tables)


def _pairwise(spectra, tables, pairs):
    # Stream at most 256 pairs per FFT.
    i, j = pairs
    shifts, peaks = [], []
    for start in range(0, len(i), 256):
        batch = slice(start, start + 256)
        a = hnp.take(spectra, hnp.asarray(i[batch], dtype=hnp.uint32))
        b = hnp.take(spectra, hnp.asarray(j[batch], dtype=hnp.uint32))
        shift, peak = _correlate(a, b, tables)
        shifts.append(shift)
        peaks.append(peak)
    if len(shifts) == 1:
        return shifts[0], peaks[0]
    return hnp.concatenate(shifts), hnp.concatenate(peaks)


def pair_indices(active, rows, cols, mode):
    n = len(active)
    if n < 2:
        raise ValueError("CAO requires at least two active subapertures")
    if mode == "single_reference":
        center = active.index((rows // 2) * cols + cols // 2)
        return np.arange(n), np.full(n, center)
    if n * (n - 1) // 2 > 2**32:
        raise ValueError("Too many subaperture pairs for uint32 edge indices")
    return np.triu_indices(n, k=1)


def box_mask(h, w, radius):
    # Subtract in integer pixel coordinates before normalization so opposite
    # edge pixels compare identically when the radius hits their centers.
    y, x = np.ogrid[:h, :w]
    return (np.abs(2*x + 1 - w) / (2*w) <= radius) & (np.abs(2*y + 1 - h) / (2*h) <= radius)


def _spectra(images, calibration, roi):
    _, rows, cols, h, w = images.shape
    active = hnp.asarray(calibration["active"], dtype=hnp.uint32)
    tiles = hnp.take(images.reshape((rows * cols, h, w)), active)
    if roi.pattern == "box":
        inside = box_mask(h, w, roi.radius)
        mask = hnp.asarray(inside, dtype=hnp.uint8)
        count = int(inside.sum())
        taper = 1.0
    else:
        mask = hnp.asarray(calibration["mask"], dtype=hnp.uint8).reshape((h, w))
        count = calibration["roi_count"]
        taper = hnp.asarray(calibration["taper"]).reshape((h, w))
    if not count:
        raise ValueError("CAO correlation ROI does not cover any tile pixels")
    masked = hnp.where(mask, tiles, 0.0)
    mean = hnp.sum(masked, axis=(-2, -1), keepdims=True) / count
    return hnp.fft.fft2(hnp.where(mask, (tiles - mean) * taper, 0.0))


def projection(cao, sensor, wavelength, dy, dx):
    rows, cols, h, w = sensor
    geometry = {
        "lambda": wavelength, "dx": dx, "dy": dy,
        "subaperture_height": h, "subaperture_width": w, "stride_y": h, "stride_x": w,
        "skip_subapertures_outside_pupil": cao.skip_outside_pupil,
    }
    active, matrix = hf._native._zernike_projection(
        rows, cols, json.dumps(dict(geometry, indexes=cao.zernike_modes)))
    return geometry, active, matrix


def fit_coefficients(images, config, *, pupil=None, diagnostics=None):
    """Calibrate once at trace time. All packet-dependent work stays on the GPU."""
    _, rows, cols, h, w = images.shape
    cao = config.pipeline.cao
    if pupil is None:
        acquisition = config.acquisition
        geometry, active, matrix = projection(cao, images.shape[1:], acquisition.wavelength_m,
                                              *acquisition.pixel_pitch_m)
    else:
        geometry, active, matrix = pupil
    radius = cao.correlation_roi.radius
    settings = dict(geometry, mode=cao.slope_mode, z=1.0 if pupil else config.pipeline.propagation.distance_m,
                    correlation_roi=dict(cx=0.5, cy=0.5, rx=radius, ry=radius, angle=0.0))
    calibration = hf._ops._slope_constants("ShackHartmannSlopes", images, settings)
    if active != calibration["active"]:
        raise ValueError("Inconsistent pupil geometry for the Zernike fit")
    spectra = _spectra(images, calibration, cao.correlation_roi)
    tables = _peak_tables(h, w)
    count = len(active)
    pairs = pair_indices(active, rows, cols, cao.slope_mode)
    if cao.slope_mode == "single_reference":
        center = pairs[1][0].item()
        shifts, peaks = _correlate(spectra, spectra[center:center+1], tables)
        raw = selected = shifts - shifts[center:center+1]
        retained = hnp.asarray(np.ones(count))
    else:
        shifts, peaks = _pairwise(spectra, tables, pairs)
        with stage("TranSync" if cao.transync.enabled else "Pair synchronization"):
            raw, selected, retained = synchronize(shifts, pairs, count, cao.transync)

    # Inverse propagation of a pupil tile reverses the sign of a phase ramp.
    scale = hnp.asarray(calibration["scale"]) * (-1 if pupil else 1)
    response = hnp.asarray(matrix)

    def coefficients(pixels):
        slopes = pixels * scale
        slopes = slopes - hnp.sum(slopes, axis=0, keepdims=True) / count
        return (slopes.reshape((1, 2 * count)) @ response)[0]

    fit = coefficients(selected)
    if diagnostics is not None:
        diagnostics.update(cao_shifts=shifts, cao_correlation_peaks=peaks,
                           cao_coefficients_unfiltered=fit if selected is raw else coefficients(raw),
                           cao_pair_retained=retained, cao_pair_residuals=residuals(shifts, selected, pairs))
    return fit
