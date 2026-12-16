# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Phase-correlation displacements and a calibrated, zero-mean slope fit."""

import json

import numpy as np

from ...runtime.bindings import load_holoflow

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
    return hnp.take(coordinates, peak) + hnp.where(valid, delta, 0.0)


def _correlate(moving, reference, tables):
    power = moving * hnp.conj(reference)
    magnitude = hnp.abs(power)
    valid = hnp.greater(magnitude, 1e-12)
    normalized = power / hnp.where(valid, magnitude, 1.0)
    maps = hnp.fft.ifft2(hnp.where(valid, normalized, 0.0)).astype(hnp.float32)
    return peak_shifts(maps, tables)


def _pairwise(spectra, tables, scale):
    # For the complete graph, the zero-mean Laplacian solution is the signed
    # edge sum divided by the active vertex count. Stream at most 256 pairs per FFT.
    n = spectra.shape[0]
    if n * (n - 1) // 2 > 2**32:
        raise ValueError("Too many subaperture pairs for uint32 edge indices")
    i, j = np.triu_indices(n, k=1)
    batches = []
    for start in range(0, len(i), 256):
        batch = slice(start, start + 256)
        a = hnp.take(spectra, hnp.asarray(i[batch], dtype=hnp.uint32))
        b = hnp.take(spectra, hnp.asarray(j[batch], dtype=hnp.uint32))
        batches.append(_correlate(a, b, tables) * scale)
    shifts = batches[0] if len(batches) == 1 else hnp.concatenate(batches)

    # Each row lists all other vertices in order, omitting the diagonal. Store
    # both endpoints of every edge once, keeping the index and sign tables O(n²).
    edges = np.empty((n, n - 1), dtype=np.uint32)
    signs = np.empty((n, n - 1, 1), dtype=np.float32)
    edges[i, j - 1] = edges[j, i] = np.arange(len(i), dtype=np.uint32)
    signs[i, j - 1] = 1
    signs[j, i] = -1
    incident = hnp.take(shifts, hnp.asarray(edges, dtype=hnp.uint32))
    return hnp.sum(incident * hnp.asarray(signs), axis=1) / n


def active_slopes(images, calibration, mode):
    """Measure only the subapertures used by the Zernike projection."""
    _, rows, cols, h, w = images.shape
    active = calibration["active"]
    count = len(active)
    tiles = hnp.take(images.reshape((rows * cols, h, w)), hnp.asarray(active, dtype=hnp.uint32))
    mask = hnp.asarray(calibration["mask"], dtype=hnp.uint8).reshape((h, w))
    taper = hnp.asarray(calibration["taper"]).reshape((h, w))
    masked = hnp.where(mask, tiles, 0.0)
    mean = hnp.sum(masked, axis=(-2, -1), keepdims=True) / max(calibration["roi_count"], 1)
    spectra = hnp.fft.fft2(hnp.where(mask, (tiles - mean) * taper, 0.0))
    scale = hnp.asarray(calibration["scale"])
    tables = _peak_tables(h, w)
    if mode == "single_reference":
        center = active.index((rows // 2) * cols + cols // 2)
        shifts = _correlate(spectra, spectra[center:center+1], tables)
        slopes = (shifts - shifts[center:center+1]) * scale
    else:
        slopes = _pairwise(spectra, tables, scale)
    return slopes - hnp.sum(slopes, axis=0, keepdims=True) / count


def fit_coefficients(images, config):
    """Calibrate once at trace time. All packet-dependent work stays on the GPU."""
    _, rows, cols, h, w = images.shape
    cao = config.pipeline.cao
    dy, dx = config.acquisition.pixel_pitch_m
    geometry = {
        "lambda": config.acquisition.wavelength_m, "dx": dx, "dy": dy,
        "subaperture_height": h, "subaperture_width": w, "stride_y": h, "stride_x": w,
        "skip_subapertures_outside_pupil": cao.skip_outside_pupil,
    }
    settings = dict(geometry, mode=cao.slope_mode, z=config.pipeline.propagation.distance_m,
                    correlation_roi=dict(cx=0.5, cy=0.5, rx=0.9, ry=0.9, angle=0.0))
    calibration = hf._ops._slope_constants("ShackHartmannSlopes", images, settings)
    active, projection = hf._native._zernike_projection(
        rows, cols, json.dumps(dict(geometry, indexes=cao.zernike_modes)))
    if active != calibration["active"]:
        raise ValueError("Inconsistent pupil geometry for the Zernike fit")
    slopes = active_slopes(images, calibration, cao.slope_mode)
    return (slopes.reshape((1, 2 * len(active))) @ hnp.asarray(projection))[0]
