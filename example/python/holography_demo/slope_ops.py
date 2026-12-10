# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Array computations for Shack–Hartmann slope recovery and Zernike fitting."""

from itertools import combinations, islice

import holoflow as hf
import numpy as np
from holoflow._ops import _finish_slope_recipe, _slope_constants


def _phase_correlation(moving, reference):
    power = moving * hf.conj(reference)
    magnitude = hf.abs(power)
    valid = hf.greater(magnitude, 1e-12)
    denominator = hf.where(valid, magnitude, hf.asarray(1.0))
    zero = hf.asarray(0.0).astype(hf.complex64)
    return hf.real(hf.fft.ifft2(hf.where(valid, power / denominator, zero)))


def _peak_shifts(maps, coordinates):
    count, height, width = maps.shape
    shape = (count, height * width)
    flat = maps.reshape(shape, copy=False)
    peak = hf.argmax(flat, axis=-1, keepdims=True)
    center = hf.take_along_axis(flat, peak, axis=-1)
    twice_center = center * 2.0

    def refine(coordinate, dy, dx):
        def neighbor(sign):
            shifted = hf.roll(maps, (sign * dy, sign * dx), axis=(-2, -1))
            return hf.take_along_axis(shifted.reshape(shape, copy=False), peak, axis=-1)

        minus, plus = neighbor(1), neighbor(-1)
        denominator = minus - twice_center + plus
        valid = hf.greater(hf.abs(denominator), 1e-9)
        safe = hf.where(valid, denominator, hf.asarray(1.0))
        delta = hf.where(valid, ((minus - plus) * 0.5) / safe, hf.asarray(0.0))
        return hf.take(coordinate, peak, axis=0) + delta

    x, y = coordinates
    return hf.concatenate((refine(x, 0, 1), refine(y, 1, 0)), axis=1)


def phase_correlated_slopes(x, wavelength, dx, dy, z, subaperture_height, subaperture_width,
                            stride_y, stride_x, *, mode="full_pairwise", correlation_roi=None,
                            skip_subapertures_outside_pupil=True, output_xcorr_maps=False,
                            pair_batch_size=256, output_pair_shifts=False):
    kind = "ShackHartmannSlopes"
    params = {
        "lambda": wavelength, "dx": dx, "dy": dy, "z": z, "mode": mode,
        "subaperture_height": subaperture_height, "subaperture_width": subaperture_width,
        "stride_y": stride_y, "stride_x": stride_x,
        "correlation_roi": (dict(angle=0.0, cx=0.5, cy=0.5, rx=0.9, ry=0.9)
                            if correlation_roi is None else correlation_roi),
        "skip_subapertures_outside_pupil": skip_subapertures_outside_pupil,
        "output_xcorr_maps": output_xcorr_maps, "pair_batch_size": pair_batch_size,
        "output_pair_shifts": output_pair_shifts,
    }
    cal = _slope_constants(kind, x, params)
    _, sy, sx, height, width = x.shape
    count, active = sy * sx, cal["active"]
    first = x.reshape((count, height, width), copy=not cal["packed"])
    indices = hf.asarray(active, dtype=hf.uint32)
    images = hf.take(first, indices) if mode == "full_pairwise" else first

    mask = hf.asarray(np.reshape(cal["mask"], (height, width)), dtype=hf.uint8)
    taper = hf.asarray(np.reshape(cal["taper"], (height, width)))
    zero = hf.asarray(0.0)
    masked = hf.where(mask, images, zero)
    average = hf.sum(masked, axis=(-2, -1), keepdims=True) / max(cal["roi_count"], 1)
    spectra = hf.fft.fft2(hf.where(mask, (images - average) * taper, zero))

    def signed(coordinate, size):
        return hf.asarray(np.where(coordinate < (size + 1) // 2, coordinate, coordinate - size).ravel())

    y, x_pixels = np.indices((height, width))
    coordinates = signed(x_pixels, width), signed(y, height)
    scale = hf.asarray(cal["scale"])

    if mode == "single_reference":
        center = hf.asarray([(sy // 2) * sx + sx // 2], dtype=hf.uint32)
        maps = _phase_correlation(spectra, hf.take(spectra, center))
        shifts = _peak_shifts(maps, coordinates)
        scaled = (shifts - hf.take(shifts, center)) * scale
        mean = hf.mean(hf.take(scaled, indices), axis=0, keepdims=True)
        pupil = np.zeros((count, 1), dtype=np.uint8)
        pupil[active] = 1
        slopes = hf.where(hf.asarray(pupil, dtype=hf.uint8), scaled - mean, hf.asarray(0.0))
    else:
        n = len(active)
        accum = hf.asarray(np.zeros((n, 2)))
        negative = hf.asarray(-1.0)
        pairs = combinations(range(n), 2)
        shift_batches = []
        while batch := list(islice(pairs, pair_batch_size)):
            source, dest = (hf.asarray(indexes, dtype=hf.uint32) for indexes in zip(*batch))
            maps = _phase_correlation(hf.take(spectra, source), hf.take(spectra, dest))
            shifts = _peak_shifts(maps, coordinates) * scale
            # Each edge contributes with opposite signs at its two endpoints.
            accum = hf.add_at(accum, source, shifts)
            accum = hf.add_at(accum, dest, shifts * negative)
            if output_pair_shifts:
                shift_batches.append(shifts)
        recovered = accum / n
        gauged = recovered - hf.mean(recovered, axis=0, keepdims=True)
        slopes = hf.add_at(hf.asarray(np.zeros((count, 2))), indices, gauged)

    outputs = [(slopes, (1, sy, sx, 2))]
    if output_pair_shifts:
        edges = shift_batches[0] if len(shift_batches) == 1 else hf.concatenate(shift_batches)
        outputs.append((edges, (1, n * (n - 1) // 2, 2)))
    if output_xcorr_maps:
        outputs.append((maps, x.shape))
    return _finish_slope_recipe(kind, params, cal, first, outputs)


def fit_zernike(x, indexes, wavelength, dx, dy, subaperture_height, subaperture_width,
                stride_y, stride_x, *, skip_subapertures_outside_pupil=True):
    kind = "ZernikeFromSlopes"
    params = {
        "indexes": list(indexes), "lambda": wavelength, "dx": dx, "dy": dy, "ny": 1, "nx": 1,
        "subaperture_height": subaperture_height, "subaperture_width": subaperture_width,
        "stride_y": stride_y, "stride_x": stride_x,
        "skip_subapertures_outside_pupil": skip_subapertures_outside_pupil,
    }
    cal = _slope_constants(kind, x, params)
    _, sy, sx, _ = x.shape
    first = x.reshape((sy * sx, 2), copy=not cal["packed"])
    slopes = first.to("device") if x.device == "host" else first
    samples = hf.take(slopes, hf.asarray(cal["active"], dtype=hf.uint32))
    n, m = len(cal["positions"]), samples.shape[0] * 2
    k = len(indexes)
    if n:
        derivatives = hf.asarray(np.reshape(cal["derivatives"], (n, m)))
        rhs = derivatives @ samples.reshape((m, 1), copy=False)
        # The centered derivative Gram matrix includes the diagonal ridge term.
        gram = hf.asarray(np.reshape(cal["gram"], (n, n)))
        solution = hf.linalg.solve(gram, rhs.reshape((n,), copy=False),
                                   pivot_tolerance=1e-12, zero_on_singular=True)
        radians = solution * cal["radians_per_meter"]
        order = np.full(k, n, dtype=np.uint32)
        order[cal["positions"]] = np.arange(n)
        coefficients = hf.take(hf.concatenate((radians, hf.asarray(0.0))),
                               hf.asarray(order, dtype=hf.uint32))
    else:
        # The zero-only fit still emits once per input.
        value = hf.take(samples.reshape((m,), copy=False), hf.asarray([0], dtype=hf.uint32))
        coefficients = hf.where(hf.asarray([0], dtype=hf.uint8), value.reshape((1,), copy=False),
                                hf.asarray(np.zeros(k)))
    if x.device == "host":
        coefficients = coefficients.to("host")
    return _finish_slope_recipe(kind, params, cal, first, [(coefficients, (1, 1, k))])
