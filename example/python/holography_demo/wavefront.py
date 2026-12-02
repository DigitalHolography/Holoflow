# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Shack–Hartmann sensor reconstruction and wavefront fitting."""

from collections import deque
from dataclasses import replace
from functools import lru_cache
from math import factorial

import numpy as np

from .numerics import _angular_kernel, lens, pca_sum, power_spectrum, reject_fast, svd_filter, temporal_fft
from .scientific import fast_mask, frequency_mask


def sensor_images(frames, config):
    shape = frames.shape[-2:]
    fast = config.pipeline == "fast"
    space = replace(config.space, padding=(0, 0), output_kernel=False)
    settings = config.aberration
    gy, gx = (5, 5) if fast else settings.grid_yx
    h, w = shape[0] // gy, shape[1] // gx
    if min(h, w) < 1:
        raise ValueError("Shack–Hartmann grid exceeds the image dimensions")
    y0, x0 = (shape[0] - gy * h) // 2, (shape[1] - gx * w) // 2
    if space.method == "fresnel":
        frames = frames * lens(shape, space)
    elif space.method == "angular_spectrum":
        frames = np.fft.fft2(frames.astype(np.complex64, copy=False)) * _angular_kernel(shape, space)
        frames = np.fft.fftshift(frames[:, y0:y0 + gy*h, x0:x0 + gx*w], axes=(-2, -1))
        y0 = x0 = 0
    else:
        raise ValueError("Shack–Hartmann needs Fresnel or angular spectrum propagation")
    output = np.empty((gy, gx, h, w), dtype=np.float32)
    for y, x in np.ndindex(gy, gx):
        tile = frames[:, y0 + y*h:y0 + (y+1)*h, x0 + x*w:x0 + (x+1)*w]
        if space.method == "angular_spectrum":
            tile = np.fft.ifft2(np.fft.ifftshift(tile, axes=(-2, -1)))
        if not fast and settings.image != "pca_sum" and settings.svd_filter > 0:
            values = replace(config.svd, threshold=settings.svd_filter, reject=0, remove_dc=False,
                             remove_spatial_dc=False, local_window=None, mode="number_of_values",
                             remove_nyquist=False, inverse_selection=False)
            tile = svd_filter(tile, values, regularization=settings.svd_regularization)
        if space.method == "fresnel":
            tile = np.fft.fftshift(np.fft.fft2(tile), axes=(-2, -1))
        if (fast and config.time.method == "pca") or (not fast and settings.image == "pca_sum"):
            bounds = ((config.time.component_begin, config.time.component_end)
                      if fast else settings.pca_range)
            output[y, x] = pca_sum(tile, bounds)
        else:
            if fast:
                tile = reject_fast(tile, config.svd.reject)
                mask = fast_mask(len(tile), config.time.frequency_ranges)
                power = power_spectrum(tile)
            else:
                rate = config.input.sampling_hz / config.input.frame_step
                mask = frequency_mask(len(tile), rate, config.time.band_hz)
                spectrum = np.fft.fft(tile, axis=0) if space.method == "fresnel" else temporal_fft(tile)
                power = np.abs(spectrum)**2
            if fast:
                output[y, x] = power[mask].sum(axis=0)
            else:
                output[y, x] = power[mask].mean(axis=0) if mask.any() else np.nan
    return output


def _peaks(stack):
    n, h, w = stack.shape
    if min(h, w) < 3:
        return np.full((n, 2), np.nan)
    loc = np.argmax(stack.reshape(n, -1), axis=1)
    y, x = np.clip(loc // w, 1, h - 2), np.clip(loc % w, 1, w - 2)
    indices = np.arange(n)
    central = stack[indices, y, x]
    a, b = stack[indices, y-1, x], stack[indices, y+1, x]
    dy = y + 0.5 * (a - b) / (a + b - 2 * central + 1e-12) - h // 2
    a, b = stack[indices, y, x-1], stack[indices, y, x+1]
    dx = x + 0.5 * (a - b) / (a + b - 2 * central + 1e-12) - w // 2
    return np.column_stack((dy, dx))


def displacements(images, threshold, max_shift, deviations, *, pairwise=True):
    gy, gx, height, width = images.shape
    grid_y, grid_x = np.meshgrid(np.linspace(-1, 1, gy), np.linspace(-1, 1, gx), indexing="ij")
    active = np.flatnonzero((grid_y**2 + grid_x**2 <= threshold).ravel())
    count = gy * gx
    shifts = np.full((count, 2), np.nan, dtype=np.float32)
    pairs = np.full((count, count, 2), np.nan, dtype=np.float32)
    if len(active) >= (2 if pairwise else 1):
        center = (active[np.argmin((active // gx - gy // 2)**2 + (active % gx - gx // 2)**2)]
                  if pairwise else (gy // 2) * gx + gx // 2)
        stack = images.reshape(count, height, width)[active]
        spectrum = np.fft.fft2(stack - stack.mean(axis=(-2, -1), keepdims=True))
        reference = images[gy // 2, gx // 2]
        references = spectrum if pairwise else np.fft.fft2(reference - reference.mean())[None]
        for i, transform in zip(active if pairwise else (center,), references):
            cross = spectrum * transform.conj()
            corr = np.abs(np.fft.fftshift(np.fft.ifft2(cross / (np.abs(cross) + 1e-12)), axes=(-2, -1)))
            measured = _peaks(corr)
            valid = np.all(np.isfinite(measured) & (np.abs(measured) <= 2 * max_shift), axis=1)
            valid &= active != i
            pairs[i, active[valid]] = measured[valid]
        if pairwise:
            edge = np.isfinite(pairs[..., 0])
            weights = (edge | edge.T).astype(np.float64)
            signed = np.nan_to_num(pairs) - np.nan_to_num(pairs.transpose(1, 0, 2))
            signed[edge & edge.T] *= 0.5
            ids = active[active != center]
            system = np.diag(weights[ids].sum(axis=1) + 1e-12) - weights[np.ix_(ids, ids)]
            shifts[ids] = np.linalg.solve(system, -signed[ids].sum(axis=1))
        else:
            shifts[active] = measured
        if pairwise:
            shifts[center] = 0
        values = shifts[np.isfinite(shifts[:, 0])]
        if len(values):
            outlier = (np.abs(shifts - values.mean(axis=0)) > deviations * (values.std(axis=0) + 1e-12))
            shifts[np.any(outlier | (np.abs(shifts) > max_shift), axis=1)] = np.nan
    return shifts.reshape(gy, gx, 2), pairs.reshape(gy, gx, gy, gx, 2)


# The reference's mode ordering is explicit because it differs from the native CAO demo.
_ORDERS = ((0, 0), (1, 1), (1, -1), (2, 0), (2, -2), (2, 2), (3, -1), (3, 1),
           (3, -3), (3, 3), (4, 0), (4, 2), (4, -2), (4, 4), (4, -4),
           (5, 1), (5, -1), (5, 3), (5, -3), (5, 5), (5, -5))


@lru_cache(maxsize=24)
def _basis(shape, modes):
    ny, nx = shape
    scale = min(shape)
    y, x = np.meshgrid(np.linspace(-ny / scale, ny / scale, ny),
                       np.linspace(-nx / scale, nx / scale, nx), indexing="ij")
    radius, angle = np.hypot(y, x), np.arctan2(y, x)
    result = []
    for mode in modes:
        if not 1 <= mode <= len(_ORDERS):
            raise ValueError(f"Unsupported aberration mode index: {mode}")
        order, angular = _ORDERS[mode - 1]
        m = abs(angular)
        polynomial = sum((-1)**k * factorial(order - k) /
                         (factorial(k) * factorial((order + m) // 2 - k) * factorial((order - m) // 2 - k)) *
                         radius**(order - 2*k) for k in range((order - m) // 2 + 1))
        orientation = np.sin(m * angle) if angular < 0 else np.cos(m * angle)
        plane = np.sqrt((order + 1) * (2 if m else 1)) * polynomial * orientation
        result.append(np.where(radius <= 2, plane, np.nan))
    return np.asarray(result)


@lru_cache(maxsize=32)
def _gradients(shape, grid, modes, pitch, wavelength):
    basis = _basis(shape, modes)
    gy, gx = grid
    h, w = shape[0] // gy, shape[1] // gx
    gradient = np.gradient(basis, *pitch, axis=(-2, -1))
    result = np.empty((gy, gx, 2, len(modes)))
    for y, x in np.ndindex(gy, gx):
        for axis in (0, 1):
            tile = gradient[axis][:, y*h:(y+1)*h, x*w:(x+1)*w]
            count = np.isfinite(tile).sum(axis=(-2, -1))
            result[y, x, axis] = np.divide(np.nansum(tile, axis=(-2, -1)), count,
                                            out=np.full(len(modes), np.nan), where=count > 0)
    return result * (wavelength / (2 * np.pi))


def _render_phase(phase, shifts):
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    height, width = phase.shape
    rows, columns = shifts.shape[:2]
    canvas = FigureCanvasAgg(Figure(figsize=(8, 8), dpi=300, facecolor="white"))
    axes = canvas.figure.add_axes([0, 0, 1, 1])
    palette = colormaps["twilight"].with_extremes(bad="white")
    axes.imshow(np.ma.masked_invalid(phase % (2 * np.pi)), origin="lower", extent=(0, width, 0, height),
                cmap=palette, vmin=0, vmax=2 * np.pi, interpolation="nearest")
    y = (np.arange(rows) + .5) * height / rows
    x = (np.arange(columns) + .5) * width / columns
    valid = np.all(np.isfinite(shifts), axis=-1)
    if valid.any():
        dy, dx = shifts[valid].T
        typical = np.percentile(np.hypot(dy, dx), 95) or 1
        factor = width / (2.5 * max(rows, columns) * typical)
        xx, yy = np.meshgrid(x, y)
        axes.quiver(xx[valid], yy[valid], factor * dx, factor * dy,
                    angles="xy", scale_units="xy", scale=1, color="white")
    axes.set_axis_off()
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def wavefront(images, shape, config, *, fixed=False, render=False):
    settings, space = config.aberration, config.space
    fast = config.pipeline == "fast"
    modes = (4, 5, 6) if fast else settings.zernike_modes
    pairwise = fast or settings.slope_mode == "full_pairwise"
    shifts, pairs = displacements(images, 1.5 if fast else settings.pupil_threshold,
                                  20 if fast else settings.max_shift_px,
                                  3 if fast else settings.deviation_threshold,
                                  pairwise=pairwise)
    grid = images.shape[:2]
    mosaic = images.transpose(0, 2, 1, 3).reshape((grid[0] * images.shape[2], grid[1] * images.shape[3]))
    outputs = {"shack_hartmann_sub_images": mosaic, "shack_hartmann_shifts": pairs if pairwise else shifts}
    if not fast and not settings.fit_zernike:
        return None, outputs
    pitch = space.pitch_yx
    rows = _gradients(shape, grid, modes, pitch, space.wavelength_m).reshape(-1, len(modes))
    if space.method == "angular_spectrum":
        scale = np.asarray(pitch) * grid / space.distance_m
    else:
        scale = space.wavelength_m / (np.asarray(pitch) * (np.asarray(shape) // grid))
    slopes = (shifts * scale).ravel()
    valid = np.isfinite(slopes) & np.all(np.isfinite(rows), axis=1)
    coefs = np.full(len(modes), np.nan, np.float32)
    phase = None
    if valid.sum() >= len(modes):
        solution, _, rank, _ = np.linalg.lstsq(rows[valid], slopes[valid], rcond=None)
        if rank == len(modes):
            coefs = solution.astype(np.float32)
            phase = np.einsum("i,ihw->hw", coefs, _basis(shape, modes)).astype(np.float32)
            if space.method == "angular_spectrum":
                phase *= -1
    outputs["shack_hartmann_zernike_coefs"] = coefs
    outputs["shack_hartmann_wavefront_phase"] = phase if phase is not None else np.zeros(shape, np.float32)
    if render:
        outputs["shack_hartmann_wavefront_color_image"] = _render_phase(
            outputs["shack_hartmann_wavefront_phase"], shifts)
    if phase is None:
        return None, outputs
    if fixed and (4 not in modes or not np.isfinite(phase).all() or
                  abs(coefs[modes.index(4)]) > (1.5 if fast else settings.max_defocus_rad)):
        return None, outputs
    return phase, outputs


class SensorHistory:
    def __init__(self, windows):
        self._images = deque(maxlen=windows)

    def append(self, images):
        self._images.append(images)
        return np.add.reduce(self._images)
