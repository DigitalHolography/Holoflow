# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Array implementations for scientific profiles and diagnostic stages."""

from functools import lru_cache
from math import ceil, pi
import re

import numpy as np
from holoflow.scipy.ndimage import gaussian_filter
from holoflow.scipy.signal.windows import get_window

from .scientific import fresnel_coordinates, frequency_mask


@lru_cache(maxsize=32)
def lens(shape, space):
    y, x = fresnel_coordinates(shape, space.pitch_yx)
    return np.exp(1j * pi * (y[:, None] ** 2 + x[None, :] ** 2) /
                  (space.wavelength_m * space.distance_m)).astype(np.complex64)


@lru_cache(maxsize=32)
def lens_out(shape, space):
    fy, fx = (np.fft.fftshift(np.fft.fftfreq(n, p)) for n, p in zip(shape, space.pitch_yx))
    scale = space.wavelength_m * space.distance_m
    radius = fy[:, None] ** 2 + fx[None, :] ** 2
    return (np.exp(1j * (2 * pi * space.distance_m / space.wavelength_m + pi * scale * radius))
            / (1j * scale)).astype(np.complex64)


@lru_cache(maxsize=32)
def _angular_kernel(shape, space):
    y, x = ((np.arange(n) - round(n / 2)) / (n * p) for n, p in zip(shape, space.pitch_yx))
    k = space.wavelength_m
    with np.errstate(invalid="ignore"):
        radial = np.sqrt(1 - (k * y[:, None]) ** 2 - (k * x[None, :]) ** 2)
    return np.fft.fftshift(np.exp(2j * pi * space.distance_m / k * radial)).astype(np.complex64)


@lru_cache(maxsize=16)
def _sas_kernels(shape, space):
    k, z = space.wavelength_m, space.distance_m
    sy, sx = (2 * n for n in shape)
    dy, dx = space.pitch_yx
    cy, cx = k * np.fft.fftfreq(sy, dy)[:, None], k * np.fft.fftfreq(sx, dx)[None, :]
    rho = cx**2 + cy**2
    ty, tx = sy * dy / (2 * z) + abs(cy), sx * dx / (2 * z) + abs(cx)
    mask = ((rho <= 1) & (rho + (cx / tx) ** 2 <= 1) & (rho + (cy / ty) ** 2 <= 1))
    delta = -rho**2 / (2 * (1 + np.sqrt(np.maximum(1 - rho, 0))) ** 2)
    correction = (mask * np.exp(2j * pi * z / k * delta)).astype(np.complex64)
    y, x = (np.arange(sy) - sy // 2)[:, None], (np.arange(sx) - sx // 2)[None, :]
    chirp = np.exp(1j * pi / (k * z) * ((y * dy) ** 2 + (x * dx) ** 2)).astype(np.complex64)
    return correction, chirp


def _sas(frames, space):
    ny, nx = frames.shape[-2:]
    sy, sx = (ny + 1) // 2, (nx + 1) // 2
    correction, chirp = _sas_kernels((ny, nx), space)
    frames = np.pad(frames, ((0, 0), (sy, ny - sy), (sx, nx - sx)))
    axes = (-2, -1)
    spectrum = np.fft.fft2(np.fft.ifftshift(frames, axes=axes), norm="ortho")
    corrected = np.fft.fftshift(np.fft.ifft2(spectrum * correction, norm="ortho"), axes=axes)
    field = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(corrected * chirp, axes=axes), norm="ortho"), axes=axes)
    return np.ascontiguousarray(field[:, sy:sy + ny, sx:sx + nx])


def propagate(frames, space, phase=None, *, center=True, kernel=None):
    """Reconstruct complex fields using the configured propagation method."""
    frames = frames.astype(np.complex64, copy=False)
    method = space.method
    if method == "scalable_angular_spectrum":
        return _sas(frames, space)
    if method == "fresnel":
        frames = frames * (lens(frames.shape[-2:], space) if kernel is None else kernel)
    if phase is not None:
        frames = frames * correction(phase)
    if any(space.padding):
        frames = np.pad(frames, ((0, 0), *((n, n) for n in space.padding)))
    if method == "none":
        return frames
    if method == "angular_spectrum":
        spectrum = np.fft.fft2(frames, norm="ortho")
        return np.fft.ifft2(spectrum * _angular_kernel(frames.shape[-2:], space), norm="ortho")
    field = np.fft.fft2(frames, norm="ortho")
    if center or space.output_kernel:
        field = np.fft.fftshift(field, axes=(-2, -1))
    if space.output_kernel:
        field = field * lens_out(field.shape[-2:], space)
    return field


@lru_cache(maxsize=32)
def ellipse(shape, radius):
    height, width = shape
    y, x = np.indices(shape, dtype=np.float64)
    if radius <= 0:
        return np.zeros(shape, dtype=bool)
    radius = min(radius, 1)
    return ((y - height / 2) / (radius * height / 2)) ** 2 + (
            (x - width / 2) / (radius * width / 2)) ** 2 <= 1


def spatial_filter(frames, fraction):
    mask = ~ellipse(frames.shape[-2:], fraction)
    return np.fft.ifft2(np.fft.fft2(frames.astype(np.float32, copy=False)) * np.fft.fftshift(mask))


def correction(phase):
    return np.nan_to_num(np.exp(-1j * phase), nan=0).astype(np.complex64, copy=False)


def flatfield(image, sigma):
    background = gaussian_filter(image, sigma)
    return np.divide(image, background, out=np.zeros_like(image), where=background != 0)


def covariance(field):
    return field.reshape(len(field), -1).T


def eigenbasis(samples):
    return np.linalg.eigh(samples.conj().T @ samples)


def _rank(energy):
    positive = energy[energy > 0]
    if not len(positive):
        return 0
    p = positive / positive.sum()
    return float(np.exp(-np.dot(p, np.log(p))))


def rank_multiplier(bound):
    match = re.fullmatch(r"\s*(?:([+\d.eE-]+)\s*\*\s*)?[\"']?effective[ _]rank[\"']?\s*", bound)
    if match is None:
        raise ValueError(f"Invalid PCA effective rank expression: {bound!r}")
    multiplier = float(match[1] or 1)
    if not np.isfinite(multiplier) or multiplier < 0:
        raise ValueError("PCA rank multiplier must be finite and nonnegative")
    return multiplier


def project(field, bounds=None):
    samples = covariance(field)
    values, vectors = eigenbasis(samples)
    if bounds is not None:
        rank = _rank(values) if any(isinstance(bound, str) for bound in bounds) else 0
        begin, end = (min(len(field), ceil(rank_multiplier(bound) * rank)) if isinstance(bound, str)
                      else bound for bound in bounds)
        if not 0 <= begin <= end <= len(field):
            raise ValueError("PCA interval must fit the supplied frames")
        vectors = vectors[:, begin:end]
    return (samples @ vectors).T.reshape((-1, *field.shape[-2:]))


def pca_sum(field, bounds):
    return np.abs(project(field, bounds)).sum(axis=0, dtype=np.float32)


def pca_packet_mean(field, window, bounds):
    count = len(field) // window
    if not count:
        raise ValueError("PCA window exceeds the supplied frames")
    total = np.zeros(field.shape[-2:], dtype=np.float32)
    for offset in range(0, count * window, window):
        total += pca_sum(field[offset:offset + window], bounds)
    return total / count


def reject_fast(field, count):
    if not count:
        return field
    samples = covariance(field)
    _, basis = eigenbasis(samples)
    basis = basis[:, -count:] if count > 0 else basis[:, :-count]
    return (samples - (samples @ basis) @ basis.conj().T).T.reshape(field.shape)


def _local_starts(length, window, stride):
    last = length - window
    return sorted(set(range(0, last + 1, stride)) | {last})


def local_svd(field, settings):
    size, stride, count = settings.local_window, settings.local_stride, settings.local_reject
    height, width = field.shape[-2:]
    if size > min(height, width):
        raise ValueError("svd.local_window exceeds the image dimensions")
    if settings.remove_dc:
        field = field - field.mean(axis=0)
    if not count:
        return field
    result = np.zeros_like(field)
    count = min(count, len(field), size * size)
    if count == min(len(field), size * size):
        return result
    weights = np.zeros((height, width), dtype=np.float32)
    for y in _local_starts(height, size, stride):
        for x in _local_starts(width, size, stride):
            area = np.s_[:, y:y + size, x:x + size]
            result[area] += reject_fast(field[area], count)
            weights[area[1:]] += 1
    return result / weights


def svd_filter(field, settings, *, diagnostics=None, regularization=0):
    if settings.local_window is not None:
        return local_svd(field, settings)
    remove_dc = settings.remove_dc and settings.threshold >= 0
    remove_spatial = settings.remove_spatial_dc and settings.threshold >= 0
    if remove_dc:
        dc = field.mean(axis=0)
        field = field - dc
    if remove_spatial:
        spatial_dc = field.mean(axis=(-2, -1))
        field = field - spatial_dc[:, None, None]
    if diagnostics is not None:
        diagnostics["svd_dc"] = np.abs(dc) if remove_dc else np.zeros(field.shape[-2:], dtype=np.float32)
        if remove_spatial:
            diagnostics["svd_dc_spatial"] = np.abs(spatial_dc)
    signed = settings.reject
    if not signed and diagnostics is None and not settings.remove_nyquist and not settings.inverse_selection and (
            settings.threshold < 0 or settings.mode == "number_of_values" and settings.threshold == 0):
        return field
    samples = covariance(field)
    cov = samples.conj().T @ samples
    if regularization:
        cov.flat[::len(cov) + 1] += regularization
    values, basis = np.linalg.eigh(cov)
    values, basis = values[::-1], basis[:, ::-1]
    size = len(values)
    energy = np.maximum(values, 0)
    mode, threshold = settings.mode, settings.threshold
    if signed:
        remove = np.arange(size) < signed if signed > 0 else np.arange(size) >= size + signed
    elif threshold < 0:
        remove = np.zeros(size, dtype=bool)
    elif mode == "amplitude_threshold":
        remove = values > threshold
    else:
        count = int(threshold)
        if mode in ("effective_rank", "participation_ratio", "energy_fraction"):
            count = 0
            if energy.sum() > 0:
                p = energy / energy.sum()
                if mode == "effective_rank":
                    count = ceil(settings.effective_rank_multiplier * _rank(energy))
                elif mode == "participation_ratio":
                    count = ceil(settings.participation_ratio_multiplier / np.dot(p, p))
                else:
                    tolerance = size * np.finfo(values.dtype).eps
                    count = np.searchsorted(np.cumsum(p), settings.energy_fraction - tolerance) + 1
        remove = np.arange(size) < count
    eigen_power = None
    if settings.remove_nyquist or diagnostics is not None:
        eigen_power = abs(np.fft.fft(basis.conj(), axis=0, norm="ortho")) ** 2
    if settings.remove_nyquist and threshold >= 0:
        distance = (0.5 - np.abs(np.fft.fftfreq(size))) * size
        weights = np.exp(-0.5 * (distance / settings.nyquist_width_bins)**2)
        scores = weights @ eigen_power / eigen_power.sum(axis=0)
        remove |= scores >= settings.nyquist_energy_fraction
    if settings.inverse_selection and threshold >= 0:
        remove = ~remove
    if diagnostics is not None:
        diagnostics["svd_eigenvalues"] = values
        diagnostics["eigen_spectrogram"] = np.fft.fftshift(eigen_power, axes=0).T
        components = np.abs(samples @ basis)
        if settings.eigenvalue_weighting:
            components *= energy
        for name, mask in (("static", remove), ("dynamic", ~remove)):
            diagnostics[f"pc_sum_{name}"] = components[:, mask].sum(axis=1).reshape(field.shape[-2:])
    if not remove.any():
        return field
    rejected = basis[:, remove]
    return (samples - samples @ rejected @ rejected.conj().T).T.reshape(field.shape)


def temporal_fft(field):
    return np.fft.fft(field, axis=0, norm="ortho")


def power_spectrum(field, welch=None):
    if welch is None or not welch.enabled:
        return abs(temporal_fft(field)) ** 2
    count = welch.window_frames
    starts = range(0, len(field) - count + 1, welch.stride_frames)
    if not len(starts):
        raise ValueError("Welch window exceeds the supplied frames")
    weights = (np.ones(count) if welch.window is None else get_window(welch.window, count)).astype(np.float32)
    energy = np.mean(weights**2)
    if energy <= 0 or not np.isfinite(energy):
        raise ValueError("Welch taper energy must be positive")
    total = np.zeros((count, *field.shape[-2:]), dtype=np.float32)
    for begin in starts:
        total += abs(temporal_fft(field[begin:begin + count] * weights[:, None, None])) ** 2
    return total / (energy * len(starts))


def moments(power, sampling, mask, orders=(0, 1, 2)):
    frequencies = np.fft.fftfreq(len(power), 1 / sampling).astype(np.float32)[mask]
    selected = power[mask].reshape(len(frequencies), np.prod(power.shape[-2:]))
    weights = np.stack([frequencies**order for order in orders])
    return (weights @ selected).reshape((len(orders), *power.shape[-2:]))


def mean_band(power, rate, bounds):
    mask = frequency_mask(len(power), rate, bounds)
    return power[mask].mean(axis=0) if np.any(mask) else np.full(power.shape[-2:], np.nan, np.float32)


def cumulative_frequency(power, rate, threshold):
    length = len(power)
    folded = power[:length // 2 + 1].astype(np.float64, copy=True)
    pairs = (length - 1) // 2
    if pairs:
        folded[1:pairs + 1] += power[-1:-pairs - 1:-1]
    np.cumsum(folded, axis=0, out=folded)
    valid = np.all(np.isfinite(power) & (power >= 0), axis=0) & (folded[-1] > 0)
    return np.where(valid, np.argmax(folded >= threshold * folded[-1], axis=0) * (rate / length), 0)


def gaussian_width(power, rate):
    if len(power) < 5:
        raise ValueError("Gaussian width requires at least five bins")
    power = abs(power).astype(np.float64)
    spectrum = np.fft.fft(power, axis=0)
    first, second = abs(spectrum[1]), abs(spectrum[2])
    limit = 100 * np.finfo(np.float64).eps * spectrum[0].real
    valid = np.isfinite(first) & np.isfinite(second) & (first > second) & (second > limit) & (limit > 0)
    output = np.zeros(first.shape)
    output[valid] = (2 * np.sqrt(2 * np.log(2)) * rate / (pi * np.sqrt(6))
                     * np.sqrt(np.log(first[valid]) - np.log(second[valid])))
    return output
