# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Numerical products and reference state for the scientific profiles."""

from dataclasses import replace
from math import ceil

import numpy as np
from holoflow.scipy.ndimage import gaussian_filter, uniform_filter, zoom

from . import numerics as n
from .registration_ops import affine, reference_fft, shift_image, translation, warp_image
from .scientific import fast_mask, frequency_mask
from .wavefront import SensorHistory, sensor_images, wavefront


def lsci(frames, settings):
    frames = frames.astype(np.float64)
    mean = frames.mean(axis=0)
    second = np.square(frames).mean(axis=0)
    mean = uniform_filter(mean, settings.pixel_window, mode=settings.boundary, cval=settings.cval)
    second = uniform_filter(second, settings.pixel_window, mode=settings.boundary, cval=settings.cval**2)
    std = np.sqrt(np.maximum(second - mean**2, 0))
    ratio = std / np.maximum(mean, 1e-6)
    ratio = np.clip(ratio, *np.percentile(ratio, (1, 99)))
    return {"STD": std, "MEAN": mean, "RATIO": ratio}


def _named_moments(power, config, rate, *, fast=False):
    mask = (fast_mask(len(power), config.time.frequency_ranges) if fast else
            frequency_mask(len(power), rate, config.time.band_hz))
    return dict(zip(("moment0", "moment1", "moment2"), n.moments(power, rate, mask)))


def _bands(result, power, config, rate):
    names = []
    for k, (low, high) in enumerate(config.time.bands_hz):
        name = f"band_{k}_{low}_{high}"
        result[name] = n.mean_band(power, rate, (low, high))
        names.append(name)
    if names and config.pipeline == "default":
        first, last = result[names[0]], result[names[-1]]
        valid = np.isfinite(first) & np.isfinite(last) & (first != 0)
        result["band_ratio"] = np.divide(last, first, out=np.zeros_like(first), where=valid)


def _resize(image, shape, order=3):
    if image.shape[-2:] == shape:
        return image
    factors = tuple(new / old for new, old in zip(shape, image.shape[-2:]))
    return zoom(image, (1,) * (image.ndim - 2) + factors, order=order)


def _spectrogram(power, settings):
    lo, hi = settings.spectrogram_slice
    if (lo, hi) == (None, None):
        length = len(power)
        lo, hi = (int(length * fraction) for fraction in settings.spectrogram_frequency_fraction)
        selected = np.concatenate((power[:hi], power[length // 2 + lo:]))
    else:
        selected = power[lo:hi]
    size = settings.spectrogram_binning
    if size > 1:
        if len(selected) % size:
            raise ValueError("The selected spectrogram bins must be divisible by spectrogram_binning")
        selected = selected.reshape((-1, size, *power.shape[-2:])).mean(axis=1)
    if settings.spectrogram_shape is not None:
        selected = _resize(selected, settings.spectrogram_shape, order=settings.spectrogram_order)
    return selected


def _resize_products(maps):
    for key, image in maps.items():
        if image.ndim == 2 and not key.startswith("shack_hartmann"):
            maps[key] = _resize(image, (max(image.shape),) * 2)


def _range_scale(array, low=None, high=None):
    low = np.min(array) if low is None else low
    high = np.max(array) if high is None else high
    return np.clip((array - low) / (high - low), 0, 1) if high > low else np.clip(array, 0, 1)


def _rescale_channel(image, *, zero_mean=False):
    centered = image - (image.mean() if zero_mean else image.min())
    scale = abs(centered).max()
    return centered / scale if scale else centered


def _decorrelated_rgb(low, high):
    red, green = _rescale_channel(high), _rescale_channel(low)
    rgb = np.stack((red, green, green), axis=-1)
    pixels = rgb.reshape(-1, 3).astype(np.float64)
    means = pixels.mean(axis=0)
    centered = pixels - means
    covariance = centered.T @ centered / max(len(pixels) - 1, 1)
    deviations = np.sqrt(np.maximum(covariance.diagonal(), 0))
    divisor = np.where(deviations > 0, deviations, 1)
    values, vectors = np.linalg.eigh(covariance / np.outer(divisor, divisor))
    cutoff = 3 * np.finfo(np.float64).eps * max(values.max(), 1)
    factors = np.where(values > cutoff, 1 / np.sqrt(np.maximum(values, cutoff)), 0)
    transform = (vectors * factors) @ vectors.T
    return (((centered / divisor) @ transform) * deviations + means).reshape(rgb.shape)


def _lab_rgb(power, low, high):
    light = (100 * _rescale_channel(power) + 16) / 116
    a = 127 * _rescale_channel(high, zero_mean=True)
    b = 127 * _rescale_channel(low, zero_mean=True)
    xyz = np.stack((light + (a - .7 * b) / 500, light, light + .7 * b / 200), axis=-1)
    limit = 6 / 29
    xyz = np.where(xyz > limit, xyz**3, 3 * limit**2 * (xyz - 4 / 29))
    xyz *= (0.95047, 1, 1.08883)
    matrix = np.array(((3.2404542, -1.5371385, -.4985314), (-.9692660, 1.8760108, .0415560),
                       (.0556434, -.2040259, 1.0572252)))
    rgb = xyz @ matrix.T
    return np.clip(np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 0)**(1 / 2.4) - .055), 0, 1)


def _stretch(array, low, high):
    bins = np.floor(np.clip(array, 0, 1) * 65535 + 0.5).astype(np.int32)
    cdf = np.cumsum(np.bincount(bins.ravel(), minlength=65536)) / bins.size
    a = np.searchsorted(cdf, low, side="right") / 65535
    b = np.searchsorted(cdf, high, side="left") / 65535
    return _range_scale(array, a, b)


def _color_maps(result, power, config, rate):
    settings = config.doppler
    total = len(power)
    if settings.directional:
        first, last = (max(1, min(ceil(hz * total / rate), ceil(total / 2)))
                       for hz in settings.directional_band_hz)
        pos = power[first - 1:last].sum(axis=0)
        neg = power[total - last:total - first + 1].sum(axis=0)
        sigma = settings.directional_sigma_px
        denominator = gaussian_filter(pos + neg, sigma, mode="nearest", radius=ceil(2 * sigma))
        for name, image in (("positive", pos), ("negative", neg)):
            normalized = np.divide(image, denominator, where=denominator > 0, out=np.zeros_like(image))
            norm = normalized.sum()
            if norm > 0:
                normalized *= image.sum() / norm
            result[f"directional_Doppler_m0_{name}"] = normalized
    if settings.color:
        for name, limits in (("low", settings.color_low_hz), ("high", settings.color_high_hz)):
            start = max(1, min(int(limits[0] * total / rate + 0.5) + 1, ceil(total / 2)))
            end = max(1, min(int(limits[1] * total / rate + 0.5), ceil(total / 2)))
            image = np.sqrt(np.maximum(power[start - 1:end], 0)).sum(axis=0)
            width = max(config.postprocessing.flatfield_sigma_px, 20)
            blur = gaussian_filter(image, width, mode="nearest", radius=ceil(2 * width))
            result[f"_color_Doppler_{name}"] = np.divide(image, blur, where=blur > 0, out=np.zeros_like(image))


def _finish_colors(maps, settings):
    if settings.directional:
        pos, neg = (maps[f"directional_Doppler_m0_{key}"] for key in ("positive", "negative"))
        lo, hi = min(pos.min(), neg.min()), max(pos.max(), neg.max())
        pos, neg = _range_scale(pos, lo, hi), _range_scale(neg, lo, hi)
        difference = pos - neg
        saturation = 0.7 * _stretch(np.abs(difference), .6, .999)
        brightness = _stretch(_range_scale((pos + neg) / 2), .02, .998)
        hue = np.where(difference > 0, 1., .66)
        hue_rgb = np.clip(np.abs(((hue[..., None] + np.array([0, 2/3, 1/3])) % 1) * 6 - 3) - 1, 0, 1)
        rgb = brightness[..., None] * (1 - saturation[..., None] + saturation[..., None] * hue_rgb)
        maps["directional_Doppler_image"] = _range_scale(rgb * (difference != 0)[..., None])
    if settings.color:
        low, high = (maps.pop(f"_color_Doppler_{name}") for name in ("low", "high"))
        maps["color_Doppler_image"] = (_lab_rgb(maps["moment0"], low, high) if settings.color_lab
                                       else _decorrelated_rgb(low, high))
        maps["color_Doppler_low"] = _rescale_channel(low)
        maps["color_Doppler_high"] = _rescale_channel(high)


def _doppler(field, config, rate, wanted):
    result = {}
    settings = config.doppler
    sigma = config.postprocessing.flatfield_sigma_px
    diagnostics = result if any(key.startswith(("svd_", "pc_sum_", "eigen_spectrogram")) for key in wanted) else None
    cluttered = n.svd_filter(field, config.svd, diagnostics=diagnostics)
    power = n.power_spectrum(cluttered, config.welch)
    if settings.corner_compensation:
        mean = power[:, n.ellipse(power.shape[-2:], 1.2)].mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            power = power / mean[:, None, None]
    result.update(_named_moments(power, config, rate))
    result["moment0ff"] = n.flatfield(result["moment0"], sigma)
    result["spectrum_line"] = power.mean(axis=(-2, -1))
    _bands(result, power, config, rate)
    if config.pipeline != "default":
        return result
    if settings.cumulative_frequency or "cumsum" in wanted:
        result["cumsum"] = n.cumulative_frequency(power, rate, settings.cumsum_threshold)
    for k, (lo, hi) in enumerate(settings.moment_ranges_hz):
        mask = frequency_mask(len(power), rate, (lo, hi))
        m0, m1 = n.moments(power, rate, mask, orders=(0, 1))
        suffix = f"range_{k}_{lo}_{hi}"
        result.update({f"moment0_{suffix}": m0, f"moment1_{suffix}": m1,
                       f"moment0ff_{suffix}": n.flatfield(m0, sigma)})
    if settings.negative_entropy or "neg_spectral_entropy" in wanted:
        magnitude = abs(n.temporal_fft(cluttered))
        bins = abs(np.fft.fftfreq(len(magnitude), 1 / rate))
        low, high = config.time.band_hz
        selected = magnitude[(bins >= low) & (bins <= (high if high is not None else np.inf))]
        result["neg_spectral_entropy"] = (selected * np.log(np.where(selected > 0, selected, 1))).sum(axis=0)
    if settings.gaussian_width:
        source = field if config.gaussian_width_svd is None else n.svd_filter(field, config.gaussian_width_svd)
        width_power = n.power_spectrum(source)
        cutoff = settings.gaussian_width_filter_hz
        if cutoff > 0:
            bins = abs(np.fft.fftfreq(len(width_power), 1 / rate))
            response = np.zeros_like(bins)
            valid = bins > 0
            response[valid] = 1 / (1 + (cutoff / bins[valid])**(2 * settings.gaussian_width_filter_order))
            if settings.gaussian_width_max_hz is not None:
                response[bins >= settings.gaussian_width_max_hz] = 0
            width_power *= response[:, None, None]
        result["gaussian_width"] = n.gaussian_width(width_power, rate)
    if settings.pca:
        result["pca_sum"] = n.pca_packet_mean(field, settings.pca_window_frames, config.pca.index_range)
        if settings.pca_flatfield:
            result["pca_sum_ff"] = n.flatfield(result["pca_sum"], sigma)
    if "spectrograms" in wanted or "averaged_spectrogram" in wanted:
        result["_spectrogram"] = power
    _color_maps(result, power, config, rate)
    return result


def _central_pad(frames, target):
    pad = [((new - old) // 2, (new - old + 1) // 2) for new, old in zip(target, frames.shape[-2:])]
    return np.pad(frames, ((0, 0), *pad))


def _quadrants(raw, config, phase):
    h, w = raw.shape[-2:]
    if min(h, w) < 2:
        raise ValueError("Split apertures require at least two pixels along each axis")
    space = replace(config.space, padding=(0, 0))
    ny, nx = (h + 1) // 2, (w + 1) // 2
    kernel = n.lens((h, w), space) if space.method == "fresnel" else 1
    field = raw * kernel
    if phase is not None:
        field *= n.correction(phase)
    for name in ("NW", "NE", "SW", "SE"):
        ys = (0, h // 2) if name[0] == "N" else (h // 2, h)
        xs = (0, w // 2) if name[1] == "W" else (w // 2, w)
        tile = field[:, ys[0]:ys[1], xs[0]:xs[1]]
        if space.method == "fresnel":
            image = np.fft.fftshift(np.fft.fft2(tile, s=(ny, nx), axes=(-2, -1), norm="ortho"), axes=(-2, -1))
            dy, dx = space.pitch_yx
            y0, x0 = (sum(ys) - ny / 2) * dy / 2, (sum(xs) - nx / 2) * dx / 2
            fy, fx = (np.fft.fftshift(np.fft.fftfreq(length, pitch))
                      for length, pitch in ((ny, dy), (nx, dx)))
            image *= np.exp(-2j * np.pi * (fy[:, None] * y0 + fx[None, :] * x0)).astype(np.complex64)
            if space.output_kernel:
                image *= n.lens_out((ny, nx), space)
        else:
            image = n.propagate(_central_pad(tile, (ny, nx)), space)
        yield name, n.svd_filter(image, config.svd)


def _split(raw, config, rate, phase):
    full = n.propagate(raw, config.space, phase)
    power = n.power_spectrum(n.svd_filter(full, config.svd))
    result = _named_moments(power, config, rate)
    sigma = config.postprocessing.flatfield_sigma_px
    result["moment0ff"] = n.flatfield(result["moment0"], sigma)
    _bands(result, power, config, rate)
    mask = frequency_mask(len(full), rate, config.time.band_hz)
    spectra = {}
    fields = dict(_quadrants(raw, config, phase))
    for name, field in fields.items():
        spectrum = n.temporal_fft(field)
        spectra[name] = spectrum
        m0, m1 = n.moments(abs(spectrum)**2, rate, mask, orders=(0, 1))
        result.update({f"{name}_moment0": m0, f"{name}_moment1": m1,
                       f"{name}_moment0ff": n.flatfield(m0, sigma)})
    total = sum(result[f"{name}_moment0"] for name in fields)
    result["QSum_moment0"] = total
    result["J0_moment0"] = total - _resize(result["moment0"], total.shape)
    for a, b in (("NW", "SE"), ("NE", "SW")):
        cross = fields[a] * fields[b].conj()
        pairs = (("Hconj", n.temporal_fft(cross)), ("SHconj", spectra[a] * spectra[b].conj()))
        for suffix, spectrum in pairs:
            prefix = f"{a}x{b}__{suffix}"
            amplitude = abs(spectrum)
            result[f"{prefix}_moment0_HF"] = amplitude[mask].sum(axis=0)
            result[f"{prefix}_moment0_HF_phi"] = np.angle(spectrum[mask]).sum(axis=0)
            for k, band in enumerate(config.time.bands_hz):
                selected = frequency_mask(len(full), rate, band)
                result[f"{prefix}_moment0_LF_{k}"] = amplitude[selected].sum(axis=0)
        projected = abs(n.project(cross - cross.mean(axis=0)))
        for k, (lo, hi) in enumerate(config.pca.split_ranges):
            result[f"{a}x{b}__Hconj_PCA_{k}"] = projected[lo:hi].mean(axis=0)
    return result


class ProfileProcessor:
    """Keep reference images, sensor history, and global summaries scoped to one run."""

    def __init__(self, config, read_frames):
        self.config = config
        self.read_frames = read_frames
        self.rate = (config.input.sampling_hz or 1) / config.input.frame_step
        self.static = {}
        self.phase = None
        self.reference = {}
        self.reference_ready = False
        self.ecc_reference = None
        self.ecc_background = {}
        self.history = SensorHistory(config.aberration.history_windows)
        self.spectral_sum = None
        self.wanted = set(config.output.products)
        if config.registration.enabled:
            self.wanted.add(config.registration.image)

    def _raw(self, frames):
        settings = self.config.spatial_filter
        return n.spatial_filter(frames, settings.low_fraction) if settings.enabled else frames

    def _initialize(self, frames):
        cfg = self.config
        if cfg.aberration.mode == "fixed":
            if cfg.pipeline == "fast":
                count = cfg.temporal_frames
                sensor = np.add.reduce([sensor_images(frames[i:i + count], cfg)
                                        for i in range(0, len(frames), count)]) / cfg.time.accumulation
            else:
                start = cfg.aberration.reference_start
                count = cfg.aberration.reference_frames
                first = cfg.input.start_frame if start is None else start
                reference = frames if start is None and (count is None or count == len(frames)) else self._raw(
                    self.read_frames(first, count or len(frames)))
                sensor = sensor_images(reference, cfg)
            render = cfg.aberration.render_wavefront or "shack_hartmann_autofocus_wavefront_color_image" in self.wanted
            self.phase, diagnostics = wavefront(sensor, frames.shape[-2:], cfg, fixed=True, render=render and cfg.pipeline != "fast")
            if cfg.pipeline != "fast":
                self.static.update({name.replace("shack_hartmann_", "shack_hartmann_autofocus_"): item
                                    for name, item in diagnostics.items()})
        reg = cfg.registration
        if reg.enabled and cfg.pipeline not in ("fast", "pca_accumulation", "lsci") and (
                reg.reference_start is not None or reg.reference_frames is not None):
            first = cfg.input.start_frame if reg.reference_start is None else reg.reference_start
            raw = self._raw(self.read_frames(first, reg.reference_frames or len(frames)))
            phase = self.phase
            if cfg.aberration.mode in ("per_window", "sliding"):
                phase, _ = wavefront(sensor_images(raw, cfg), raw.shape[-2:], cfg)
            self._set_reference(self._products(raw, phase))

    def _products(self, frames, phase):
        cfg = self.config
        sigma = cfg.postprocessing.flatfield_sigma_px
        if cfg.pipeline == "lsci":
            return lsci(frames, cfg.lsci)
        if cfg.pipeline == "split_apertures":
            return _split(frames, cfg, self.rate, phase)
        field = n.propagate(frames, cfg.space, phase, center=cfg.pipeline != "fast")
        if cfg.pipeline not in ("fast", "pca_accumulation"):
            return _doppler(field, cfg, self.rate, self.wanted)
        count = cfg.temporal_frames
        if cfg.time.method == "pca":
            bounds = ((cfg.time.component_begin, cfg.time.component_end)
                      if cfg.pipeline == "fast" else cfg.pca.index_range)
            image = n.pca_packet_mean(field, count, bounds)
            maps = {"pca_sum": image}
            primary, flat = "pca_sum", "pca_sum_ff"
        else:
            power = np.zeros((count, *field.shape[-2:]), dtype=np.float32)
            for i in range(0, len(field), count):
                packet = n.reject_fast(field[i:i + count], cfg.svd.reject)
                power += n.power_spectrum(packet)
            maps = _named_moments(power / cfg.time.accumulation, cfg, self.rate, fast=True)
            primary, flat = "moment0", "moment0ff"
        if cfg.pipeline == "fast":
            maps = {key: np.fft.fftshift(image) for key, image in maps.items()}
        maps[flat] = n.flatfield(maps[primary], sigma)
        return maps

    def _registration_key(self, maps):
        return {"lsci": "RATIO", "pca_accumulation": "pca_sum_ff"}.get(self.config.pipeline,
                 self.config.registration.image if self.config.registration.image in maps else
                 "pca_sum_ff" if "pca_sum_ff" in maps else "moment0ff")

    def _set_reference(self, maps):
        radius = self.config.registration.radius
        key = self._registration_key(maps)
        self.reference[key] = reference_fft(maps[key], radius)
        self.reference_ready = True

    def _register(self, maps):
        settings = self.config.registration
        key = self._registration_key(maps)
        if not self.reference_ready:
            self._set_reference(maps)
            shift = (0.0, 0.0)
        else:
            shift = translation(self.reference[key], maps[key], settings.radius, settings.subpixel)
            shape = maps[key].shape
            for name, image in maps.items():
                if image.ndim < 2 or name.startswith("shack_hartmann") or (image.ndim > 2 and name != "_spectrogram"):
                    continue
                if image.shape[-2:] == shape:
                    applied = shift
                else:
                    applied = tuple(value * new / old for value, new, old in zip(shift, image.shape[-2:], shape))
                maps[name] = shift_image(image, applied, settings.subpixel)
        if self.config.pipeline != "fast":
            maps["registration"] = np.asarray(shift, dtype=np.float32)

    def process(self, frames, index):
        config = self.config
        raw = self._raw(frames)
        if index == 0:
            self._initialize(raw)
        phase = self.phase
        diagnostics = {}
        if config.aberration.mode in ("per_window", "sliding"):
            sensor = sensor_images(raw, config)
            if config.aberration.mode == "sliding":
                sensor = self.history.append(sensor)
            render = config.aberration.render_wavefront or "shack_hartmann_wavefront_color_image" in self.wanted
            phase, diagnostics = wavefront(sensor, raw.shape[-2:], config, render=render)
        maps = self._products(raw, phase)
        if config.registration.enabled and config.pipeline != "lsci":
            self._register(maps)
        if config.registration.ecc:
            key = self._registration_key(maps)
            if index == 0:
                self.ecc_reference = maps[key].copy()
                self.ecc_background = {name: image.mean() for name, image in maps.items() if image.ndim == 2}
            matrix, diagnostics["registration_ecc"] = affine(self.ecc_reference, maps[key], config.registration, index)
            for name, image in maps.items():
                if image.ndim == 2 and image.shape == self.ecc_reference.shape:
                    fill = self.ecc_background[name] if config.pipeline == "lsci" else 0
                    maps[name] = warp_image(image, matrix, fill)
        if config.postprocessing.square:
            _resize_products(maps)
        if config.pipeline == "default":
            if (power := maps.pop("_spectrogram", None)) is not None:
                if "spectrograms" in self.wanted:
                    maps["spectrograms"] = _spectrogram(power, config.doppler)
                if "averaged_spectrogram" in self.wanted:
                    self.spectral_sum = power.astype(np.float64) if self.spectral_sum is None else self.spectral_sum + power
            _finish_colors(maps, config.doppler)
        maps.update(diagnostics)
        return {name: value if value.dtype == np.uint8 else np.asarray(value, dtype=np.float32)
                for name, value in maps.items()}

    def finish(self, count):
        if self.spectral_sum is not None:
            self.static["averaged_spectrogram"] = (self.spectral_sum / count).astype(np.float32)
        return self.static
