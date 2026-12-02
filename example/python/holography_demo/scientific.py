# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Traced processing stages for the scientific profiles."""

from math import pi, sqrt

import holoflow as hf
import numpy as np
from holoflow import numpy as hnp
from holoflow._graph import operation
from holoflow.scipy.ndimage import gaussian_filter, uniform_filter
from holoflow.scipy.signal.windows import get_window


def fresnel_coordinates(shape, pitch):
    ny, nx = shape
    dy, dx = pitch
    return (np.arange(ny) - round(ny / 2)) * dy, (np.arange(nx) - round(nx / 2)) * dx


def _complex_constant(value):
    return hf.asarray(value.real.astype(np.float32)) + hf.asarray(value.imag.astype(np.float32)) * 1j


def fresnel_field(frames, space, phase=None, *, center=False):
    """Apply the reference input chirp on its native rectangular grid."""
    ny, nx = frames.shape[-2:]
    dy, dx = space.pitch_yx
    z, wavelength = space.distance_m, space.wavelength_m
    x, y = hf.meshgrid(hf.arange(0, nx), hf.arange(0, ny))
    scale = pi / (wavelength * z)
    chirp = hf.exp((hf.square((x - round(nx / 2)) * dx)
                    + hf.square((y - round(ny / 2)) * dy)) * (1j * scale))
    if phase is not None:
        chirp = chirp * hf.exp(phase * -1j)
    # A constant pre-scale makes the normalized transform eligible for the lens load callback.
    py, px = space.padding
    chirp = chirp * (1 / sqrt((ny + 2 * py) * (nx + 2 * px)))
    field = frames * chirp
    if any(space.padding):
        field = hnp.pad(field, [(0, 0)] * (len(frames.shape) - 2) + [(n, n) for n in space.padding])
    field = hf.fft.fft2(field)
    if center or space.output_kernel:
        field = hf.fft.fftshift(field, axes=(-2, -1))
    if space.output_kernel:
        height, width = field.shape[-2:]
        fy, fx = (np.fft.fftshift(np.fft.fftfreq(n, d=p)) for n, p in ((height, dy), (width, dx)))
        phase = pi * wavelength * z * (fy[:, None] ** 2 + fx[None, :] ** 2)
        factor = np.exp(2j * pi * z / wavelength) / (1j * wavelength * z)
        field = field * _complex_constant(factor * np.exp(1j * phase))
    return field


def pca_images(field, begin, end, *, reject=False):
    """Project a time-first field onto selected ascending covariance modes."""
    window, height, width = field.shape
    samples = field.reshape((window, height * width), copy=False)
    pixels = samples.T
    _, vectors = hf.linalg.eigh(hf.conj(samples) @ pixels)
    basis = vectors[:, begin:end]
    projected = pixels @ basis
    if reject:
        rejected = projected @ hf.conj(hf.copy(basis)).T
        return (pixels + rejected * -1.0).T.reshape(field.shape, copy=True)
    return hf.sum(hf.abs(projected), axis=1).reshape((height, width), copy=False)


def frequency_mask(length, rate, bounds):
    frequencies = np.abs(np.fft.fftfreq(length, d=1 / rate))
    low, high = bounds
    return (frequencies > low) & (frequencies < high if high is not None else True)


def fast_mask(length, ranges):
    mask = np.zeros(length, dtype=bool)
    for begin, end in ranges or ((0, length),):
        mask[begin:end] = True
    return mask


def _power(field):
    return hf.square(hf.abs(hf.fft.fft(field, axis=0, norm="ortho")))


def spectral_power(field, welch):
    if not welch.enabled:
        return _power(field)
    size = welch.window_frames
    starts = range(0, field.shape[0] - size + 1, welch.stride_frames)
    taper = None if welch.window is None else get_window(welch.window, size)
    if taper is None:
        energy = 1.0
    else:
        energy = float(np.mean(taper**2))
        taper = hf.asarray(taper.astype(np.float32).reshape(size, 1, 1))
    spectral = None
    for start in starts:
        part = field[start:start + size, :, :]
        power = _power(part if taper is None else part * taper)
        spectral = power if spectral is None else spectral + power
    return spectral / (len(starts) * energy)


def weighted_moments(power, sampling_hz, mask, *, compact=False):
    time, height, width = power.shape
    bands = tuple((int(begin), int(end))
                  for begin, end in np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2))
    if compact and bands and not mask.all():
        power = hf.concatenate(tuple(power[begin:end, :, :] for begin, end in bands))
        bins = hf.concatenate(tuple(hf.arange(begin, end) for begin, end in bands))
        selected = bins * 0.0 + 1.0
    else:
        bins = hf.arange(0, time)
        zero, one = hf.asarray(0.0), hf.asarray(1.0)
        selected = bins * 0.0
        for begin, end in bands:
            above_begin = hf.where(hf.greater(bins, begin - 1), one, zero)
            selected = selected + hf.where(hf.greater(bins, end - 1), zero, above_begin)
    signed_bins = hf.where(hf.greater(bins, (time - 1) // 2), bins - time, bins)
    frequencies = signed_bins * (1.0 / (time * (1.0 / sampling_hz)))
    packed_bins = power.shape[0]
    weights = hf.concatenate(tuple(row.reshape((1, packed_bins), copy=False)
                                   for row in (selected, frequencies * selected, hf.square(frequencies) * selected)))
    return (weights @ power.reshape((packed_bins, height * width), copy=False)).reshape(
        (3, height, width), copy=False)


def flatfield(image, sigma):
    background = gaussian_filter(image, sigma, axes=(-2, -1))
    valid = hf.greater(background, 0)
    return hf.where(valid, image / hf.where(valid, background, hf.asarray(1.0)), hf.asarray(0.0))


def _registration_fft(load, inputs, node_id, *, projection=None):
    settings = {"axes": [-2, -1], "norm": "backward", "inverse": projection is not None, "load": load}
    if projection is not None:
        settings["projection"] = projection
        settings["backend"] = "cuFFT inverse projection store callback + load callback"
    else:
        settings["backend"] = "cuFFT load callback"
    return operation("FFT2", inputs, settings, node_id=node_id)


def register_maps(maps, reference_key, config):
    settings = config.registration
    image = maps[reference_key]
    height, width = image.shape
    x, y = hf.meshgrid(hf.arange(0, width), hf.arange(0, height))
    normalized_x = (x - width / 2) / (width * settings.radius / 2)
    normalized_y = (y - height / 2) / (height * settings.radius / 2)
    roi = hf.where(hf.greater(1 - hf.square(normalized_x) - hf.square(normalized_y), -1e-7),
                   hf.asarray(1.0), hf.asarray(0.0))
    count = hf.sum(hf.sum(roi, axis=0, keepdims=True), axis=1, keepdims=True)
    valid_count = hf.where(hf.greater(count, 1), count, hf.asarray(1.0))
    fused = config.graph.fuse_tasks
    if fused:
        total = image.reshape((1, height * width), copy=False) @ roi.reshape((height * width, 1), copy=False)
    else:
        total = hf.sum(hf.sum(image * roi, axis=0, keepdims=True), axis=1, keepdims=True)
    mean = total / valid_count
    moving = (_registration_fft("center_roi", (image, roi, mean), "registration_moving_fft")
              if fused else hf.fft.fft2((image - mean) * roi))
    reference = hf.hold_first(moving, node_id="registration_reference")
    correlation = (_registration_fft("conj_product", (moving, reference), "registration_correlation",
                                     projection="abs")
                   if fused else hf.abs(hf.fft.ifft2(moving * hf.conj(reference))))
    peak = hf.correlation_peak(correlation, subpixel=settings.subpixel)
    fy, fx = (hf.fft.fftfreq(n) for n in (height, width))
    if fused:
        ramp = operation("RegistrationPhaseRamp", (peak, fy, fx), {}, node_id="registration_phase_ramp")
    else:
        dy, dx = peak[:1], peak[1:]
        fx, fy = hf.meshgrid(fx, fy)
        ramp = hf.exp((dy * fy + dx * fx) * (2j * pi))
    packed = hf.concatenate(tuple(image.reshape((1, height, width), copy=False) for image in maps.values()))
    spectra = hf.fft.fft2(packed)
    result = (_registration_fft("phase_multiply", (spectra, ramp), "registration_shifted_maps",
                                projection="real")
              if fused else hf.real(hf.fft.ifft2(spectra * ramp)))
    outputs = {name: result[i, :, :] for i, name in enumerate(maps)}
    if config.pipeline != "fast":
        dy, dx = peak[:1], peak[1:]
        outputs["registration"] = hf.concatenate((-1 * dy, -1 * dx))
    return outputs


def _lsci(frames, config):
    # Subtract a per-window offset before forming moments to retain low-contrast detail.
    # Reduce one axis at a time so the device keeps independent pixels in flight.
    offset = hf.mean(hf.mean(hf.mean(frames, axis=0), axis=0), axis=0)
    shifted = frames - offset
    mean = hf.mean(shifted, axis=0)
    second = hf.mean(hf.square(shifted), axis=0)
    size, mode, cval = config.lsci.pixel_window, config.lsci.boundary, config.lsci.cval
    mean = uniform_filter(mean, size, mode=mode)
    second = uniform_filter(second, size, mode=mode)
    if mode == "constant" and size > 1:
        outside = 1 - uniform_filter(mean * 0.0 + 1.0, size, mode="constant")
        border = cval - offset
        mean = mean + outside * border
        second = second + outside * hf.square(border)
    variance = second - hf.square(mean)
    mean = mean + offset
    std = hnp.sqrt(hnp.maximum(variance, 0))
    rate = std / hnp.maximum(mean, 1e-6)
    clipped = hf.pct_clip(rate.reshape((1, *rate.shape), copy=False), 1, 99, roi_radius=None)
    rate = clipped.reshape(rate.shape, copy=False)
    return {"STD": std, "MEAN": mean, "RATIO": rate}


def _spectral_products(frames, config, phase):
    field = (fresnel_field(frames, config.space, phase) if config.space.method == "fresnel"
             else frames.astype(hf.complex64))
    fast = config.pipeline == "fast"
    if config.time.method == "pca":
        begin, end = ((config.time.component_begin, config.time.component_end)
                      if fast else config.pca.index_range)
        return pca_images(field, begin, end).reshape((1, *field.shape[-2:]), copy=False), ("pca_sum",), {}
    if config.svd.reject:
        count = field.shape[0]
        reject = config.svd.reject
        bounds = (count - reject, count) if reject > 0 else (0, -reject)
        field = pca_images(field, *bounds, reject=True)
    power = spectral_power(field, config.welch)
    rate = config.input.sampling_hz / config.input.frame_step
    mask = (fast_mask(power.shape[0], config.time.frequency_ranges) if fast else
            frequency_mask(power.shape[0], rate, config.time.band_hz))
    extras = {} if fast else {"spectrum_line": hf.mean(hf.mean(power, axis=1), axis=1)}
    return weighted_moments(power, rate, mask, compact=fast and config.graph.fuse_tasks), (
        "moment0", "moment1", "moment2"), extras


def can_trace(config):
    """Select profile variants expressed entirely as device graph operations."""
    space = config.space
    aligned = config.input.frame_step == 1 and config.output_stride == config.group_span
    if not aligned and config.time.accumulation > 1:
        return False
    if config.registration.ecc or config.aberration.mode not in ("none", "fixed"):
        return False
    if config.aberration.mode == "fixed" and config.pipeline != "fast":
        return False
    if config.registration.enabled and config.pipeline not in ("fast", "pca_accumulation"):
        return False
    # The fixed reference can share a section with several asynchronous readers.
    # Use the serial host path for looping until that prequeued graph is safe across wraps.
    if config.registration.enabled and config.input.mode == "looping":
        return False
    if config.postprocessing.square:
        return False
    if config.pipeline == "lsci":
        return True
    if config.pipeline == "fast":
        return True
    if config.pipeline == "pca_accumulation":
        return (space.method == "fresnel" and not config.spatial_filter.enabled and
                all(type(bound) is int for bound in config.pca.index_range))
    if config.pipeline in ("default", "sliding_shack_hartmann"):
        from .config import DopplerConfig, SvdConfig

        return (space.method in ("none", "fresnel") and not config.spatial_filter.enabled and
                config.svd == SvdConfig() and config.doppler == DopplerConfig() and not config.time.bands_hz and
                (set(config.output.products) | dict(config.output.time_projections).keys())
                <= {"moment0", "moment1", "moment2", "moment0ff", "spectrum_line"})
    return False


def scientific_pipeline(config, staging=None, *, stream_output=None):
    source, queues = config.input, config.queues
    aligned = source.frame_step == 1 and config.output_stride == config.group_span
    batch = config.source_batch_size if aligned else config.group_span
    frames = hf.sources.holofile(source.path, batch_size=batch, load_kind=source.load_kind,
                                 start_frame=source.start_frame, end_frame=source.end_frame,
                                 max_fps=source.max_fps, loop=source.mode == "looping", tail="error",
                                 window_stride=None if aligned else config.output_stride,
                                 node_id="profile_source")
    interval = config.metrics.interval_ms
    frames = hf.latency_start(frames, node_id="ingress", history_batches=config.metrics.history_batches)
    frames = hf.throughput(frames, interval_ms=interval, node_id="input_fps")
    frames = hf.copy(frames) if frames.device == "device" else frames.to("device")
    count = config.temporal_frames
    if aligned:
        frames = hf.batch_queue(frames, queues.input_frames, count, count, node_id="scientific_windows")
    elif source.frame_step != 1:
        frames = hf.copy(frames[::source.frame_step, :, :])
    frames = frames.astype(hf.float32)
    if config.pipeline == "lsci":
        maps = _lsci(frames, config)
    else:
        phase = None
        if config.aberration.mode == "fixed":
            from .execution import read_recording
            from .products import ProfileProcessor

            recording = read_recording(source.path)
            raw = recording[source.start_frame:source.start_frame + config.group_frames]
            processor = ProfileProcessor(config, None)
            processor._initialize(raw)
            if processor.phase is not None:
                phase = hf.asarray(processor.phase)
        packed, labels, extras = _spectral_products(frames, config, phase)
        accumulation = config.time.accumulation
        if accumulation > 1:
            packed = packed.reshape((1, *packed.shape), copy=False)
            packed = hf.batch_queue(packed, max(queues.propagation_windows, 2 * accumulation),
                                    accumulation, accumulation, node_id="accumulation_groups")
            packed = hf.mean(packed, axis=0)
        if config.space.method == "fresnel" and not config.space.output_kernel:
            packed = hf.fft.fftshift(packed, axes=(-2, -1))
        maps = {name: packed[i, :, :] for i, name in enumerate(labels)}
        primary = labels[0]
        flat = "pca_sum_ff" if primary == "pca_sum" else "moment0ff"
        maps[flat] = flatfield(maps[primary], config.postprocessing.flatfield_sigma_px)
        if config.registration.enabled:
            maps = register_maps(maps, flat, config)
        maps.update(extras)
    selected = config.output.products or tuple(maps)
    exported = selected
    if staging is not None or stream_output is not None:
        exported = tuple(dict.fromkeys((*selected, *dict(config.output.time_projections))))
    if missing := set(exported) - maps.keys():
        raise ValueError(f"Unknown output products: {', '.join(sorted(missing))}")
    image = maps[next(iter(maps))]
    image = image.reshape((1, *image.shape), copy=False)
    if config.pipeline != "lsci":
        # The metrics queue owns one image per slot. Detach it from the packed maps.
        image = hf.copy(image, node_id="scientific_output_frame")
    image = hf.batch_queue(image, queues.output_images, 1, 1, node_id="scientific_output")
    image = hf.throughput(image, interval_ms=interval, node_id="output_fps")
    image = hf.latency_end(image, source_node_id="ingress", node_id="latency", interval_ms=interval,
                           window_frames=config.group_span, stride_frames=config.group_span if not aligned else
                           config.output_stride)
    hf.sinks.void(image, node_id="measured_output")
    if stream_output is not None:
        stream_output({name: maps[name] for name in exported})
        return None
    collect = config.output.collect or config.viewer.enabled
    results = {}
    for name in exported:
        image = maps[name].reshape((1, *maps[name].shape), copy=False)
        if image.offset and (staging is not None or collect):
            image = hf.copy(image)
        if staging is not None:
            hf.sinks.npy(image, staging / f"{name}.npy", length=config.output_count, node_id=f"export_{name}")
        if collect and name in selected:
            results[name] = hf.sinks.numpy(image, length=config.output_count, node_id=f"collect_{name}")
        elif staging is None:
            hf.sinks.void(image, node_id=f"consume_{name}")
    return results if collect else None
