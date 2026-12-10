# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Load and validate the holography demo settings."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from math import gcd, isfinite, lcm
from pathlib import Path
from typing import Literal
from warnings import warn

import yaml

from holoflow import _native


class _Section(Mapping):
    """Allow the legacy graph helpers to read typed sections as mappings."""

    def __iter__(self):
        return (field.name for field in fields(self))

    def __len__(self):
        return len(fields(self))

    def __getitem__(self, key):
        if key not in self.__dataclass_fields__:
            raise KeyError(key)
        return getattr(self, key)


@dataclass(frozen=True)
class InputConfig(_Section):
    path: Path | None = None
    mode: Literal["finite", "looping"] = "finite"
    start_frame: int = 0
    end_frame: int | None = None
    batch_size: int = 32
    load_kind: Literal["live", "cpu_cached", "gpu_cached"] = "live"
    tail: Literal["drop", "error"] = "drop"
    max_fps: int | None = None
    duration_seconds: float | None = None
    sampling_hz: float | None = None
    frame_step: int = 1


@dataclass(frozen=True)
class TimeConfig(_Section):
    method: Literal["none", "pca", "fft"] = "pca"
    precision: Literal["fp32", "fp16"] = "fp32"
    window_frames: int = 32
    stride_frames: int | None = None
    component_begin: int = 0
    component_end: int = 16
    frequency_ranges: tuple[tuple[int, int], ...] = ()
    band_hz: tuple[float, float | None] = (0, None)
    bands_hz: tuple[tuple[float, float], ...] = ()
    accumulation: int = 1


@dataclass(frozen=True)
class SpaceConfig(_Section):
    method: Literal["none", "fresnel", "angular_spectrum", "scalable_angular_spectrum"] = "fresnel"
    wavelength_m: float = 8.51e-7
    pixel_pitch_m: float | tuple[float, float] = 2.0e-5
    distance_m: float = 0.49
    padding: tuple[int, int] = (0, 0)
    output_kernel: bool = False

    @property
    def pitch_yx(self):
        return self.pixel_pitch_m if isinstance(self.pixel_pitch_m, tuple) else (self.pixel_pitch_m,) * 2


@dataclass(frozen=True)
class SpatialFilterConfig(_Section):
    enabled: bool = False
    r_inner: int = 3
    r_outer: int = 1024
    s_inner: int = 0
    s_outer: int = 1
    low_fraction: float = 0.03


@dataclass(frozen=True)
class AberrationConfig(_Section):
    enabled: bool = False
    subapertures: int = 5
    zernike_modes: tuple[int, ...] = (4, 5, 6)
    skip_outside_pupil: bool = True
    slope_mode: Literal["single_reference", "full_pairwise"] = "full_pairwise"
    transync_c: float = 0.9
    transync_max_iterations: int = 30
    transync_min_threshold: float = 1e-8
    mode: Literal["none", "fixed", "per_window", "sliding"] = "none"
    history_windows: int = 4
    grid_yx: tuple[int, int] = (5, 5)
    image: Literal["moment0", "pca_sum"] = "moment0"
    pca_range: tuple[int, int] = (0, 16)
    max_defocus_rad: float = 1.5
    pupil_threshold: float = 1.5
    deviation_threshold: float = 3.0
    max_shift_px: float = 20.0
    reference_start: int | None = None
    reference_frames: int | None = None
    svd_filter: int = 0
    svd_regularization: float = 1e-12
    fit_zernike: bool = True
    render_wavefront: bool = False


@dataclass(frozen=True)
class MetricsConfig(_Section):
    interval_ms: int = 1000
    history_batches: int = 8192


@dataclass(frozen=True)
class PercentileClipConfig(_Section):
    min_pct: float
    max_pct: float
    roi_radius: float


@dataclass(frozen=True)
class PostprocessingConfig(_Section):
    average_window: int = 1
    flatfield_cutoff_m: float | None = None
    percentile_clip: PercentileClipConfig | None = None
    flatfield_sigma_px: float = 35.0
    square: bool = False


@dataclass(frozen=True)
class ViewerConfig(_Section):
    enabled: bool = False
    max_frames: int = 256
    cao_diagnostics: bool = False
    cao_coefficients_only: bool = False
    cao_compare_modes: bool = False


@dataclass(frozen=True)
class GraphConfig(_Section):
    enabled: bool = False
    log_dir: Path = Path("logs/python")
    open_browser: bool = True
    perfetto: bool = False
    fuse_tasks: bool = True


@dataclass(frozen=True)
class QueuesConfig(_Section):
    input_frames: int = 1024
    propagation_windows: int = 8
    corrected_windows: int = 2
    output_images: int = 32


@dataclass(frozen=True)
class SvdConfig(_Section):
    reject: int = 0
    mode: Literal["number_of_values", "amplitude_threshold", "effective_rank", "participation_ratio",
                  "energy_fraction"] = "number_of_values"
    threshold: float = 0
    remove_dc: bool = False
    remove_spatial_dc: bool = False
    inverse_selection: bool = False
    effective_rank_multiplier: float = 1.0
    participation_ratio_multiplier: float = 1.0
    energy_fraction: float = 0.9
    remove_nyquist: bool = False
    nyquist_width_bins: float = 2.0
    nyquist_energy_fraction: float = 0.5
    local_window: int | None = None
    local_stride: int = 1
    local_reject: int = 0
    eigenvalue_weighting: bool = True


@dataclass(frozen=True)
class WelchConfig(_Section):
    enabled: bool = False
    window_frames: int = 32
    stride_frames: int = 32
    window: str | None = None


@dataclass(frozen=True)
class RegistrationConfig(_Section):
    enabled: bool = False
    image: str = "moment0ff"
    radius: float = 0.8
    subpixel: bool = True
    reference_start: int | None = None
    reference_frames: int | None = None
    ecc: bool = False
    ecc_radius: float = 0.8
    ecc_min_correlation: float = 0.7


@dataclass(frozen=True)
class OutputConfig(_Section):
    path: Path | None = None
    format: Literal["hdf5", "numpy"] = "hdf5"
    products: tuple[str, ...] = ()
    compression: int = 0
    collect: bool = False
    time_projections: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass(frozen=True)
class LsciConfig(_Section):
    pixel_window: int = 5
    boundary: Literal["reflect", "constant", "nearest", "mirror", "wrap"] = "reflect"
    cval: float = 0.0


@dataclass(frozen=True)
class DopplerConfig(_Section):
    corner_compensation: bool = False
    moment_ranges_hz: tuple[tuple[float, float], ...] = ()
    cumsum_threshold: float = 0.75
    cumulative_frequency: bool = False
    gaussian_width: bool = False
    gaussian_width_filter_hz: float = 1000
    gaussian_width_filter_order: int = 4
    gaussian_width_max_hz: float | None = None
    negative_entropy: bool = False
    color: bool = False
    color_lab: bool = False
    color_low_hz: tuple[float, float] = (1000, 6000)
    color_high_hz: tuple[float, float] = (6000, 18000)
    directional: bool = False
    directional_band_hz: tuple[float, float] = (4000, 18000)
    directional_sigma_px: float = 35.0
    pca: bool = False
    pca_flatfield: bool = False
    pca_window_frames: int = 32
    spectrogram_slice: tuple[int | None, int | None] = (None, None)
    spectrogram_frequency_fraction: tuple[float, float] = (0.0, 0.5)
    spectrogram_binning: int = 1
    spectrogram_shape: tuple[int, int] | None = None
    spectrogram_order: int = 1


@dataclass(frozen=True)
class PcaConfig(_Section):
    index_range: tuple[int | str, int | str] = (0, 16)
    split_ranges: tuple[tuple[int, int], ...] = ((0, 16),)


@dataclass(frozen=True)
class ExecutionConfig(_Section):
    backend: Literal["auto", "cuda", "numpy"] = "auto"
    warmup_seconds: float = 2.0
    benchmark_seconds: float = 10.0


_SECTIONS = {
    "input": InputConfig, "time": TimeConfig, "space": SpaceConfig,
    "spatial_filter": SpatialFilterConfig, "aberration": AberrationConfig, "metrics": MetricsConfig,
    "postprocessing": PostprocessingConfig, "viewer": ViewerConfig, "graph": GraphConfig,
    "queues": QueuesConfig, "svd": SvdConfig, "welch": WelchConfig,
    "registration": RegistrationConfig, "output": OutputConfig, "lsci": LsciConfig,
    "doppler": DopplerConfig, "pca": PcaConfig, "execution": ExecutionConfig,
}
PROFILES = ("legacy", "fast", "default", "lsci", "pca_accumulation",
            "sliding_shack_hartmann", "split_apertures")


@dataclass(frozen=True)
class DemoConfig:
    input: InputConfig
    time: TimeConfig
    space: SpaceConfig
    spatial_filter: SpatialFilterConfig
    aberration: AberrationConfig
    metrics: MetricsConfig
    postprocessing: PostprocessingConfig
    viewer: ViewerConfig
    graph: GraphConfig
    queues: QueuesConfig
    temporal_frames: int
    correction_window: int
    output_count: int
    temporal_count: int
    pipeline: str = "legacy"
    svd: SvdConfig = SvdConfig()
    welch: WelchConfig = WelchConfig()
    registration: RegistrationConfig = RegistrationConfig()
    output: OutputConfig = OutputConfig()
    lsci: LsciConfig = LsciConfig()
    doppler: DopplerConfig = DopplerConfig()
    pca: PcaConfig = PcaConfig()
    execution: ExecutionConfig = ExecutionConfig()
    gaussian_width_svd: SvdConfig | None = None

    def __post_init__(self):
        for name, cls in _SECTIONS.items():
            value = getattr(self, name)
            if not isinstance(value, cls):
                object.__setattr__(self, name, cls(**value))

    @property
    def output_stride(self):
        return self.time.stride_frames or self.group_frames

    @property
    def group_frames(self):
        return self.temporal_frames * self.time.accumulation

    @property
    def group_span(self):
        return (self.group_frames - 1) * self.input.frame_step + 1

    @property
    def source_batch_size(self):
        return gcd(self.input.batch_size, self.input.end_frame - self.input.start_frame)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, minimum=1, maximum=(1 << 31) - 1):
    return type(value) is int and minimum <= value <= maximum


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _validate_transync(settings):
    _check(_number(settings["transync_c"]) and 0 < settings["transync_c"] < 1,
           "aberration.transync_c must be between zero and one (exclusive)")
    _check(_integer(settings["transync_max_iterations"], 0),
           "aberration.transync_max_iterations must be a nonnegative integer")
    _check(_number(settings["transync_min_threshold"]) and settings["transync_min_threshold"] >= 0,
           "aberration.transync_min_threshold must be finite and nonnegative")


def load_synthetic_settings(filename):
    raw = yaml.safe_load(Path(filename).read_text(encoding="utf-8"))
    _check(isinstance(raw, dict), "config must be a YAML mapping")
    section = raw.get("aberration", {})
    _check(isinstance(section, dict) and section.keys() <= set(AberrationConfig()),
           "invalid aberration settings")
    settings = AberrationConfig(**section)
    _validate_transync(settings)
    return settings


def load_config(filename, *, input_path=None, preview=False):
    filename = Path(filename).resolve()
    raw = yaml.safe_load(filename.read_text(encoding="utf-8"))
    _check(isinstance(raw, dict), "config must be a YAML mapping")
    profile = raw.pop("pipeline", "legacy")
    _check(profile in PROFILES, f"Unknown pipeline: {profile!r}")
    defaults = {name: dict(cls()) for name, cls in _SECTIONS.items()}
    width_svd = raw.pop("gaussian_width_svd", None)
    if width_svd is not None:
        _check(isinstance(width_svd, dict) and width_svd.keys() <= set(defaults["svd"]),
               "gaussian_width_svd must contain SVD settings")
        width_svd = SvdConfig(**width_svd)
    if profile != "legacy":
        defaults["time"]["method"] = ("pca" if profile == "pca_accumulation" else
                                      "none" if profile == "lsci" else "fft")
    legacy_keys = {"time": {"batch_windows"}, "queues": {"preprocessing_windows"}}
    for name, fields in raw.items():
        _check(name in defaults, f"Unknown YAML section: {name}")
        _check(isinstance(fields, dict), f"{name} must be a mapping")
        for key, value in fields.items():
            if key in legacy_keys.get(name, ()):
                continue
            _check(key in defaults[name], f"Unknown YAML key: {name}.{key}")
            defaults[name][key] = value
    source = defaults["input"]
    if input_path is not None:
        source["path"] = Path(input_path).resolve()
    else:
        _check(isinstance(source["path"], str) and source["path"].strip(), "input.path is required")
        source["path"] = (filename.parent / source["path"]).resolve()
    _check(source["mode"] in ("finite", "looping"), "input.mode must be finite or looping")
    _check(source["load_kind"] in ("live", "cpu_cached", "gpu_cached"), "Invalid input.load_kind")
    _check(source["tail"] in ("drop", "error"), "input.tail must be drop or error")
    for key in ("batch_size", "start_frame", "end_frame", "max_fps", "frame_step"):
        value = source[key]
        if key in ("end_frame", "max_fps") and value is None:
            continue
        _check(_integer(value, 0 if key == "start_frame" else 1), f"Invalid input.{key}")
    duration = source["duration_seconds"]
    _check(duration is None or (source["mode"] == "looping" and _number(duration) and duration > 0),
           "input.duration_seconds must be positive and is only used in looping mode")
    graph = defaults["graph"]
    _check(isinstance(graph["log_dir"], (str, Path)) and str(graph["log_dir"]).strip(),
           "graph.log_dir must be a path")
    graph["log_dir"] = (filename.parent / graph["log_dir"]).resolve()
    for name in ("graph", "viewer", "aberration", "registration", "welch", "svd", "space",
                 "spatial_filter", "postprocessing", "doppler", "output"):
        for key, default in _SECTIONS[name]().items():
            if type(default) is bool:
                _check(type(defaults[name][key]) is bool, f"{name}.{key} must be a boolean")
    if profile != "legacy":
        return _load_profile(defaults, profile, filename.parent, preview, width_svd)
    _check(not preview, "--preview requires a named processing profile")

    time = defaults["time"]
    _check(time["method"] in ("none", "pca"), "time.method must be none or pca")
    temporal_frames = 1
    if time["method"] == "pca":
        temporal_frames = time["window_frames"]
        _check(_integer(temporal_frames, 2), "time.window_frames must be at least 2")
        begin, end = time["component_begin"], time["component_end"]
        _check(_integer(begin, 0) and _integer(end) and begin < end <= temporal_frames,
               "time.component_begin and time.component_end must bound a nonempty range within time.window_frames")
    _check(time["precision"] in ("fp32", "fp16"), "time.precision must be fp32 or fp16")
    space = defaults["space"]
    _check(space["method"] in ("none", "fresnel"), "space.method must be none or fresnel")
    spatial_filter = defaults["spatial_filter"]
    _check(type(spatial_filter["enabled"]) is bool, "spatial_filter.enabled must be a boolean")
    for key in ("r_inner", "r_outer", "s_inner", "s_outer"):
        _check(_integer(spatial_filter[key], 0), f"spatial_filter.{key} must be a nonnegative integer")
    _check(spatial_filter["r_inner"] < spatial_filter["r_outer"],
           "spatial_filter.r_inner must be less than spatial_filter.r_outer")
    aberration = defaults["aberration"]
    viewer = defaults["viewer"]
    _check(type(viewer["cao_compare_modes"]) is bool, "viewer.cao_compare_modes must be a boolean")
    _check(not viewer["cao_compare_modes"] or viewer["cao_coefficients_only"] is True,
           "viewer.cao_compare_modes requires viewer.cao_coefficients_only")
    _check(aberration["slope_mode"] in ("single_reference", "full_pairwise"),
           "aberration.slope_mode must be single_reference or full_pairwise")
    _validate_transync(aberration)
    if time["precision"] == "fp16":
        _check(source["batch_size"] == 32 and time["method"] == "pca"
               and temporal_frames == 32 and end - begin <= 16,
               "time.precision: fp16 requires 32-frame input and PCA windows with at most 16 components")
        _check(space["method"] == "fresnel", "time.precision: fp16 requires native Fresnel")
    post = defaults["postprocessing"]
    average_window = post["average_window"]
    _check(_integer(average_window), "postprocessing.average_window must be a positive integer")
    for key, value in defaults["queues"].items():
        _check(_integer(value), f"queues.{key} must be positive")
    for key in ("cao_diagnostics", "cao_coefficients_only"):
        _check(type(viewer[key]) is bool, f"viewer.{key} must be a boolean")
        _check(not viewer[key] or (viewer["enabled"] and aberration["enabled"]),
               f"viewer.{key} requires viewer.enabled and aberration.enabled")
    _check(not (viewer["cao_diagnostics"] and viewer["cao_coefficients_only"]),
           "Choose either viewer.cao_diagnostics or viewer.cao_coefficients_only")
    cutoff = post["flatfield_cutoff_m"]
    _check(cutoff is None or (_number(cutoff) and cutoff > 0),
           "postprocessing.flatfield_cutoff_m must be positive or null")
    clip = post["percentile_clip"]
    if clip is not None:
        keys = {"min_pct", "max_pct", "roi_radius"}
        _check(isinstance(clip, dict) and set(clip) == keys and all(map(_number, clip.values())),
               "postprocessing.percentile_clip requires min_pct, max_pct, and roi_radius")
        _check(0 <= clip["min_pct"] < clip["max_pct"] <= 100 and 0 < clip["roi_radius"] <= 1,
               "Invalid postprocessing.percentile_clip bounds or ROI radius")
        post["percentile_clip"] = PercentileClipConfig(**clip)
    for name, section in (("aberration", aberration), ("viewer", viewer), ("graph", graph)):
        _check(type(section["enabled"]) is bool, f"{name}.enabled must be a boolean")
    _check(type(graph["perfetto"]) is bool, "graph.perfetto must be a boolean")
    _check(not graph["perfetto"] or graph["enabled"], "graph.perfetto requires graph.enabled")
    _check(type(graph["open_browser"]) is bool, "graph.open_browser must be a boolean")
    correction_window = average_window if aberration["enabled"] else 1
    if aberration["enabled"]:
        _check(type(aberration["skip_outside_pupil"]) is bool,
               "aberration.skip_outside_pupil must be a boolean")
        _check(_integer(aberration["subapertures"], 2), "aberration.subapertures must be at least 2")
        modes = aberration["zernike_modes"]
        _check(isinstance(modes, (tuple, list)) and modes and all(_integer(mode, 2) for mode in modes)
               and len(set(modes)) == len(modes), "aberration.zernike_modes must contain unique Noll indices >= 2")
        _check(not viewer["cao_coefficients_only"] or {4, 5, 6}.issubset(modes),
               "viewer.cao_coefficients_only requires aberration.zernike_modes to include 4, 5, and 6")
    for key in ("wavelength_m", "pixel_pitch_m"):
        _check(_number(space[key]) and space[key] > 0, f"space.{key} must be positive")
    distance = space["distance_m"]
    if aberration["enabled"]:
        _check(_number(distance) and distance > 0, "space.distance_m must be positive for CAO")
    elif space["method"] == "fresnel":
        _check(_number(distance) and distance != 0, "space.distance_m must be finite and nonzero")
    for key, value in defaults["metrics"].items():
        _check(_integer(value), f"metrics.{key} must be a positive integer")
    _check(_integer(viewer["max_frames"]), "viewer.max_frames must be a positive integer")
    _check(not viewer["enabled"] or source["mode"] == "finite", "viewer.enabled requires input.mode: finite")

    try:
        total = _native.file_frame_count(str(source["path"]))
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"input.path: {exc}") from exc
    start = source["start_frame"]
    end = total if source["end_frame"] is None else source["end_frame"]
    _check(start < end <= total, f"input.start_frame and input.end_frame must select a range within {total} frames")
    alignment = lcm(source["batch_size"], temporal_frames)
    remainder = (end - start) % alignment
    _check(not remainder or source["tail"] == "drop",
           f"input.tail: selected range must be divisible by {alignment} for complete source batches and temporal windows")
    source["end_frame"] = end - remainder
    windows = (source["end_frame"] - start) // temporal_frames
    _check(windows > 0, "input range has no complete source batch and temporal window")
    if time["precision"] == "fp16" and source["mode"] == "finite":
        group_size = 4
        _check(windows >= group_size, "time.precision: finite fp16 requires at least four PCA windows")
        dropped_windows = windows % group_size
        if dropped_windows:
            dropped_frames = dropped_windows * temporal_frames
            if (source["end_frame"] - dropped_frames - start) % source["batch_size"] == 0:
                source["end_frame"] -= dropped_frames
            windows -= dropped_windows
            warn(f"Finite FP16 input dropped {dropped_windows} trailing PCA window(s) "
                 f"({dropped_frames} frames) to keep complete four-window groups.",
                 stacklevel=2)
    output_count = max(0, windows - correction_window - average_window + 2)
    if viewer["cao_coefficients_only"]:
        _check(windows >= correction_window, "viewer.cao_coefficients_only needs a full sensor averaging window")
    elif viewer["enabled"]:
        _check(0 < output_count <= viewer["max_frames"],
               f"viewer.max_frames: selected range would produce {output_count} images")
    if viewer["cao_diagnostics"] or viewer["cao_coefficients_only"]:
        _check(windows <= viewer["max_frames"],
               f"viewer.max_frames: selected range would produce {windows} CAO updates")
    if isinstance(aberration["zernike_modes"], list):
        aberration["zernike_modes"] = tuple(aberration["zernike_modes"])
    return DemoConfig(**defaults, temporal_frames=temporal_frames,
                      correction_window=correction_window, output_count=output_count,
                      temporal_count=windows)


def _pair(value, label, check):
    _check(isinstance(value, (tuple, list)) and len(value) == 2 and check(*value), f"Invalid {label}")
    return tuple(value)


def _pairs(value, label, check):
    _check(isinstance(value, (tuple, list)), f"{label} must contain pairs")
    return tuple(_pair(pair, label, check) for pair in value)


def _validate_svd(settings, window):
    _check(settings.mode in ("number_of_values", "amplitude_threshold", "effective_rank",
                             "participation_ratio", "energy_fraction"), "Unknown SVD mode")
    _check(type(settings.reject) is int and abs(settings.reject) < window and _number(settings.threshold),
           "Invalid SVD rejection count or threshold")
    for key in ("remove_dc", "remove_spatial_dc", "inverse_selection", "eigenvalue_weighting", "remove_nyquist"):
        _check(type(settings[key]) is bool, f"svd.{key} must be a boolean")
    for key in ("effective_rank_multiplier", "participation_ratio_multiplier", "nyquist_width_bins"):
        _check(_number(settings[key]) and settings[key] > 0, f"Invalid svd.{key}")
    for key in ("energy_fraction", "nyquist_energy_fraction"):
        _check(_number(settings[key]) and 0 < settings[key] <= 1, f"Invalid svd.{key}")
    _check(_integer(settings.local_stride) and _integer(settings.local_reject, 0), "Invalid local SVD stride or count")
    _check(settings.local_window is None or _integer(settings.local_window, settings.local_stride),
           "svd.local_window must be at least svd.local_stride")


def _load_profile(settings, profile, directory, preview, width_svd):
    source, temporal, space = (settings[name] for name in ("input", "time", "space"))
    registration, aberration, welch, output = (settings[name] for name in (
        "registration", "aberration", "welch", "output"))
    primary = {"fast": ("fft", "pca"), "lsci": ("none",), "pca_accumulation": ("pca",)}
    _check(temporal["method"] in primary.get(profile, ("fft",)), f"Invalid time.method for {profile}")
    _check(temporal["precision"] == "fp32", "Scientific profiles use time.precision: fp32")
    count = temporal["window_frames"]
    accumulation = temporal["accumulation"]
    _check(_integer(count) and _integer(accumulation), "Invalid time.window_frames or time.accumulation")
    _validate_svd(SvdConfig(**settings["svd"]), count)
    if width_svd is not None:
        _validate_svd(width_svd, count)
    _check(accumulation == 1 or profile in ("fast", "pca_accumulation"),
           "time.accumulation is available for fast and pca_accumulation")
    stride = temporal["stride_frames"]
    _check(stride is None or _integer(stride), "Invalid time.stride_frames")
    span = (count * accumulation - 1) * source["frame_step"] + 1
    stride = stride or count * accumulation
    if profile == "fast":
        _check(stride == span == count * accumulation, "fast requires contiguous, disjoint groups")
    bounds = lambda lo, hi: _integer(lo, 0) and _integer(hi) and lo < hi <= count
    if profile == "fast" and temporal["method"] == "pca":
        _check(bounds(temporal["component_begin"], temporal["component_end"]), "Invalid PCA component bounds")
    temporal["frequency_ranges"] = _pairs(temporal["frequency_ranges"], "time.frequency_ranges", bounds)
    positive = lambda value: _number(value) and value > 0
    frequency_band = lambda lo, hi: _number(lo) and lo >= 0 and positive(hi) and hi > lo
    temporal["band_hz"] = _pair(temporal["band_hz"], "time.band_hz",
                                lambda lo, hi: _number(lo) and lo >= 0 and (hi is None or frequency_band(lo, hi)))
    temporal["bands_hz"] = _pairs(temporal["bands_hz"], "time.bands_hz", frequency_band)
    doppler = settings["doppler"]
    doppler["moment_ranges_hz"] = _pairs(doppler["moment_ranges_hz"], "doppler.moment_ranges_hz", frequency_band)
    doppler["directional_band_hz"] = _pair(doppler["directional_band_hz"],
                                           "doppler.directional_band_hz", frequency_band)
    for key in ("color_low_hz", "color_high_hz"):
        doppler[key] = _pair(doppler[key], f"doppler.{key}", frequency_band)
    _check(positive(doppler["cumsum_threshold"]) and doppler["cumsum_threshold"] <= 1 and
           _integer(doppler["spectrogram_binning"]) and _integer(doppler["spectrogram_order"], 0, 5),
           "Invalid Doppler frequency or spectrogram setting")
    doppler["spectrogram_slice"] = _pair(doppler["spectrogram_slice"], "doppler.spectrogram_slice",
                                          lambda lo, hi: all(v is None or _integer(v, 0) for v in (lo, hi)) and
                                          (lo is None or hi is None or lo < hi))
    doppler["spectrogram_frequency_fraction"] = _pair(doppler["spectrogram_frequency_fraction"],
        "doppler.spectrogram_frequency_fraction", lambda lo, hi: _number(lo) and _number(hi) and 0 <= lo < hi <= .5)
    if doppler["spectrogram_shape"] is not None:
        doppler["spectrogram_shape"] = _pair(doppler["spectrogram_shape"], "doppler.spectrogram_shape",
                                               lambda h, w: _integer(h) and _integer(w))
    _check(_integer(doppler["pca_window_frames"]) and
           (not doppler["pca"] or doppler["pca_window_frames"] <= count), "Invalid Doppler PCA window")
    pca = settings["pca"]
    limit = doppler["pca_window_frames"] if profile == "default" else count
    if profile == "pca_accumulation" or profile == "default" and doppler["pca"]:
        pca["index_range"] = _pair(pca["index_range"], "pca.index_range",
                                   lambda lo, hi: all(isinstance(v, str) or _integer(v, 0, limit) for v in (lo, hi)) and
                                   (isinstance(lo, str) or isinstance(hi, str) or lo < hi))
        from .numerics import rank_multiplier

        for bound in pca["index_range"]:
            if isinstance(bound, str):
                rank_multiplier(bound)
    if profile == "split_apertures":
        pca["split_ranges"] = _pairs(pca["split_ranges"], "pca.split_ranges", bounds)
    _check(source["sampling_hz"] is None and profile == "lsci" or positive(source["sampling_hz"]),
           "input.sampling_hz must be positive")
    pitch = space["pixel_pitch_m"]
    if not positive(pitch):
        space["pixel_pitch_m"] = _pair(pitch, "space.pixel_pitch_m", lambda y, x: positive(y) and positive(x))
    _check(positive(space["wavelength_m"]) and _number(space["distance_m"]) and space["distance_m"] != 0,
           "Invalid space.wavelength_m or space.distance_m")
    _check(space["method"] in ("fresnel", "angular_spectrum", "scalable_angular_spectrum", "none"),
           "Invalid space.method")
    low_fraction = settings["spatial_filter"]["low_fraction"]
    _check(_number(low_fraction) and 0 <= low_fraction <= 1, "Invalid spatial_filter.low_fraction")
    space["padding"] = _pair(space["padding"], "space.padding", lambda y, x: _integer(y, 0) and _integer(x, 0))
    if profile == "fast":
        _check(space["method"] == "fresnel" and not any(space["padding"]) and not space["output_kernel"],
               "fast uses unpadded Fresnel propagation with an input kernel")
        _check(type(settings["svd"]["reject"]) is int and abs(settings["svd"]["reject"]) < count,
               "fast requires abs(svd.reject) < time.window_frames")
        _check(temporal["method"] != "pca" or settings["svd"]["reject"] == 0,
               "fast SVD rejection is only available in FFT mode")
        _check(aberration["mode"] in ("none", "fixed"), "fast autofocus is fixed")
    if space["method"] == "scalable_angular_spectrum":
        _check(not any(space["padding"]) and aberration["mode"] == "none",
               "Scalable angular spectrum uses internal padding and requires aberration.mode: none")
    _check(aberration["mode"] in ("none", "fixed", "per_window", "sliding"), "Invalid aberration.mode")
    _check(aberration["mode"] == "none" or space["method"] in ("fresnel", "angular_spectrum"),
           "Shack–Hartmann requires Fresnel or angular spectrum propagation")
    _check(aberration["image"] in ("moment0", "pca_sum"), "Invalid aberration.image")
    _check(_integer(aberration["history_windows"]) and all(positive(aberration[key]) for key in (
           "pupil_threshold", "max_defocus_rad", "max_shift_px", "deviation_threshold")), "Invalid aberration settings")
    _check(type(aberration["svd_filter"]) is int and _number(aberration["svd_regularization"]) and
           aberration["svd_regularization"] >= 0, "Invalid Shack–Hartmann SVD settings")
    aberration["grid_yx"] = _pair(aberration["grid_yx"], "aberration.grid_yx",
                                  lambda y, x: _integer(y, 2) and _integer(x, 2))
    modes = aberration["zernike_modes"]
    _check(isinstance(modes, (list, tuple)) and modes and all(_integer(m, 2) for m in modes)
           and len(set(modes)) == len(modes), "Invalid aberration.zernike_modes")
    aberration["zernike_modes"] = tuple(modes)
    aberration["pca_range"] = _pair(aberration["pca_range"], "aberration.pca_range",
                                   lambda lo, hi: _integer(lo, 0) and _integer(hi) and lo < hi)
    for where in (aberration, registration):
        _check(where["reference_start"] is None or _integer(where["reference_start"], 0), "Invalid reference_start")
        _check(where["reference_frames"] is None or _integer(where["reference_frames"]), "Invalid reference_frames")
    for key in ("radius", "ecc_radius", "ecc_min_correlation"):
        _check(_number(registration[key]) and 0 < registration[key] <= 1, f"Invalid registration.{key}")
    _check(isinstance(registration["image"], str) and registration["image"], "Invalid registration.image")
    _check(_integer(welch["window_frames"]) and _integer(welch["stride_frames"])
           and (not welch["enabled"] or welch["window_frames"] <= count), "Invalid Welch window or stride")
    if welch["enabled"]:
        _check(profile == "default", "Welch processing is available in the default pipeline")
        if welch["window"] is not None:
            _check(isinstance(welch["window"], str), "welch.window must be a window name or null")
            from holoflow.scipy.signal.windows import get_window

            weights = get_window(welch["window"], welch["window_frames"])
            _check(positive(float((weights**2).mean())), "Welch taper energy must be positive")
    lsci = settings["lsci"]
    _check(_integer(lsci["pixel_window"]) and lsci["pixel_window"] % 2 == 1,
           "lsci.pixel_window must be a positive odd integer")
    _check(lsci["boundary"] in ("reflect", "constant", "nearest", "mirror", "wrap") and _number(lsci["cval"]),
           "Invalid LSCI boundary or fill value")
    _check(positive(settings["postprocessing"]["flatfield_sigma_px"]), "Invalid postprocessing.flatfield_sigma_px")
    _check(output["format"] in ("hdf5", "numpy") and _integer(output["compression"], 0, 9), "Invalid output format or compression")
    _check(isinstance(output["products"], (list, tuple)) and all(isinstance(p, str) and p for p in output["products"]),
           "output.products must contain product names")
    output["products"] = tuple(output["products"])
    projections = output["time_projections"]
    _check(isinstance(projections, dict) or projections == (),
           "output.time_projections must map product names to format lists")
    if projections:
        _check(output["format"] == "hdf5" and output["path"],
               "output.time_projections requires an HDF5 output path")
        for name, formats in projections.items():
            _check(isinstance(name, str) and name and name not in (".", "..") and
                   not any(c in name for c in "/\\:") and isinstance(formats, (list, tuple)) and
                   formats and all(fmt in ("h5", "png") for fmt in formats),
                   "output.time_projections expects product names and nonempty lists of h5 or png")
        output["time_projections"] = tuple((name, tuple(formats)) for name, formats in projections.items())
    else:
        output["time_projections"] = ()
    if output["path"] is not None:
        _check(isinstance(output["path"], str) and output["path"].strip(), "Invalid output.path")
        output["path"] = (directory / output["path"]).resolve()
        extensions = (".h5", ".hdf5") if output["format"] == "hdf5" else (".npz",)
        _check(output["path"].suffix.lower() in extensions, f"output.path must end in {' or '.join(extensions)}")
    viewer, graph = settings["viewer"], settings["graph"]
    execution = settings["execution"]
    _check(execution["backend"] in ("auto", "cuda", "numpy"), "Invalid execution.backend")
    _check(_number(execution["warmup_seconds"]) and execution["warmup_seconds"] >= 0 and
           positive(execution["benchmark_seconds"]), "Invalid benchmark duration")
    _check(_integer(viewer["max_frames"]), "Invalid viewer.max_frames")
    _check(not graph["perfetto"] or graph["enabled"], "graph.perfetto requires graph.enabled")
    if preview:
        source["mode"] = "finite"
        source["duration_seconds"] = None
        output["collect"] = True
        registration["ecc"] = False
        if profile in ("default", "sliding_shack_hartmann", "split_apertures"):
            registration["enabled"] = False
    if source["mode"] == "looping":
        _check(not (output["path"] or output["collect"] or viewer["enabled"] or registration["ecc"]),
               "Export, collection, viewing, and ECC require finite input")
    for name in ("metrics", "queues"):
        for key, value in settings[name].items():
            _check(_integer(value), f"{name}.{key} must be positive")
    try:
        total = _native.file_frame_count(str(source["path"]))
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"input.path: {exc}") from exc
    start = source["start_frame"]
    end = total if source["end_frame"] is None else source["end_frame"]
    _check(start < end <= total, f"Input range must be within {total} frames")
    for section, label, active in ((aberration, "aberration", aberration["mode"] == "fixed" and profile != "fast"),
                                   (registration, "registration", registration["enabled"] and
                                    profile not in ("fast", "lsci", "pca_accumulation"))):
        if active and (section["reference_start"] is not None or section["reference_frames"] is not None):
            first = start if section["reference_start"] is None else section["reference_start"]
            last = first + ((section["reference_frames"] or count) - 1) * source["frame_step"]
            _check(last < total, f"{label} reference exceeds the recording")
    groups = max(0, 1 + (end - start - span) // stride)
    _check(groups > 0, "Input range has no complete processing group")
    used = (groups - 1) * stride + span
    _check(source["tail"] == "drop" or end == start + used, "input.tail: incomplete final processing group")
    if preview:
        groups, used = 1, span
    source["end_frame"] = start + used
    _check(not viewer["enabled"] or groups <= viewer["max_frames"], "Output exceeds viewer.max_frames")
    return DemoConfig(**settings, pipeline=profile, gaussian_width_svd=width_svd,
                      temporal_frames=count, correction_window=1,
                      output_count=groups, temporal_count=groups * accumulation)
