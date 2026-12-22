# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Adaptive optics geometry, device primitives, replay and archive alignment."""

import struct

import h5py
import numpy as np
import pytest
from pydantic import ValidationError

from holodoppler.config.models import RunConfig
from holodoppler.config.profiles import profiles


def recording(tmp_path, raw):
    n, h, w = raw.shape
    path = tmp_path / "input.holo"
    path.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, w, h, n, raw.nbytes,
                                 0, bytes(35)) + raw.tobytes())
    return str(path)


def settings(tmp_path, raw, method, window, mode="single_reference"):
    data = profiles()["fast_" + method + "_cao"].model_dump()
    data["input"].update(path=recording(tmp_path, raw), first_frame=1)
    data["outputs"]["batch_size"] = 3
    p = data["pipeline"]
    p["partitioning"]["window_size"] = 4
    if method == "pca":
        p["temporal_analysis"]["components"] = [1, 3]
    p["cao"].update(subapertures=3, slope_mode=mode)
    p["postprocessing"]["sliding_average"] = dict(window_size=window, discard_first=1)
    return RunConfig.model_validate(data)


def test_cao_validation():
    base = profiles()["fast_fft_cao"]
    assert base.pipeline.cao.sensor_shape((320, 512)) == (5, 5, 64, 102)
    assert base.derived()["first_corrected_frame"] == 1024
    for shape in ((6, 9), (24, 21)):
        with pytest.raises(ValueError):
            base.pipeline.cao.sensor_shape(shape)
    for modes in ([], [1], [4, 4], [11]):
        cfg = base.model_dump()
        cfg["pipeline"]["cao"]["zernike_modes"] = modes
        with pytest.raises(ValidationError):
            RunConfig.model_validate(cfg)
    for profile in ("fast_pca", "fast_fft", "oct"):
        cfg = profiles()[profile].model_dump()
        cfg["pipeline"]["cao"] = {}
        if profile == "oct":
            cfg["pipeline"]["propagation"] = dict(method="fresnel", distance_m=0.002)
        else:
            cfg["pipeline"]["temporal_analysis"]["transform_order"] = "spatial_first"
        with pytest.raises(ValidationError):
            RunConfig.model_validate(cfg)


@pytest.mark.parametrize("fusion", [False, True])
def test_peak_indices_and_warmup(tmp_path, hf, fusion):
    hnp = hf.numpy
    raw = np.zeros((4, 1, 65540), np.uint16)
    raw[0, 0, 1] = 100
    raw[1, 0, 65537:] = 65535
    raw[2, 0, 3] = 1
    raw[3, 0, [31, 32]] = 10
    path = recording(tmp_path, raw)

    def graph():
        frames = hf.sources.holofile(path, batch_size=1, loop=False).to("device")
        values = frames.astype(hnp.float32).reshape((1, raw.shape[-1]))
        peak = hnp.argmax(values, axis=-1, keepdims=True)
        maximum = hnp.take_along_axis(values, peak, axis=-1)
        power = hnp.square(maximum).reshape((1, 1, 1))
        valid = hf.sliding_average(hnp.copy(power), 4, 1, discard_first=1)
        mask = hnp.greater(maximum, 10.0)
        return tuple(hf.sinks.numpy(t) for t in (peak, valid, mask))

    with hf.trace(graph).compile(capture=False, fuse_tasks=fusion, cooperative_fusion=fusion,
                                 fuse_specialized_tasks=False) as execution:
        execution.start()
        peaks, valid, mask = execution.result()
    assert peaks.dtype == np.uint32
    np.testing.assert_array_equal(peaks.ravel(), [1, 65537, 3, 31])
    np.testing.assert_array_equal(valid.ravel(), np.square(raw.astype(np.float32).max((1, 2))[1:]))
    np.testing.assert_array_equal(mask.ravel(), [1, 1, 0, 0])


@pytest.mark.parametrize("mode,grid", [("single_reference", 3), ("full_pairwise", 3),
                                       ("full_pairwise", 5)])
def test_native_stages(tmp_path, hf, mode, grid):
    from holoflow._graph import operation
    from holodoppler.computations.adaptive_optics import sensor_images, fit_coefficients, zernike_phase

    shape = (8 * grid + 1, 9 * grid + 1)
    raw = np.random.default_rng(42).integers(0, 512, (6, *shape), dtype=np.uint16)
    config = settings(tmp_path, raw, "fft", 1, mode)
    if grid == 5:
        # All 25 vertices participate, exercising both the 256-pair FFT and its 44-pair tail.
        config.pipeline.cao.subapertures = grid
        config.pipeline.cao.skip_outside_pupil = False
        config.pipeline.cao.zernike_modes = tuple(range(2, 11))
    modes = config.pipeline.cao.zernike_modes
    geometry = {"lambda": 852e-9, "dx": 20e-6, "dy": 20e-6, "subaperture_height": 8,
                "subaperture_width": 9, "stride_y": 8, "stride_x": 9,
                "skip_subapertures_outside_pupil": config.pipeline.cao.skip_outside_pupil}

    def graph():
        frames = hf.sources.holofile(config.input.path, batch_size=2, loop=False).to("device")
        planes = frames.astype(hf.float32)
        tiled = hf.short_time_fresnel_diffraction(planes, 852e-9, 20e-6, 20e-6, 0.49, 8, 9, 8, 9)
        sensor = hf.fft.fftshift(hf.mean(tiled, axis=0, keepdims=True), axes=(-2, -1))
        images = sensor_images(planes, config)
        slopes = operation("ShackHartmannSlopes", (images,), dict(
            geometry, mode=mode, z=0.49, correlation_roi=dict(cx=0.5, cy=0.5, rx=0.9, ry=0.9, angle=0.0)))
        fit = operation("ZernikeFromSlopes", (slopes,), dict(geometry, indexes=modes))[0, 0]
        coefficients = fit_coefficients(images, config)
        phase = zernike_phase(coefficients, modes, shape)
        expected = hf.zernike_phase(coefficients, modes, *shape, dx=geometry["dx"], dy=geometry["dy"])
        outputs = (sensor, images, fit, coefficients, expected, phase,
                   hf.correct_phase(planes, phase), planes * hf.numpy.exp(phase * -1j))
        return tuple(hf.sinks.numpy(t) for t in outputs)

    with hf.trace(graph).compile(capture=False, fuse_tasks=False) as execution:
        execution.start()
        values = execution.result()
    if grid == 5:
        np.testing.assert_array_equal(values[3].reshape(-1, len(modes))[:, :2], 0)
    for i, (native, traced) in enumerate(zip(values[::2], values[1::2])):
        assert native.size and np.any(native)
        np.testing.assert_allclose(traced, native, rtol=2e-4,
                                   atol=5e-5 if i == 1 else 2e-6 * abs(native).max())


@pytest.mark.parametrize("method,mode,window,fusion", [
    ("fft", "single_reference", 4, True),
    ("pca", "full_pairwise", 3, False),
    ("fft", "full_pairwise", 1, False),
    ("pca", "single_reference", 2, True),
])
def test_corrected_archive(tmp_path, hf, capsys, method, mode, window, fusion):
    from holodoppler.pipeline import build_pipeline
    from holodoppler.runtime.runner import run

    raw = np.random.default_rng(27).integers(0, 512, (43, 25, 28), dtype=np.uint16)
    if method == "pca":
        # Separate the temporal eigenvalues so float32 and float64 select the same
        # modes. A nearly degenerate eigenspace can rotate the individual vectors.
        for i in range(4):
            raw[1+i::4] *= i + 1
    config = settings(tmp_path, raw, method, window, mode)
    config.cooperative_fusion = fusion
    if method == "fft" and window == 1:
        data = config.model_dump()
        data["pipeline"]["temporal_analysis"]["svd"] = dict(mode="signed_count", count=1)
        config = RunConfig.model_validate(data)
    graph = hf.trace(build_pipeline, config, 41)
    kinds = {node["type"] for node in graph.to_json()["nodes"].values()}
    assert {"numpy.argmax", "numpy.take", "numpy.greater", "numpy.take_along_axis"} <= kinds
    assert not kinds.intersection({"ShackHartmannSlopes", "CorrectPhase", "ZernikePhase",
                                   "ZernikeFromSlopes", "ShortTimeFresnelDiffraction", "Roll"})
    count = 11 - window
    first = 1 + (window // 2) * 4
    name = "moment0" if method == "fft" else "pca_sum"
    with h5py.File(run(config)) as archive:
        assert f"{count} matched, 0 unmatched" in capsys.readouterr().out
        assert archive["cao_coefficients"].shape == (count, 3)
        assert archive["cao_shack_hartmann"].shape == (count, 3, 3, 8, 9)
        phase = archive["cao_phase"][:]
        assert phase.shape == (count, 25, 28) and np.any(phase)
        for key in ("cao_coefficients", "cao_shack_hartmann", "cao_phase", name):
            assert archive[key].dtype == np.float32
            assert archive[key].attrs["first_frame"] == first
            assert np.isfinite(archive[key][:]).all()
        originals = archive[name][:]
        averaged = archive[name + "_avg"]
        assert averaged.shape == (count - window, 25, 28)
        assert averaged.attrs["first_frame"] == first + 4
        for i, image in enumerate(averaged):
            np.testing.assert_allclose(image, originals[i+1:i+1+window].mean(0), rtol=2e-5,
                                       atol=2e-6 * abs(originals).max())
        # Reconstruct the delayed packet independently using the saved phase.
        y, x = np.indices((25, 28))
        lens = np.exp(1j * np.pi * ((y - 12)**2 + (x - 14)**2) * (20e-6)**2 / (852e-9 * 0.49))
        for i, original in enumerate(originals):
            start = first + i * 4
            packet = raw[start:start+4].astype(float)
            samples = packet.reshape(4, -1)
            if method == "pca":
                vectors = np.linalg.eigh(samples @ samples.T)[1]
                planes = (vectors[:, 1:3].T @ samples).reshape(2, 25, 28)
            else:
                if window == 1:
                    v = np.linalg.eigh(samples @ samples.T)[1][:, -1:]
                    packet = (samples - v @ (v.T @ samples)).reshape(packet.shape)
                planes = np.fft.fft(packet, axis=0)[list(config.fft_bins())]
            field = np.fft.fft2(planes * np.exp(-1j * phase[i]) * lens)
            image = (abs(field)**2 if method == "fft" else abs(field)).sum(0)
            np.testing.assert_allclose(original, np.fft.fftshift(image), rtol=2e-4,
                                       atol=1e-5 * image.max())


@pytest.mark.parametrize("packets", [2, 3, 5])
def test_short_recording(tmp_path, hf, packets):
    from holodoppler.runtime.runner import run

    raw = np.zeros((1 + 4 * packets, 25, 28), np.uint16)
    config = settings(tmp_path, raw, "fft", 3)
    with h5py.File(run(config)) as archive:
        assert archive["cao_phase"].shape == (packets - 2, 25, 28)
        assert archive["moment0_avg"].shape == (0, 25, 28)
        assert not np.any(archive["cao_phase"][:])


def test_sensor_only_rolling_history(tmp_path, hf):
    from holodoppler.runtime.runner import run

    raw = np.random.default_rng(16).integers(0, 512, (37, 25, 28), dtype=np.uint16)
    config = settings(tmp_path, raw, "fft", 1)
    config.outputs.products = ["cao_shack_hartmann"]
    with h5py.File(run(config)) as archive:
        single = archive["cao_shack_hartmann"][:]
    assert single.shape == (9, 3, 3, 8, 9)
    assert np.any(single[0] != single[-1])
    config.pipeline.postprocessing.sliding_average.window_size = 3
    with h5py.File(run(config, overwrite=True)) as archive:
        assert list(archive) == ["cao_shack_hartmann"]
        tiles = archive["cao_shack_hartmann"]
        assert tiles.shape == (7, 3, 3, 8, 9)
        assert tiles.attrs["first_frame"] == 5
        expected = np.stack([single[i:i+3].mean(axis=0) for i in range(7)])
        np.testing.assert_allclose(tiles[:], expected, rtol=2e-5, atol=2e-6 * expected.max())


def test_steady_state_flatfield_only(tmp_path, hf):
    from holodoppler.pipeline import build_pipeline

    raw = np.zeros((9, 25, 28), np.uint16)
    config = settings(tmp_path, raw, "fft", 1)
    config.pipeline.postprocessing.sliding_average = None
    config.steady_state = True
    config.outputs.products = ["moment0_ff"]
    config.outputs.uint8_ranges = "auto"
    assert hf.trace(build_pipeline, config, 9)


def test_fused_phase_and_normalization(tmp_path, hf):
    """Keep the exported phase and reject accidental fallback to separate pointwise kernels."""
    hnp = hf.numpy
    raw = np.random.default_rng(7).integers(0, 10, (5, 16, 17), dtype=np.uint16)
    raw[0] = 0
    path = recording(tmp_path, raw)

    def graph():
        src = hf.sources.holofile(path, batch_size=1, loop=False).to("device")
        phase = src.astype(hnp.float32) * 0.125
        phasor = hnp.exp(phase * -1j, node_id="phase_factor")
        cross = phase * phasor
        magnitude = hnp.abs(cross)
        valid = hnp.greater(magnitude, 1e-12)
        unit = cross / hnp.where(valid, magnitude, 1.0)
        normalized = hnp.where(valid, unit, 0.0, node_id="normalized_cross_power")
        return tuple(hf.sinks.numpy(t) for t in (phase, phasor, normalized))

    trace = hf.trace(graph)
    phase = raw.astype(np.float32) * 0.125
    phasor = np.exp(-1j * phase)
    expected = (phase, phasor, np.where(phase > 0, phasor, 0))
    for fusion in (False, True):
        with trace.compile(capture=False, fuse_tasks=fusion, cooperative_fusion=fusion,
                           fuse_specialized_tasks=False) as execution:
            if fusion:
                fused = {node for group in execution.cooperative_stages.values() for node in group}
                assert {"phase_factor", "normalized_cross_power"} <= fused
            execution.start()
            results = execution.result()
            assert np.signbit(results[1][0].imag).all()
            for actual, reference in zip(results, expected):
                np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=1e-6)
