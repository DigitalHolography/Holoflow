# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Independent spatial-first SVD oracle and packet replay checks."""

from functools import partial
import struct

import h5py
import numpy as np
from pydantic import ValidationError
import pytest

from holodoppler.config.models import RunConfig
from holodoppler.config.profiles import profiles


@pytest.mark.parametrize("settings", [
    dict(mode="signed_count", count=True), dict(mode="signed_count", count=32),
    dict(mode="signed_count", count=-32), dict(mode="signed_count", count=2, remove_dc=True),
    dict(mode="number_of_values", threshold=True), dict(mode="energy_fraction", energy_fraction=0),
    dict(mode="amplitude_threshold", nyquist_width_bins=0), dict(mode="effective_rank", count=1),
    dict(mode="participation_ratio", participation_ratio_multiplier=-1),
    dict(mode="number_of_values", nyquist_energy_fraction=1.1),
])
def test_invalid_svd(settings):
    data = profiles()["fast_fft"].model_dump(mode="json")
    data["pipeline"]["temporal_analysis"]["svd"] = settings
    with pytest.raises(ValidationError):
        RunConfig.model_validate(data)


def reference(raw, cfg):
    """Propagate every frame, then remove modes using a direct complex SVD."""
    n, h, w = raw.shape
    analysis = cfg.pipeline.temporal_analysis
    optics = cfg.pipeline.propagation
    settings = analysis.svd
    dy, dx = cfg.acquisition.pixel_pitch_m
    wavelength_z = cfg.acquisition.wavelength_m * optics.distance_m
    x = (np.arange(w) - round(w / 2)) * dx
    y = (np.arange(h) - round(h / 2)) * dy
    phase = np.pi * (x**2 + y[:, None]**2) / wavelength_z
    mask = cfg.pipeline.filter2d
    if mask is not None:
        r = np.hypot((np.arange(h) - h // 2)[:, None], np.arange(w) - w // 2)
        band = np.fft.ifftshift((r >= mask.inner_radius) & (r < mask.outer_radius))
        raw = np.fft.ifft2(np.fft.fft2(raw.astype(np.float64)) * band)
    field = np.fft.fft2(raw * np.exp(1j * phase), norm=optics.normalization)
    if optics.apply_output_phase_offset:
        fx, fy = np.fft.fftfreq(w, dx), np.fft.fftfreq(h, dy)
        field *= np.exp(1j * np.pi * wavelength_z * (fx**2 + fy[:, None]**2))

    signed = settings.mode == "signed_count"
    if signed or settings.threshold >= 0:
        if not signed and settings.remove_dc:
            field -= field.mean(axis=0)
        if not signed and settings.remove_spatial_dc:
            field -= field.mean(axis=(1, 2), keepdims=True)
        matrix = field.reshape(n, -1)
        u, s, _ = np.linalg.svd(matrix, full_matrices=False)
        energy = s**2
        if signed:
            count = abs(settings.count)
        elif settings.mode == "number_of_values":
            count = int(settings.threshold)
        elif settings.mode == "amplitude_threshold":
            count = np.count_nonzero(energy > settings.threshold)
        elif not energy.sum():
            count = 0
        else:
            p = energy / energy.sum()
            if settings.mode == "effective_rank":
                p = p[p > 0]
                count = np.ceil(settings.effective_rank_multiplier * np.exp(-p @ np.log(p)))
            elif settings.mode == "participation_ratio":
                count = np.ceil(settings.participation_ratio_multiplier / (p @ p))
            else:
                cutoff = settings.energy_fraction - n * np.finfo(np.float32).eps
                count = np.searchsorted(np.cumsum(p), cutoff) + 1
        reject = np.arange(n) < count
        if signed and settings.count < 0:
            reject = reject[::-1]
        if not signed and settings.remove_nyquist_modes:
            power = np.abs(np.fft.fft(u, axis=0))**2
            distance = n * (0.5 - np.abs(np.fft.fftfreq(n)))
            weights = np.exp(-0.5 * (distance / settings.nyquist_width_bins)**2)
            reject |= (weights @ power) / power.sum(axis=0) >= settings.nyquist_energy_fraction
        basis = u[:, reject]
        matrix -= basis @ (basis.conj().T @ matrix)
        field = matrix.reshape(n, h, w)
        if reject.all():
            field.fill(0)

    bins = cfg.fft_bins()
    power = np.abs(np.fft.fft(field, axis=0, norm=analysis.normalization)[list(bins)])**2
    freq = np.array(list(bins.values()))[:, None, None]
    return np.stack([np.fft.fftshift((power * freq**i).sum(axis=0)) for i in range(3)])


@pytest.mark.parametrize("n", [32, 64])
def test_selected_projection_dispatch(hf, n):
    from holodoppler.computations.temporal_analysis.svd import _use_selected

    positive = list(range(1, n // 4 + 1))
    bins = positive + [n - k for k in reversed(positive)]
    assert _use_selected(n, bins, centered=True, real=True, cooperative=True)
    assert not _use_selected(n, [0, *bins], True, True, True)
    assert not _use_selected(n, bins, False, True, True)
    assert not _use_selected(n, bins, True, False, True)
    assert not _use_selected(n, bins, True, True, False)
    assert not _use_selected(16, [1, 15], True, True, True)


@pytest.mark.parametrize("low_hz,selected", [(8000, True), (5000, False)])
def test_svd_pipeline_dispatch(tmp_path, hf, low_hz, selected):
    from holodoppler.pipeline import build_pipeline

    raw = np.zeros((32, 5, 7), np.uint8)
    source = tmp_path / "packet.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 8, 7, 5, 32,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())
    data = profiles()["fast_fft"].model_dump(mode="json")
    data["input"]["path"] = str(source)
    data["pipeline"]["postprocessing"] = {}
    data["pipeline"]["temporal_analysis"].update(
        svd=dict(mode="number_of_values", threshold=4, remove_dc=True),
        frequency_selection=dict(method="absolute_hz", ranges=[[low_hz, 16000]]),
    )
    cfg = RunConfig.model_validate(data)
    trace = hf.trace(build_pipeline, cfg, 32)
    nodes = trace.to_json()["nodes"]
    assert "svd_eigensolver" in nodes
    assert not any(node["type"] == "numpy.array" for node in nodes.values())
    transforms = [node for node in nodes.values() if node["type"] == "numpy.fft.fft"]
    if selected:
        assert not transforms
        reversed_view, = (name for name, node in nodes.items() if node["type"] == "numpy.slice"
                          and node["params"]["slices"] == [dict(start=None, stop=None, step=-1)])
        inputs = {(edge["to"], edge["in"]): edge["from"] for edge in trace.to_json()["edges"]}
        conjugate, = (name for name, node in nodes.items() if node["type"] == "numpy.conj"
                      and inputs[name, 0] == reversed_view)
        pair, = (name for name, node in nodes.items() if node["type"] == "numpy.concatenate"
                 and inputs.get((name, 1)) == conjugate)
        assert inputs[pair, 0] == inputs[reversed_view, 0]
        with trace.compile(tmp_path, capture=False, cooperative_fusion=True, fuse_specialized_tasks=False) as execution:
            assert "cuda-reduce-broadcast" in execution.cooperative_paths.values()
            hf._native.flush_diagnostics()
            dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
            coefficient, = (line for line in dot.splitlines() if 'label="svd_dft' in line)
            assert "Constant (runs once per scheduler)" in coefficient
    else:
        assert "svd_dft" not in nodes
        assert len(transforms) == 1 and transforms[0]["params"]["axis"] == 0


@pytest.mark.parametrize("n,rows,norm,real", [
    (32, list(range(7, 14)), "backward", True),
    (64, [0, 5, 23, 32], "ortho", True),
    (7, [0, 1, 5, 6], "ortho", False),
    (32, [7, 13, 19, 25], "backward", False),
])
def test_svd_fourier_rows(tmp_path, hf, n, rows, norm, real):
    from holodoppler.computations.temporal_analysis.svd import _fourier_rows

    # A finite zero-valued source lets the collector observe the GPU constants.
    source = tmp_path / "zero.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 8, 1, 1, 1, 1, 0, bytes(35)) + bytes(1))

    def graph():
        zero = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        dft = _fourier_rows(n, rows, norm, real)
        return hf.sinks.numpy(dft + zero.reshape((1, 1)).astype(hf.numpy.float32))

    trace = hf.trace(graph)
    assert not any(node["type"] == "numpy.array" for node in trace.to_json()["nodes"].values())
    with trace.compile(capture=False, cooperative_fusion=True, fuse_specialized_tasks=False) as execution:
        execution.start()
        actual = execution.result()
    expected = np.fft.fft(np.eye(n), axis=0, norm=norm)[rows]
    if real:
        expected = np.vstack((expected.real, expected.imag))
    np.testing.assert_allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize("schedule", ["spatial", "sensor", "selected"])
@pytest.mark.parametrize("n,settings,phase", [
    (32, dict(mode="signed_count", count=4), False),
    (7, dict(mode="signed_count", count=0), False),
    (7, dict(mode="signed_count", count=2), False),
    (8, dict(mode="signed_count", count=-2), False),
    (8, dict(mode="signed_count", count=-6), False),
    (8, dict(mode="signed_count", count=6), False),
    (7, dict(mode="number_of_values", threshold=2, remove_dc=True, remove_spatial_dc=True), True),
    (8, dict(mode="number_of_values", threshold=99), False),
    (8, dict(mode="amplitude_threshold", threshold=1e6, remove_dc=True), False),
    (7, dict(mode="effective_rank", effective_rank_multiplier=0.4, remove_dc=True), False),
    (8, dict(mode="participation_ratio", participation_ratio_multiplier=0.6,
             remove_dc=True, remove_spatial_dc=True), False),
    (7, dict(mode="energy_fraction", energy_fraction=0.55, remove_dc=True,
             remove_nyquist_modes=True, nyquist_width_bins=1), False),
    (8, dict(mode="number_of_values", threshold=-1, remove_dc=True, remove_nyquist_modes=True), False),
])
def test_svd_replay(tmp_path, hf, monkeypatch, schedule, n, settings, phase):
    ranges = [[1 if n != 8 else 0, 2], [4, n]]
    _check_replay(tmp_path, monkeypatch, schedule, n, settings, phase, ranges)


@pytest.mark.parametrize("settings", [
    dict(mode="signed_count", count=4),
    dict(mode="number_of_values", threshold=4, remove_dc=True),
])
def test_paired_svd_replay(tmp_path, hf, monkeypatch, settings):
    _check_replay(tmp_path, monkeypatch, "selected", 32, settings, False, [[7, 14], [19, 26]])


@pytest.mark.parametrize("settings", [
    dict(mode="signed_count", count=0),  # Direct FFT without SVD.
    dict(mode="number_of_values", threshold=2, remove_dc=True, remove_spatial_dc=True),
])
def test_filtered_sensor_replay(tmp_path, hf, monkeypatch, settings):
    _check_replay(tmp_path, monkeypatch, "sensor", 7, settings, False, [[1, 4]],
                  filter2d=dict(inner_radius=1, outer_radius=3))


def _check_replay(tmp_path, monkeypatch, schedule, n, settings, phase, ranges, *, filter2d=None):
    from holodoppler import pipeline
    from holodoppler.runtime.runner import run

    rng = np.random.default_rng(814)
    packets = rng.integers(0, 25, size=(6, n, 5, 7), dtype=np.uint8)
    if n == 32:
        # Orthogonal rows, with ties away from the split after the four strongest modes.
        packets.fill(0)
        for i, packet in enumerate(packets):
            indices = np.arange(n)
            packet.reshape(n, -1)[indices, (indices + i) % 35] = (indices // 2 + i + 1) * 8
    else:
        packets *= np.arange(1, n + 1, dtype=np.uint8)[None, :, None, None]
    packets[0].fill(0)
    source = tmp_path / "svd.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 8, 7, 5, 6*n,
                                   packets.nbytes, 0, bytes(35)) + packets.tobytes())
    data = profiles()["fast_fft"].model_dump(mode="json")
    data.update(prepare_cuda=False, cooperative_fusion=n != 7)
    data["input"]["path"] = str(source)
    data["pipeline"]["partitioning"]["window_size"] = n
    data["pipeline"]["filter2d"] = filter2d
    data["pipeline"]["postprocessing"] = {}
    data["pipeline"]["propagation"].update(apply_output_phase_offset=phase,
                                           normalization="backward" if n == 8 else "ortho")
    data["pipeline"]["temporal_analysis"].update(
        svd=settings, transform_order="spatial_first" if schedule == "spatial" else "temporal_first",
        normalization="backward" if n == 8 else "ortho",
        frequency_selection=dict(method="native_bins", ranges=ranges),
    )
    data["outputs"] = dict(products=["moment0", "moment1", "moment2"])
    cfg = RunConfig.model_validate(data)
    assert cfg.derived()["svd"]["mode"] == settings["mode"]
    monkeypatch.setattr(pipeline.svd, "spectrum", partial(pipeline.svd.spectrum, selected=schedule == "selected"))
    with h5py.File(run(cfg)) as output:
        for i in range(3):
            assert output[f"moment{i}"].shape == (6, 5, 7)
            assert output[f"moment{i}"].dtype == np.float32
        for index, packet in enumerate(packets):
            for i, expected in enumerate(reference(packet, cfg)):
                np.testing.assert_allclose(output[f"moment{i}"][index], expected, rtol=2e-4,
                                           atol=1e-5 * abs(expected).max())
