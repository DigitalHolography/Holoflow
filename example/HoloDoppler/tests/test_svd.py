# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Independent spatial-first SVD oracle and packet replay checks."""

from contextlib import nullcontext
import json
from pathlib import Path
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


def _study_control(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "bench/fusion"))
    import svd_control
    return svd_control


def test_linear_spectra_replay(tmp_path, hf, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "bench/fusion"))
    from linear_examples import check_spectra

    cases = {"delay", "residual", "cascade", "gain", "broadcast", "cancellation",
             "weak_mix", "weak_residual", "tiny", "weak_pair"}
    observed = {(row["case"], row["algebra"]) for row in check_spectra(hf, tmp_path)}
    assert {(case, algebra) for case in cases for algebra in (False, True)} <= observed


@pytest.mark.parametrize("n,mode,centered,extra,continuous,selected", [
    (32, "number_of_values", True, False, True, True),
    (64, "energy_fraction", True, False, True, True),
    (32, "number_of_values", True, False, False, False),
    (64, "energy_fraction", True, False, False, False),
    (32, "number_of_values", True, True, True, False),
    (64, "number_of_values", True, True, True, False),
    (32, "number_of_values", False, False, True, False),
    (16, "number_of_values", True, False, True, False),
])
def test_svd_pipeline_dispatch(tmp_path, hf, n, mode, centered, extra, continuous, selected):
    from holodoppler.pipeline import build_pipeline

    raw = np.zeros((n, 5, 7), np.uint8)
    source = tmp_path / "packet.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 8, 7, 5, n,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())
    data = profiles()["fast_fft"].model_dump(mode="json")
    data["input"]["path"] = str(source)
    data["pipeline"]["postprocessing"] = {}
    if continuous:
        data["outputs"] = dict(products=["moment0", "moment1", "moment2"])
    data["pipeline"]["partitioning"]["window_size"] = n
    data["pipeline"]["temporal_analysis"].update(
        svd=dict(mode=mode, threshold=4, remove_dc=centered),
        frequency_selection=dict(method="native_bins", ranges=[[0 if extra else 1, n//4 + 1], [3*n//4, n]]),
    )
    cfg = RunConfig.model_validate(data)
    trace = hf.trace(build_pipeline, cfg, n)
    graph = trace.to_json()
    nodes = graph["nodes"]
    assert "svd_eigensolver" in nodes and "svd_dft" not in nodes
    transform, = (node for node in nodes.values() if node["type"] == "numpy.fft.fft")
    assert transform["params"]["axis"] == 0
    assert any(node["type"] == "numpy.take" for node in nodes.values())
    assert ("flatfield_divide" in nodes) == (not continuous)
    for fusion, algebra in [(False, False), (False, True), (True, False), (True, True)]:
        cfg.cooperative_fusion = fusion
        cfg.algebraic_simplification = algebra
        assert hf.trace(build_pipeline, cfg, n).to_json() == graph
        with trace.compile(tmp_path, capture=False, fuse_tasks=fusion, cooperative_fusion=fusion,
                           algebraic_simplification=algebra, fuse_specialized_tasks=False) as execution:
            paths = execution.cooperative_paths.values()
            assert ("cuda-reduce-broadcast" in paths) == (fusion and centered)
            hf._native.flush_diagnostics()
            dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
            if not continuous:
                # The zero-denominator decision sees the source spectrum
                # even if a small floating-point difference could flip it.
                assert "cufft-f32-load" not in paths
                if algebra:
                    assert "Source FFT order | downstream decision" in dot
            if algebra and selected:
                # The optical transfer and frequency weights can amplify
                # cancellation in the projected temporal spectrum.
                assert "DFT rows blocked | unbounded projection consumer" in dot
            if algebra and selected and fusion:
                report = json.loads((execution.artifacts.directory / "plan_selection.json").read_text())
                prices = {f["label"]: (f["launches"], f["bytes"]) for f in report["forms"]}
                # Blocking the DFT rows leaves just the unchanged temporal
                # transform. Its independent F32 load can still be hosted.
                assert report["selected"] == "heuristic"
                assert report["pruned"]["original"] == "unchanged"
                assert report["fusion_trials"] == 1
                assert prices == {"heuristic": (17, 101972) if n == 32 else (25, 297580)}
                assert report["forms"][0]["regions"] == (4 if n == 32 else 7)
                assert report["launch_bytes"] == 1 << 20
                for form in report["forms"]:
                    assert form["score"] == form["bytes"] + (form["launches"] << 20)
                assert "cufft-f32-load" in paths
            assert "Fourier rows" not in dot


@pytest.mark.parametrize("export", [False, True])
@pytest.mark.parametrize("fusion", [False, True])
def test_shared_projection_replay(tmp_path, hf, export, fusion):
    from holodoppler.computations.temporal_analysis.fft import select_bins, temporal_fft

    hnp = hf.numpy
    raw = np.random.default_rng(42).integers(0, 256, (6, 32, 5, 7), dtype=np.uint8)
    source = tmp_path / "packet.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 8, 7, 5, 6*32,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())
    bins = [25, 0, 7, 16]

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=32, loop=False).to("device")
        samples = hf.batch_queue(frames, 64, 32, 32).astype(hnp.float32)
        x = (samples - hnp.mean(samples, axis=0, keepdims=True)).reshape((32, -1))
        # Distinct ascending eigenvalues make this the first four coordinate
        # axes up to sign, giving an exact reference independent of the solver.
        _, vectors = hnp.linalg.eigh(hnp.asarray(np.diag(np.arange(1, 33, dtype=np.float32))))
        basis = vectors[:, :4]
        projected = basis @ (basis.T @ x)
        spectrum = temporal_fft((x - projected).reshape((32, 5, 7)), norm="ortho")
        selected = select_bins(spectrum, bins)
        result = hf.sinks.numpy(hf.batch_queue(selected, 8, 4, 4))
        if export:
            return result, hf.sinks.numpy(hf.batch_queue(hnp.copy(projected), 64, 32, 32))
        return result

    with hf.trace(graph).compile(tmp_path, capture=False, cooperative_fusion=fusion,
                                 algebraic_simplification=True, fuse_specialized_tasks=False) as execution:
        hf._native.flush_diagnostics()
        dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
        assert ("Fourier rows" in dot) == (not fusion)
        if not fusion:
            coefficient, = (line for line in dot.splitlines() if "Fourier rows" in line)
            assert "Constant (runs once per scheduler)" in coefficient
        else:
            report = json.loads((execution.artifacts.directory / "plan_selection.json").read_text())
            prices = {f["label"]: f["score"] for f in report["forms"]}
            assert report["selected"] == "original"
            assert prices["original"] < prices["heuristic"]
        execution.start()
        actual = execution.result()
    centered = raw.astype(np.float64) - raw.mean(axis=1, keepdims=True)
    projected = centered.copy()
    projected[:, 4:] = 0
    if export:
        actual, observed = actual
        np.testing.assert_array_equal(observed, projected.reshape(-1, 35))
    expected = np.fft.fft(centered - projected, axis=1, norm="ortho")[:, bins]
    np.testing.assert_allclose(actual.reshape(expected.shape), expected,
                               rtol=2e-5, atol=2e-6 * abs(expected).max())


@pytest.mark.parametrize("n,rows,norm,real", [
    (32, list(range(7, 14)), "backward", True),
    (64, [0, 5, 23, 32], "ortho", True),
    (7, [0, 1, 5, 6], "ortho", False),
    (32, [7, 13, 19, 25], "backward", False),
])
def test_svd_fourier_rows(tmp_path, hf, monkeypatch, n, rows, norm, real):
    control = _study_control(monkeypatch)

    # A finite zero-valued source lets the collector observe the GPU constants.
    source = tmp_path / "zero.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 8, 1, 1, 1, 1, 0, bytes(35)) + bytes(1))

    def graph():
        zero = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        dft = control.fourier_rows(n, rows, norm, real)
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
@pytest.mark.parametrize("schedule", ["selected", "automatic"])
def test_paired_svd_replay(tmp_path, hf, monkeypatch, settings, schedule):
    _check_replay(tmp_path, monkeypatch, schedule, 32, settings, False, [[7, 14], [19, 26]])


@pytest.mark.parametrize("settings", [
    dict(mode="signed_count", count=0),  # Direct FFT without SVD.
    dict(mode="number_of_values", threshold=2, remove_dc=True, remove_spatial_dc=True),
])
def test_filtered_sensor_replay(tmp_path, hf, monkeypatch, settings):
    _check_replay(tmp_path, monkeypatch, "sensor", 7, settings, False, [[1, 4]],
                  filter2d=dict(inner_radius=1, outer_radius=3))


def _check_replay(tmp_path, monkeypatch, schedule, n, settings, phase, ranges, *, filter2d=None):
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
    control = _study_control(monkeypatch).explicit_projection() if schedule == "selected" else nullcontext()
    with control, h5py.File(run(cfg)) as output:
        for i in range(3):
            assert output[f"moment{i}"].shape == (6, 5, 7)
            assert output[f"moment{i}"].dtype == np.float32
        for index, packet in enumerate(packets):
            for i, expected in enumerate(reference(packet, cfg)):
                np.testing.assert_allclose(output[f"moment{i}"][index], expected, rtol=2e-4,
                                           atol=1e-5 * abs(expected).max())
