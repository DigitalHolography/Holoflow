# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Selected-depth pupil calibration, graph synchronization and OCT archive alignment."""

from pathlib import Path
import struct
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from pydantic import ValidationError

from holodoppler.config.cao import AdaptiveOptics
from holodoppler.config.models import RunConfig
from holodoppler.config.profiles import profiles


def recording(tmp_path, data):
    n, h, w = data.shape
    path = tmp_path / "test.holo"
    path.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, w, h, n, data.nbytes, 0,
                                 bytes(35)) + data.tobytes())
    return str(path)


def test_cao_parameters():
    legacy = AdaptiveOptics()
    assert legacy.correlation_roi.pattern == "cosine" and legacy.correlation_roi.radius == 0.9
    assert legacy.correction_gain == 1 and not legacy.transync.enabled
    assert AdaptiveOptics(correlation_roi=dict(radius=1.5)).correlation_roi.radius == 1.5
    for changes in (dict(transync=dict(enabled=True)), dict(transync=dict(c=1)),
                    dict(correlation_roi=dict(radius=0)), dict(correction_gain=float("nan"))):
        with pytest.raises(ValidationError):
            AdaptiveOptics(**changes)


def test_box_boundary(hf):
    from holodoppler.computations.adaptive_optics.slopes import box_mask

    expected = np.zeros((10, 10), dtype=bool)
    expected[4:6, 4:6] = True
    np.testing.assert_array_equal(box_mask(10, 10, 0.05), expected)
    assert box_mask(7, 10, 0.5).all()


@pytest.mark.parametrize("fusion", [False, True])
def test_transync(tmp_path, hf, monkeypatch, fusion):
    from holodoppler.computations.adaptive_optics.transync import synchronize

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))
    from holography_demo import transync

    # Six vertices. A single corrupt x measurement must drop the whole 2D
    # edge, and the next replay must start from the complete graph again.
    n = 6
    pairs = np.triu_indices(n, 1)
    rng = np.random.default_rng(39)
    shifts = rng.integers(-1000, 1000, size=(4, len(pairs[0]), 2))
    shifts[0] = 0
    shifts[0, 0, 0] = 600
    shifts[1] = 0
    # Tied cross-component residuals disconnect two internally connected components.
    i, j = pairs
    shifts[2] = 0
    shifts[2, (i < 2) & (j >= 2), 0] = [300, -300, 300, -300, -300, 300, -300, 300]
    path = recording(tmp_path, (shifts + 1024).astype(np.uint16))
    settings = AdaptiveOptics(slope_mode="full_pairwise", transync=dict(enabled=True, max_iterations=4)).transync
    reference = SimpleNamespace(transync_c=settings.c, transync_max_iterations=settings.max_iterations,
                                transync_min_threshold=settings.min_threshold)

    def graph():
        frames = hf.sources.holofile(path, batch_size=1, loop=False).to("device")
        edges = frames[0].astype(hf.numpy.float32) - 1024
        _, selected, mask = synchronize(edges, pairs, n, settings)
        return hf.sinks.numpy(selected), hf.sinks.numpy(mask)

    with hf.trace(graph).compile(capture=False, fuse_tasks=fusion, cooperative_fusion=fusion,
                                 fuse_specialized_tasks=False) as execution:
        execution.start()
        fit, retained = execution.result()
    fit = fit.reshape(len(shifts), n, 2)
    retained = retained.reshape(len(shifts), -1)
    for k, edges in enumerate(shifts):
        matrix = transync.measurements(edges, n)
        expected = transync.synchronize(matrix, matrix.mean(axis=1), reference)
        np.testing.assert_array_equal(retained[k], expected.retained)
        np.testing.assert_allclose(fit[k], expected.slopes, atol=1e-4, rtol=2e-5)


@pytest.mark.parametrize("profile", ["oct_cao", "oct_cao_depth"])
def test_pupil_defocus(tmp_path, hf, profile):
    from holodoppler.computations.adaptive_optics.pupil import measure

    # A quadratic phase with exactly one pixel of shift per adjacent tile.
    config = profiles()[profile]
    config.pipeline.cao = AdaptiveOptics(slope_mode="full_pairwise", correlation_roi=dict(pattern="box", radius=0.5))
    side = 100
    path = recording(tmp_path, np.broadcast_to(np.array([0, 1, 2], np.uint16)[:, None, None], (3, side, side)))
    y, x = (np.indices((side, side)) - (side - 1) / 2) / (side / 2)
    amplitude = 2*np.pi*2.5**2 / (4*np.sqrt(3))
    defocus = amplitude * np.sqrt(3) * (2*(x*x + y*y) - 1)

    def graph():
        frames = hf.sources.holofile(path, batch_size=1, loop=False).to("device")
        phase = (frames.astype(hf.numpy.float32) - 1) * hf.numpy.asarray(np.fft.ifftshift(defocus))
        products = measure(hf.numpy.exp(phase * 1j), config)
        return hf.sinks.numpy(products["cao_coefficients"]), hf.sinks.numpy(products["cao_phase"])

    with hf.trace(graph).compile(capture=False, fuse_tasks=False) as execution:
        execution.start()
        coefficients, phase = execution.result()
    expected = np.array([[-amplitude, 0, 0], [0, 0, 0], [amplitude, 0, 0]])
    np.testing.assert_allclose(coefficients.reshape(3, 3), expected, atol=5e-5)
    np.testing.assert_allclose(phase.reshape(3, side, side), np.stack([-defocus, defocus*0, defocus]), atol=2e-4)


@pytest.mark.parametrize("fusion,start,width,gain", [(False, 1, 1, 1.0), (True, 3, 0, -0.5), (True, 0, 0, 0.0)])
def test_oct_cao_archive(tmp_path, hf, fusion, start, width, gain):
    from holodoppler.runtime.runner import run

    data = profiles()["oct_cao"].model_dump()
    raw = np.random.default_rng(122).integers(0, 512, (14, 25, 28), dtype=np.uint16)
    data["input"].update(path=recording(tmp_path, raw), first_frame=1)
    data["outputs"].update(directory=str(tmp_path), batch_size=2, export_graphs=False, export_perfetto=False)
    data["cooperative_fusion"] = fusion
    data["acquisition"]["pixel_pitch_m"] = [12e-6, 14e-6]
    data["pipeline"].update(
        partitioning=dict(window_size=4), filter2d=dict(inner_radius=2, outer_radius=14),
        cuts=dict(z=dict(start=start, width=width), y=dict(start=8, width=2), x=dict(start=5, width=3)),
        cao=dict(slope_mode="full_pairwise", subapertures=3, correction_gain=gain,
                 correlation_roi=dict(pattern="box", radius=0.5), transync=dict(enabled=True, max_iterations=2)))
    config = RunConfig.model_validate(data)
    path = run(config)
    assert path.name == "test_oct_cao.h5"
    z = slice(start, start + width + 1)
    fy, fx = np.fft.fftfreq(25, 12e-6)[:, None], np.fft.fftfreq(28, 14e-6)
    transfer = np.exp(2j*np.pi*0.002*np.sqrt((852e-9)**-2 - fy**2 - fx**2))
    y, x = np.indices((25, 28))
    radius = np.fft.ifftshift(np.hypot(y - 12, x - 14))
    transfer *= (radius >= 2) & (radius < 14)
    with h5py.File(path) as archive:
        assert set(archive) == set(config.outputs.products) | {"cao_pair_indices"}
        assert archive.attrs["cao_delay_packets"] == 0
        assert archive.attrs["cao_z_start"] == z.start and archive.attrs["cao_z_stop"] == z.stop
        for key in config.outputs.products:
            assert archive[key].dtype == np.float32
            assert len(archive[key]) == 3 and archive[key].attrs["first_frame"] == 1
            assert np.isfinite(archive[key][:]).all()
        assert archive["cao_shifts"].shape == (3, len(archive["cao_pair_indices"]), 2)
        assert np.any(archive["cao_phase"][:])
        for k in range(3):
            spectrum = np.fft.fft(raw[1+4*k:5+4*k].astype(float), axis=0)
            pupil = np.fft.fft2(spectrum) * transfer
            centered = np.fft.fftshift(pupil[z], axes=(-2, -1))[:, :24, :27]
            tiles = centered.reshape(-1, 3, 8, 3, 9).transpose(0, 1, 3, 2, 4)
            sensor = np.abs(np.fft.ifft2(tiles)).mean(0)
            pupil[z] *= np.exp(-1j*gain*np.fft.ifftshift(archive["cao_phase"][k]))
            mag = np.abs(np.fft.ifft2(pupil))
            views = dict(oct_xy=mag[z].mean(0), oct_xz=mag[:, 8:11].mean(1),
                         oct_yz=mag[:, :, 5:9].mean(2).T, cao_shack_hartmann=sensor)
            for name, image in views.items():
                np.testing.assert_allclose(archive[name][k], image, rtol=2e-4, atol=1e-5*image.max())


def test_oct_cao_diagnostics_only(tmp_path, hf):
    from holodoppler.runtime.runner import run

    data = profiles()["oct_cao"].model_dump()
    raw = np.zeros((8, 24, 24), dtype=np.uint16)
    data["input"].update(path=recording(tmp_path, raw))
    data["outputs"] = dict(directory=str(tmp_path), products=["cao_phase", "cao_coefficients"])
    data["pipeline"].update(
        partitioning=dict(window_size=4), filter2d=None,
        cuts=dict(z=dict(start=1, width=0), y=dict(start=8, width=2), x=dict(start=5, width=3)),
        cao=dict(slope_mode="single_reference", subapertures=3, correlation_roi=dict(radius=1.5)))
    with h5py.File(run(RunConfig.model_validate(data))) as archive:
        assert set(archive) == {"cao_phase", "cao_coefficients"}
        assert archive["cao_phase"].shape == (2, 24, 24)
        np.testing.assert_array_equal(archive["cao_phase"][:], 0)
        np.testing.assert_array_equal(archive["cao_coefficients"][:], 0)


def test_depth_scan_configuration():
    data = profiles()["oct_cao_depth"].model_dump()
    pipeline = data["pipeline"]
    assert pipeline["cuts"] is None
    windows = RunConfig.model_validate(data).derived()["depth_windows"]
    assert len(windows) == 32 and windows[0] == (0, 16) and windows[-1] == (496, 512)
    for change in (dict(window_size=0), dict(start=1), dict(stop=528),
                   dict(min_feature_fraction=-0.1), dict(min_retained_fraction=1.1)):
        with pytest.raises(ValidationError):
            RunConfig.model_validate(dict(data, pipeline=dict(pipeline, depth_scan={**pipeline["depth_scan"], **change})))
    for change in (dict(cao=None), dict(depth_scan=None)):
        with pytest.raises(ValidationError):
            RunConfig.model_validate(dict(data, pipeline={**pipeline, **change}))
    for change in (dict(products=["oct_xz"]), dict(products=["cao_phase"]), dict(export_hdf5=False)):
        with pytest.raises(ValidationError):
            RunConfig.model_validate(dict(data, outputs={**data["outputs"], **change}))


@pytest.mark.parametrize("fusion,screen", [(True, True), (False, False)])
def test_depth_scan_recording(tmp_path, hf, fusion, screen):
    from holodoppler.pipeline import build_pipeline
    from holodoppler.runtime.runner import run

    # A complete flat packet between two distinct recordings checks for stale
    # estimates when reusing the GPU estimator and crossing download boundaries.
    data = profiles()["oct_cao_depth"].model_dump()
    raw = np.random.default_rng(59).integers(0, 1024, (26, 25, 28), dtype=np.uint16)
    raw[9:17] = 0
    data["input"].update(path=recording(tmp_path, raw), first_frame=1)
    data["outputs"].update(directory=str(tmp_path), batch_size=2, export_graphs=False, export_perfetto=False)
    data["cooperative_fusion"] = fusion
    data["pipeline"].update(
        partitioning=dict(window_size=8), filter2d=None,
        depth_scan=dict(start=1, stop=7, window_size=2, min_feature_fraction=float(screen),
                        min_retained_fraction=0.0, report_html=screen),
        cao=dict(slope_mode="full_pairwise", subapertures=3, correction_gain=-1.0,
                 correlation_roi=dict(pattern="box", radius=0.5), transync=dict(enabled=True, max_iterations=2)))
    config = RunConfig.model_validate(data)
    kinds = [node["type"] for node in hf.trace(build_pipeline, config, 25).to_json()["nodes"].values()]
    assert kinds.count("numpy.argmax") == 1
    path = run(config)
    assert path.name == "test_oct_cao_depth.h5"
    page = path.with_suffix("") / "comparison.html"
    assert page.exists() == screen
    if screen:
        html = page.read_text(encoding="utf-8")
        assert "/*DATA*/" not in html and 'id="depth"' in html and 'id="chart"' in html
        assert len(list((page.parent / "previews").glob("*.png"))) == 27
    fy, fx = np.fft.fftfreq(25, 12e-6)[:, None], np.fft.fftfreq(28, 12e-6)
    transfer = np.exp(2j*np.pi*0.002*np.sqrt((852e-9)**-2 - fy**2 - fx**2))
    with h5py.File(path) as output:
        intervals = output["cao_depth_windows"][:]
        np.testing.assert_array_equal(intervals, [(1, 3), (3, 5), (5, 7)])
        assert output["cao_phase"].shape == (3, 3, 25, 28)
        assert output["cao_coefficients"].shape == (3, 3, 3)
        assert output["oct_xy"].attrs["first_frame"] == 1
        assert output.attrs["output_frame_stride"] == 8
        measured = output["cao_coefficients_measured"][:]
        assert np.any(measured[0])
        valid = output["cao_valid"][:].astype(bool)
        features = (output["cao_correlation_peaks"][:] > 4.5 / np.sqrt(8 * 9)).mean(axis=-1)
        np.testing.assert_allclose(output["cao_feature_fraction"][:], features, atol=1e-6)
        np.testing.assert_allclose(output["cao_retained_fraction"][:], output["cao_pair_retained"][:].mean(-1), atol=1e-6)
        np.testing.assert_array_equal(valid, features >= float(screen))
        np.testing.assert_array_equal(valid[1], not screen)
        np.testing.assert_array_equal(output["cao_coefficients"][:], np.where(valid[..., None], measured, 0))
        np.testing.assert_array_equal(output["cao_phase"][:][~valid], 0)
        np.testing.assert_array_equal(output["oct_xy"][:][~valid], output["oct_xy_raw"][:][~valid])
        for t in range(3):
            spectrum = np.fft.fft(raw[1+8*t:9+8*t].astype(float), axis=0)
            for z, (start, stop) in enumerate(intervals):
                pupil = np.fft.fft2(spectrum[start:stop]) * transfer
                phase = np.fft.ifftshift(output["cao_phase"][t, z])
                for name, field in (("oct_xy_raw", pupil), ("oct_xy", pupil*np.exp(1j*phase))):
                    expected = np.abs(np.fft.ifft2(field)).mean(axis=0)
                    np.testing.assert_allclose(output[name][t, z], expected, rtol=2e-4, atol=1e-5*expected.max())


def test_depth_scan_center_reference(tmp_path, hf):
    from holodoppler.runtime.runner import run

    data = profiles()["oct_cao_depth"].model_dump()
    raw = np.random.default_rng(42).integers(0, 256, (8, 24, 24), dtype=np.uint16)
    data["input"].update(path=recording(tmp_path, raw))
    data["outputs"] = dict(directory=str(tmp_path), products=["cao_coefficients", "cao_correlation_peaks"])
    data["pipeline"].update(
        partitioning=dict(window_size=4), filter2d=None,
        depth_scan=dict(start=0, stop=4, window_size=2),
        cao=dict(slope_mode="single_reference", subapertures=3, zernike_modes=[6]))
    with h5py.File(run(RunConfig.model_validate(data))) as archive:
        assert archive["cao_coefficients"].shape == (2, 2, 1)
        pairs = archive["cao_pair_indices"][:]
        distinct = pairs[:, 0] != pairs[:, 1]
        assert distinct.sum() == 8
        peaks = archive["cao_correlation_peaks"][:]
        expected = (peaks[:, :, distinct] > 4.5 / 8).mean(-1)
        np.testing.assert_array_equal(archive["cao_feature_fraction"][:], expected)
        np.testing.assert_array_equal(archive["cao_retained_fraction"][:], 1)
        np.testing.assert_array_equal(archive["cao_valid"][:], expected >= 0.25)


def test_depth_report_rejects_partial_regeneration(tmp_path):
    from holodoppler.outputs.depth_report import render_depth_report

    source = tmp_path / "scan.h5"
    with h5py.File(source, "w") as archive:
        archive.attrs.update(zernike_modes=[4], first_frame=0, output_frame_stride=4, cao_correction_gain=1.0)
        archive["cao_depth_windows"] = [[0, 2], [2, 4]]
        archive["cao_coefficients"] = np.zeros((1, 2, 1))
        for key in ("cao_valid", "cao_feature_fraction", "cao_retained_fraction"):
            archive[key] = np.ones((1, 2))
        for key in ("oct_xy_raw", "oct_xy", "cao_phase"):
            archive[key] = np.zeros((1, 2, 4, 4))
    page = render_depth_report(source)
    preview = page.parent / "previews" / "0-0-raw.png"
    before = page.read_bytes(), preview.read_bytes()
    with h5py.File(source, "r+") as archive:
        archive["oct_xy_raw"][0, 0] = 1
        archive["cao_phase"][0, 1] = np.nan
    with pytest.raises(ValueError, match="depth window 1"):
        render_depth_report(source)
    assert (page.read_bytes(), preview.read_bytes()) == before
