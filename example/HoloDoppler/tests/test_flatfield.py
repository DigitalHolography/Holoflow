# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
import struct

import h5py
import numpy as np
import pytest

from holodoppler.config.models import RunConfig
from holodoppler.config.profiles import profiles


def corrected_image(image, sigma, mode="symmetric"):
    radius = int(4 * sigma + 0.5)
    weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    weights /= weights.sum()
    def blur(line):
        return np.convolve(np.pad(line, radius, mode=mode), weights, mode="valid")
    background = np.apply_along_axis(blur, 1, np.apply_along_axis(blur, 0, image))
    return np.divide(image, background, out=np.zeros_like(background), where=background != 0)


def config_for(tmp_path, method, images, products, *, window=None, sigma=1.5):
    frames, h, w = images.shape
    path = tmp_path / "input.holo"
    path.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, w, h, frames,
                                 images.nbytes, 0, bytes(35)) + images.tobytes())
    cfg = profiles()["fast_" + method].model_dump()
    cfg["input"]["path"] = str(path)
    cfg["outputs"] = dict(products=products, batch_size=3)
    pipe = cfg["pipeline"]
    pipe["partitioning"]["window_size"] = 4
    if method == "fft":
        cfg.update(prepare_cuda=False, cooperative_fusion=False)
        cfg["input"]["load_kind"] = "live"
        pipe["propagation"].update(distance_m=0.386, normalization="ortho")
        pipe["temporal_analysis"].update(
            transform_order="spatial_first", normalization="ortho",
            frequency_selection=dict(method="native_bins", ranges=[[1, 3]])
        )
        pipe["postprocessing"] = dict(flatfield={})
    else:
        pipe["temporal_analysis"]["components"] = [1, 4]
    pipe["postprocessing"]["flatfield"]["sigma_px"] = sigma
    if window:
        pipe["postprocessing"]["sliding_average"] = {"window_size": window, "discard_first": 1}
    return RunConfig.model_validate(cfg)


@pytest.mark.parametrize("method,order,continuous,window", [
    ("pca", "temporal_first", False, 3),
    ("pca", "temporal_first", True, None),
    ("pca", "spatial_first", True, 3),
    ("fft", "temporal_first", False, 3),
    ("fft", "temporal_first", True, None),
    ("fft", "spatial_first", True, 3),
])
def test_default_queue_capacities(tmp_path, hf, method, order, continuous, window):
    from holodoppler.runtime.recording import recording_graph
    raw = np.zeros((24, 5, 7), dtype=np.uint16)
    products = ["pca_sum"] if method == "pca" else ["moment0"]
    cfg = config_for(tmp_path, method, raw, products, window=window)
    cfg.steady_state = continuous
    cfg.outputs.export_hdf5 = False
    cfg.pipeline.temporal_analysis.transform_order = order
    nodes = hf.trace(recording_graph, cfg, len(raw)).to_json()["nodes"]
    assert nodes["device_products"]["params"]["target_capacity"] == 2
    if window:
        assert nodes["output_sliding_average"]["params"]["target_capacity"] == 2
    if method == "pca":
        for name in ("pca_covariance_queue", "pca_vectors_queue"):
            assert nodes[name]["params"]["target_capacity"] == 2 * cfg.pipeline.partitioning.window_size


@pytest.mark.parametrize("auto", [False, True])
def test_continuous_fft_queue_capacities(tmp_path, hf, auto):
    from holodoppler.runtime.recording import recording_graph
    raw = np.zeros((24, 5, 7), dtype=np.uint16)
    cfg = config_for(tmp_path, "fft", raw, ["moment0", "moment0_ff"], window=3)
    cfg.pipeline.temporal_analysis.transform_order = "temporal_first"
    cfg.steady_state = True
    cfg.outputs.export_hdf5 = False
    cfg.outputs.uint8_ranges = "auto" if auto else {}
    nodes = hf.trace(recording_graph, cfg, len(raw)).to_json()["nodes"]
    assert nodes["device_frames"]["params"]["target_capacity"] == 4 * cfg.pipeline.partitioning.window_size
    assert nodes["device_products"]["params"]["target_capacity"] == 2
    assert nodes["output_sliding_average"]["params"]["target_capacity"] == 5
    assert nodes["device_flatfield_products"]["params"]["target_capacity"] == 2
    assert nodes["host_products"]["params"]["target_capacity"] == 2
    assert ("raw_bytes" in nodes) == auto
    if auto:
        assert nodes["raw_bytes"]["params"]["target_capacity"] == 2


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("kind,products,profile", [
    ("live", ["pca_sum_ff"], False),
    ("cpu_cached", ["pca_sum", "pca_sum_ff"], True),
])
def test_continuous_average(tmp_path, hf, kind, products, profile, auto, monkeypatch, capsys):
    from holodoppler.runtime import runner
    raw = np.random.default_rng(42).integers(0, 100, (11, 5, 7), dtype=np.uint16)
    cfg = config_for(tmp_path, "pca", raw, products, window=3)
    cfg.input.first_frame = 1
    cfg.input.load_kind = kind
    cfg.outputs.export_hdf5 = False
    cfg.outputs.uint8_ranges = "auto" if auto else {}
    cfg.steady_state = True
    cfg.nsight.enabled = profile
    cfg.nsight.warmup_seconds = 0
    cfg.nsight.capture_seconds = 0.01
    nodes = hf.trace(runner.build_pipeline, cfg, 9).to_json()["nodes"]
    assert nodes["device_products"]["params"]["target_capacity"] == 4
    assert nodes["output_sliding_average"]["params"]["target_capacity"] == 5
    for name in ("pca_covariance_queue", "pca_vectors_queue"):
        assert nodes[name]["params"]["target_capacity"] == 4 * cfg.pipeline.partitioning.window_size
    assert nodes["averaged_products"]["type"] == "Void"
    assert nodes["download_products"]["type"] == "Memcpy"
    if auto:
        assert nodes["flatfield_divide"]["type"] == "numpy.where"
        for kind in ("numpy.min", "numpy.max"):
            assert sum(n["type"] == kind for n in nodes.values()) == len(products) + int("pca_sum" in products)
        assert ("raw_bytes" in nodes) == ("pca_sum" in products)
    if "pca_sum" in products:
        assert nodes["products"]["type"] == "Void"
        assert nodes["download_averages"]["type"] == "Memcpy"
    assert all(n["type"] != "ArrayStream" for n in nodes.values())

    calls = []
    monkeypatch.setattr(hf._native, "_profiler_start", lambda: calls.append("start"))
    monkeypatch.setattr(hf._native, "_profiler_stop", lambda: calls.append("stop"))
    receive = runner.RunMetrics.receive
    polls = []

    def interrupt(metrics, execution):
        receive(metrics, execution)
        polls.append(execution.progress()["successful_emissions"]["averaged_products"])
        if metrics.final:
            return
        if len(polls) > 100:
            pytest.fail("Continuous playback did not advance")
        if polls[-1] > 2 and not profile:
            raise KeyboardInterrupt

    monkeypatch.setattr(runner.RunMetrics, "receive", interrupt)
    assert runner.run(cfg) is None
    assert polls[-1] > 2
    assert calls == (["start", "stop"] if profile else [])
    report = capsys.readouterr().out
    assert ("Nsight capture complete" in report) == profile
    assert ("Stopping continuous playback" in report) == (not profile)
    assert "Output packets" in report
    assert not (tmp_path / "input.h5").exists()


@pytest.mark.parametrize("export", [True, False])
def test_nsight_stops_finite_recording(tmp_path, hf, export, monkeypatch, capsys):
    from holodoppler.runtime import runner
    raw = np.zeros((4000, 5, 7), dtype=np.uint16)
    cfg = config_for(tmp_path, "fft", raw, ["moment0"], window=3)
    cfg.nsight.enabled = True
    cfg.nsight.warmup_seconds = 0
    cfg.nsight.capture_seconds = 0.001
    cfg.outputs.export_hdf5 = export
    previous = tmp_path / "input.h5"
    previous.write_bytes(b"previous run")
    monkeypatch.setattr(hf._native, "_profiler_start", lambda: None)
    monkeypatch.setattr(hf._native, "_profiler_stop", lambda: None)
    assert runner.run(cfg, overwrite=True) is None
    assert previous.read_bytes() == b"previous run"
    report = capsys.readouterr().out
    assert "Nsight capture complete" in report
    assert ("Discarding partial HDF5 output" in report) == export


@pytest.mark.parametrize("method,primary,window", [
    ("fft", "moment0", None), ("fft", "moment0", 3),
    ("pca", "pca_sum", None), ("pca", "pca_sum", 3),
])
def test_recording_flatfield(tmp_path, hf, method, primary, window):
    from holodoppler.runtime.runner import run
    raw = np.random.default_rng(42).integers(0, 100, (28, 5, 7), dtype=np.uint16)
    corrected = primary + "_ff"
    cfg = config_for(tmp_path, method, raw, [corrected, primary], window=window)
    cfg.outputs.export_graphs = bool(shutil.which("dot"))
    with h5py.File(run(cfg)) as archive:
        images = archive[primary][:]
        base = images if not window else np.array([images[i:i+window].mean(0)
                                                   for i in range(1, len(images)-window+1)])
        expected = np.stack([corrected_image(image, 1.5) for image in base])
        series = archive[corrected]
        assert series.attrs["sigma_px"] == 1.5
        assert series.attrs["flatfield_method"] == "spatial_reflect"
        assert series.attrs["source"] == primary + ("_avg" if window else "")
        np.testing.assert_allclose(series[:], expected, rtol=2e-5, atol=1e-6)
        if window:
            assert series.attrs["first_frame"] == 4 and series.attrs["window_size"] == window
            pre = np.mean([corrected_image(im, 1.5) for im in images[1:1+window]], axis=0)
            assert not np.allclose(pre, expected[0], rtol=1e-3)
    if cfg.outputs.export_graphs:
        report, = tmp_path.glob("input_graphs/run-*/section_cuda_graphs.json")
        sections = json.loads(report.read_text())
        tasks = [(task["kind"], section) for section in sections for task in section["tasks"]]
        if cfg.cooperative_fusion:
            # The quotient and the zero-background guard execute in one map.
            section, = (s for s in sections for t in s["tasks"]
                        if t["name"] == "flatfield_divide" and t["kind"] == "CooperativeFusion")
            dot = report.with_name("compilation_success.dot").read_text(encoding="utf-8")
            recipes = [json.loads(line.strip()[3:]) for line in dot.splitlines()
                       if line.strip().startswith("// {")]
            recipe, = (r for r in recipes if "flatfield_divide" in r.get("absorbed", []))
            kinds = [stage["kind"] for stage in recipe["stages"]]
            assert kinds == ["numpy.divide", "numpy.where"]
            assert recipe["stages"][1]["args"][1] == 0
            tasks.extend((kind, section) for kind in kinds)
        for kind, count in (("scipy.ndimage.correlate1d", 2), ("numpy.divide", 1), ("numpy.where", 1)):
            stages = [section for operation, section in tasks if operation == kind]
            assert len(stages) == count and all(s["launches"] > 0 for s in stages)

    cfg.outputs.export_graphs = False
    cfg.outputs.products = [corrected]
    with h5py.File(run(cfg, overwrite=True)) as archive:
        assert set(archive) == {corrected}
        np.testing.assert_allclose(archive[corrected][:], expected, rtol=2e-5, atol=1e-6)
    cfg.outputs.export_hdf5 = False
    assert run(cfg) is None


def test_fft_hidden_intensity(tmp_path, hf):
    from holodoppler.runtime.runner import run
    raw = np.random.default_rng(16).integers(0, 100, (28, 5, 7), dtype=np.uint16)
    cfg = config_for(tmp_path, "fft", raw, ["moment1", "moment0"], window=3)
    with h5py.File(run(cfg)) as ref:
        moment, average = ref["moment1"][:], ref["moment1_avg"][:]
        corrected = np.stack([corrected_image(im, 1.5) for im in ref["moment0_avg"]])
    cfg.outputs.products = ["moment0_ff", "moment1"]
    with h5py.File(run(cfg, overwrite=True)) as archive:
        assert set(archive) == {"moment0_ff", "moment1", "moment1_avg"}
        np.testing.assert_allclose(archive["moment0_ff"][:], corrected, rtol=2e-5)
        np.testing.assert_allclose(archive["moment1"][:], moment)
        np.testing.assert_allclose(archive["moment1_avg"][:], average)


def test_empty_corrected_stream(tmp_path, hf):
    from holodoppler.runtime.runner import run
    raw = np.zeros((8, 3, 5), dtype=np.uint16)
    cfg = config_for(tmp_path, "fft", raw, ["moment0_ff"], window=4)
    with h5py.File(run(cfg)) as archive:
        assert set(archive) == {"moment0_ff"}
        series = archive["moment0_ff"]
        assert series.shape == (0, 3, 5) and "first_frame" not in series.attrs


@pytest.mark.parametrize("method,primary,shape,window", [
    ("pca", "pca_sum", (5, 7), 3),
    ("pca", "pca_sum", (16, 24), 3),
    ("fft", "moment0", (8, 12), None),
])
def test_periodic_flatfield(tmp_path, hf, method, primary, shape, window):
    from holodoppler.runtime.runner import run
    raw = np.random.default_rng(42).integers(0, 100, (28, *shape), dtype=np.uint16)
    cfg = config_for(tmp_path, method, raw, [primary, primary + "_ff"], window=window)
    cfg.pipeline.postprocessing.flatfield.method = "fft_periodic"
    cfg.cooperative_fusion = True
    with h5py.File(run(cfg)) as archive:
        source = archive[primary + ("_avg" if window else "")][:]
        corrected = archive[primary + "_ff"]
        assert corrected.attrs["flatfield_method"] == "fft_periodic"
        expected = np.stack([corrected_image(im, 1.5, "wrap") for im in source])
        np.testing.assert_allclose(corrected[:], expected, rtol=2e-5, atol=1e-6)
        assert not np.allclose(expected[0], corrected_image(source[0], 1.5))


@pytest.mark.parametrize("method", ["spatial_reflect", "fft_periodic"])
def test_constant_flatfield(tmp_path, hf, method):
    from holodoppler.computations.postprocessing import flatfield
    raw = np.stack((np.zeros((5, 7), "uint16"), np.full((5, 7), 23, "uint16")))
    cfg = config_for(tmp_path, "fft", raw, ["moment0_ff"], sigma=35)
    cfg.pipeline.postprocessing.flatfield.method = method
    def graph():
        data = hf.sources.holofile(cfg.input.path, batch_size=1, loop=False).to("device")
        return hf.sinks.numpy(flatfield(data.astype(hf.numpy.float32),
                                        cfg.pipeline.postprocessing.flatfield))
    traced = hf.trace(graph)
    if method == "fft_periodic":
        kinds = [node["type"] for node in traced.to_json()["nodes"].values()]
        assert "numpy.array" not in kinds
        assert "numpy.arange" in kinds and kinds.count("numpy.fft.fft") == 2
    with traced.compile(log_dir=tmp_path / "graphs", capture=False) as execution:
        execution.start()
        zero, constant = execution.result()
    if method == "fft_periodic":
        report = execution.artifacts.directory / "section_cuda_graphs.json"
        live = [task["kind"] for section in json.loads(report.read_text()) for task in section["tasks"]]
        assert "numpy.fft.fft" not in live and "numpy.exp" not in live
        # Only the multiplication of the image spectrum by the resident mask repeats.
        assert live.count("numpy.multiply") == 1
    np.testing.assert_array_equal(zero, 0)
    np.testing.assert_allclose(constant, 1, rtol=2e-5)


@pytest.mark.parametrize("method,order,primary", [
    ("fft", "spatial_first", "moment0"),
    ("fft", "temporal_first", "moment0"),
    ("pca", "temporal_first", "pca_sum"),
    ("pca", "spatial_first", "pca_sum"),
])
@pytest.mark.parametrize("filter_method", ["spatial_reflect", "fft_periodic"])
def test_recording_array_factories(tmp_path, hf, method, order, primary, filter_method):
    from holodoppler.pipeline import build_pipeline

    raw = np.zeros((12, 5, 7), np.uint16)
    cfg = config_for(tmp_path, method, raw, [primary, primary + "_ff"], window=2)
    cfg.pipeline.temporal_analysis.transform_order = order
    cfg.pipeline.postprocessing.flatfield.method = filter_method
    cfg.steady_state = True
    cfg.outputs.export_hdf5 = False
    cfg.outputs.uint8_ranges = "auto"
    nodes = hf.trace(build_pipeline, cfg, len(raw)).to_json()["nodes"]
    kinds = {node["type"] for node in nodes.values()}
    streaming = {"Holofile", "Memcpy", "BatchQueue", "MultiReaderBatchQueue", "SlidingAverage",
                 "Throughput", "LatencyStart", "LatencyEnd", "Void"}
    assert all(kind.startswith("numpy.") or kind == "scipy.ndimage.correlate1d"
               for kind in kinds - streaming)
    assert {"numpy.fft.fft2", "numpy.fft.fftshift", "numpy.where", "numpy.clip"} <= kinds
    assert ("numpy.linalg.eigh" if method == "pca" else "numpy.fft.fft") in kinds
    if filter_method == "fft_periodic":
        assert {"numpy.pad", "numpy.fft.rfft2", "numpy.fft.irfft2"} <= kinds
    else:
        assert "scipy.ndimage.correlate1d" in kinds


@pytest.mark.parametrize("kind,dtype,settings", [
    ("numpy.pad", "F32", {"mode": "edge", "pad_width": [[2, 1], [1, 0]]}),
    ("numpy.fft.rfft2", "F32", {"axes": [-2, -1]}),
    ("numpy.fft.irfft2", "CF32", {"axes": [-2, -1], "s": [3, 5]}),
])
def test_numpy_input_layout(hf, kind, dtype, settings):
    size = 4 if dtype == "F32" else 8
    desc = dict(shape=[3, 3], dtype=dtype, mem_loc="Device", strides=[3 * size, size], offset=size)

    def infer(**overrides):
        return hf._native._pointwise_contract(kind, json.dumps([desc | overrides]), json.dumps(settings))

    assert "descriptor" in infer()
    for strides in ([], [size]):
        with pytest.raises(ValueError, match="^invalid tensor stride count$"):
            infer(strides=strides)
    with pytest.raises(ValueError, match="layout"):
        infer(offset=1)


@pytest.mark.parametrize("complex_input", [False, True])
def test_pad_strided_sensor_planes(tmp_path, hf, complex_input):
    raw = np.arange(8 * 4 * 8, dtype=np.uint16).reshape(8, 4, 8)
    cfg = config_for(tmp_path, "fft", raw, ["moment0"])
    modes = ("constant", "edge", "reflect", "symmetric", "wrap")
    # Exercise singletons and padding that extends beyond the source width.
    widths = ((0, 0), (2, 1), (6, 5))

    def graph():
        frames = hf.sources.holofile(cfg.input.path, batch_size=2, loop=False).to("device")
        x = frames.astype(hf.float32)
        if complex_input:
            x = x * (1 + 0.5j)
        view = x[:, 1:2, 1::2]
        return tuple(hf.sinks.numpy(hf.numpy.pad(view, widths, mode, constant_values=-3))
                     for mode in modes)

    traced = hf.trace(graph)
    assert sum(node["type"] == "numpy.pad" for node in traced.to_json()["nodes"].values()) == len(modes)
    with traced.compile(capture=False) as execution:
        execution.start()
        outputs = execution.result()
    view = raw[:, 1:2, 1::2].astype(np.float32)
    if complex_input:
        view = view * np.complex64(1 + 0.5j)
    for mode, output in zip(modes, outputs, strict=True):
        kwargs = {"constant_values": -3} if mode == "constant" else {}
        assert output.dtype == view.dtype
        np.testing.assert_array_equal(output, np.pad(view, widths, mode=mode, **kwargs))


@pytest.mark.parametrize("width,batch,strided,norm", [
    (7, 1, False, "backward"), (8, 2, False, "ortho"),
    (7, 2, True, "forward"), (8, 2, True, "backward"),
])
def test_real_fft_replay(tmp_path, hf, width, batch, strided, norm):
    raw = np.random.default_rng(42).integers(
        0, 64, (8 * batch, 5, 2 * width if strided else width), dtype=np.uint16
    )
    cfg = config_for(tmp_path, "fft", raw, ["moment0"])

    def graph():
        frames = hf.sources.holofile(cfg.input.path, batch_size=batch, loop=False).to("device")
        # Consecutive slots alternate complex alignment for a single 5 x 7 plane.
        x = hf.batch_queue(frames.astype(hf.float32), 2 * batch, batch, batch)
        if strided:
            x = x[:, :, 1::2]
        spectrum = hf.fft.rfft2(x, norm=norm, node_id="forward")
        packed = spectrum
        if strided:
            padded = hf.numpy.pad(spectrum, ((0, 0), (0, 0), (1, 1)))
            packed = padded[:, :, 1:-1]
        result = hf.fft.irfft2(packed, s=(5, width) if width % 2 else None,
                                norm=norm, node_id="inverse")
        # Export the shared spectrum too. cuFFT can otherwise overwrite its C2R input.
        return tuple(hf.sinks.numpy(hf.batch_queue(y, 2 * batch, batch, batch))
                     for y in (result, spectrum))

    traced = hf.trace(graph)
    nodes = traced.to_json()["nodes"]
    assert nodes["forward"]["type"] == "numpy.fft.rfft2"
    assert nodes["inverse"]["type"] == "numpy.fft.irfft2"
    with traced.compile(log_dir=tmp_path, capture=False) as execution:
        execution.start()
        restored, spectrum = execution.result()
    hf._native.flush_diagnostics()
    sections = json.loads((execution.artifacts.directory / "section_cuda_graphs.json").read_text())
    for name in ("forward", "inverse"):
        section, = (s for s in sections if any(t["name"] == name for t in s["tasks"]))
        assert section["launches"] > 1, section["blockers"]
    expected = raw[:, :, 1::2] if strided else raw
    assert restored.dtype == np.float32 and spectrum.dtype == np.complex64
    np.testing.assert_allclose(spectrum, np.fft.rfft2(expected, norm=norm), rtol=2e-5, atol=1e-4)
    np.testing.assert_allclose(restored, expected, rtol=2e-5, atol=2e-5)
