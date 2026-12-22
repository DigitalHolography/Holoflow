# Copyright 2026 Digital Holography Foundation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import shutil
import struct
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import yaml

import pytest

from holodoppler.cli import main
from holodoppler.config.models import RunConfig
from holodoppler.config.profiles import profiles


def recording_settings(profile):
    """Use four-frame test packets without the example's diagnostics or averaging."""
    data = profiles()[profile].model_dump(mode="json")
    data["pipeline"]["partitioning"]["window_size"] = 4
    if profile == "fast_fft":
        data.update(prepare_cuda=False, cooperative_fusion=False)
        data["input"]["load_kind"] = "live"
        data["outputs"] = dict(products=["moment0", "moment1", "moment2"])
        data["pipeline"]["postprocessing"] = {}
        data["pipeline"]["propagation"].update(distance_m=0.386, normalization="ortho")
        data["pipeline"]["temporal_analysis"].update(
            transform_order="spatial_first", normalization="ortho",
            frequency_selection=dict(method="native_bins", ranges=[[1, 3]])
        )
    return data


def test_steady_state_skips_overwrite_prompt(tmp_path, hf, monkeypatch, capsys):
    from holodoppler.runtime import runner

    cfg = profiles()["fast_fft"]
    cfg.input.path = str(tmp_path / "input.holo")
    cfg.steady_state = True
    settings = tmp_path / "loop.yaml"
    settings.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    archive = tmp_path / "input.h5"
    archive.write_bytes(b"existing recording")
    calls = []

    def run(config, *, overwrite):
        calls.append((config.steady_state, config.outputs.export_hdf5, overwrite))

    monkeypatch.setattr(runner, "run", run)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail(prompt))
    assert main(["run", str(settings)]) == 0
    assert calls == [(True, False, False)]
    assert capsys.readouterr().err.count("Warning:") == 1
    assert archive.read_bytes() == b"existing recording"


@pytest.mark.parametrize("waits,expected", [
    ([True], []), ([False, True], ["start", "stop"]),
    ([False, False], ["start", "stop playback", "stop"]),
])
def test_nsight_window(hf, capsys, waits, expected):
    from holodoppler.runtime.runner import _capture_window
    settings = profiles()["fast_pca"].nsight
    timings = []
    calls = []
    snapshots = iter([
        dict(timestamp_seconds=1, successful_emissions=dict(input_fps=20, output_fps=16)),
        dict(timestamp_seconds=6, successful_emissions=dict(input_fps=30, output_fps=21)),
    ])
    native = SimpleNamespace(_profiler_start=lambda: calls.append("start"),
                             _profiler_stop=lambda: calls.append("stop"))
    execution = SimpleNamespace(completed=lambda: False, progress=lambda: next(snapshots),
                                stop=lambda: calls.append("stop playback"))

    def wait(seconds):
        timings.append(seconds)
        return waits[len(timings) - 1]

    _capture_window(native, execution, settings, 32, SimpleNamespace(wait=wait))
    assert timings == [2.0, 5.0][:len(waits)]
    assert calls == expected
    report = capsys.readouterr().out
    assert ("incomplete" in report) == any(waits)
    if expected:
        assert "64.0 frames/s" in report and "1.0 packets/s" in report


def test_nsight_failure_closes_range(hf, capsys):
    from holodoppler.runtime.runner import nsight_capture
    config = profiles()["fast_pca"]
    config.nsight.enabled = True
    config.nsight.warmup_seconds = 0
    calls = []
    native = SimpleNamespace(_profiler_start=lambda: calls.append("start"),
                             _profiler_stop=lambda: calls.append("stop"))

    def failed_progress():
        raise RuntimeError("progress unavailable")

    execution = SimpleNamespace(completed=lambda: False, progress=failed_progress)
    with pytest.raises(RuntimeError, match="progress unavailable"):
        with nsight_capture(native, execution, config) as capture:
            capture.result(timeout=2)
    assert calls == ["start", "stop"]
    assert "Nsight capture incomplete" in capsys.readouterr().out


@pytest.mark.parametrize("load_kind", ["live", "cpu_cached"])
@pytest.mark.parametrize("profile,subset,fusion,order,output_phase", [
    ("fast_fft", False, False, None, True), ("fast_fft", True, False, None, True),
    ("fast_fft", False, True, None, True),
    ("fast_pca", False, False, "spatial_first", True), ("fast_pca", False, True, "spatial_first", True),
    ("fast_pca", False, False, "temporal_first", True), ("fast_pca", False, True, "temporal_first", True),
    ("fast_pca", False, True, "temporal_first", False),
])
def test_recording(tmp_path, profile, subset, fusion, order, output_phase, load_kind, hf, monkeypatch, capsys):
    np = pytest.importorskip("numpy")
    h5py = pytest.importorskip("h5py")
    from holodoppler.pipeline import build_pipeline
    from holodoppler.runtime.runner import run

    raw = np.random.default_rng(814).integers(0, 100, (27, 5, 7), dtype=np.uint16)
    source = tmp_path / "input.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 7, 5, 27,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())
    data = recording_settings(profile)
    data["cooperative_fusion"] = fusion
    data["input"].update(path=str(source), first_frame=1, end_frame=27, load_kind=load_kind)
    data["outputs"]["export_perfetto"] = load_kind == "live" and hf._native.perfetto_available()
    if (subset or profile == "fast_pca") and shutil.which("dot"):
        data["outputs"]["export_graphs"] = True
    analysis = data["pipeline"]["temporal_analysis"]
    if profile == "fast_fft":
        analysis["frequency_selection"]["ranges"] = [(1, 3), (2, 4)]
        data["outputs"]["products"] = ["moment1"] if subset else ["moment1", "moment0", "moment2"]
        if subset:
            analysis["frequency_selection"]["ranges"] = [(1, 2), (3, 4)]
    else:
        analysis.update(components=(1, 3), transform_order=order)
    data["acquisition"]["pixel_pitch_m"] = (2e-5, 3e-5)
    data["pipeline"]["propagation"].update(distance_m=-0.386, apply_output_phase_offset=output_phase)
    config = RunConfig.model_validate(data)
    graph = hf.trace(build_pipeline, config, 25)
    descriptor = graph.to_json()
    nodes = descriptor["nodes"]
    spatial_fft, = (node for node in nodes.values() if node["type"] == "numpy.fft.fft2")
    assert spatial_fft["params"]["norm"] == ("backward" if profile == "fast_pca" else "ortho")
    assert "allow_atomic_sum" not in spatial_fft["params"]
    assert ("Qout" in nodes) == output_phase
    first_queue = "pca_input" if order == "temporal_first" else "device_frames"
    path = ["recording", "ingress", "input_fps", "upload_frames", first_queue]
    if order == "temporal_first":
        cast, = (edge["from"] for edge in descriptor["edges"] if edge["to"] == first_queue)
        assert nodes[cast]["type"] == "numpy.astype"
        path.insert(-1, cast)
    if load_kind == "live":
        path.insert(3, "host_frames")
    edges = {(edge["from"], edge["to"]) for edge in descriptor["edges"]}
    assert set(zip(path, path[1:])) <= edges
    assert ("host_frames" in nodes) == (load_kind == "live")
    assert nodes[first_queue]["type"] == ("MultiReaderBatchQueue" if order == "temporal_first" else "BatchQueue")
    assert nodes["upload_frames"]["type"] == "Memcpy"
    output_path = ["device_products", "download_products", "host_products", "output_fps", "latency", "products"]
    assert set(zip(output_path, output_path[1:])) <= edges
    transport = {"Holofile", "Memcpy", "BatchQueue", "MultiReaderBatchQueue", "ArrayStream", "Throughput", "LatencyStart", "LatencyEnd"}
    assert all(node["type"].startswith("numpy.") or node["type"] in transport
               for node in graph.to_json()["nodes"].values())
    settings = tmp_path / "run.yaml"
    settings.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    assert main(["run", str(settings)]) == 0
    report = capsys.readouterr().out
    assert ("Cooperative regions:" in report) == fusion
    if fusion and profile == "fast_fft":
        assert "(cuda-map)" in report
    if fusion and order == "spatial_first":
        assert "(cublas-conjugate-output)" in report
        assert "(cuda-matmul-transform-reduce)" in report
    # Qout adds a second input between the FFT and the magnitude sum.
    fft_sum = fusion and order == "temporal_first" and not output_phase
    assert ("(cufft2-atomic-sum)" in report or "(fft2-separate-sum)" in report) == fft_sum
    assert "Input frames" in report and "Output packets" in report
    assert "6 matched, 0 unmatched" in report
    assert any(line.split()[:3] == ["Input", "frames", "24"] for line in report.splitlines())
    trace = tmp_path / "trace_events.perfetto-trace"
    if config.outputs.export_perfetto:
        assert b"upload_frames" in trace.read_bytes()
    else:
        assert not trace.exists()
    graphs = tmp_path / "input_graphs"
    if config.outputs.export_graphs:
        report, = graphs.glob("run-*/section_cuda_graphs.json")
        sections = json.loads(report.read_text())
        # A cooperative replacement retains its terminal node's name.
        terminal = "numpy.sum" if fft_sum else "numpy.fft.fft2"
        fft_name, = (name for name, node in nodes.items() if node["type"] == terminal)
        compute, = (section for section in sections
                    if any(task["name"] == fft_name for task in section["tasks"]))
        assert compute["launches"] > 0, compute["blockers"]
        if profile == "fast_pca":
            solver, = (s for s in sections if any(t["name"] == "pca_eigensolver" for t in s["tasks"]))
            products = {name for name, node in nodes.items() if node["type"] == "numpy.matmul"}
            if fusion and order == "spatial_first":
                products.update(name for name, node in nodes.items() if node["type"] == "numpy.sum")
            matrices = [s for s in sections if any(t["name"] in products for t in s["tasks"])]
            assert len(matrices) == 2 and solver not in matrices
            for stage in [solver, *matrices]:
                assert stage["launches"] > 0, stage["blockers"]
        run_dir = tmp_path
        for stem in ("descriptor", "compilation_success"):
            assert "digraph" in (run_dir / f"{stem}.dot").read_text(encoding="utf-8")
            assert ET.parse(run_dir / f"{stem}.svg").getroot().tag.endswith("}svg")
    else:
        assert not graphs.exists()
    path = source.with_suffix(".h5")
    y = (np.arange(5) - 2) * 2e-5
    x = (np.arange(7) - 4) * 3e-5
    phase = np.pi * (x**2 + y[:, None]**2) / (-0.386 * config.acquisition.wavelength_m)
    with h5py.File(path) as output:
        assert set(output) == set(config.outputs.products)
        assert output.attrs["first_frame"] == 1
        for packet in range(6):
            start = 1 + packet * 4
            field = np.fft.fft2(raw[start:start+4] * np.exp(1j * phase),
                                norm=config.pipeline.propagation.normalization)
            if profile == "fast_fft":
                bins = [1, 3] if subset else [1, 2, 3]
                power = abs(np.fft.fft(field, axis=0, norm="ortho")[bins]) ** 2
                f = np.fft.fftfreq(4, 1 / 37000)[bins, None, None]
                expected = {name: (power * f**int(name[-1])).sum(0) for name in config.outputs.products}
            else:
                pixels = field.reshape(4, -1).T
                _, v = np.linalg.eigh(pixels.conj().T @ pixels)
                expected = {"pca_sum": abs(pixels @ v[:, 1:3]).sum(1).reshape(5, 7)}
            for name, image in expected.items():
                assert output[name].shape == (6, 5, 7)
                assert output[name].dtype == np.float32
                np.testing.assert_allclose(output[name][packet], np.fft.fftshift(image),
                                           rtol=2e-4, atol=1e-5 * abs(image).max())
    with pytest.raises(FileExistsError):
        run(config)
    if subset:
        with h5py.File(path, "a") as archive:
            archive.attrs["previous_run"] = True
        monkeypatch.setattr("builtins.input", lambda prompt: "")
        assert main(["run", str(settings)]) == 0
        with h5py.File(path) as archive:
            assert archive.attrs["previous_run"]
        from holodoppler.outputs.hdf5 import product_archive
        with pytest.raises(RuntimeError, match="received 0"):
            with product_archive(path, config, 2, overwrite=True):
                pass
        with h5py.File(path) as archive:
            assert archive.attrs["previous_run"]
        replies = iter(["maybe", "YES"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
        assert main(["run", str(settings)]) == 0
        with h5py.File(path) as archive:
            assert "previous_run" not in archive.attrs
            assert archive["moment1"].shape == (6, 5, 7)
    data["input"]["end_frame"] = 3
    data["outputs"]["directory"] = str(tmp_path / "short")
    with pytest.raises(ValueError, match="complete packet"):
        run(RunConfig.model_validate(data))
    assert not (tmp_path / "short").exists()


@pytest.mark.parametrize("order", ["spatial_first", "temporal_first"])
@pytest.mark.parametrize("norm", ["ortho", "backward"])
@pytest.mark.parametrize("size,method,ranges,indices,phase,fusion", [
    (7, "absolute_hz", [[1000, 2000], [2000, 2000]], [1, 2, 5, 6], True, False),
    (8, "native_bins", [[1, 3], [5, 6]], [1, 2, 5], False, True),
    (8, "absolute_hz", [[4000, 4000]], [4], False, True),
    (8, "absolute_hz", [[0, 1000]], [0, 1, 7], True, True),
])
def test_fft_transform_order(tmp_path, hf, monkeypatch, order, norm, size, method, ranges, indices, phase, fusion):
    import h5py
    import numpy as np
    from holodoppler import pipeline
    from holodoppler.runtime.runner import run

    raw = np.random.default_rng(814).integers(0, 100, (3 * size, 5, 7), dtype=np.uint16)
    if method == "native_bins":
        # A large steady background can obscure the signed first moment.
        raw += 60000
    source = tmp_path / "frequency.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 7, 5, len(raw),
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())
    data = recording_settings("fast_fft")
    data["input"]["path"] = str(source)
    data["cooperative_fusion"] = fusion
    data["acquisition"]["sampling_frequency_hz"] = size * 1000
    data["pipeline"]["partitioning"]["window_size"] = size
    data["pipeline"]["propagation"].update(normalization="backward", apply_output_phase_offset=phase)
    data["pipeline"]["temporal_analysis"].update(
        transform_order=order, normalization=norm, frequency_selection=dict(method=method, ranges=ranges)
    )
    config = RunConfig.model_validate(data)
    assert config.derived()["selected_bins"] == indices

    # The two orders give the same images, but only one propagates a reduced complex batch.
    propagate = pipeline.propagate
    batches = []

    def observe(planes, config, mask):
        batches.append((planes.shape[0], planes.dtype))
        return propagate(planes, config, mask)

    monkeypatch.setattr(pipeline, "propagate", observe)
    path = run(config)
    if order == "temporal_first":
        assert batches == [(len(indices), hf.complex64)]
    else:
        assert batches == [(size, hf.uint16 if 0 in indices else hf.float32)]

    # Independently propagate every frame. The optional output phase has unit magnitude.
    y = (np.arange(5) - 2) * 2e-5
    x = (np.arange(7) - 4) * 2e-5
    chirp = np.exp(1j * np.pi * (x**2 + y[:, None]**2) / (0.386 * config.acquisition.wavelength_m))
    fields = np.fft.fft2(raw.reshape(3, size, 5, 7) * chirp)
    power = abs(np.fft.fft(fields, axis=1, norm=norm)[:, indices]) ** 2
    frequencies = np.fft.fftfreq(size, 1 / (size * 1000))[indices, None, None]
    with h5py.File(path) as output:
        for moment in range(3):
            image = (power * frequencies**moment).sum(axis=1)
            expected = np.fft.fftshift(image, axes=(-2, -1))
            np.testing.assert_allclose(output[f"moment{moment}"][:], expected,
                                       rtol=2e-4, atol=1e-5 * abs(expected).max())


@pytest.mark.parametrize("profile,mode,window,discard", [
    ("fast_fft", "live", 3, 1),
    ("fast_pca", "cpu_cached", 3, 2),
    ("fast_fft", "cpu_cached", 1, 0),
    ("fast_pca", "live", 6, 2),
    ("fast_fft", "live", 9, 0),
])
def test_sliding_average(tmp_path, hf, profile, mode, window, discard):
    import h5py
    import numpy as np
    from holodoppler.runtime.runner import run

    source = tmp_path / "average.holo"
    raw = np.random.default_rng(42).integers(0, 100, (34, 3, 5), dtype=np.uint16)
    raw[1:5] *= 3
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 5, 3, 34,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())
    data = recording_settings(profile)
    data["input"].update(path=str(source), first_frame=1, load_kind=mode)
    data["outputs"]["batch_size"] = 3
    pipeline = data["pipeline"]
    pipeline["postprocessing"] = {"sliding_average": {"window_size": window, "discard_first": discard}}
    if profile == "fast_pca":
        pipeline["temporal_analysis"]["components"] = (1, 3)
    with h5py.File(run(RunConfig.model_validate(data))) as archive:
        for name in data["outputs"]["products"]:
            originals = archive[name][:]
            assert len(originals) == 8
            averaged = archive[name + "_avg"]
            assert averaged.shape == (max(0, 9 - discard - window), 3, 5)
            if len(averaged):
                assert averaged.attrs["first_frame"] == 1 + discard * 4
            for i, image in enumerate(averaged):
                group = originals[discard+i:discard+i+window]
                np.testing.assert_allclose(image, group.mean(axis=0), rtol=2e-5,
                                           atol=2e-6 * np.abs(originals).max())


@pytest.mark.parametrize("diagnostics", [False, True])
def test_run_without_hdf5(tmp_path, hf, diagnostics, capsys, monkeypatch):
    from holodoppler.outputs.hdf5 import ProductWriter

    source = tmp_path / "input.holo"
    pixels = bytes(12 * 3 * 5 * 2)
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 5, 3, 12,
                                   len(pixels), 0, bytes(35)) + pixels)
    data = recording_settings("fast_fft")
    data["input"]["path"] = str(source)
    data["pipeline"]["postprocessing"] = {"sliding_average": {"window_size": 2}}
    directory = tmp_path / "outputs"
    graphs = diagnostics and shutil.which("dot") is not None
    trace = diagnostics and hf._native.perfetto_available()
    data["prepare_cuda"] = diagnostics
    data["nsight"].update(enabled=diagnostics, warmup_seconds=60)
    if diagnostics:
        monkeypatch.setenv("NSYS_PROFILING_SESSION_ID", "test")
    data["outputs"].update(directory=str(directory), export_hdf5=False, batch_size=2,
                           export_graphs=graphs, export_perfetto=trace)
    archive = directory / "input.h5"
    if not diagnostics:
        directory.mkdir()
        archive.write_bytes(b"previous run")
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("Unexpected overwrite prompt"))
    batches = {False: [], True: []}
    append = ProductWriter.append

    def record_batch(writer, batch, *, averaged):
        batches[averaged].append(len(batch))
        append(writer, batch, averaged=averaged)

    monkeypatch.setattr(ProductWriter, "append", record_batch)
    settings = tmp_path / "run.yaml"
    settings.write_text(yaml.safe_dump(data))
    assert main(["run", str(settings)]) == 0
    report = capsys.readouterr().out
    assert "3 matched, 0 unmatched" in report
    assert "Averaged images per product: 2" in report
    assert ("CUDA preparation:" in report) == diagnostics
    assert ("Nsight capture incomplete" in report) == diagnostics
    assert batches == {False: [2, 1], True: [2]}
    assert str(archive) not in report
    assert (directory / "compilation_success.svg").exists() == graphs
    assert (directory / "trace_events.perfetto-trace").exists() == trace
    if diagnostics:
        assert not archive.exists()
    else:
        assert list(directory.iterdir()) == [archive]
        assert archive.read_bytes() == b"previous run"


@pytest.mark.parametrize("offset,z,shape", [(True, -0.386, (3, 5)), (False, 0.386, (3, 5)),
                                             (True, 0.386, (6, 8))])
def test_complex_propagation(tmp_path, offset, z, shape, hf):
    np = pytest.importorskip("numpy")
    from holoflow import numpy as hnp
    from holodoppler.computations.spatial_propagation.fresnel import propagate

    height, width = shape
    raw = np.arange(2 * height * width, dtype=np.uint16).reshape(2, height, width)
    source = tmp_path / "field.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, width, height, 2,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())
    config = profiles()["fast_fft"]
    prop = config.pipeline.propagation.model_copy(update={"apply_output_phase_offset": offset,
                                                         "distance_m": z})
    acq = config.acquisition.model_copy(update={"pixel_pitch_m": (1e-5, 3e-5)})

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=2, loop=False).to("device")
        return hf.sinks.numpy(propagate(
            frames, pixel_pitch_m=acq.pixel_pitch_m, wavelength_m=acq.wavelength_m,
            distance_m=prop.distance_m, apply_output_phase_offset=prop.apply_output_phase_offset))

    traced = hf.trace(graph)
    nodes = traced.to_json()["nodes"]
    assert nodes["Qin"]["type"] == "numpy.exp"
    assert ("Qout" in nodes) == offset
    if offset:
        assert nodes["Qout"]["type"] == "numpy.exp"
    kinds = {node["type"] for node in nodes.values()}
    assert "numpy.arange" in kinds
    assert "numpy.array" not in kinds
    with traced.compile(capture=False) as execution:
        execution.start()
        actual = execution.result()
    dy, dx = acq.pixel_pitch_m
    wz = acq.wavelength_m * z
    y, x = np.meshgrid((np.arange(height) - round(height / 2)) * dy,
                       (np.arange(width) - round(width / 2)) * dx, indexing="ij")
    reference = np.fft.fft2(raw * np.exp(1j * np.pi * (x*x + y*y) / wz), norm="ortho")
    if offset:
        fy, fx = np.meshgrid(np.fft.fftfreq(height, dy), np.fft.fftfreq(width, dx), indexing="ij")
        kernel = np.exp(2j * np.pi * z / acq.wavelength_m) / (1j * wz)
        reference *= kernel / abs(kernel) * np.exp(1j * np.pi * wz * (fx*fx + fy*fy))
    np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=1e-5)

@pytest.mark.parametrize("uplo", ["L", "U"])
@pytest.mark.parametrize("real", [True, False])
def test_numpy_eigenpairs_and_reduction(tmp_path, hf, uplo, real):
    np = pytest.importorskip("numpy")
    from holoflow import numpy as hnp

    source = tmp_path / "matrix.holo"
    raw = np.array([[[1, 2, 4], [3, 5, 6], [9, 1, 2]]], dtype=np.uint16)
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 3, 3, 1,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        values = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        matrix = values.astype(hnp.float32).reshape((3, 3), copy=False)
        if real:
            gram = matrix.T @ matrix
        else:
            complex_matrix = matrix.astype(hnp.complex64) + hnp.copy(matrix.T) * 1j
            gram = hnp.conj(complex_matrix).T @ complex_matrix
        eigenvalues, vectors = hnp.linalg.eigh((gram + matrix).T, UPLO=uplo)
        column_sums = hnp.sum(hnp.square(matrix.T), axis=1)
        return tuple(hf.sinks.numpy(x) for x in (eigenvalues, vectors, column_sums))

    with hf.trace(graph).compile(capture=False) as execution:
        execution.start()
        eigenvalues, vectors, sums = execution.result()
    assert vectors.dtype == (np.float32 if real else np.complex64)
    matrix = raw[0].astype(np.float32) if real else raw[0] + 1j * raw[0].T
    gram = matrix.conj().T @ matrix
    triangle = (gram + raw[0]).T
    half = np.tril(triangle, -1) if uplo == "L" else np.triu(triangle, 1)
    gram = half + half.conj().T + np.diag(triangle.diagonal().real)
    np.testing.assert_allclose(eigenvalues, np.linalg.eigvalsh(gram), atol=1e-4)
    np.testing.assert_allclose(gram @ vectors, vectors * eigenvalues, atol=1e-4)
    np.testing.assert_array_equal(sums, (raw[0] ** 2).sum(axis=0))

@pytest.mark.parametrize("uplo", ["L", "U"])
@pytest.mark.parametrize("transposed", [False, True])
def test_numpy_eigh_32(tmp_path, hf, uplo, transposed):
    np = pytest.importorskip("numpy")
    from holoflow import numpy as hnp

    # Distinct triangles exercise both the dense Jacobi path and the strided fallback.
    raw = np.random.default_rng(17).integers(0, 100, (3, 32, 32), dtype=np.uint16)
    source = tmp_path / "matrices.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 32, 32, len(raw),
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        a = frames.astype(hnp.float32).reshape((32, 32), copy=False)
        w, v = hnp.linalg.eigh(a.T if transposed else a, UPLO=uplo)
        return hf.sinks.numpy(w), hf.sinks.numpy(v)

    with hf.trace(graph).compile(capture=False) as execution:
        execution.start()
        values, vectors = execution.result()
    assert values.dtype == vectors.dtype == np.float32
    for matrix, w, v in zip(raw, values.reshape(-1, 32), vectors.reshape(-1, 32, 32), strict=True):
        a = (matrix.T if transposed else matrix).astype(np.float64)
        half = np.tril(a, -1) if uplo == "L" else np.triu(a, 1)
        a = half + half.T + np.diag(a.diagonal())
        assert np.all(np.diff(w) >= 0)
        np.testing.assert_allclose(w, np.linalg.eigvalsh(a), atol=0.005, rtol=1e-5)
        assert np.linalg.norm(a @ v - v * w) / np.linalg.norm(a) < 1e-4
        np.testing.assert_allclose(v.T @ v, np.eye(32), atol=1e-4)


@pytest.mark.parametrize("auto", [True, False])
@pytest.mark.parametrize("fusion", [True, False])
def test_uint8_output_planes(tmp_path, hf, auto, fusion):
    np = pytest.importorskip("numpy")
    from holodoppler.computations.postprocessing import output_planes

    raw = np.array([[[0, 10, 11], [265, 300, 127]], [[10, 100, 11], [20, 200, 1]],
                    [[0, 1, 2], [3, 4, 5]], [[7, 7, 7], [7, 7, 7]]], dtype=np.uint16)
    source = tmp_path / "planes.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 3, 2, 4,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=2, loop=False).to("device")
        images = frames.astype(hf.float32).reshape((1, 2, 2, 3), copy=False)
        ranges = {"moment0": [10, 265], "moment1": [0, 255], "moment1_avg": [0, 510]}
        packed = output_planes(images, ["moment0", "moment1"], ["moment1_avg", "moment0_avg"],
                               None, "auto" if auto else ranges)
        return hf.sinks.numpy(packed.to("host"))

    with hf.trace(graph).compile(capture=False, cooperative_fusion=fusion,
                                 fuse_tasks=fusion, fuse_specialized_tasks=False) as execution:
        paths = {"extrema-grid", "extrema-two-pass"} if auto else {"cuda-map"}
        assert any(path in paths for path in execution.cooperative_paths.values()) == fusion
        execution.start()
        result = execution.result()
    assert result.dtype == np.uint8
    if auto:
        planes = raw.reshape(2, 2, 2, 3)[:, ::-1].astype(float)
        delta = planes - planes.min(axis=(-1, -2), keepdims=True)
        span = delta.max(axis=(-1, -2), keepdims=True)
        expected = np.floor(255 * delta / np.where(span == 0, 1, span) + 0.5)
    else:
        expected = np.stack((np.floor(raw[1::2] / 2 + 0.5),
                             np.clip(raw[::2].astype(float) - 10, 0, 255)), axis=1)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("shape", [(3, 5), (513, 513)])
@pytest.mark.parametrize("fusion", [True, False])
def test_uint8_divide_before_scaling(tmp_path, hf, shape, fusion):
    """Cover both a small group and a plane too large for a single cooperative grid."""
    np = pytest.importorskip("numpy")
    from holoflow import numpy as hnp
    from holodoppler.computations.postprocessing import divide_or_zero, scale

    assert not hasattr(hnp, "scale") and not hasattr(hnp, "divide_or_zero")

    h, w = shape
    raw = np.empty((2, h, w), dtype=np.uint16)
    raw[0] = np.resize([6, 12, 12, 9, 3], shape)
    raw[1] = np.resize([0, 3, 2, 3, 1], shape)
    source = tmp_path / "ratio.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, w, h, 2,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=2, loop=False).to("device")
        images = frames.astype(hnp.float32)
        ratio = divide_or_zero(images[0], hnp.copy(images[1]), node_id="ratio")
        levels = scale(ratio, node_id="scale")
        packed = levels.astype(hnp.uint8, node_id="bytes")
        return hf.sinks.numpy(packed.to("host"))

    traced = hf.trace(graph)
    nodes = traced.to_json()["nodes"]
    assert nodes["scale"]["type"] == nodes["ratio"]["type"] == "numpy.where"
    kinds = {node["type"] for node in nodes.values()}
    assert {"numpy.min", "numpy.max", "numpy.isfinite", "numpy.divide", "numpy.floor", "numpy.clip"} <= kinds
    assert not kinds.intersection({"numpy.scale", "numpy.divide_or_zero"})
    assert nodes["bytes"]["type"] == "numpy.astype"
    with traced.compile(tmp_path, capture=True, cooperative_fusion=fusion, fuse_tasks=fusion,
                        fuse_specialized_tasks=False) as execution:
        if fusion:
            assert {"ratio", "scale", "bytes"} <= set(execution.cooperative_stages["bytes"])
            scalars = {name for name, node in nodes.items() if node["type"] == "numpy.scalar"}
            assert len(scalars) == 7
            assert scalars.isdisjoint(execution.cooperative_stages["bytes"])
            hf._native.flush_diagnostics()
            dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
            lines = dot.splitlines()

            def vertex(name):
                line, = (line for line in lines if f'[label="{name}\\n' in line)
                return line.split()[0]

            group, _ = vertex("bytes").rsplit("_s", 1)
            assert f"subgraph cluster_fusion_{group} {{" in dot
            inputs = [edge for edge in traced.to_json()["edges"] if edge["from"] in scalars]
            assert {edge["from"] for edge in inputs} == scalars
            for edge in inputs:
                src, dst = vertex(edge["from"]), vertex(edge["to"])
                assert not src.startswith(group + "_s")
                assert dst.startswith(group + "_s")
                ports = f'[taillabel="{edge["out"]}", headlabel="{edge["in"]}"]'
                assert f" {src} -> {dst} {ports}" in dot
            assert dot.count("Constant (evaluated during compilation)") == len(scalars)
            assert execution.cooperative_paths["bytes"] in {"extrema-grid", "extrema-two-pass"}
            if h * w > 262144:
                assert execution.cooperative_paths["bytes"] == "extrema-two-pass"
        else:
            assert not execution.cooperative_stages
        execution.start()
        result = execution.result()
    np.testing.assert_array_equal(result, np.resize([0, 170, 255, 128, 128], shape))


def _replayed_tasks(hf, execution, *names):
    hf._native.flush_diagnostics()
    report = execution.artifacts.directory / "section_cuda_graphs.json"
    sections = json.loads(report.read_text())
    for name in names:
        section, = (s for s in sections if any(task["name"] == name for task in s["tasks"]))
        assert section["launches"] > 0, section["blockers"]
    return {task["kind"] for s in sections for task in s["tasks"]}


def test_fixed_levels_recompile(tmp_path, hf):
    np = pytest.importorskip("numpy")
    from holodoppler.computations.postprocessing import scale

    raw = np.array([0, 1, 3, 10, 255, 511, 2, 5, 15, 23, 254, 509], np.uint16).reshape(3, 1, 4)
    source = tmp_path / "fixed.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 4, 1, 3,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph(high):
        frames = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        x = hf.batch_queue(frames, 2, 1, 1).astype(hf.float32)
        packed = scale(x, (0, high)).astype(hf.numpy.uint8, node_id="packed")
        # Start with a binary operation so a cast/abs offer cannot split this map.
        positive = hf.numpy.square(hf.numpy.add(x, x))
        signed = hf.numpy.multiply(positive, hf.numpy.asarray(-0.0), node_id="signed")
        return tuple(hf.sinks.numpy(hf.batch_queue(y, 2, 1, 1)) for y in (packed, signed))

    def check(execution, gain):
        assert execution.cooperative_paths["packed"] == execution.cooperative_paths["signed"] == "cuda-map"
        assert gain_id not in execution.cooperative_stages["packed"]
        execution.start()
        packed, signed = execution.result()
        _replayed_tasks(hf, execution, "packed", "signed")
        dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
        assert any(f'[label="{gain_id}\\n' in line and "Constant (evaluated during compilation)" in line
                   for line in dot.splitlines())
        expected = np.floor(np.clip(raw.astype(np.float32) * gain, 0, 255) + 0.5)
        assert packed.dtype == np.uint8 and signed.dtype == np.float32
        np.testing.assert_array_equal(packed, expected)
        np.testing.assert_array_equal(signed, np.zeros_like(raw))
        assert np.signbit(signed).all()

    options = dict(capture=False, cooperative_fusion=True, fuse_specialized_tasks=False)
    trace = hf.trace(graph, 510)
    gain_id, = (name for name, node in trace.to_json()["nodes"].items() if node["type"] == "numpy.divide")
    with trace.compile(tmp_path, **options) as first:
        check(first, 0.5)
        changed = hf.trace(graph, 255)
        with changed._compile(hf.Artifacts.create(tmp_path), previous=first, **options) as updated:
            check(updated, 1.0)
    with changed.compile(tmp_path, **options) as fresh:
        check(fresh, 1.0)


@pytest.mark.parametrize("case", ["tensor", "singleton", "shared", "limit", "view", "keepdims"])
def test_numpy_constant_boundary(tmp_path, hf, case):
    np = pytest.importorskip("numpy")
    from holoflow import numpy as hnp

    raw = np.arange(12, dtype=np.uint16).reshape(3, 1, 4)
    source = tmp_path / "constant.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 4, 1, 3,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())
    value = {"tensor": [0., 1., 2., 3.], "singleton": [2.], "shared": 2., "limit": 1.,
             "view": [11., 2., 3.], "keepdims": [[1., 2.], [3., 4.]]}[case]

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        x = hf.batch_queue(frames, 2, 1, 1).astype(hnp.float32, node_id="cast")
        base = offset = hnp.asarray(value)
        if case == "view":
            offset = base[1:2]
        elif case == "keepdims":
            offset = hnp.sum(base, axis=(0, 1), keepdims=True)
        else:
            for _ in range(65 if case == "limit" else 2):
                offset = hnp.square(offset)
        gain = hnp.copy(base) if case == "shared" else offset
        shifted = hnp.add(x, offset, node_id="shift")
        result = hnp.multiply(shifted, gain, node_id="result")
        return hf.sinks.numpy(hf.batch_queue(result, 2, 1, 1))

    trace = hf.trace(graph)
    with trace.compile(tmp_path, capture=False, cooperative_fusion=True, fuse_specialized_tasks=False) as execution:
        assert {"shift", "result"} <= set(execution.cooperative_stages["result"])
        absorbed = set().union(*execution.cooperative_stages.values())
        assert absorbed <= {"cast", "shift", "result"}
        execution.start()
        actual = execution.result()
        live = _replayed_tasks(hf, execution, "result")
        dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
        phase = "runs once per scheduler" if case == "tensor" else "evaluated during compilation"
        constants = {name for name, node in trace.to_json()["nodes"].items()
                     if node["type"] in {"numpy.array", "numpy.scalar", "numpy.square",
                                         "numpy.sum", "numpy.slice", "numpy.copy"}}
        assert constants
        assert dot.count(f"Constant ({phase})") == len(constants)
    assert "numpy.square" not in live
    base = np.asarray(value, np.float32)
    if case == "view":
        offset = base[1:2]
    elif case == "keepdims":
        offset = base.sum(keepdims=True)
    else:
        offset = base ** 4
    expected = (raw.astype(np.float32) + offset) * (base if case == "shared" else offset)
    np.testing.assert_array_equal(actual, expected)


def test_numpy_writable_constant_alias(tmp_path, hf):
    np = pytest.importorskip("numpy")
    from holoflow import numpy as hnp

    raw = np.arange(4, dtype=np.uint16).reshape(1, 1, 4)
    source = tmp_path / "alias.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 4, 1, 1,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        x = frames.astype(hnp.float32)
        c = hnp.asarray([-1.0])
        # The scheduler writes through this view before either input is consumed.
        wrapped = hf.wrap2pi(c[0:1])
        result = hnp.add(hnp.add(x, c), wrapped, node_id="result")
        return hf.sinks.numpy(result.to("host"))

    trace = hf.trace(graph)
    outputs = []
    for fusion in (False, True):
        with trace.compile(tmp_path, capture=False, cooperative_fusion=fusion,
                           fuse_tasks=fusion, fuse_specialized_tasks=False) as execution:
            if fusion:
                assert execution.cooperative_paths["result"] == "cuda-map"
            execution.start()
            outputs.append(execution.result())
            hf._native.flush_diagnostics()
            dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
            assert "Constant (evaluated during compilation)" not in dot
    np.testing.assert_allclose(outputs[0], raw + 2 * (2 * np.pi - 1), rtol=1e-6)
    np.testing.assert_array_equal(outputs[1], outputs[0])


def test_numpy_uint8_cast_without_scaling(tmp_path, hf):
    np = pytest.importorskip("numpy")
    from holoflow import numpy as hnp

    raw = np.array([0, 3, 5, 512, 518], dtype=np.uint16)
    source = tmp_path / "cast.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 5, 1, 1,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        values = frames.astype(hnp.float32) * 0.5 + (-1.0)
        return hf.sinks.numpy(values.astype(hnp.uint8))

    with hf.trace(graph).compile(capture=False, fuse_tasks=False) as execution:
        execution.start()
        result = execution.result()
    np.testing.assert_array_equal(result.ravel(), (raw.astype(np.float32) * 0.5 - 1).astype(np.uint8))


def test_uint8_ignores_nonfinite_pixels(tmp_path, hf):
    np = pytest.importorskip("numpy")
    from holoflow import numpy as hnp
    from holodoppler.computations.postprocessing import scale

    raw = np.array([0, 1, 2, 1000], dtype=np.uint16)
    source = tmp_path / "nonfinite.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 4, 1, 1,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        image = hnp.square(frames.astype(hnp.float32)[0] * 1e18)
        levels = scale(image + image * 0.0, node_id="levels")
        packed = levels.astype(hnp.uint8, node_id="packed")
        return hf.sinks.numpy(levels), hf.sinks.numpy(packed)

    with hf.trace(graph).compile(capture=False, cooperative_fusion=True) as execution:
        assert "levels" not in execution.cooperative_stages.get("packed", [])
        execution.start()
        levels, result = execution.result()
    assert levels.dtype == np.float32 and result.dtype == np.uint8
    np.testing.assert_array_equal(levels.ravel(), [0, 64, 255, 0])
    np.testing.assert_array_equal(result, levels)


@pytest.mark.parametrize("fusion", [False, True])
def test_recording_levels_edge_cases(tmp_path, hf, fusion):
    np = pytest.importorskip("numpy")
    from holodoppler.computations.postprocessing import scale

    raw = np.array([0, 1, 3, 511], np.uint16)
    source = tmp_path / "levels.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 4, 1, 1,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        x = frames.astype(hf.float32)
        outputs = (scale(x, (0, 510)), scale(x * 0.0), scale(x / 0.0))
        return tuple(hf.sinks.numpy(y) for y in outputs)

    with hf.trace(graph).compile(capture=True, cooperative_fusion=fusion, fuse_tasks=fusion) as execution:
        execution.start()
        fixed, constant, invalid = execution.result()
    np.testing.assert_array_equal(fixed.ravel(), [0, 1, 2, 255])
    np.testing.assert_array_equal(constant, 0)
    np.testing.assert_array_equal(invalid, 0)


def test_numpy_exceptional_values(tmp_path, hf):
    np = pytest.importorskip("numpy")
    from holoflow import numpy as hnp

    source = tmp_path / "limits.holo"
    raw = np.array([0, 1, 2], dtype=np.uint16)
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 3, 1, 1,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        scaled = frames.astype(hnp.float32) * 1e30
        squared = hnp.square(scaled)
        invalid = squared * 0.0
        return hf.sinks.numpy(squared), hf.sinks.numpy(invalid)

    with hf.trace(graph).compile(capture=False) as execution:
        execution.start()
        squared, invalid = execution.result()
    np.testing.assert_array_equal(squared.ravel(), [0, np.inf, np.inf])
    np.testing.assert_array_equal(invalid.ravel(), [0, np.nan, np.nan])

def test_numpy_strided_reductions_and_views(tmp_path, hf):
    import numpy as np
    from holoflow import numpy as hnp

    source = tmp_path / "strided.holo"
    raw = np.arange(105, dtype=np.uint16).reshape(3, 5, 7)
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 7, 5, 3,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        values = hf.sources.holofile(str(source), batch_size=3, loop=False).to("device")
        field = values.astype(hnp.float32)
        view = field[:, 1:5:2, 1:7:2]
        outputs = (hnp.copy(view), hnp.sum(view, axis=(-1, 0), keepdims=True),
                   hnp.sum(field), hnp.sum(view, axis=1))
        with pytest.raises(ValueError, match="broadcast"):
            hnp.multiply(field, hnp.asarray([1., 2.]))
        return tuple(hf.sinks.numpy(array) for array in outputs)

    with hf.trace(graph).compile(capture=False) as execution:
        execution.start()
        outputs = execution.result()
    view = raw[:, 1:5:2, 1:7:2].astype(np.float32)
    expected = (view, view.sum(axis=(-1, 0), keepdims=True), [raw.sum()], view.sum(axis=1))
    for result, reference in zip(outputs, expected, strict=True):
        np.testing.assert_array_equal(result, reference)

def test_numpy_fft_axes_and_inverse(tmp_path, hf):
    import numpy as np
    from holoflow import numpy as hnp

    source = tmp_path / "axes.holo"
    raw = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 5, 4, 3,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=3, loop=False).to("device")
        data = frames.astype(hnp.complex64)
        middle = hnp.fft.fft(data, axis=1, norm="forward")
        inverse = hnp.fft.ifft(middle, axis=1, norm="forward")
        spatial = hnp.fft.fft2(data.transpose(0, 2, 1), norm="backward")
        return tuple(hf.sinks.numpy(array) for array in (middle, inverse, spatial))

    with hf.trace(graph).compile(capture=False) as execution:
        execution.start()
        outputs = execution.result()
    references = (np.fft.fft(raw, axis=1, norm="forward"), raw,
                  np.fft.fft2(raw.transpose(0, 2, 1)))
    for result, reference in zip(outputs, references, strict=True):
        np.testing.assert_allclose(result, reference, rtol=2e-5, atol=1e-5)
