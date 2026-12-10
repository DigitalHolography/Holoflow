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

import shutil
import struct
import xml.etree.ElementTree as ET
import yaml

import pytest

from holodoppler.cli import main
from holodoppler.config.models import RunConfig
from holodoppler.config.profiles import profiles


@pytest.mark.parametrize("load_kind", ["live", "cpu_cached"])
@pytest.mark.parametrize("profile,subset", [("fast_fft", False), ("fast_fft", True), ("fast_pca", False)])
def test_recording(tmp_path, profile, subset, load_kind, hf, monkeypatch, capsys):
    np = pytest.importorskip("numpy")
    h5py = pytest.importorskip("h5py")
    from holodoppler.runtime.recording import recording_graph
    from holodoppler.runtime.runner import run

    raw = np.random.default_rng(814).integers(0, 100, (27, 5, 7), dtype=np.uint16)
    source = tmp_path / "input.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 7, 5, 27,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())
    data = profiles()[profile].model_dump()
    data["input"].update(path=str(source), first_frame=1, end_frame=27, load_kind=load_kind)
    data["outputs"]["export_perfetto"] = load_kind == "live" and hf._native.perfetto_available()
    if (subset or profile == "fast_pca") and shutil.which("dot"):
        data["outputs"]["export_graphs"] = True
    data["pipeline"]["partitioning"]["window_size"] = 4
    analysis = data["pipeline"]["temporal_analysis"]
    if profile == "fast_fft":
        analysis["frequency_selection"]["ranges"] = [(1, 3), (2, 4)]
        data["outputs"]["products"] = ["moment1"] if subset else ["moment1", "moment0", "moment2"]
        if subset:
            analysis["frequency_selection"]["ranges"] = [(1, 2), (3, 4)]
    else:
        analysis["components"] = (1, 3)
    data["acquisition"]["pixel_pitch_m"] = (2e-5, 3e-5)
    data["pipeline"]["propagation"].update(distance_m=-0.386, apply_output_phase_offset=True)
    config = RunConfig.model_validate(data)
    graph = hf.trace(recording_graph, config, 25)
    descriptor = graph.to_json()
    nodes = descriptor["nodes"]
    path = ["recording", "ingress", "input_fps", "upload_frames", "device_frames"]
    if load_kind == "live":
        path.insert(3, "host_frames")
    edges = {(edge["from"], edge["to"]) for edge in descriptor["edges"]}
    assert set(zip(path, path[1:])) <= edges
    assert ("host_frames" in nodes) == (load_kind == "live")
    assert nodes["device_frames"]["type"] == "BatchQueue"
    assert nodes["upload_frames"]["type"] == "Memcpy"
    output_path = ["device_products", "download_products", "host_products", "output_fps", "latency", "products"]
    assert set(zip(output_path, output_path[1:])) <= edges
    transport = {"Holofile", "Memcpy", "BatchQueue", "ArrayStream", "Throughput", "LatencyStart", "LatencyEnd"}
    assert all(node["type"].startswith("numpy.") or node["type"] in transport
               for node in graph.to_json()["nodes"].values())
    settings = tmp_path / "run.yaml"
    settings.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    assert main(["run", str(settings)]) == 0
    report = capsys.readouterr().out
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
            field = np.fft.fft2(raw[start:start+4] * np.exp(1j * phase), norm="ortho")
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
        with hnp.target():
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

def test_numpy_eigenpairs_and_reduction(tmp_path, hf):
    np = pytest.importorskip("numpy")
    from holoflow import numpy as hnp

    source = tmp_path / "matrix.holo"
    raw = np.array([[[1, 2, 4], [3, 5, 6], [9, 1, 2]]], dtype=np.uint16)
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 3, 3, 1,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        values = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        with hnp.target():
            matrix = values.astype(hnp.float32).reshape((3, 3), copy=False)
            complex_matrix = matrix.astype(hnp.complex64) + hnp.copy(matrix.T) * 1j
            gram = hnp.conj(complex_matrix).T @ complex_matrix
            eigenvalues, vectors = hnp.linalg.eigh(gram)
            column_sums = hnp.sum(hnp.square(matrix.T), axis=1)
            return tuple(hf.sinks.numpy(x) for x in (eigenvalues, vectors, column_sums))

    with hf.trace(graph).compile(capture=False) as execution:
        execution.start()
        eigenvalues, vectors, sums = execution.result()
    matrix = raw[0] + 1j * raw[0].T
    gram = matrix.conj().T @ matrix
    np.testing.assert_allclose(gram @ vectors, vectors * eigenvalues, atol=1e-4)
    np.testing.assert_array_equal(sums, (raw[0] ** 2).sum(axis=0))

def test_numpy_exceptional_values(tmp_path, hf):
    np = pytest.importorskip("numpy")
    from holoflow import numpy as hnp

    source = tmp_path / "limits.holo"
    raw = np.array([0, 1, 2], dtype=np.uint16)
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 3, 1, 1,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=1, loop=False).to("device")
        with hnp.target():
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
        with hnp.target():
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
        with hnp.target():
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
