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

"""Check the temporal computations directly on a packet before spatial centering."""
import json
import struct

import numpy as np
import pytest


def test_temporal_maps(tmp_path, hf):
    from holodoppler.computations.temporal_analysis.fft import moments
    from holodoppler.computations.temporal_analysis.pca import magnitude_sum

    raw = np.random.default_rng(23).integers(0, 100, size=(5, 3, 7), dtype=np.uint16)
    source = tmp_path / "packet.holo"
    source.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 7, 3, 5,
                                   raw.nbytes, 0, bytes(35)) + raw.tobytes())
    bins = [1, 3, 4]
    rate = 37000

    def graph():
        frames = hf.sources.holofile(str(source), batch_size=5, loop=False).to("device")
        field = frames.astype(hf.numpy.complex64)
        maps = moments(field, sampling_frequency_hz=rate, bins=bins, orders=[1, 0])
        assert list(maps) == ["moment1", "moment0"]
        image = magnitude_sum(field, (1, 3))
        # The multi-input projection section needs an asynchronous output boundary
        # before the collector acquires its host buffer, as in the recording graph.
        maps["pca_sum"] = hf.batch_queue(image, 2 * image.shape[0], image.shape[0], image.shape[0])
        return {name: hf.sinks.numpy(image) for name, image in maps.items()}

    with hf.trace(graph).compile(capture=False) as execution:
        execution.start()
        actual = execution.result()
    power = abs(np.fft.fft(raw, axis=0, norm="ortho")[bins]) ** 2
    frequencies = np.fft.fftfreq(5, 1 / rate)[bins, None, None]
    pixels = raw.astype(np.complex128).reshape(5, -1).T
    _, vectors = np.linalg.eigh(pixels.conj().T @ pixels)
    expected = {"moment0": power.sum(0), "moment1": (frequencies * power).sum(0),
                "pca_sum": abs(pixels @ vectors[:, 1:3]).sum(1).reshape(3, 7)}
    for name, reference in expected.items():
        np.testing.assert_allclose(actual[name], reference, rtol=2e-4, atol=1e-5 * abs(reference).max())


def write_packets(tmp_path, raw):
    source = tmp_path / "sensor.holo"
    count, height, width = raw.shape
    with source.open("wb") as stream:
        stream.write(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, raw.itemsize * 8, width, height,
                                 count, raw.nbytes, 0, bytes(35)))
        raw.tofile(stream)
    return str(source)


@pytest.mark.parametrize("orders", [[0], [1], [2], [2, 0, 1]])
def test_symbolic_moment_weights(tmp_path, hf, orders):
    from holodoppler.computations.temporal_analysis.fft import moments

    raw = np.random.default_rng(42).integers(0, 256, (7, 3, 5), dtype=np.uint8)
    source = write_packets(tmp_path, raw)
    bins = [1, 2, 4]

    def graph():
        frames = hf.sources.holofile(source, batch_size=7, loop=False).to("device")
        images = moments(frames, sampling_frequency_hz=7000, bins=iter([*bins, bins[0]]),
                         orders=iter(orders))
        return {name: hf.sinks.numpy(image) for name, image in images.items()}

    traced = hf.trace(graph)
    kinds = [node["type"] for node in traced.to_json()["nodes"].values()]
    arrays = [node["params"] for node in traced.to_json()["nodes"].values() if node["type"] == "numpy.array"]
    assert arrays == [dict(shape=[len(bins)], dtype="U32", values=bins)] * (1 + any(orders))
    assert ("numpy.arange" in kinds) == any(orders)
    assert kinds.count("numpy.square") == 1 + (2 in orders)
    with traced.compile(capture=False, cooperative_fusion=True, fuse_specialized_tasks=False) as execution:
        execution.start()
        actual = execution.result()
    assert list(actual) == [f"moment{order}" for order in orders]
    power = abs(np.fft.fft(raw, axis=0, norm="ortho")[bins]) ** 2
    frequencies = np.fft.fftfreq(7, 1 / 7000)[bins, None, None]
    for order in orders:
        expected = (power * frequencies**order).sum(axis=0)
        np.testing.assert_allclose(actual[f"moment{order}"], expected,
                                   rtol=2e-4, atol=1e-5 * abs(expected).max())


def test_invalid_moment_order(tmp_path, hf):
    from holodoppler.computations.temporal_analysis.fft import moments

    source = write_packets(tmp_path, np.ones((3, 5, 7), np.uint8))

    def graph():
        frames = hf.sources.holofile(source, batch_size=3, loop=False).to("device")
        moments(frames, sampling_frequency_hz=3000, bins=[1], orders=[3])

    with pytest.raises(ValueError, match="moment"):
        hf.trace(graph)


def test_u8_projection_replay(tmp_path, hf):
    from holodoppler.computations.temporal_analysis.pca import project_frames

    # Disjoint supports and strictly increasing energies give a known basis
    # up to sign. Change both amplitude and location across the queue wrap.
    packets = 8
    raw = np.zeros((packets, 32, 320, 512), np.uint8)
    for packet, frames in enumerate(raw):
        for i, frame in enumerate(frames):
            frame[i * 10 + packet, :] = i + packet + 1
    shuffled = np.stack([np.roll(frames, i, axis=0) for i, frames in enumerate(raw)])
    source = write_packets(tmp_path, shuffled.reshape(-1, 320, 512))

    def graph():
        frames = hf.sources.holofile(source, batch_size=32, loop=False).to("device")
        y = project_frames(frames, (7, 23), queue_packets=4)
        return hf.sinks.numpy(hf.batch_queue(y, 64, 16, 16))

    trace = hf.trace(graph)
    casts = {k for k, node in trace.to_json()["nodes"].items() if node["type"] == "numpy.astype"}
    cast, = casts
    with trace.compile(log_dir=tmp_path, capture=False, cooperative_fusion=True,
                       algebraic_simplification=False, fuse_specialized_tasks=False) as execution:
        products = {path: set(execution.cooperative_stages[name])
                    for name, path in execution.cooperative_paths.items()}
        matrices = {name for name, path in execution.cooperative_paths.items() if path.startswith("cuda-u8-")}
        assert cast in products["cuda-u8-gram"]
        assert cast + "_reader_1" in products["cuda-u8-projection"]
        execution.start()
        actual = execution.result()
    hf._native.flush_diagnostics()
    report, = tmp_path.glob("run-*/section_cuda_graphs.json")
    all_sections = json.loads(report.read_text())
    assert {cast, cast + "_reader_1"}.isdisjoint(task["name"] for s in all_sections for task in s["tasks"])
    sections = [section for section in all_sections
                if any(task["name"] in matrices for task in section["tasks"])]
    assert len(sections) == 2
    for section in sections:
        assert section["launches"] > 0, section["blockers"]
    assert actual.dtype == np.float32
    for packet, y in enumerate(actual.reshape(packets, 16, 320, 512)):
        np.testing.assert_array_equal(np.abs(y), raw[packet, 7:23])


@pytest.mark.parametrize("export", [False, True])
def test_u8_gram_saturated_and_exported(tmp_path, hf, export):
    raw = np.full((32, 320, 512), 255, np.uint8)
    source = write_packets(tmp_path, raw)

    def graph():
        frames = hf.sources.holofile(source, batch_size=32, loop=False).to("device")
        x = frames.reshape((32, 320 * 512), copy=False).astype(hf.numpy.float32)
        gram = hf.sinks.numpy(x @ x.T)
        return (gram, hf.sinks.numpy(x)) if export else gram

    with hf.trace(graph).compile(capture=False, cooperative_fusion=True,
                                 fuse_specialized_tasks=False) as execution:
        assert ("cuda-u8-gram" in execution.cooperative_paths.values()) == (not export)
        execution.start()
        result = execution.result()
    if export:
        result, values = result
        np.testing.assert_array_equal(values, raw.reshape(32, -1))
    expected = np.full((32, 32), 320 * 512 * 255**2, np.float32)
    assert result.dtype == np.float32
    if export:
        np.testing.assert_allclose(result, expected, rtol=2e-4)
    else:
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("modes", [15, 16])
def test_shared_u8_reader_keeps_float_products(tmp_path, hf, modes):
    raw = np.full((32, 320, 512), 255, np.uint8)
    source = write_packets(tmp_path, raw)

    def graph():
        frames = hf.sources.holofile(source, batch_size=32, loop=False).to("device")
        left, right = hf.multi_reader_batch_queue(frames, 128, 32, 32, 2)
        view = left.reshape((32, -1), copy=False)
        x = view.astype(hf.numpy.float32)
        samples = right.reshape((32, -1), copy=False).astype(hf.numpy.float32)
        basis = hf.numpy.asarray(np.eye(32, dtype=np.float32))
        projected = basis[:, :modes].T @ samples
        # Isolate each synchronous collector from the multi-reader reservations.
        def collect(value):
            n = value.shape[0]
            return hf.sinks.numpy(hf.batch_queue(value, 2*n, n, n))

        return collect(hf.numpy.copy(view)), collect(x @ x.T), collect(projected)

    with hf.trace(graph).compile(capture=False, cooperative_fusion=True,
                                 fuse_specialized_tasks=False) as execution:
        assert not any(path.startswith("cuda-u8-") for path in execution.cooperative_paths.values())
        execution.start()
        observed, gram, projected = execution.result()
    np.testing.assert_array_equal(observed, raw.reshape(32, -1))
    np.testing.assert_allclose(gram, np.full((32, 32), 320 * 512 * 255**2, np.float32), rtol=2e-4)
    np.testing.assert_array_equal(projected, raw[:modes].reshape(modes, -1))


@pytest.mark.parametrize("boundary", ["owned", "exported"])
def test_shared_cast_preserves_upload_ownership(tmp_path, hf, boundary):
    from holodoppler.computations.temporal_analysis.pca import project_frames

    raw = np.zeros((32, 320, 512), np.uint8)
    for i, frame in enumerate(raw):
        frame[i, :] = i + 1
    source = write_packets(tmp_path, raw)

    def graph():
        frames = hf.sources.holofile(source, batch_size=32, loop=False).to("device")
        if boundary == "owned":
            frames = hf.batch_queue(frames, 64, 32, 32)
        projected = project_frames(frames, (0, 16))
        result = hf.sinks.numpy(hf.batch_queue(projected, 32, 16, 16))
        if boundary == "exported":
            return result, hf.sinks.numpy(hf.batch_queue(hf.numpy.copy(frames), 64, 32, 32))
        return result

    with hf.trace(graph).compile(tmp_path, capture=False, cooperative_fusion=True,
                                 fuse_specialized_tasks=False) as execution:
        assert not any(path.startswith("cuda-u8-") for path in execution.cooperative_paths.values())
        hf._native.flush_diagnostics()
        assert execution.artifacts.compiled_dot.read_text(encoding="utf-8").count("(numpy.astype)") == 1
        execution.start()
        actual = execution.result()
    if boundary == "exported":
        actual, frames = actual
        np.testing.assert_array_equal(frames, raw)
    np.testing.assert_array_equal(np.abs(actual), raw[:16])


@pytest.mark.parametrize("dtype,width,order,fusion,modes,direct", [
    (np.uint8, 512, "temporal_first", True, 16, True),
    (np.uint8, 512, "temporal_first", False, 16, False),
    (np.uint8, 511, "temporal_first", True, 16, False),
    (np.uint8, 512, "temporal_first", True, 15, False),
    (np.uint16, 512, "temporal_first", True, 16, False),
    (np.uint8, 512, "spatial_first", True, 16, False),
])
def test_fast_pca_upload(tmp_path, hf, dtype, width, order, fusion, modes, direct):
    from holodoppler.config.profiles import profiles
    from holodoppler.runtime.recording import recording_graph

    cfg = profiles()["fast_pca"]
    cfg.input.path = write_packets(tmp_path, np.zeros((32, 320, width), dtype))
    cfg.pipeline.partitioning.window_size = 32
    cfg.pipeline.temporal_analysis.transform_order = order
    cfg.pipeline.temporal_analysis.components = (0, modes)
    cfg.cooperative_fusion = fusion
    trace = hf.trace(recording_graph, cfg, 32)
    graph = trace.to_json()
    for cooperative in (False, True):
        for algebra in (False, True):
            cfg.cooperative_fusion = cooperative
            cfg.algebraic_simplification = algebra
            assert hf.trace(recording_graph, cfg, 32).to_json() == graph
    successor, = (e["to"] for e in graph["edges"] if e["from"] == "upload_frames")
    assert graph["nodes"]["pca_input"]["params"]["target_capacity"] == 128
    if order == "temporal_first":
        cast, = (name for name, node in graph["nodes"].items() if node["type"] == "numpy.astype")
        assert successor == cast
        assert [e["to"] for e in graph["edges"] if e["from"] == cast] == ["pca_input"]
    else:
        assert successor == "device_frames"
    with trace.compile(tmp_path, capture=False, fuse_tasks=fusion, cooperative_fusion=fusion,
                       algebraic_simplification=False, fuse_specialized_tasks=False) as execution:
        paths = execution.cooperative_paths.values()
        assert ("cuda-u8-gram" in paths) == direct
        assert ("cuda-u8-projection" in paths) == direct
        if order == "temporal_first" and not direct:
            hf._native.flush_diagnostics()
            dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
            assert dot.count("(numpy.astype)") == 1
            assert cast + "_reader_" not in dot


@pytest.mark.parametrize("mode,step", [("fast_f16", 1), (1, 1), ("default", 2)])
def test_u8_gram_declines_unknown_math_mode_or_stride(tmp_path, hf, mode, step):
    raw = np.full((32, 320, 512 * step), 1, np.uint8)
    if step == 2:
        raw[:, :, 1::2] = 9
    source = write_packets(tmp_path, raw)

    def graph():
        frames = hf.sources.holofile(source, batch_size=32, loop=False).to("device")
        samples = frames.reshape((32, 320 * 512 * step), copy=False)
        x = samples[:, ::step].astype(hf.numpy.float32)
        return hf.sinks.numpy(hf.numpy.matmul(x, x.T, math_mode=mode))

    with hf.trace(graph).compile(capture=False, cooperative_fusion=True,
                                 fuse_specialized_tasks=False) as execution:
        assert "cuda-u8-gram" not in execution.cooperative_paths.values()
        execution.start()
        result = execution.result()
    np.testing.assert_array_equal(result, np.full((32, 32), 320 * 512, np.float32))
