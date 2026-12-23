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


@pytest.mark.parametrize("replay", [False, True])
def test_u8_gram_from_odd_queue_slots(tmp_path, hf, replay):
    # The descriptor offset stays zero but the actual input pointer advances
    # by 5,247,489 bytes between consecutive slots. Wrap the queue twice.
    values = np.arange(1, 7, dtype=np.uint8)
    raw = np.broadcast_to(values[:, None, None], (len(values), 2049, 2561)).copy()
    source = write_packets(tmp_path, raw)

    def graph():
        frames = hf.sources.holofile(source, batch_size=1, loop=False).to("device")
        packet = hf.batch_queue(frames, 3, 1, 1)
        prefix = packet.reshape((-1,), copy=False)[:32*320*512]
        x = prefix.reshape((32, 320*512), copy=False).astype(hf.numpy.float32)
        gram = x.T.T @ x.T
        # A downstream queue isolates the product from the ordinary host
        # collector so both dispatch modes exercise the same input slots.
        return hf.sinks.numpy(hf.batch_queue(gram, 64, 32, 32) if replay else gram)

    with hf.trace(graph).compile(tmp_path, capture=False, cooperative_fusion=True,
                                 algebraic_simplification=False, fuse_specialized_tasks=False) as execution:
        node, = [name for name, path in execution.cooperative_paths.items() if path == "cuda-u8-gram"]
        assert execution._get()._cooperative_algorithms[node] == "wide integer"
        execution.start()
        actual = execution.result().reshape(len(values), 32, 32)
    hf._native.flush_diagnostics()
    sections = json.loads((execution.artifacts.directory / "section_cuda_graphs.json").read_text())
    section, = [s for s in sections if any(task["name"] == node for task in s["tasks"])]
    assert (section["launches"] > 0) == replay, section
    assert section["launches" if replay else "ordinary_iterations"] >= len(values), section
    expected = values.astype(np.float64)**2 * (320*512)
    np.testing.assert_array_equal(actual, np.broadcast_to(expected[:, None, None], actual.shape))


@pytest.mark.parametrize("solver", ["numpy.linalg.eigh", "Eigh", "SymmetricEigendecomposition"])
def test_u8_gram_source_rounding_across_queue(tmp_path, hf, solver):
    # Distinct full-range packets expose low-bit differences hidden by
    # sparse inputs. Six packets wrap the input, covariance and sink queues.
    packets = 6
    raw = np.random.default_rng(42).integers(0, 256, (packets * 32, 320, 512), dtype=np.uint8)
    source = write_packets(tmp_path, raw)

    def graph():
        frames = hf.sources.holofile(source, batch_size=32, loop=False).to("device")
        # Isolate file reads and host upload from the captured product.
        frames = hf.batch_queue(frames, 64, 32, 32)
        x = frames.reshape((32, -1), copy=False).astype(hf.numpy.float32)
        gram = x @ x.T
        if solver == "Eigh":
            gram = hf.numpy.copy(gram)
        gram = hf.batch_queue(gram, 64, 32, 32)
        matrix = gram if solver == "numpy.linalg.eigh" else gram.reshape((1, 32, 32), copy=False)
        if solver == "SymmetricEigendecomposition":
            outputs = (hf.symmetric_eigendecomposition(matrix),)
        else:
            outputs = hf.numpy.linalg.eigh(matrix)

        def collect(y):
            n = y.shape[0]
            return hf.sinks.numpy(hf.batch_queue(y, 2 * n, n, n))

        # The tap goes straight to the host. A second arithmetic reader here
        # would mask a failure to follow the solver's view and queue edges.
        return (hf.sinks.numpy(gram), *(collect(y) for y in outputs))

    trace = hf.trace(graph)
    assert solver in {node["type"] for node in trace.to_json()["nodes"].values()}
    for fusion in (False, True):
        with trace.compile(tmp_path, capture=False, cooperative_fusion=fusion,
                           algebraic_simplification=fusion, fuse_specialized_tasks=False) as execution:
            if fusion:
                node, = [name for name, path in execution.cooperative_paths.items()
                         if path == "cuda-u8-gram"]
                assert execution._get()._cooperative_algorithms[node] == "source SGEMM"
            execution.start()
            result = execution.result()
        if not fusion:
            reference = result
            x = raw[:32].reshape(32, -1)
            wide = np.einsum("ik,jk->ij", x, x, dtype=np.float64).astype(np.float32)
            assert np.any(wide != reference[0][:32])
            assert not np.array_equal(reference[0][:32], reference[0][-32:])
            continue
        for actual, expected in zip(result, reference, strict=True):
            np.testing.assert_array_equal(actual, expected)
        hf._native.flush_diagnostics()
        dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
        assert "source SGEMM" in dot
        report = execution.artifacts.directory / "section_cuda_graphs.json"
        section, = [s for s in json.loads(report.read_text())
                    if any(task["name"] == node for task in s["tasks"])]
        assert section["launches"] > 0, section["blockers"]


@pytest.mark.parametrize("instrument", [False, True])
def test_standalone_u8_gram_through_transports(tmp_path, hf, instrument):
    raw = np.random.default_rng(42).integers(0, 256, (64, 320, 512), dtype=np.uint8)
    source = write_packets(tmp_path, raw)

    def graph():
        frames = hf.sources.holofile(source, batch_size=32, loop=False)
        if instrument:
            frames = hf.latency_start(frames, node_id="ingress")
        x = frames.to("device").reshape((32, -1), copy=False).astype(hf.numpy.float32)
        gram = hf.numpy.copy(x @ x.T)
        if instrument:
            gram = hf.batch_queue(gram.to("host"), 64, 32, 32)
            gram = hf.throughput(gram, node_id="fps", interval_ms=60_000)
            gram = hf.latency_end(gram, source_node_id="ingress", node_id="egress",
                                  window_frames=32, stride_frames=32, interval_ms=60_000)
        return hf.sinks.numpy(gram)

    with hf.trace(graph).compile(capture=False, cooperative_fusion=True,
                                 fuse_specialized_tasks=False) as execution:
        node, = [name for name, path in execution.cooperative_paths.items() if path == "cuda-u8-gram"]
        assert execution._get()._cooperative_algorithms[node] == "wide integer"
        execution.start()
        observed = execution.result()
        if instrument:
            assert execution.latency("egress")["matched_outputs"] == 2
    expected = [np.einsum("ik,jk->ij", frame, frame, dtype=np.float64).astype(np.float32)
                for frame in raw.reshape(2, 32, -1)]
    np.testing.assert_array_equal(observed, np.concatenate(expected))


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


@pytest.mark.parametrize("collision", [False, True])
def test_shared_cast_crosses_each_readers_private_views(tmp_path, hf, collision):
    values = np.arange(1, 7, dtype=np.uint8)
    raw = np.broadcast_to(values[:, None, None, None], (len(values), 32, 320, 512))
    source = write_packets(tmp_path, raw.reshape(-1, 320, 512).copy())

    def graph():
        with hf._graph._stage("Input"):
            frames = hf.sources.holofile(source, batch_size=32, loop=False).to("device")
            matrix = hf.numpy.copy(frames.reshape((32, -1), copy=False),
                                   node_id="samples_reader_1" if collision else None)
            shared = matrix.astype(hf.numpy.float32, node_id="samples")
            direct, viewed = hf.multi_reader_batch_queue(shared, 128, 32, 32, 2)
        with hf._graph._stage("Products"):
            viewed = viewed.reshape((32, 320, 512), copy=False).reshape((32, -1), copy=False)
            return tuple(hf.sinks.numpy(hf.batch_queue(x @ x.T, 64, 32, 32)) for x in (direct, viewed))

    with hf.trace(graph).compile(tmp_path, capture=False, cooperative_fusion=True,
                                 algebraic_simplification=False, fuse_specialized_tasks=False) as execution:
        products = [name for name, path in execution.cooperative_paths.items() if path == "cuda-u8-gram"]
        assert len(products) == 2
        assert {stage for name in products for stage in execution.cooperative_stages[name]
                if stage.startswith("samples")} == {"samples", "samples_reader_1_" if collision
                                                     else "samples_reader_1"}
        overview = execution.artifacts.stages_dot.read_text(encoding="utf-8")
        for name in products:
            assert f"Shared {name}  cuda-u8-gram  S0  S1" in overview
            assert f"Shares {name} with S0" in overview
        execution.start()
        outputs = execution.result()
    hf._native.flush_diagnostics()
    sections = json.loads((execution.artifacts.directory / "section_cuda_graphs.json").read_text())
    for product, result in zip(products, outputs, strict=True):
        section, = [s for s in sections if any(task["name"] == product for task in s["tasks"])]
        assert section["launches"] >= len(values), section
        expected = np.square(values.astype(np.float64)) * (320*512)
        np.testing.assert_array_equal(result.reshape(len(values), -1),
                                      np.broadcast_to(expected[:, None], (len(values), 32*32)))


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
    (np.uint8, 511, "temporal_first", True, 16, True),
    (np.uint8, 512, "temporal_first", True, 15, True),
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
        # A combined transform replaces only the projection on supported GPUs.
        combined = "cufftdx-product-fft2" in paths
        assert not combined or (direct and width == 512)
        assert ("cuda-u8-projection" in paths) == (direct and not combined)
        for name, path in execution.cooperative_paths.items():
            if path in ("cuda-u8-projection", "cuda-u8-gram"):
                assert execution._get()._cooperative_algorithms[name] == "source SGEMM"
        if order == "temporal_first" and not direct:
            hf._native.flush_diagnostics()
            dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
            assert dot.count("(numpy.astype)") == 1
            assert cast + "_reader_" not in dot


@pytest.mark.parametrize("guard", ["zero-radius", "uint8"])
def test_fast_pca_preserves_protected_decisions(tmp_path, hf, guard):
    from holodoppler.config.profiles import profiles
    from holodoppler.runtime.recording import recording_graph

    cfg = profiles()["fast_pca"]
    cfg.input.path = write_packets(tmp_path, np.zeros((32, 320, 512), np.uint8))
    cfg.pipeline.partitioning.window_size = 32
    cfg.pipeline.postprocessing.sliding_average = None
    cfg.outputs.products = ["pca_sum_ff"]
    cfg.steady_state = True
    cfg.outputs.export_hdf5 = False
    if guard == "zero-radius":
        cfg.pipeline.postprocessing.flatfield.sigma_px = 0.1
    else:
        cfg.outputs.uint8_ranges = "auto"
    trace = hf.trace(recording_graph, cfg, 32)
    nodes = trace.to_json()["nodes"]
    assert "flatfield_divide" in nodes
    assert any(node["type"] == "numpy.astype" and node["params"]["target"] == "U8"
               for node in nodes.values()) == (guard == "uint8")
    with trace.compile(tmp_path, capture=False, cooperative_fusion=True,
                       algebraic_simplification=True, fuse_specialized_tasks=False) as execution:
        paths = execution.cooperative_paths
        assert "cufftdx-product-fft2" not in paths.values()
        projection, = [name for name, path in paths.items() if path == "cuda-u8-projection"]
        assert execution._get()._cooperative_algorithms[projection] == "source SGEMM"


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
