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

"""Finite native stream, EOF draining, and NumPy ownership integration tests."""
from pathlib import Path
import json
import struct
import tempfile
import subprocess
import sys
import threading
import unittest

import numpy as np
import holoflow as hf
from holoflow._graph import _legacy_operations, operation
from fixture import write_holo


class FiniteTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "input.holo"
        write_holo(self.path, frames=96, width=4, height=3)
        self.expected = np.frombuffer(self.path.read_bytes(), dtype=np.uint16, offset=64).reshape(96, 3, 4)

    def collect(self, pipeline):
        with hf.trace(pipeline).compile() as run:
            run.start()
            result = run.result()
            if isinstance(result, np.ndarray):
                self.assertIs(run.result(), result)
        return result

    def source(self, **kwargs):
        return hf.sources.holofile(self.path, batch_size=8, loop=False, **kwargs)

    def test_filter2d_real_and_complex_against_fft(self):
        for complex_input in (False, True):
            def pipeline():
                x = self.source().to("device").astype(hf.float32)
                if complex_input:
                    x = x.astype(hf.complex64)
                return hf.sinks.numpy(hf.filter2d(x, 0, 100, 0, 0))
            # Native FFT forward/inverse pairs are intentionally unnormalized.
            expected = np.fft.ifft2(np.fft.fft2(self.expected, axes=(-2, -1)), axes=(-2, -1)) * 12
            if complex_input:
                # Native complex mask stores the pass coefficient in both components.
                expected *= 1 + 1j
            else:
                expected = expected.real
            np.testing.assert_allclose(self.collect(pipeline), expected, rtol=1e-5, atol=0.01)

    def test_semi_constant_composition(self):
        def pipeline():
            z = hf.semi_constant("z", 2.0, positive=True)
            data = self.source().to("device").astype(hf.float32)
            factor = z * z
            queued = hf.batch_queue(data * factor, 16, 8, 8)
            return hf.sinks.numpy(queued * factor)

        for capture in (False, True):
            with self.subTest(capture=capture), hf.trace(pipeline).compile(capture=capture) as run:
                with self.assertRaises(ValueError):
                    run.set_parameter("z", 0.0)
                run.set_parameter("z", 3.0)
                run.start()
                np.testing.assert_array_equal(run.result(), self.expected.astype(np.float32) * 81.0)

    def test_typed_parameters_and_atomic_update(self):
        def pipeline():
            x = self.source().to("device").astype(hf.float32)
            gain = hf.semi_constant("gain", 1.0, positive=True)
            bias = hf.semi_constant("bias", 1, dtype=hf.uint16)
            return hf.sinks.numpy(x * gain + bias.astype(hf.float32))

        with hf.trace(pipeline).compile() as run:
            run.set_parameters({"gain": 2.0, "bias": np.uint16(17)})
            for invalid in (-1, 0.5, 65536, 1j, True):
                with self.assertRaises((ValueError, TypeError)):
                    run.set_parameters({"gain": 5.0, "bias": invalid})
            with self.assertRaises(ValueError):
                run.set_parameters({"gain": -1.0, "bias": 9})
            run.start()
            np.testing.assert_array_equal(run.result(), self.expected.astype(np.float32) * 2 + 17)

    def test_semi_constant_types(self):
        def pipeline(dtype, initial):
            self.assertEqual(hf.semi_constant("x", initial, dtype).dtype, dtype)

        for dtype, initial, edit, invalid in (
                (hf.uint8, 255, 0, 256), (hf.uint16, 65535, 101, -1),
                (hf.uint32, 1, 2**32 - 1, 2**32), (hf.float16, 1.5, 0.5, 1e6),
                (hf.float32, -1.0, 0, 1e100), (hf.complex32, 1 + 2j, 3 + 2j, 1e6j),
                (hf.complex64, 3 - 4j, np.complex64(4 - 3j), 1e100j)):
            with self.subTest(dtype=dtype), hf.trace(pipeline, dtype, initial).compile() as run:
                run.set_parameter("x", edit)
                with self.assertRaises(ValueError):
                    run.set_parameter("x", invalid)

    def test_half_parameter_conversion_across_batches(self):
        def pipeline(source_type, target_type):
            x = self.source().to("device").astype(target_type)
            gain = hf.semi_constant("gain", 1.5, dtype=source_type)
            return hf.sinks.numpy(x * gain.astype(target_type))

        for source, target, gain in ((hf.float16, hf.float32, -0.75),
                                     (hf.complex32, hf.complex64, 0.5 + 2j)):
            graph = hf.trace(pipeline, source, target)
            for capture in (False, True):
                with self.subTest(source=source, capture=capture), graph.compile(capture=capture) as run:
                    run.set_parameter("gain", gain)
                    run.start()
                    np.testing.assert_array_equal(run.result(), self.expected.astype(np.float32) * gain)

    def test_shifted_parameter_across_batches(self):
        def pipeline():
            x = self.source().to("device").astype(hf.float32)
            factors = hf.fft.fftshift(hf.arange(0, 4) * hf.semi_constant("gain", 1.0))
            return hf.sinks.numpy(x * factors)

        with hf.trace(pipeline).compile(capture=False) as run:
            run.set_parameter("gain", 2.0)
            run.start()
            expected = self.expected.astype(np.float32) * np.fft.fftshift(np.arange(4) * 2)
            np.testing.assert_array_equal(run.result(), expected)

    def test_finite_rejects_unsupported_parameter_only_transform(self):
        def pipeline():
            x = self.source().to("device").astype(hf.complex64)
            factors = hf.arange(0, 4) * hf.semi_constant("gain", 1.0)
            return hf.sinks.numpy(x * hf.fft.fft(factors, node_id="gain_fft"))

        graph = hf.trace(pipeline)
        with self.assertRaisesRegex(RuntimeError, "No on-change evaluation for gain_fft"):
            graph.compile()

    def test_fusion_preserves_prepared_scalar(self):
        def pipeline():
            data = self.source().to("device").astype(hf.float32)
            z = hf.semi_constant("z", 2.0)
            factor = hf.multiply(z, z, node_id="prepared")
            scaled = hf.multiply(data, factor, node_id="scale")
            return hf.sinks.numpy(hf.square(scaled, node_id="power"))

        with hf.trace(pipeline).compile(cooperative_fusion=True) as run:
            stages = [name for group in run.cooperative_stages.values() for name in group]
            self.assertNotIn("prepared", stages)
            self.assertIn("scale", stages)
            self.assertIn("power", stages)
            run.set_parameter("z", 3.0)
            run.start()
            np.testing.assert_array_equal(run.result(), np.square(self.expected.astype(np.float32) * 9))

    def test_semi_constant_native_optics(self):
        def pipeline(live):
            x = self.source().to("device").astype(hf.float32)
            z = hf.semi_constant("z", np.float32(0.125), device="host", positive=True) if live else 0.25
            image = hf.fresnel_diffraction(x, 850e-9, 8e-6, 4e-6, z, output_magnitude=True)
            filtered = (hf.flatfield(image, 2.0, 1.5, z=z) if live
                        else hf.flatfield(image, 1.0, 0.75))
            return hf.sinks.numpy(filtered)

        reference = self.collect(lambda: pipeline(False))
        with hf.trace(lambda: pipeline(True)).compile() as run:
            run.set_parameter("z", 0.25)
            run.start()
            np.testing.assert_allclose(run.result(), reference, rtol=1e-5, atol=1e-3)

    def test_flatfield_gaussian_reference(self):
        sy, sx = 0.75, 1.25
        def pipeline():
            return hf.sinks.numpy(hf.flatfield(self.source().to("device").astype(hf.float32), sy, sx))
        background = self.expected.astype(np.float64)
        for axis, sigma in ((-1, sx), (-2, sy)):
            radius = int(np.ceil(3 * sigma))
            kernel = np.exp(-np.arange(-radius, radius + 1)**2 / (2 * sigma**2))
            kernel /= kernel.sum()
            background = np.apply_along_axis(
                lambda row: np.convolve(np.pad(row, (radius, radius), mode="edge"), kernel, mode="valid"),
                axis, background)
        np.testing.assert_allclose(self.collect(pipeline), self.expected - background, atol=0.002)

    def test_spatial_filter_validation(self):
        for op in (lambda x: hf.filter2d(x, -1, 10), lambda x: hf.flatfield(x, -1, 1)):
            with self.assertRaises(ValueError):
                hf.trace(lambda: hf.sinks.numpy(op(self.source().to("device").astype(hf.float32))))
        for op in (lambda x: hf.filter2d(x, 0, 10), lambda x: hf.flatfield(x, 1, 1)):
            with self.assertRaises(ValueError):
                hf.trace(lambda: hf.sinks.numpy(op(self.source())))

    def test_source_copy_and_lifetime(self):
        result = self.collect(lambda: hf.sinks.numpy(self.source()))
        np.testing.assert_array_equal(result, self.expected)
        self.assertEqual(result.dtype, np.uint16)
        self.assertTrue(result.flags.c_contiguous)
        self.assertIsNotNone(result.base)
        # A later executable must not reuse or free the first result's backing storage.
        self.collect(lambda: hf.sinks.numpy(self.source()))
        np.testing.assert_array_equal(result, self.expected)

    def test_cached_range_and_gpu_transfer(self):
        for kind in ("live", "cpu_cached", "gpu_cached"):
            with self.subTest(kind=kind):
                result = self.collect(lambda: hf.sinks.numpy(
                    self.source(load_kind=kind, start_frame=16, end_frame=80)))
                np.testing.assert_array_equal(result, self.expected[16:80])

    def test_device_conversion_and_fanout(self):
        def pipeline():
            x = self.source()
            return {"raw": hf.sinks.numpy(x),
                    "float": hf.sinks.numpy(x.to("device").astype(hf.float32))}
        results = self.collect(pipeline)
        np.testing.assert_array_equal(results["raw"], self.expected)
        np.testing.assert_array_equal(results["float"], self.expected.astype(np.float32))

    def test_complex_values_survive_device_collection(self):
        def pipeline():
            x = self.source().to("device").astype(hf.float32).astype(hf.complex64)
            return hf.sinks.numpy(x + hf.asarray(1j))
        actual = self.collect(pipeline)
        self.assertEqual(actual.dtype, np.complex64)
        np.testing.assert_array_equal(actual, self.expected.astype(np.complex64) + 1j)

    def test_reversed_device_views_with_fusion_and_replay(self):
        def pipeline():
            x = hf.batch_queue(self.source().to("device"), 16, 8, 8).astype(hf.float32)
            view = hf.numpy.transpose(x[::-2, ::-1, 1:], (0, 2, 1))
            coeff = hf.arange(1, 4)[::-1]
            mapped = hf.numpy.square(view + coeff)
            complex_x = x + 1j
            paired = hf.numpy.concatenate((complex_x, hf.numpy.conj(complex_x[::-1])))
            def collect_device(v):
                n = v.shape[0]
                return hf.sinks.numpy(hf.batch_queue(v, 2 * n, n, n))
            return tuple(collect_device(v) for v in (mapped, hf.numpy.copy(view), paired))

        batches = self.expected.reshape(-1, 8, 3, 4).astype(np.float32)
        view = batches[:, ::-2, ::-1, 1:].swapaxes(-1, -2).reshape(-1, 3, 3)
        mapped = np.square(view + np.arange(1, 4, dtype=np.float32)[::-1])
        paired = np.concatenate((batches + 1j, batches[:, ::-1] - 1j), axis=1).reshape(-1, 3, 4)
        for enabled in (False, True):
            with self.subTest(cooperative=enabled), hf.trace(pipeline).compile(
                    log_dir=self.directory.name, capture=False, cooperative_fusion=enabled,
                    fuse_specialized_tasks=False) as run:
                self.assertEqual("cuda-map" in run.cooperative_paths.values(), enabled)
                run.start()
                actual = run.result()
                for output, reference in zip(actual, (mapped, view, paired), strict=True):
                    np.testing.assert_array_equal(output, reference)
            if enabled:
                self.assert_replayed(run, "cuda-map")

    def test_queue_input_must_cover_the_producer(self):
        def pipeline(selection, copy):
            x = self.source().to("device").astype(hf.float32)
            view = selection(x)
            n = view.shape[0]
            queued = hf.batch_queue(hf.numpy.copy(view) if copy else view, 2 * n, n, n)
            return hf.sinks.numpy(queued)

        for select in (lambda x: x[::-1][:4:-1], lambda x: x[::-1][2::-1]):
            trace = hf.trace(pipeline, select, False)
            with self.assertRaisesRegex(RuntimeError, r"input slot.*hnp\.copy"):
                trace.compile()
            batches = self.expected.reshape(-1, 8, 3, 4)
            expected = np.concatenate([select(batch) for batch in batches])
            np.testing.assert_array_equal(self.collect(lambda: pipeline(select, True)), expected)
        reshaped = self.collect(lambda: pipeline(lambda x: x[::-1][::-1].reshape((8, 12)), False))
        np.testing.assert_array_equal(reshaped, self.expected.reshape(96, 12))

    def test_device_concatenation_nonzero_axis(self):
        actual = self.collect(lambda: hf.sinks.numpy(self.source().to("device"), axis=1))
        expected = np.concatenate(np.split(self.expected, 12), axis=1)
        np.testing.assert_array_equal(actual, expected)

    def test_concatenate_nonzero_and_negative_axes(self):
        for axis in (1, -1):
            with self.subTest(axis=axis):
                actual = self.collect(lambda: hf.sinks.numpy(self.source(), axis=axis))
                expected = np.concatenate(np.split(self.expected, 12), axis=axis)
                np.testing.assert_array_equal(actual, expected)

    def test_queues_drain_under_backpressure(self):
        def pipeline():
            x = hf.batch_queue(self.source(), 16, 16, 16)
            x = hf.batch_queue(x.to("host"), 32, 32, 32)
            return hf.sinks.numpy(x)
        np.testing.assert_array_equal(self.collect(pipeline), self.expected)

    def test_gpu_math_constants_and_queued_eof(self):
        def pipeline():
            x = self.source().to("device").astype(hf.float32)
            x = hf.batch_queue(x, 16, 8, 8)
            y = hf.abs(hf.fft.fft2((x + hf.asarray(1)).astype(hf.complex64)))
            y = hf.batch_queue(y, 16, 8, 8)
            return hf.sinks.numpy(y)
        actual = self.collect(pipeline)
        expected = np.abs(np.fft.fft2(self.expected.astype(np.float32) + 1, axes=(-2, -1)))
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=0.02)

    def test_numpy_style_fft_and_scalar_operators(self):
        def pipeline():
            x = self.source().to("device")
            real = x + 2
            complex_field = 0.5j + real
            scaled = 2 * complex_field * (1 + 0.5j)
            return tuple(hf.sinks.numpy(y) for y in (
                hf.fft.fftshift(scaled),
                hf.fft.fftshift(scaled, axes=(-2, -1)),
                hf.fft.fftshift(scaled, -1),
                hf.fft.fftshift(scaled, ()),
                hf.fftshift(scaled),
                hf.fft.fft2(real),
                hf.fft.fft2(real, norm="forward"),
                hf.fft.fft2(real, norm="ortho"),
                hf.fft2(real.astype(hf.complex64)),
            ))

        nodes = hf.trace(pipeline).to_json()["nodes"]
        self.assertTrue({"numpy.scalar", "numpy.add", "numpy.multiply"} <=
                        {n["type"] for n in nodes.values()})
        actual = self.collect(pipeline)
        real = self.expected.astype(np.float32) + 2
        scaled = 2 * (0.5j + real) * (1 + 0.5j)
        # Default shift runs on each source emission, including its batch axis.
        batches = scaled.reshape(-1, 8, *scaled.shape[1:])
        shifted = np.fft.fftshift(batches, axes=(1, 2, 3)).reshape(scaled.shape)
        np.testing.assert_array_equal(actual[0], shifted)
        for result, axes in zip(actual[1:5], ((-2, -1), -1, (), (-2, -1))):
            np.testing.assert_array_equal(result, np.fft.fftshift(scaled, axes=axes))
        for result, norm in zip(actual[5:], (None, "forward", "ortho", None)):
            np.testing.assert_allclose(result, np.fft.fft2(real, norm=norm), rtol=1e-5, atol=0.02)
        with self.assertRaisesRegex(ValueError, "last two axes"):
            hf.trace(lambda: hf.fft.fft2(self.source(), axes=(0, 1)))

    def test_fftfreq_constructs_signed_bins(self):
        axes = ((1, 0.25), (2, 0.8), (7, -0.75), (320, 1.0), (512, 1.0))

        def pipeline():
            source = self.source(end_frame=8).to("device").astype(hf.float32)
            zero = hf.mean(source) * 0.0
            return tuple(hf.sinks.numpy(hf.fft.fftfreq(n, d) + zero) for n, d in axes)

        nodes = hf.trace(pipeline).to_json()["nodes"].values()
        self.assertTrue({"ArrayLiteral", "numpy.array"}.isdisjoint(node["type"] for node in nodes))
        for actual, (n, d) in zip(self.collect(pipeline), axes, strict=True):
            np.testing.assert_array_equal(actual, np.fft.fftfreq(n, d).astype(np.float32))

    def assert_replayed(self, execution, path):
        names = {node for node, backend in execution.cooperative_paths.items() if backend == path}
        hf._native.flush_diagnostics()
        report = execution.artifacts.directory / "section_cuda_graphs.json"
        section, = [s for s in json.loads(report.read_text())
                    if any(task["name"] in names for task in s["tasks"])]
        self.assertGreater(section["launches"], 0, section["blockers"])

    def test_cast_reduce_broadcast(self):
        rng = np.random.default_rng(814)
        path = "cuda-reduce-broadcast"
        for depth, axis, mode in (
            (16, 0, "mean"), (32, 0, "mean"), (64, -3, "reverse"), (32, 0, "sum"), (32, 0, "multiply"),
            (32, 0, "shared-cast"), (32, 0, "shared-mean"), (32, 0, "unfused"),
            (32, 1, "other-axis"), (32, 0, "squeezed"), (15, 0, "short"),
            (32, 0, "strided"), (32, 0, "float32"),
        ):
            with self.subTest(depth=depth, axis=axis, mode=mode):
                samples = rng.integers(0, 256, (6 * depth, 7, 13), dtype=np.uint8)
                self.path.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 8, 13, 7,
                                                  len(samples), samples.nbytes, 0, bytes(35))
                                      + samples.tobytes())
                keep = mode != "squeezed"
                total = mode in ("sum", "other-axis", "short")

                def combine(x, stat):
                    if mode == "multiply":
                        return x * stat
                    return stat - x if mode == "reverse" else x - stat

                def pipeline():
                    raw = hf.sources.holofile(self.path, batch_size=depth, loop=False).to("device")
                    if mode == "float32":
                        raw = raw.astype(hf.float32)
                    raw = hf.batch_queue(raw, 2 * depth, depth, depth)
                    if mode == "strided":
                        raw = raw[:, :, ::-1]
                    x = raw if mode == "float32" else raw.astype(hf.float32)
                    reduce = hf.numpy.sum if total else hf.mean
                    stat = reduce(x, axis=axis, keepdims=keep)
                    y = combine(x, stat)
                    result = hf.sinks.numpy(hf.batch_queue(y, 2 * depth, depth, depth))
                    if mode.startswith("shared"):
                        return result, hf.sinks.numpy(x if mode == "shared-cast" else stat)
                    return result

                with hf.trace(pipeline).compile(log_dir=self.directory.name, capture=False,
                                                cooperative_fusion=mode != "unfused",
                                                fuse_specialized_tasks=False) as execution:
                    selected = execution.cooperative_paths.values()
                    self.assertEqual(path in selected, mode in ("mean", "reverse", "sum", "multiply"))
                    if mode in ("short", "float32"):
                        self.assertIn("cuda-map", selected)
                    execution.start()
                    result = execution.result()
                if path in selected:
                    self.assert_replayed(execution, path)
                x = samples.astype(np.float32).reshape(-1, depth, 7, 13)
                if mode == "strided":
                    x = x[..., ::-1]
                stat = (np.sum if total else np.mean)(x, axis=1 + axis % 3, keepdims=True)
                if mode.startswith("shared"):
                    result, other = result
                    extra = x if mode == "shared-cast" else stat
                    np.testing.assert_array_equal(other, extra.reshape(-1, 7, 13))
                expected = combine(x, stat)
                np.testing.assert_array_equal(result, expected.reshape(samples.shape))

    def test_fft_sensor_load(self):
        for dtype, size, width, mode in (
            (np.uint8, 7, 8, "callback"), (np.uint16, 32, 5, "callback"),
            (np.uint8, 7, 5, "unaligned"), (np.uint16, 7, 5, "unaligned"),
            (np.uint8, 8, 5, "offset"), (np.uint16, 8, 5, "view"),
            (np.uint16, 8, 5, "fallback"), (np.uint8, 8, 5, "shared"),
            (np.uint16, 8, 5, "unfused"), (np.uint16, 8, 5, "ortho"),
        ):
            with self.subTest(dtype=dtype, size=size, width=width, mode=mode):
                packet = size + (mode in ("offset", "view"))
                samples = np.random.default_rng(42).integers(
                    0, np.iinfo(dtype).max, (6 * packet, 3, width), dtype=dtype)
                self.path.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, samples.itemsize * 8,
                                                  width, 3, len(samples), samples.nbytes, 0, bytes(35))
                                      + samples.tobytes())
                norm = "ortho" if mode == "ortho" else "backward"

                def pipeline():
                    x = hf.sources.holofile(self.path, batch_size=packet, loop=False).to("device")
                    x = hf.batch_queue(x, 2 * packet, packet, packet)
                    if mode == "offset":
                        x = x[1:]
                    if mode == "view":
                        x = x[:size]
                    x = x.astype(hf.float32)
                    if mode == "fallback":
                        y = operation("FFT", (x,), dict(axis=0, inverse=False, norm=norm,
                                                       allow_load_callback=False))
                    else:
                        y = hf.fft.fft(x, axis=0, norm=norm)
                    result = hf.sinks.numpy(hf.batch_queue(y, 2 * size, size, size))
                    return (result, hf.sinks.numpy(x)) if mode == "shared" else result

                with hf.trace(pipeline).compile(log_dir=self.directory.name, capture=False,
                                                cooperative_fusion=mode != "unfused",
                                                fuse_specialized_tasks=False) as execution:
                    paths = execution.cooperative_paths.values()
                    self.assertEqual("cufft-sensor-load" in paths, mode in ("callback", "view"))
                    self.assertEqual("fft-sensor-convert" in paths, mode in ("fallback", "unaligned", "offset"))
                    execution.start()
                    result = execution.result()
                if mode in ("callback", "view"):
                    self.assert_replayed(execution, "cufft-sensor-load")
                if mode == "shared":
                    result, cast = result
                    np.testing.assert_array_equal(cast, samples)
                frames = samples.reshape(6, packet, 3, width)
                frames = frames[:, 1:] if mode == "offset" else frames[:, :size]
                expected = np.fft.fft(frames, axis=1, norm=norm)
                np.testing.assert_allclose(result.reshape(expected.shape), expected,
                                           rtol=2e-5, atol=2e-6 * abs(expected).max())

    def test_hermitian_expansion(self):
        import holoflow.numpy as hn

        rng = np.random.default_rng(814)
        compact = "cufft-hermitian-compact"
        inverse = "cufft-hermitian-inverse"
        load = "cufft-hermitian-load"
        paired = "cufft-hermitian-paired"
        for mode, n, dtype, norm, path in (
            ("asymmetric", 8, np.uint8, "backward", inverse),
            ("real-asymmetric", 7, np.uint16, "ortho", inverse),
            ("selected-inverse", 7, np.uint8, "forward", inverse),
            ("negative-inverse", 9, np.uint8, "backward", inverse),
            ("negative-filtered", 9, np.uint16, "ortho", load),
            ("dynamic", 8, np.uint8, "backward", inverse),
            ("fallback", 7, np.uint8, "backward", "fft-hermitian-separate"),
            ("filter", 8, np.uint8, "backward", compact),
            ("filter-reversed", 8, np.uint8, "backward", compact),
            ("forward", 7, np.uint8, "ortho", compact),
            ("temporal", 7, np.uint16, "ortho", compact),
            ("selected-product", 8, np.uint16, "forward", load),
            ("selected-take", 8, np.uint16, "forward", load),
            ("selected-paired", 8, np.uint8, "forward", paired),
            ("selected-explicit", 8, np.uint8, "backward", "fft-hermitian-separate"),
            ("filtered-product", 7, np.uint8, "backward", paired),
            ("shared-factor", 7, np.uint8, "backward", None),
            ("shared", 8, np.uint8, "backward", None),
            ("complex", 7, np.uint8, "backward", None),
            ("disabled", 8, np.uint8, "backward", None),
        ):
            with self.subTest(mode=mode):
                h, w = 5, 6
                raw = rng.integers(0, 256, (6*n, h, w), dtype=dtype)
                self.path.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, raw.itemsize * 8,
                                                  w, h, len(raw), raw.nbytes, 0, bytes(35))
                                      + raw.tobytes())
                phase = rng.standard_normal((h, w)).astype(np.float32)
                selected = mode.startswith("selected") or mode == "fallback"
                negative = mode.startswith("negative")
                count = 4 if selected else 2 if negative else n

                def pipeline():
                    samples = hf.sources.holofile(self.path, batch_size=n, loop=False).to("device")
                    x = hf.batch_queue(samples, 2*n, n, n).astype(hn.float32)
                    if mode == "complex":
                        x = x * (1+1j)
                    if mode == "real-asymmetric":
                        x = x * 0.5
                    if mode in ("selected-paired", "selected-explicit"):
                        u = operation("FFT", (x,), dict(axis=0, inverse=False, norm=norm, pair_products=True,
                                                       allow_load_callback=mode == "selected-paired"))
                    elif mode == "fallback":
                        u = operation("FFT", (x,), dict(axis=0, inverse=False, norm=norm,
                                                       allow_load_callback=False))
                    else:
                        u = hn.fft.fft(x, axis=0, norm=norm)
                    if mode == "selected-take":
                        u = hn.take(u, hn.asarray([n-2, n-1, 1, 2], dtype=hn.uint32), axis=0)
                    elif selected:
                        u = hn.concatenate((u[-2:], u[1:3]))
                    if negative:
                        u = hn.copy(u[-3:-1])
                    if mode not in ("forward", "temporal", "filter", "filter-reversed", "shared-factor"):
                        q = x[0] * 0.01 if mode == "dynamic" else hn.asarray(phase)
                        if mode != "real-asymmetric":
                            q = hn.exp(q * 1j)
                    if mode == "temporal":
                        v = hn.abs(u)
                    elif mode == "forward":
                        v = hn.copy(hn.conj(hn.fft.fft2(u, norm=norm)).transpose(0, 2, 1))
                    elif mode in ("filter", "filter-reversed", "filtered-product", "negative-filtered", "shared-factor"):
                        y = hn.fft.fftfreq(h, d=1/h).reshape((h, 1))
                        x = hn.fft.fftfreq(w, d=1/w)
                        reverse = mode == "filter-reversed"
                        radius = y*y + x*x if reverse else hn.square(y) + hn.square(x)
                        mask = hn.clip(5.0 - radius, 0.0, 1.0)
                        v = hn.fft.ifft2(mask * hn.fft.fft2(u) if reverse else hn.fft.fft2(u) * mask)
                        if mode not in ("filter", "filter-reversed"):
                            v = hn.fft.fft2(v * (mask if mode == "shared-factor" else q))
                    elif mode in ("selected-product", "selected-paired", "selected-explicit", "selected-take"):
                        v = hn.square(hn.abs(hn.fft.fft2(q * u if mode == "selected-take" else u * q, norm=norm)))
                    else:
                        v = hn.fft.ifft2(hn.fft.fft2(u, norm=norm) * q, norm=norm)
                        if mode == "asymmetric":
                            v = hn.abs(v)
                    sink = hf.sinks.numpy(hf.batch_queue(v, 2*count, count, count))
                    return (sink, hf.sinks.numpy(u)) if mode == "shared" else sink

                with hf.trace(pipeline).compile(log_dir=self.directory.name, capture=False,
                                                cooperative_fusion=mode != "disabled",
                                                fuse_specialized_tasks=False) as execution:
                    paths = [p for p in execution.cooperative_paths.values() if "hermitian" in p]
                    self.assertEqual(paths, [path] if path else [])
                    execution.start()
                    actual = execution.result()
                if path:
                    self.assert_replayed(execution, path)
                    # Check the displayed labels, excluding the full recipe in DOT comments.
                    dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
                    labels = "\n".join(line for line in dot.splitlines() if not line.lstrip().startswith("//"))
                    self.assertIn(rf"Backend: {path}\nHermitian symmetry", labels)
                    self.assertIn(f"Exec: R2C | {n} -> {n//2+1} planes", labels)
                    if mode == "asymmetric":
                        self.assertIn("Exec: Forward | 5 transforms", labels)
                        self.assertIn("Exec: Inverse | 8 transforms", labels)
                        self.assertIn(r"Hermitian expansion 5 -> 8 planes\nInverse FFT load callback", labels)
                        self.assertIn("Exec: Inverse FFT store callback", labels)
                        self.assertIn("Est. logical traffic: 8.44 -> 6.33 KiB (-25.0%)", labels)
                    elif mode in ("real-asymmetric", "dynamic"):
                        self.assertIn(rf"R2C | {n} -> {n//2+1} planes\nF32 sample load callback", labels)
                    elif mode in ("filter", "filter-reversed"):
                        self.assertIn("Exec: Inverse | 5 transforms", labels)
                        self.assertIn("Hermitian expansion 5 -> 8 planes at output", labels)
                    elif mode in ("selected-product", "selected-take"):
                        self.assertIn("4 selected planes, 2 representatives", labels)
                        self.assertIn("Virtual [2,5,6]", labels)
                        self.assertNotIn("Physical [2,5,6]", labels)
                        self.assertIn("Exec: Forward | 4 transforms", labels)
                        self.assertIn("Forward FFT load callback", labels)
                    elif path == paired:
                        self.assertIn("Paired products", labels)
                    elif path == "fft-hermitian-separate":
                        self.assertNotIn("FFT load callback", labels)
                        self.assertNotIn("FFT store callback", labels)
                        self.assertIn("Projection kernel", labels)

                frames = raw.reshape(6, n, h, w).astype(np.float64)
                frames = frames * ((1+1j) if mode == "complex" else 0.5 if mode == "real-asymmetric" else 1)
                u = np.fft.fft(frames, axis=1, norm=norm)
                if selected:
                    u = u[:, [-2, -1, 1, 2]]
                if negative:
                    u = u[:, -3:-1]
                q = phase if mode == "real-asymmetric" else np.exp(1j * phase.astype(np.float64))
                if mode == "dynamic":
                    q = np.exp(0.01j * frames[:, :1])
                if mode == "temporal":
                    expected = np.abs(u)
                elif mode == "forward":
                    expected = np.fft.fft2(u, norm=norm).conj().swapaxes(-2, -1)
                elif mode in ("filter", "filter-reversed", "filtered-product", "negative-filtered", "shared-factor"):
                    r2 = np.fft.fftfreq(h, d=1/h)[:, None]**2 + np.fft.fftfreq(w, d=1/w)**2
                    expected = np.fft.ifft2(np.fft.fft2(u) * (r2 < 5))
                    if mode not in ("filter", "filter-reversed"):
                        expected = np.fft.fft2(expected * ((r2 < 5) if mode == "shared-factor" else q))
                elif mode in ("selected-product", "selected-paired", "selected-explicit", "selected-take"):
                    expected = abs(np.fft.fft2(u * q, norm=norm))**2
                else:
                    expected = np.fft.ifft2(np.fft.fft2(u, norm=norm) * q, norm=norm)
                    if mode == "asymmetric":
                        expected = abs(expected)
                if mode == "shared":
                    actual, observed = actual
                    np.testing.assert_allclose(observed.reshape(u.shape), u, rtol=2e-5,
                                               atol=2e-6 * abs(u).max())
                self.assertEqual(actual.dtype, np.complex64 if np.iscomplexobj(expected) else np.float32)
                self.assertEqual(actual.shape, (6*count, *expected.shape[2:]))
                np.testing.assert_allclose(actual.reshape(expected.shape), expected,
                                           rtol=2e-5, atol=2e-6 * abs(expected).max())

    def test_algebra_across_shared_spectrum(self):
        import holoflow.numpy as hn

        def pipeline():
            raw = hf.sources.holofile(self.path, batch_size=16, loop=False).to("device")
            x = hf.batch_queue(raw, 32, 16, 16).astype(hn.float32)
            spectrum = hn.fft.fft(x, axis=0)
            field = hn.fft.ifft2(hn.fft.fft2(spectrum) * hn.asarray(np.float32(0.5)))
            power = hn.square(hn.abs(field))
            return (hf.sinks.numpy(spectrum), hf.sinks.numpy(hn.copy(spectrum)), hf.sinks.numpy(power))

        traced = hf.trace(pipeline)
        reference = np.fft.fft(self.expected.reshape(6, 16, 3, 4).astype(np.float64), axis=1)
        for algebra in (False, True):
            for fusion in (False, True):
                with self.subTest(algebra=algebra, fusion=fusion):
                    with traced.compile(log_dir=self.directory.name, capture=False, fuse_tasks=fusion,
                                        cooperative_fusion=fusion, fuse_specialized_tasks=False,
                                        algebraic_simplification=algebra) as execution:
                        execution.start()
                        spectrum, second, power = execution.result()
                        np.testing.assert_array_equal(second, spectrum)
                    hf._native.flush_diagnostics()
                    dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
                    labels = "\n".join(line for line in dot.splitlines() if not line.lstrip().startswith("//"))
                    self.assertEqual("Physical [9,3,4]" in labels, algebra)
                    self.assertEqual(labels.count("(numpy._expand)"), 2 if algebra else 0)
                    self.assertEqual(bool(execution.cooperative_paths), fusion)
                    if fusion and algebra:
                        self.assertTrue(set(execution.cooperative_paths.values()) &
                                        {"cufft-r2c-load", "fft-r2c-separate"})
                        self.assertEqual(labels.count("(numpy._r2c)"), 1)
                        spatial = [name for name, backend in execution.cooperative_paths.items()
                                   if backend in ("cufft2-store-callback", "fft2-separate-map")]
                        self.assertEqual(len(spatial), 1)
                        self.assertEqual(len(execution.cooperative_stages[spatial[0]]), 3)
                    for actual, expected, dtype in ((spectrum, reference, np.complex64),
                                                    (power, abs(reference * 0.5)**2, np.float32)):
                        self.assertEqual(actual.dtype, dtype)
                        self.assertEqual(actual.shape, (96, 3, 4))
                        np.testing.assert_allclose(actual.reshape(expected.shape), expected,
                                                   rtol=2e-5, atol=2e-6 * abs(expected).max())

    def test_algebra_preserves_queue_ownership(self):
        import holoflow.numpy as hn

        def pipeline():
            x = self.source().to("device").astype(hn.float32) * (1+2j)
            first = hf.batch_queue(x, 16, 8, 8)
            copied = hn.conj(hn.conj(first)).reshape((8, 12))
            return hf.sinks.numpy(hf.batch_queue(copied, 16, 8, 8))

        for fusion in (False, True):
            with self.subTest(fusion=fusion):
                with hf.trace(pipeline).compile(fuse_tasks=fusion, cooperative_fusion=fusion,
                                                algebraic_simplification=True) as execution:
                    execution.start()
                    actual = execution.result()
                np.testing.assert_array_equal(actual, self.expected.reshape(96, 12) * (1+2j))

    def test_algebra_matmul_without_fusion(self):
        import holoflow.numpy as hn

        def pipeline():
            x = self.source().to("device").astype(hn.float32).reshape((8, 12))
            a, b = x * (1+2j), x * (2-1j)
            return hf.sinks.numpy(hn.conj(a.transpose(1, 0)) @ b)

        x = self.expected.reshape(12, 8, 12).astype(np.float64)
        expected = (x * (1+2j)).swapaxes(-2, -1).conj() @ (x * (2-1j))
        for algebra in (False, True):
            with self.subTest(algebra=algebra):
                with hf.trace(pipeline).compile(log_dir=self.directory.name, capture=False, fuse_tasks=False,
                                                algebraic_simplification=algebra) as execution:
                    execution.start()
                    actual = execution.result()
                hf._native.flush_diagnostics()
                self.assertFalse(execution.cooperative_paths)
                dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
                self.assertEqual("(numpy._matmul)" in dot, algebra)
                self.assertEqual("(numpy.conj)" in dot, not algebra)
                np.testing.assert_allclose(actual.reshape(expected.shape), expected,
                                           rtol=2e-5, atol=2e-6 * abs(expected).max())

    def test_algebra_without_fusion(self):
        import holoflow.numpy as hn

        def pipeline():
            x = self.source().to("device").astype(hn.float32)
            spectrum = hn.fft.fft(x, axis=0, norm="ortho")
            selected = hn.concatenate((spectrum[-2:], spectrum[1:3]))
            transfer = hn.exp(hn.asarray(np.zeros((3, 4), np.float32)) * 1j)
            result = hn.fft.fft2(hn.conj(hn.conj(selected)) * transfer)
            return hf.sinks.numpy(result)

        with hf.trace(pipeline).compile(log_dir=self.directory.name, capture=False, fuse_tasks=False,
                                        algebraic_simplification=True) as execution:
            execution.start()
            actual = execution.result()
        hf._native.flush_diagnostics()
        self.assertFalse(execution.cooperative_paths)
        dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
        self.assertIn("(numpy._representatives)", dot)
        self.assertNotIn("(numpy.conj)", dot)
        ref = np.fft.fft(self.expected.reshape(12, 8, 3, 4).astype(np.float64), axis=1, norm="ortho")
        expected = np.fft.fft2(ref[:, [-2, -1, 1, 2]])
        np.testing.assert_allclose(actual.reshape(expected.shape), expected,
                                   rtol=2e-5, atol=2e-6 * abs(expected).max())

    def test_weighted_sum_subsets(self):
        x = self.expected.reshape(-1, 8, 3, 4).astype(np.float32)
        w = np.arange(-4, 4, dtype=np.float32).reshape(8, 1, 1)
        for orders in [(0, 1), (2, 1), (3, 1, 0, 2)]:
            with self.subTest(orders=orders):
                def pipeline():
                    samples = hf.batch_queue(self.source().to("device"), 16, 8, 8).astype(hf.float32)
                    weights = hf.arange(-4, 4).reshape((8, 1, 1))
                    values = (lambda: samples, lambda: weights * samples, lambda: samples * hf.square(weights),
                              lambda: (hf.square(weights) * weights) * samples)
                    images = [hf.sum(values[i](), axis=0).reshape((1, 3, 4)) for i in orders]
                    return hf.sinks.numpy(hf.batch_queue(hf.concatenate(images), 2*len(orders),
                                                         len(orders), len(orders)))

                with hf.trace(pipeline).compile(log_dir=self.directory.name, capture=False,
                                                cooperative_fusion=True, fuse_specialized_tasks=False,
                                                algebraic_simplification=False) as execution:
                    self.assertIn("cuda-weighted-sums", execution.cooperative_paths.values())
                    execution.start()
                    actual = execution.result()
                self.assert_replayed(execution, "cuda-weighted-sums")
                for i, exponent in enumerate(orders):
                    np.testing.assert_array_equal(actual[i::len(orders)], (x * w**exponent).sum(1))

    def test_weighted_sums_preserve_reduction_order(self):
        samples = np.ones((9, 1, 2), dtype=np.uint16)
        self.path.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 2, 1, 9,
                                          samples.nbytes, 0, bytes(35)) + samples.tobytes())
        weights = np.array([2**24, 1, 0, 0, 0, 0, 0, 0, -2**24], dtype=np.float32)

        def pipeline():
            samples = hf.sources.holofile(self.path, batch_size=9, loop=False).to("device")
            x = samples.astype(hf.float32)
            a = hf.asarray(weights.reshape(9, 1, 1))
            b = hf.arange(1, 10).reshape((9, 1, 1))
            images = [hf.sum(v, axis=0) for v in (x, x * a, x * b)]
            return hf.sinks.numpy(hf.concatenate(images))

        for enabled in (False, True):
            with hf.trace(pipeline).compile(capture=False, cooperative_fusion=enabled,
                                            fuse_specialized_tasks=False) as execution:
                self.assertEqual("cuda-weighted-sums" in execution.cooperative_paths.values(), enabled)
                execution.start()
                # Plane 0 and plane 8 cancel before adding the small plane 1 contribution.
                np.testing.assert_array_equal(execution.result(), [[9, 9], [1, 1], [45, 45]])

    def test_signed_spectral_cancellation(self):
        samples = np.zeros((3, 14, 3, 4), dtype=np.uint16)
        samples[0, [0, 13], 0, 0] = 32768
        samples[0, 6, 0, 0] = 1
        samples[2, 7, 0, 0] = 1
        self.path.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, 4, 3, 42,
                                          samples.nbytes, 0, bytes(35)) + samples.tobytes())
        frequencies = np.fft.fftfreq(32, 1 / 37000)[np.r_[7:14, 19:26]]

        def pipeline():
            x = hf.sources.holofile(self.path, batch_size=14, loop=False).to("device")
            x = hf.batch_queue(x, 28, 14, 14).astype(hf.complex64)
            lens = hf.exp(hf.arange(0, 12).reshape((3, 4)) * 1j)
            power = hf.square(hf.abs(hf.fft.fft2(x * lens)))
            weights = hf.asarray(frequencies.reshape(14, 1, 1))
            images = [hf.sum(v, axis=0).reshape((1, 3, 4))
                      for v in (power, power * weights, power * hf.square(weights))]
            return hf.sinks.numpy(hf.batch_queue(hf.concatenate(images), 6, 3, 3))

        for enabled in (False, True):
            with hf.trace(pipeline).compile(capture=False, cooperative_fusion=enabled,
                                            fuse_specialized_tasks=False) as execution:
                self.assertEqual("cuda-weighted-sums" in execution.cooperative_paths.values(), enabled)
                execution.start()
                images = execution.result().reshape(3, 3, 3, 4)
                np.testing.assert_array_equal(images[0, 1], 15031.25)
                np.testing.assert_array_equal(images[1], 0)
                np.testing.assert_array_equal(images[2, 1], -15031.25)

    def test_weighted_spectral_sums(self):
        for mode in ("joint", "shared", "unfused"):
            with self.subTest(mode=mode):
                def pipeline():
                    x = hf.batch_queue(self.source().to("device"), 16, 8, 8).astype(hf.complex64)
                    lens = hf.exp(hf.arange(0, 12).reshape((3, 4)) * 0.125j)
                    field = hf.fft.fft2(x * lens)
                    power = hf.square(hf.abs(field))
                    w = hf.arange(-4, 4).reshape((8, 1, 1))
                    # Request the squared-weight output first to expose port-order errors.
                    images = [hf.sum(values, axis=0).reshape((1, 3, 4))
                              for values in (power * hf.square(w), power, power * w)]
                    result = hf.sinks.numpy(hf.batch_queue(hf.concatenate(images), 6, 3, 3))
                    return (result, hf.sinks.numpy(power)) if mode == "shared" else result

                with hf.trace(pipeline).compile(log_dir=self.directory.name, capture=False,
                                                cooperative_fusion=mode != "unfused",
                                                fuse_specialized_tasks=False) as execution:
                    paths = execution.cooperative_paths.values()
                    self.assertEqual("cuda-weighted-sums" in paths, mode == "joint")
                    execution.start()
                    result = execution.result()
                if mode == "joint":
                    self.assert_replayed(execution, "cuda-weighted-sums")
                lens = np.exp(np.arange(12).reshape(3, 4) * 0.125j)
                power = abs(np.fft.fft2(self.expected.reshape(-1, 8, 3, 4) * lens))**2
                if mode == "shared":
                    result, actual = result
                    np.testing.assert_allclose(actual.reshape(power.shape), power,
                                               rtol=2e-4, atol=1e-5 * power.max())
                w = np.arange(-4, 4)[:, None, None]
                for i, exponent in enumerate((2, 0, 1)):
                    expected = (power * w**exponent).sum(axis=1)
                    np.testing.assert_allclose(result[i::3], expected,
                                               rtol=2e-4, atol=1e-5 * abs(expected).max())

    @_legacy_operations()
    def test_fft_store_fusions_for_packed_bands_and_inverse_projections(self):
        def pipeline():
            field = self.source().to("device").astype(hf.float32) * (1 + 0.5j)
            power = hf.square(hf.abs(hf.fft.fft(field, axis=0, norm="ortho")))
            packed = hf.concatenate((power[0:2, :, :], power[5:8, :, :]))
            magnitude = hf.abs(hf.fft.ifft2(field))
            real = hf.real(hf.fft.ifft2(field, norm="ortho"))
            return tuple(hf.sinks.numpy(x) for x in (packed, magnitude, real))

        values = []
        graph = hf.trace(pipeline)
        for enabled in (False, True):
            with graph.compile(Path(self.directory.name) / "fft_store",
                               capture=False, fuse_tasks=enabled) as run:
                run.start()
                values.append(run.result())
            # Closing the run flushes the asynchronous graph diagnostics.
            dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
            self.assertEqual("power_bands" in dot, enabled)
            self.assertEqual(dot.count("cuFFT inverse projection store callback"), 2 if enabled else 0)
        for reference, actual in zip(*values, strict=True):
            np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=1e-5)

    @_legacy_operations()
    def test_fft_power_store_with_batched_offsets_and_shared_spectrum(self):
        def pipeline():
            x = self.source().to("device").astype(hf.float32)
            temporal = hf.fft.fft(x, axis=0, norm="ortho")
            rows = hf.fft.ifft(x * (1 + 0.5j), axis=1, norm="forward")
            prime = hf.fft.fft(x * 1j, n=131, axis=1)
            shared = hf.fft.fft(x, axis=2, node_id="shared_spectrum")
            power = tuple(hf.square(hf.abs(y)) for y in (temporal, rows, prime, shared))
            return tuple(hf.sinks.numpy(y) for y in (*power, shared))

        graph = hf.trace(pipeline)
        results = []
        for enabled in (False, True):
            with graph.compile(Path(self.directory.name) / "fft_power",
                               capture=False, fuse_tasks=enabled) as run:
                run.start()
                results.append(run.result())
            dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
            self.assertEqual(dot.count("cuFFT power store callback"), 3 if enabled else 0)
            self.assertIn(r"shared_spectrum\n{", dot)
        for reference, actual in zip(*results, strict=True):
            np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=1e-5)

    def test_remainder_matches_numpy_and_preserves_input(self):
        from math import pi

        def pipeline():
            x = self.source().to("device").astype(hf.float32)
            phase = x * 0 + hf.arange(-2, 2) * (2 * pi)
            divisors = hf.arange(-2, 2)
            return tuple(hf.sinks.numpy(y) for y in (
                phase % (2 * pi), phase % -3, 3 % phase,
                hf.remainder(phase, divisors), phase,
            ))

        actual = self.collect(pipeline)
        phase = np.broadcast_to(np.arange(-2, 2, dtype=np.float32) * np.float32(2 * pi),
                                self.expected.shape)
        with np.errstate(invalid="ignore"):
            expected = (phase % np.float32(2 * pi), phase % -3, 3 % phase,
                        np.remainder(phase, np.arange(-2, 2, dtype=np.float32)), phase)
        for result, reference in zip(actual, expected):
            np.testing.assert_array_equal(result, reference)
            np.testing.assert_array_equal(np.signbit(result[reference == 0]),
                                          np.signbit(reference[reference == 0]))
        with self.assertRaisesRegex(ValueError, "broadcastable"):
            hf.trace(lambda: hf.arange(0, 2) % hf.arange(0, 3))

    def test_normalization_primitives_match_numpy(self):
        def pipeline():
            x = self.source().to("device").astype(hf.float32) + 1
            minimum = hf.min(x, axis=(-2, -1), keepdims=True)
            maximum = hf.max(x, axis=-1, keepdims=True)
            return tuple(hf.sinks.numpy(y) for y in (
                (x - minimum) / maximum, 3 - x, x - 3, 3 / x, x / 3,
                hf.min(x, axis=()), hf.max(x, keepdims=True),
            ))

        x = self.expected.astype(np.float32) + 1
        expected = (
            (x - x.min(axis=(-2, -1), keepdims=True)) / x.max(axis=-1, keepdims=True),
            3 - x, x - 3, 3 / x, x / 3, x,
            x.reshape(-1, 8, *x.shape[1:]).max(axis=(1, 2, 3)).reshape(-1, 1, 1),
        )
        for result, reference in zip(self.collect(pipeline), expected, strict=True):
            np.testing.assert_allclose(result, reference, rtol=1e-6)
        with self.assertRaisesRegex(ValueError, "broadcastable"):
            hf.trace(lambda: hf.subtract(hf.arange(0, 2), hf.arange(0, 3)))

    def test_captured_conversion_does_not_launch_after_eof(self):
        # Native diagnostics prove that this exercises actual CUDA graph replay,
        # rather than merely accepting a graph-ineligible pipeline.
        script = """
import holoflow as hf
import numpy as np
import sys

def pipeline():
    x = hf.sources.holofile(sys.argv[1], batch_size=8, loop=False).to("device")
    x = hf.batch_queue(x, 16, 8, 8)
    x = x.astype(hf.float32)
    x = hf.batch_queue(x, 16, 8, 8)
    return hf.sinks.numpy(x)

with hf.trace(pipeline).compile() as run:
    run.start()
    result = run.result()
expected = np.frombuffer(open(sys.argv[1], "rb").read(), dtype=np.uint16, offset=64).reshape(96, 3, 4)
np.testing.assert_array_equal(result, expected)
"""
        result = subprocess.run([sys.executable, "-c", script, str(self.path)],
                                capture_output=True, text=True, timeout=60)
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        self.assertRegex(output, r"shutdown: 12 launches, 1 ordinary iterations")

    def test_empty_selected_range(self):
        for kind in ("live", "cpu_cached", "gpu_cached"):
            with self.subTest(kind=kind):
                actual = self.collect(lambda: hf.sinks.numpy(
                    self.source(start_frame=16, end_frame=16, load_kind=kind)))
                self.assertEqual(actual.shape, (0, 3, 4))
                self.assertEqual(actual.dtype, np.uint16)

    def test_dual_reader_ports_close_together(self):
        def pipeline():
            current, delayed, valid = hf.dual_reader_batch_queue(self.source(), 16, 5)
            return (hf.sinks.numpy(current), hf.sinks.numpy(delayed), hf.sinks.numpy(valid))
        current, delayed, valid = self.collect(pipeline)
        np.testing.assert_array_equal(current, self.expected)
        np.testing.assert_array_equal(delayed[2:], self.expected[:-2])
        np.testing.assert_array_equal(valid, np.r_[np.zeros(4, dtype=np.uint8), np.ones(92, dtype=np.uint8)])

    def test_finite_void_branch_without_returned_collectors(self):
        with hf.trace(lambda: hf.sinks.void(self.source())).compile() as run:
            run.start()
            self.assertIsNone(run.result())

    def test_truncated_input_is_failure_not_eof(self):
        self.path.write_bytes(self.path.read_bytes()[:64])
        with self.assertRaises(hf.ExecutionError):
            self.collect(lambda: hf.sinks.numpy(self.source()))

    def test_source_tail_policies(self):
        with self.assertRaisesRegex(ValueError, "Incomplete final source batch"):
            hf.trace(lambda: hf.sinks.numpy(self.source(end_frame=95)))
        result = self.collect(lambda: hf.sinks.numpy(self.source(end_frame=95, tail="drop")))
        np.testing.assert_array_equal(result, self.expected[:88])

    def test_batch_queue_tail_policies(self):
        def pipeline(tail):
            x = hf.batch_queue(self.source(end_frame=88), 32, 32, 32, tail=tail)
            return hf.sinks.numpy(x)
        with self.assertRaisesRegex(hf.ExecutionError, "Incomplete final BatchQueue"):
            self.collect(lambda: pipeline("error"))
        np.testing.assert_array_equal(self.collect(lambda: pipeline("drop")), self.expected[:64])

    def test_stride_skipping_is_not_a_tail_error(self):
        def pipeline():
            return hf.sinks.numpy(hf.batch_queue(self.source(), 32, 8, 16))
        expected = np.concatenate([self.expected[i:i+8] for i in range(0, 96, 16)])
        np.testing.assert_array_equal(self.collect(pipeline), expected)

    def test_sliding_average_full_windows_and_empty_result(self):
        for n in (3, 10):
            with self.subTest(n=n):
                def pipeline():
                    x = hf.sources.holofile(self.path, batch_size=1, end_frame=n, loop=False)
                    x = x.to("device").astype(hf.float32)
                    return hf.sinks.numpy(hf.sliding_average(x, 4, 4))
                actual = self.collect(pipeline)
                expected = np.stack([self.expected[i:i+4].mean(axis=0) for i in range(n-3)]) if n >= 4 else np.empty((0, 3, 4))
                np.testing.assert_allclose(actual, expected, rtol=1e-5)

    def test_declared_length_checked_at_eof_and_overflow(self):
        for length, message in ((88, "overflow"), (104, "underflow")):
            with self.subTest(length=length):
                with self.assertRaisesRegex(hf.ExecutionError, message):
                    self.collect(lambda: hf.sinks.numpy(self.source(), length=length))

    def test_unequal_streams_fail(self):
        def pipeline():
            a = self.source()
            b = self.source(end_frame=88)
            return hf.sinks.numpy(a.to("device").astype(hf.float32) + b.to("device").astype(hf.float32))
        with self.assertRaisesRegex(hf.ExecutionError, "unequal lengths"):
            self.collect(pipeline)

    def test_whole_graph_failure(self):
        def pipeline():
            x = self.source()
            hf.sinks.numpy(x, length=104)  # Unreturned failing side branch.
            return hf.sinks.numpy(x)
        with self.assertRaisesRegex(hf.ExecutionError, "underflow"):
            self.collect(pipeline)

    def test_cancellation_and_wait_releases_gil(self):
        def pipeline():
            return hf.sinks.numpy(self.source(max_fps=1))
        with hf.trace(pipeline).compile() as run:
            with self.assertRaisesRegex(RuntimeError, "not been started"):
                run.result()
            run.start()
            errors = []
            ready = threading.Event()
            def wait():
                ready.set()
                try:
                    run.result()
                except Exception as exc:
                    errors.append(exc)
            worker = threading.Thread(target=wait)
            worker.start()
            self.assertTrue(ready.wait(5))
            run.stop()
            worker.join(10)
            self.assertFalse(worker.is_alive())
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], hf.CancelledError)

    def test_nested_returns_and_duplicate_handles(self):
        def pipeline():
            result = hf.sinks.numpy(self.source())
            return {"items": (result, [result]), "none": None}
        result = self.collect(pipeline)
        self.assertIs(result["items"][0], result["items"][1][0])
        self.assertIsNone(result["none"])

    def test_reject_looping_and_unsupported_finite_operator(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            hf.trace(lambda: hf.sinks.numpy(hf.sources.holofile(self.path))).compile()
        def unsupported():
            hf.sinks.holofile(self.source(), self.path.with_name("out.holo"), count=96)
        with self.assertRaisesRegex(ValueError, "finite-stream contract"):
            hf.trace(unsupported).compile()

    def test_invalid_trace_returns_and_cross_trace_handles(self):
        with self.assertRaises(TypeError):
            hf.trace(lambda: self.source())
        saved = []
        def capture():
            saved.append(hf.sinks.numpy(self.source()))
        hf.trace(capture)
        def invalid():
            self.source()
            return saved[0]
        with self.assertRaisesRegex(ValueError, "active trace"):
            hf.trace(invalid)


if __name__ == "__main__":
    unittest.main()
