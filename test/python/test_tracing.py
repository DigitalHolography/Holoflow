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

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import holoflow as hf
from holoflow._graph import _legacy_operations
from fixture import write_holo


def load_demo():
    path = Path(__file__).with_name("simple_doppler.py")
    spec = importlib.util.spec_from_file_location("simple_doppler", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TracingTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.input = Path(self.directory.name) / "input.holo"
        self.output = Path(self.directory.name) / "output.holo"
        write_holo(self.input)

    def test_demo_topology(self):
        graph = hf.trace(load_demo().simple_doppler, self.input, self.output)
        spec = graph.to_json()
        self.assertEqual(len(spec["nodes"]), 15)
        self.assertEqual(len(spec["edges"]), 14)
        self.assertEqual(spec["nodes"]["doppler_writer"]["type"], "HolofileWriter")
        self.assertEqual(sum(n["type"] == "BatchQueue" for n in spec["nodes"].values()), 3)
        self.assertIn("digraph", graph.to_dot())
        self.assertFalse(self.output.exists())

    def test_static_shapes_and_source_metadata(self):
        def pipeline():
            x = hf.sources.holofile(self.input, batch_size=32)
            self.assertEqual(x.shape, (32, 8, 8))
            self.assertEqual(x.dtype, hf.uint16)
            self.assertEqual(x.device, "host")
            self.assertEqual(x.strides, (128, 16, 2))
            self.assertEqual(x.offset, 0)
        hf.trace(pipeline)

    def test_signed_device_views(self):
        def pipeline():
            x = hf.arange(0, 120).reshape((4, 5, 6))
            reference = np.arange(120, dtype=np.float32).reshape(x.shape)
            for view in (lambda a: a[::-1], lambda a: a[::-1][::-1],
                         lambda a: a[3::-2, -2:0:-1, ::-3],
                         lambda a: a[-1, ::-2, 1:][::-1, 99:-99:-2],
                         lambda a: a[:, 1:0:-1, :],
                         lambda a: a[::-1, ::-1, ::-1].reshape((10, 12), copy=False)):
                expected = view(reference)
                actual = view(x)
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.strides, expected.strides)
                self.assertEqual(actual.offset, expected.ctypes.data - reference.ctypes.data)
            with self.assertRaisesRegex(ValueError, "requires a copy"):
                x[::-1].reshape((120,), copy=False)
            with self.assertRaisesRegex(ValueError, "nonempty"):
                x[:-1:-1]
            with self.assertRaisesRegex(ValueError, "step"):
                x[::0]
            with self.assertRaisesRegex(ValueError, "overflow"):
                x[::-(1 << 62)]
        hf.trace(pipeline)

    def test_reversed_inputs_require_explicit_copy(self):
        from holoflow.scipy.ndimage import correlate1d

        def pipeline():
            x = hf.arange(0, 12).reshape((3, 4))[::-1]
            for op in (hf.numpy.fft.fft, hf.numpy.fft.fft2, hf.numpy.sum,
                       lambda a: hf.sinks.npy(a, self.output.with_suffix(".npy"), length=3),
                       lambda a: correlate1d(a, [1.0]), lambda a: a.to("host")):
                with self.assertRaisesRegex(ValueError, r"negative strides on input 0.*hnp\.copy"):
                    op(x)
                op(hf.numpy.copy(x))
            with self.assertRaisesRegex(ValueError, "negative strides"):
                hf.sinks.numpy(x)
        hf.trace(pipeline)

    def test_context_cleanup_and_nested_trace(self):
        def failing():
            raise ValueError("test failure")
        with self.assertRaisesRegex(ValueError, "test failure"):
            hf.trace(failing)
        with self.assertRaisesRegex(RuntimeError, "require hf.trace"):
            hf.sources.holofile(self.input)
        with self.assertRaisesRegex(RuntimeError, "Nested"):
            hf.trace(lambda: hf.trace(failing))
        hf.trace(lambda: hf.sinks.void(hf.sources.holofile(self.input)))

    def test_default_and_scoped_array_factories(self):
        def pipeline():
            frames = hf.sources.holofile(self.input, batch_size=2).to("device")
            x = hf.batch_queue(frames, 4, 2, 2).astype(hf.float32)
            y = hf.square(x + 1) * hf.numpy.abs(x)
            hf.sinks.void(hf.fft.irfft2(hf.numpy.fft.rfft2(hf.numpy.pad(y, 1))))

        def kinds():
            return {node["type"] for node in hf.trace(pipeline).to_json()["nodes"].values()}

        streaming = {"Holofile", "Memcpy", "BatchQueue", "Void"}
        default = streaming | {"numpy.astype", "numpy.scalar", "numpy.add", "numpy.square",
                               "numpy.multiply", "numpy.abs", "numpy.pad",
                               "numpy.fft.rfft2", "numpy.fft.irfft2"}
        legacy = streaming | {"Conversion", "AsArray", "Add", "Square", "Multiply", "Abs",
                              "Pad", "RFFT2", "IRFFT2"}
        self.assertEqual(kinds(), default)
        with self.assertRaisesRegex(RuntimeError, "leave override"):
            with _legacy_operations():
                self.assertEqual(kinds(), legacy)
                with hf.numpy.target():
                    self.assertEqual(kinds(), default)
                self.assertEqual(kinds(), legacy)
                raise RuntimeError("leave override")
        self.assertEqual(kinds(), default)

    def test_fft_sum_settings(self):
        def pipeline():
            x = hf.arange(0, 24).reshape((2, 3, 4)).astype(hf.complex64)
            hf.numpy.fft.fft2(x, node_id="automatic")
            hf.numpy.fft.fft2(x, allow_atomic_sum=True, node_id="enabled")
            hf.numpy.fft.fft2(x, allow_atomic_sum=False, node_id="disabled")
            hf.numpy.fft.ifft2(x, node_id="inverse")

        nodes = hf.trace(pipeline).to_json()["nodes"]
        self.assertNotIn("allow_atomic_sum", nodes["automatic"]["params"])
        self.assertIs(nodes["enabled"]["params"]["allow_atomic_sum"], True)
        self.assertIs(nodes["disabled"]["params"]["allow_atomic_sum"], False)
        self.assertNotIn("allow_atomic_sum", nodes["inverse"]["params"])
        for value in ("False", "True", 0, 1, [], {}):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "allow_atomic_sum"):
                hf.trace(lambda: hf.numpy.fft.fft2(hf.arange(0, 12).reshape((3, 4)), allow_atomic_sum=value))

    def test_single_operation_override(self):
        mapping = hf.numpy._operation_names

        def graph():
            x = hf.arange(0, 4).reshape((2, 2))
            hf.linalg.eigh(x, node_id="solver")

        token = mapping.set({**mapping.get(), "Eigh": "Eigh"})
        try:
            nodes = hf.trace(graph).to_json()["nodes"]
            self.assertEqual(nodes["solver"]["type"], "Eigh")
            self.assertIn("numpy.reshape", {node["type"] for node in nodes.values()})
        finally:
            mapping.reset(token)
        self.assertEqual(hf.trace(graph).to_json()["nodes"]["solver"]["type"], "numpy.linalg.eigh")

    def test_native_variants_and_device_views(self):
        def pipeline():
            frames = hf.sources.holofile(self.input, batch_size=2)
            host = frames[:, 1:, 1:]
            self.assertEqual(host.device, "host")
            raw = frames.to("device")
            x = raw.astype(hf.float32)
            self.assertEqual(x[:, 1:, 1:].device, "device")
            mask = x.astype(hf.uint8, "scaled", node_id="scaled")
            hf.square(raw)
            hf.abs(mask)
            hf.conj(raw)
            hf.add(raw, raw)
            hf.multiply(raw, mask)
            hf.where(mask, raw, raw, node_id="integer_values")
            hf.where(mask, x, x, node_id="float_values")
            hf.min(raw)
            hf.max(x.astype(hf.complex64))
            half = x.astype(hf.float16, node_id="half")
            half.astype(hf.float32, node_id="restore")
            hf.fft.fft2(x, prefer_fp16=True, node_id="half_fft")
            hf.matmul(x, x, node_id="batch")
            hf.matmul(x[0], x[0], math_mode="fast_f16", node_id="fast")
            hf.matmul(x[0], x[0], node_id="regular")
            hf.linalg.eigh(x, node_id="solver")

        nodes = hf.trace(pipeline).to_json()["nodes"]
        kinds = {n["type"] for n in nodes.values()}
        self.assertTrue({"Slice", "numpy.slice", "numpy.astype"} <= kinds)
        self.assertTrue({"Square", "Abs", "Conj", "Add", "Multiply", "Min", "Max"} <= kinds)
        self.assertEqual(nodes["integer_values"]["type"], "Where")
        self.assertEqual(nodes["float_values"]["type"], "numpy.where")
        for name in ("scaled", "half", "restore"):
            self.assertEqual(nodes[name]["type"], "Conversion")
        self.assertEqual(nodes["half_fft"]["type"], "FFT2")
        self.assertEqual(nodes["batch"]["type"], "Matmul")
        self.assertEqual(nodes["fast"]["type"], "Matmul")
        self.assertEqual(nodes["regular"]["type"], "numpy.matmul")
        self.assertEqual(nodes["solver"]["type"], "Eigh")
        # Preserve the original Arange factory's diagnostic for host requests.
        with self.assertRaisesRegex(ValueError, "only Device output"):
            hf.trace(lambda: hf.arange(0, 4, device="host"))

    def test_mixed_trace_and_value_conversion(self):
        saved = []
        hf.trace(lambda: saved.append(hf.sources.holofile(self.input)))
        with self.assertRaisesRegex(ValueError, "active trace"):
            hf.trace(lambda: saved[0].to("device"))
        with self.assertRaises(TypeError):
            bool(saved[0])
        with self.assertRaises(TypeError):
            saved[0].item()

    def test_explicit_ids_reserve_generated_names(self):
        def pipeline():
            x = hf.sources.holofile(self.input)
            hf.sinks.holofile(x, self.output, count=32, node_id="node_0")
        nodes = hf.trace(pipeline).to_json()["nodes"]
        self.assertEqual(nodes["node_0"]["type"], "HolofileWriter")
        self.assertIn("node_1", nodes)

    def test_math_tuple_routing_and_cross_trace(self):
        saved = []
        def pipeline():
            x = hf.arange(-2, 2)
            y = hf.arange(-1, 1)
            xx, yy = hf.meshgrid(x, y)
            self.assertEqual(xx.shape, (2, 4))
            self.assertEqual(yy.shape, (2, 4))
            saved.append(xx)
            hf.sinks.void(hf.square(xx) + hf.square(yy))
        graph = hf.trace(pipeline).to_json()
        self.assertTrue(any(e["out"] == 1 for e in graph["edges"]))
        with self.assertRaisesRegex(ValueError, "active trace"):
            hf.trace(lambda: saved[0] * hf.asarray(1))

    def test_duplicate_ids_and_invalid_settings(self):
        def pipeline():
            x = hf.sources.holofile(self.input, node_id="same")
            hf.sinks.holofile(x, self.output, count=32, node_id="same")
        with self.assertRaisesRegex(ValueError, "unique"):
            hf.trace(pipeline)
        with self.assertRaisesRegex(ValueError, "[Bb]atch"):
            hf.trace(lambda: hf.sources.holofile(self.input, batch_size=0))
        with self.assertRaises(Exception):
            hf.trace(lambda: hf.sources.holofile(self.input.with_name("missing.holo")))


if __name__ == "__main__":
    unittest.main()
