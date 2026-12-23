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

"""Scientific profile configuration, traced numerical paths, and exports."""

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import holoflow as hf
from holoflow._graph import _legacy_operations
try:
    import numpy as np
    import yaml
except ImportError as exc:
    raise unittest.SkipTest("The scientific demo requires the examples dependency group") from exc

from fixture import write_holo
from holography_demo.config import OutputConfig, load_config
from holography_demo.execution import _run_host, read_recording, run_profile
from holography_demo.scientific import scientific_pipeline


class PublicScientificProfiles(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.source = self.directory / "recording.holo"
        write_holo(self.source, frames=42, height=17, width=19)

    def config(self, pipeline, *, time=None, preview=False, **sections):
        settings = {"pipeline": pipeline,
                    "input": {"path": self.source.name, "batch_size": 4, "sampling_hz": 3990},
                    "time": {"window_frames": 8, **(time or {})},
                    "space": {"pixel_pitch_m": [2e-5, 2.2e-5]},
                    "postprocessing": {"flatfield_sigma_px": 1.6},
                    "output": {"collect": True}}
        for key, fields in sections.items():
            settings.setdefault(key, {}).update(fields)
        path = self.directory / "settings.yaml"
        path.write_text(yaml.safe_dump(settings), encoding="utf-8")
        return load_config(path, preview=preview)

    def trace(self, config, *, fuse_tasks=False):
        with hf.trace(scientific_pipeline, config).compile(capture=False, fuse_tasks=fuse_tasks) as run:
            run.start()
            return run.result(), run.latency("latency")

    def assert_products_close(self, actual, expected, tolerance=2e-4):
        self.assertEqual(actual.keys(), expected.keys())
        for name in actual:
            with self.subTest(product=name):
                np.testing.assert_allclose(actual[name], expected[name], rtol=tolerance,
                                           atol=tolerance * np.max(np.abs(expected[name])))
                self.assertEqual(actual[name].dtype, np.dtype("float32"))

    def test_fast_registration_reuses_first_completed_group(self):
        config = self.config("fast", input={"end_frame": 16}, registration={"enabled": True})
        nodes = hf.trace(scientific_pipeline, config).to_json()["nodes"]
        self.assertTrue({"ArrayLiteral", "numpy.array"}.isdisjoint(node["type"] for node in nodes.values()))
        for name in ("registration_moving_fft", "registration_correlation", "registration_shifted_maps"):
            self.assertEqual(nodes[name]["type"], "FFT2")
        if not self.legacy:
            self.assertIn("numpy.fft.fft2", {node["type"] for node in nodes.values()})
        expected, _ = _run_host(config)
        actual, _ = self.trace(config, fuse_tasks=True)
        self.assert_products_close(actual, expected, tolerance=0.001)
        unfused = replace(config, graph=replace(config.graph, fuse_tasks=False))
        separate, _ = self.trace(unfused, fuse_tasks=False)
        self.assert_products_close(actual, separate, tolerance=0.001)

    legacy = False


class ScientificProfiles(PublicScientificProfiles):
    legacy = True

    def setUp(self):
        super().setUp()
        self.enterContext(_legacy_operations())

    def test_fast_band_union_accumulation_and_fusion(self):
        config = self.config("fast", time={"accumulation": 2, "frequency_ranges": [[1, 4], [3, 5]]})
        self.assertEqual(config.output_count, 2)
        self.assertEqual(config.input.end_frame, 32)
        graph = hf.trace(scientific_pipeline, config).to_json()
        self.assertTrue({"ArrayLiteral", "numpy.array"}.isdisjoint(
            node["type"] for node in graph["nodes"].values()))
        filters = {name for name, node in graph["nodes"].items() if node["type"] == "Correlate1d"}
        self.assertEqual(len(filters), 2)
        self.assertTrue(all("weights" not in graph["nodes"][name]["params"] for name in filters))
        weights = [edge["from"] for edge in graph["edges"] if edge["to"] in filters and edge["in"] == 1]
        self.assertEqual(len(weights), 2)
        self.assertEqual(weights[0], weights[1])
        with self.assertRaises(FrozenInstanceError):
            config.time.window_frames = 10
        expected, _ = _run_host(config)
        plain, latency = self.trace(config)
        with hf.trace(scientific_pipeline, config).compile(self.directory / "fusion",
                                                          capture=False) as run:
            run.start()
            fused = run.result()
            dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
            self.assertIn("cuFFT power store callback", dot)
            self.assertIn(r'\"power_bands\"', dot)
            self.assertIn(r'\"positive_divide\": true', dot)
        self.assert_products_close(plain, expected)
        self.assert_products_close(fused, plain)
        self.assertEqual(latency["matched_outputs"], 2)

    def test_complex_pca_and_signed_clutter_rejection(self):
        frames = np.random.default_rng(17).integers(0, 4096, size=(42, 17, 19), dtype=np.dtype("<u2"))
        with self.source.open("r+b") as file:
            file.seek(64)
            file.write(frames.tobytes())
        for settings in ({"time": {"method": "pca", "component_begin": 5, "component_end": 8}},
                         {"svd": {"reject": -2}}, {"svd": {"reject": 2}}):
            with self.subTest(settings=settings):
                config = self.config("fast", preview=True, **settings)
                expected, _ = _run_host(config)
                device, _ = self.trace(config, fuse_tasks=True)
                self.assert_products_close(device, expected, tolerance=5e-4)

    def test_cooperative_lsci_reflected_shipping_profile(self):
        config = self.config("lsci", time={"window_frames": 32, "stride_frames": 32},
                             input={"end_frame": 32}, lsci={"pixel_window": 5, "boundary": "reflect"})
        expected, _ = _run_host(config)
        plain, _ = self.trace(config)
        graph = hf.trace(scientific_pipeline, config)
        with graph.compile(self.directory / "lsci", cooperative_fusion=True) as run:
            hosts = [name for name, path in run.cooperative_paths.items() if path == "cuda-temporal-box"]
            self.assertEqual(len(hosts), 1)
            kinds = {name: n["type"] for name, n in graph.to_json()["nodes"].items()}
            absorbed = [kinds[n] for n in run.cooperative_stages[hosts[0]]]
            self.assertEqual(absorbed.count("Mean"), 2)
            self.assertEqual(absorbed.count("Correlate1d"), 4)
            run.start()
            fused = run.result()
        self.assertEqual(set(fused), {"MEAN", "STD", "RATIO"})
        self.assert_products_close(fused, plain)
        self.assert_products_close(fused, expected)

    def test_lsci_overlap_gap_and_skip(self):
        for stride in (4, 17):
            with self.subTest(stride=stride):
                config = self.config("lsci", time={"window_frames": 5, "stride_frames": stride},
                                     input={"frame_step": 2}, lsci={"pixel_window": 5, "boundary": "constant",
                                                                    "cval": 1250})
                expected, _ = _run_host(config)
                device, latency = self.trace(config)
                self.assert_products_close(device, expected)
                self.assertEqual(latency["matched_outputs"], config.output_count)

    def test_host_reader_accepts_recording_version_used_by_native_source(self):
        expected = read_recording(self.source)[:2].copy()
        with self.source.open("r+b") as file:
            file.seek(4)
            file.write(pack("<H", 7))
        np.testing.assert_array_equal(read_recording(self.source)[:2], expected)

    def test_numpy_and_hdf5_exports(self):
        config = self.config("fast", preview=True)
        expected, _ = self.trace(config)
        path = self.directory / "products.npz"
        output = OutputConfig(path=path, format="numpy", products=("moment0", "moment2"))
        run_profile(replace(config, output=output))
        with np.load(path) as arrays:
            self.assertEqual(set(arrays), {"moment0", "moment2"})
            for name in arrays:
                np.testing.assert_allclose(arrays[name], expected[name], rtol=2e-4, atol=1e-4)
        try:
            import h5py
        except ImportError:
            return
        path = self.directory / "products.h5"
        run_profile(replace(config, output=replace(output, path=path, format="hdf5", compression=1)))
        with h5py.File(path) as arrays:
            self.assertEqual(arrays.attrs["output_frame_stride"], 8)
            self.assertEqual(arrays["moment0"].shape, (1, 17, 19))
            self.assertEqual(arrays["moment0"].dtype, np.dtype("float32"))
            np.testing.assert_allclose(arrays["moment0"], expected["moment0"], rtol=2e-4, atol=1e-4)

    def test_fast_hdf5_export_preserves_groups_across_batches(self):
        try:
            import h5py
        except ImportError:
            self.skipTest("HDF5 export requires h5py")
        config = self.config("fast", input={"start_frame": 1},
                             output={"products": ["moment0", "moment2"],
                                     "time_projections": {"moment2": ["h5"]},
                                     "path": "streamed.h5"})
        expected, _ = self.trace(config, fuse_tasks=True)
        path = self.directory / "streamed.h5"
        output = replace(config.output, path=path, collect=False)
        diagnostics = replace(config.graph, enabled=True, open_browser=False,
                              log_dir=self.directory / "stream-graphs")
        with patch("holography_demo.execution._HDF5_BUFFER_BYTES", 2 * 2 * 17 * 19 * 4), \
                patch.object(hf.Graph, "compile", autospec=True, side_effect=hf.Graph.compile) as compile_graph:
            self.assertIsNone(run_profile(replace(config, graph=diagnostics, output=output)))
        compile_graph.assert_called_once()
        artifacts, = diagnostics.log_dir.iterdir()
        for name in ("descriptor.json", "descriptor_graph.html", "compiled_graph.html", "section_cuda_graphs.json"):
            self.assertTrue((artifacts / name).is_file())
        graph = compile_graph.call_args.args[0].to_json()
        self.assertNotIn("NpyStream", {node["type"] for node in graph["nodes"].values()})
        queue = graph["nodes"]["export_device_queue"]
        self.assertEqual(queue["type"], "BatchQueue")
        self.assertEqual(queue["params"]["target_capacity"], config.queues.output_images)
        grouped, = (edge["from"] for edge in graph["edges"] if edge["to"] == "export_device_queue")
        packed, = (edge["from"] for edge in graph["edges"] if edge["to"] == grouped)
        self.assertEqual(graph["nodes"][packed]["type"], "Concatenate")
        for edge in graph["edges"]:
            if edge["to"] == packed:
                self.assertEqual(graph["nodes"][edge["from"]], {
                    "type": "Reshape", "params": {"shape": [1, 17, 19], "copy": False},
                })
        copy, = (edge["to"] for edge in graph["edges"] if edge["from"] == "export_device_queue")
        self.assertEqual(graph["nodes"][copy]["type"], "Memcpy")
        self.assertEqual(graph["nodes"][copy]["params"]["target"], "Host")
        self.assertTrue(any(edge["from"] == copy and edge["to"] == "hdf5_outputs" for edge in graph["edges"]))
        with h5py.File(path) as arrays:
            self.assertEqual(arrays.attrs["first_frame"], 1)
            self.assertEqual(arrays.attrs["output_frame_stride"], 8)
            self.assertIsNone(arrays["moment0"].compression)
            self.assert_products_close({name: arrays[name][:] for name in output.products}, expected)
            np.testing.assert_allclose(arrays["moment2_time_projection"][:],
                                       expected["moment2"].mean(axis=0, dtype=np.float64),
                                       rtol=2e-6)
        path = self.directory / "staged.npz"
        run_profile(replace(config, output=replace(output, path=path, format="numpy", time_projections=())))
        with np.load(path) as arrays:
            self.assert_products_close(dict(arrays), expected)

        path = self.directory / "failed.h5"
        with patch("holography_demo.execution._HDF5_BUFFER_BYTES", 1), \
                patch.object(h5py.Group, "create_dataset", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                run_profile(replace(config, output=replace(output, path=path)))
        self.assertFalse(path.exists())

    def test_registered_time_projection_without_exporting_its_frames(self):
        try:
            import h5py
        except ImportError:
            self.skipTest("HDF5 export requires h5py")
        from matplotlib.image import imread

        config = self.config("fast", registration={"enabled": True}, queues={"output_images": 2},
                             output={"path": "registered.h5", "products": ["moment0"],
                                     "time_projections": {"moment0ff": ["h5", "png"]}})
        expected, _ = self.trace(replace(config, output=replace(config.output, products=())),
                                 fuse_tasks=True)
        collected = run_profile(config)
        self.assertEqual(set(collected), {"moment0"})
        with h5py.File(config.output.path) as archive:
            self.assertEqual(set(archive), {"moment0", "moment0ff_time_projection"})
            np.testing.assert_allclose(archive["moment0ff_time_projection"][:],
                                       expected["moment0ff"].mean(axis=0, dtype=np.float64),
                                       rtol=2e-6)
        png = self.directory / "registered_moment0ff_time_projection.png"
        self.assertEqual(imread(png).shape[:2], (17, 19))

        log_dir = self.directory / "registered-graphs"
        streamed = replace(config, graph=replace(config.graph, enabled=True, open_browser=False, log_dir=log_dir),
                           output=replace(config.output, path=self.directory / "registered-stream.h5", collect=False))
        self.assertIsNone(run_profile(streamed))
        artifacts, = log_dir.iterdir()
        dot = (artifacts / "compilation_success.dot").read_text(encoding="utf-8")
        self.assertEqual(dot.count("cuFFT inverse projection store callback"), 2)
        for operation in ("center_roi", "conj_product", "phase_multiply", "RegistrationPhaseRamp"):
            self.assertIn(operation, dot)
        sections = json.loads((artifacts / "section_cuda_graphs.json").read_text(encoding="utf-8"))
        registered, = (section for section in sections
                       if any(task["name"] == "registration_reference" for task in section["tasks"]))
        self.assertEqual(registered["status"], "ready")
        self.assertGreater(registered["launches"], 0)
        self.assertTrue({"registration_moving_fft", "registration_correlation",
                         "registration_phase_ramp", "registration_shifted_maps"}.issubset(
                             {task["name"] for task in registered["tasks"]}))
        with h5py.File(streamed.output.path) as archive:
            self.assertEqual(set(archive), {"moment0", "moment0ff_time_projection"})
            np.testing.assert_allclose(archive["moment0ff_time_projection"][:],
                                       expected["moment0ff"].mean(axis=0, dtype=np.float64),
                                       rtol=2e-6)

    def test_remaining_profiles_emit_scientific_products(self):
        for profile, sections, key in (
            ("default", {"welch": {"enabled": True, "window_frames": 4, "stride_frames": 2, "window": "hann"}}, "spectrum_line"),
            ("pca_accumulation", {"pca": {"index_range": [5, 8]}}, "pca_sum_ff"),
            ("sliding_shack_hartmann", {"aberration": {"mode": "sliding", "history_windows": 2}},
             "shack_hartmann_zernike_coefs"),
            ("split_apertures", {"pca": {"split_ranges": [[5, 8]]}}, "QSum_moment0"),
        ):
            with self.subTest(profile=profile):
                config = self.config(profile, preview=True, **sections)
                products, _ = _run_host(config)
                self.assertEqual(products[key].shape[0], 1)
                self.assertEqual(products[key].dtype, np.dtype("float32"))
                if profile == "default":
                    traced, _ = self.trace(config, fuse_tasks=True)
                    self.assert_products_close(traced, products)


if __name__ == "__main__":
    unittest.main()
