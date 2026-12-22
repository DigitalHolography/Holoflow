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
import struct
import sys
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from unittest.mock import patch
from pathlib import Path
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "example/python"))
import holoflow as hf
from holoflow._graph import _legacy_operations
from fixture import write_holo
from fresnel_aberration_numpy import input_range, pipeline, collect_frames, XY_OFFSET
from holography_demo.viewer import create_viewer


class AberrationTest(unittest.TestCase):
    @_legacy_operations()
    def test_filter2d_array_graph_matches_native_and_preserves_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for h, w, dtype, normalize in (
                (9, 10, hf.float32, False), (10, 9, hf.float32, True),
                (9, 11, hf.float16, True), (9, 11, hf.complex64, False),
                (10, 12, hf.complex64, False),
            ):
                with self.subTest(shape=(h, w), dtype=dtype, normalize=normalize):
                    path = root / "filter.holo"
                    write_holo(path, frames=8, width=w, height=h)
                    original = np.frombuffer(path.read_bytes(), dtype="<u2", offset=64)
                    original = original.reshape(4, 2, h, w).astype(np.float32)
                    expected_source = original * (1 + 0.25j) if dtype == hf.complex64 else original
                    forward_name = "fft2" if dtype == hf.complex64 else "rfft2"
                    forward = getattr(hf.fft, forward_name)

                    def pipeline(shared):
                        x = hf.sources.holofile(path, batch_size=4, loop=False).to("device")
                        x = x.astype(hf.float32).reshape((2, 2, h, w))
                        if dtype == hf.complex64:
                            x = x * (1 + 0.25j)
                        elif dtype == hf.float16:
                            x = x.astype(hf.float16)
                        reference = hf.filter2d(hf.copy(x), 1, 4, 2, 0, normalize=normalize)
                        spectra = []

                        def keep_spectrum(*args, **kwargs):
                            result = forward(*args, **kwargs)
                            spectra.append(result)
                            return result

                        with patch.object(hf.fft, forward_name, keep_spectrum):
                            result = hf.filter2d_decomposed(x, 1, 4, 2, 0, normalize=normalize,
                                                            node_id="filter")
                        if dtype == hf.float16:
                            reference, result, x = (t.astype(hf.float32) for t in (reference, result, x))
                        outputs = (reference, result, x)
                        if shared:
                            outputs += (spectra[0],)
                        return tuple(hf.sinks.numpy(t) for t in outputs)

                    for fuse, shared in ((False, False), (True, False), (True, True)):
                        graph = hf.trace(pipeline, shared)
                        with graph.compile(root, capture=False, fuse_tasks=fuse) as run:
                            run.start()
                            reference, result, source, *_ = run.result()
                            dot = run.artifacts.compiled_dot
                        self.assertEqual("(FusedFilter2D)" in dot.read_text(encoding="utf-8"),
                                         fuse and not shared)
                        np.testing.assert_array_equal(
                            source, expected_source.astype(np.float16) if dtype == hf.float16 else expected_source)
                        atol = (0.25 if dtype == hf.float16 else
                                2e-6 * max(1.0, np.max(np.abs(reference))))
                        np.testing.assert_allclose(result, reference, rtol=2e-4, atol=atol)

    @_legacy_operations()
    def test_filter2d_all_pass_and_recompile_with_changed_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "filter_update.holo"
            write_holo(path, frames=4, width=9, height=8)
            expected = np.frombuffer(path.read_bytes(), dtype="<u2", offset=64).reshape(4, 8, 9)

            def pipeline(cutoff):
                x = hf.sources.holofile(path, batch_size=1, loop=False).to("device").astype(hf.float32)
                return hf.sinks.numpy(hf.filter2d_decomposed(x, 0, cutoff, 0, 0,
                                                               normalize=True, node_id="filter"))

            graph = hf.trace(pipeline, 100)
            with graph.compile(root, capture=False) as first:
                first.start()
                np.testing.assert_allclose(first.result(), expected, rtol=2e-6)
                updated = hf.trace(pipeline, 0)
                with updated._compile(hf.Artifacts.create(root), capture=False, previous=first) as run:
                    run.start()
                    np.testing.assert_array_equal(run.result(), np.zeros_like(expected))
                    dot = run.artifacts.compiled_dot
                self.assertIn("(FusedFilter2D)", dot.read_text(encoding="utf-8"))

            restored = hf.Graph(hf._native.Graph(json.dumps(graph.to_json())))
            with restored.compile(root, capture=False) as run:
                run.start()
                run.wait()
                dot = run.artifacts.compiled_dot
            self.assertIn("(FusedFilter2D)", dot.read_text(encoding="utf-8"))

    @_legacy_operations()
    def test_slope_recipes_match_legacy_and_preserve_shared_peaks(self):
        from holoflow._graph import operation
        from holography_demo.slope_ops import fit_zernike, phase_correlated_slopes

        argmax = hf.argmax

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for h, w, mode in ((9, 10, "single_reference"), (8, 11, "full_pairwise")):
                with self.subTest(mode=mode):
                    path = root / f"{mode}.holo"
                    y, x = np.indices((h, w))
                    frames = [np.zeros((3, 3, h, w), np.uint16)]
                    for offset in (0.25, -0.5):
                        images = []
                        for sy, sx in np.ndindex(3, 3):
                            distance = ((x - w // 2 - (sx - 1) * 1.5 - offset) ** 2 +
                                        (y - h // 2 - (sy - 1) - offset) ** 2)
                            images.append((2000 * np.exp(-0.3 * distance)).astype(np.uint16))
                        frames.append(np.array(images).reshape(3, 3, h, w))
                    data = np.array(frames, dtype="<u2").tobytes()
                    path.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, w, 9 * h,
                                                 len(frames), len(data), 0, bytes(35)) + data)

                    geometry = dict(dx=1.0, dy=1.0, subaperture_height=h, subaperture_width=w,
                                    stride_y=h, stride_x=w, skip_subapertures_outside_pupil=True)
                    slope_params = dict(**geometry, z=2.0, mode=mode, pair_batch_size=7,
                                        output_xcorr_maps=mode == "single_reference",
                                        output_pair_shifts=mode == "full_pairwise")
                    roi = dict(angle=8.0, cx=0.52, cy=0.48, rx=0.75, ry=0.8)
                    indexes = [8, 2, 4, 3, 6]

                    def pipeline(shared):
                        source = hf.sources.holofile(path, batch_size=1, loop=False).to("device")
                        images = source.astype(hf.float32).reshape((1, 3, 3, h, w))
                        baseline = operation("ShackHartmannSlopes", (images,),
                                             {**slope_params, "lambda": 1.0, "correlation_roi": roi})
                        peaks = []

                        def keep_peak(*args, **kwargs):
                            tensor = argmax(*args, **kwargs)
                            peaks.append(tensor)
                            return tensor

                        with patch.object(hf, "argmax", keep_peak):
                            slopes = phase_correlated_slopes(
                                images, wavelength=1.0, correlation_roi=roi, **slope_params)
                        baseline = baseline if isinstance(baseline, tuple) else (baseline,)
                        slopes = slopes if isinstance(slopes, tuple) else (slopes,)
                        expected = operation("ZernikeFromSlopes", (baseline[0],),
                                             {**geometry, "lambda": 1.0, "indexes": indexes})
                        coefficients = fit_zernike(slopes[0], indexes, 1.0, **geometry)

                        def phase(fit):
                            return hf.zernike_phase(fit[0, 0, :], indexes, h, w,
                                                    dx=geometry["dx"], dy=geometry["dy"]).reshape((1, h, w))

                        outputs = (*baseline, expected, phase(expected),
                                   *slopes, coefficients, phase(coefficients))
                        if shared:
                            outputs += (peaks[0],)
                        return tuple(hf.sinks.numpy(tensor) for tensor in outputs)

                    for fuse, shared in ((False, False), (True, False), (True, True)):
                        with self.subTest(fuse=fuse, shared=shared):
                            graph = hf.trace(pipeline, shared)
                            with graph.compile(root, capture=False, fuse_tasks=fuse) as run:
                                run.start()
                                result = run.result()
                                dot = run.artifacts.compiled_dot
                            report = dot.read_text(encoding="utf-8")
                            self.assertEqual("(FusedShackHartmannSlopes)" in report, fuse and not shared)
                            self.assertEqual("(FusedZernikeFromSlopes)" in report, fuse)
                            outputs = 4
                            for expected, actual in zip(result[:outputs], result[outputs:2 * outputs]):
                                np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=5e-5)
                            np.testing.assert_array_equal(result[2 * outputs - 2][..., [1, 3]], 0)
                            np.testing.assert_array_equal(result[outputs][0], 0)
                            self.assertTrue(np.any(result[outputs][1:] != 0))
                            if mode == "full_pairwise":
                                from holography_demo.config import AberrationConfig, SpaceConfig
                                from holography_demo.transync import measurements, weighted_slopes, zernike_projection

                                active, projection = zernike_projection(
                                    (3, 3), (h, w), AberrationConfig(zernike_modes=indexes),
                                    SpaceConfig(wavelength_m=1.0, pixel_pitch_m=1.0))
                                weights = ~np.eye(len(active), dtype=bool)
                                for slopes, edges, coefs in zip(*result[:3]):
                                    uniform = weighted_slopes(measurements(edges, len(active)), weights)
                                    np.testing.assert_allclose(uniform, slopes.reshape(-1, 2)[active],
                                                               rtol=2e-4, atol=5e-5)
                                    np.testing.assert_allclose(uniform.ravel() @ projection, coefs.ravel(),
                                                               rtol=2e-4, atol=5e-5)
                            if shared:
                                self.assertEqual(result[-1].dtype, np.dtype("uint32"))

                    graph = hf.trace(pipeline, False)
                    restored = hf.Graph(hf._native.Graph(json.dumps(graph.to_json())))
                    with restored.compile(root, capture=False) as run:
                        run.start()
                        run.wait()
                        dot = run.artifacts.compiled_dot
                    report = dot.read_text(encoding="utf-8")
                    self.assertIn("(FusedShackHartmannSlopes)", report)
                    self.assertIn("(FusedZernikeFromSlopes)", report)

    def test_tip_tilt_only_and_degenerate_fits_emit_host_results(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "host_slopes.holo"
            write_holo(path, frames=4, width=6, height=3)

            def pipeline():
                source = hf.sources.holofile(path, batch_size=1, loop=False)
                slopes = source.to("device").astype(hf.float32).to("host")
                slopes = slopes.reshape((1, 3, 3, 2)).transpose(0, 2, 1, 3)
                tip_tilt = hf.zernike_from_slopes(slopes, [3, 2], 1, 1, 1, 3, 3, 3, 3)
                one_sample = slopes[:, 1:2, 1:2, :]
                fit = hf.zernike_from_slopes(one_sample, [4, 5, 6], 1, 1, 1, 3, 3, 3, 3)
                return hf.sinks.numpy(tip_tilt), hf.sinks.numpy(fit)

            for fuse in (False, True):
                with hf.trace(pipeline).compile(capture=False, fuse_tasks=fuse) as run:
                    run.start()
                    tip_tilt, fit = run.result()
                np.testing.assert_array_equal(tip_tilt, np.zeros((4, 1, 2), np.float32))
                np.testing.assert_array_equal(fit, np.zeros((4, 1, 3), np.float32))

    def test_device_solve_matches_numpy_and_rejects_singular_matrix(self):
        from holoflow._graph import operation

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "solve.holo"
            write_holo(path, frames=2, width=2, height=1)
            rhs = np.frombuffer(path.read_bytes(), dtype="<u2", offset=64).reshape(2, 2)

            def pipeline(matrix):
                vector = hf.sources.holofile(path, batch_size=1, loop=False).to("device")
                vector = vector.astype(hf.float32).reshape((2,))
                a = operation("ArrayLiteral", (), {
                    "shape": [2, 2], "dtype": "F32", "values": matrix.flatten().tolist(),
                })
                return hf.sinks.numpy(hf.linalg.solve(a, vector).reshape((1, 2)))

            matrix = np.array([[0, 3], [2, 1]], dtype=np.float32)
            with hf.trace(pipeline, matrix).compile() as run:
                run.start()
                np.testing.assert_allclose(run.result(), np.linalg.solve(matrix, rhs.T).T)

            with self.assertRaisesRegex(hf.ExecutionError, "singular matrix"):
                with hf.trace(pipeline, np.ones((2, 2), np.float32)).compile() as run:
                    run.start()
                    run.result()

    def test_argmax_wide_indices_keep_first_peak_above_uint16_range(self):
        from holoflow._graph import operation

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wide_argmax.holo"
            w, h = 257, 256
            image = np.zeros(w * h, dtype="<u2")
            image[-2:] = 1
            path.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 16, w, h, 1,
                                         image.nbytes, 0, bytes(35)) + image.tobytes())

            def pipeline():
                source = hf.sources.holofile(path, batch_size=1, loop=False).to("device")
                flat = source.reshape((1, w * h))
                peak = operation("Argmax", (flat,), {"axis": -1, "wide_indices": True})
                return hf.sinks.numpy(peak)

            with hf.trace(pipeline).compile() as run:
                run.start()
                result = run.result()
            np.testing.assert_array_equal(result, np.array([w * h - 2], dtype=np.uint32))

    def test_ranges_and_rounding(self):
        self.assertEqual(input_range(163840), (0, 36864, 1024))
        self.assertEqual(input_range(163840, 128, 2), (128, 4224, 2))
        self.assertEqual(input_range(163840, end=4096), (0, 4096, 2))
        self.assertEqual(input_range(163840, end=128), (0, 128, 0))
        with self.assertRaises(ValueError):
            input_range(163840, end=4128)

    def test_causal_average_and_strided_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.holo"
            write_holo(path, frames=8, width=8, height=8)
            expected = np.frombuffer(path.read_bytes(), dtype=np.uint16, offset=64).reshape(8, 8, 8)
            def graph():
                x = hf.sources.holofile(path, batch_size=1, loop=False)
                avg = hf.causal_sliding_average(x.to("device").astype(hf.float32), 3)
                return {"avg": hf.sinks.numpy(avg), "slice": hf.sinks.numpy(x[:, 1:, 1:3])}
            with hf.trace(graph).compile() as run:
                run.start()
                result = run.result()
            reference = np.stack([expected[max(0, i-2):i+1].mean(axis=0) for i in range(8)])
            np.testing.assert_allclose(result["avg"], reference, rtol=1e-5)
            np.testing.assert_array_equal(result["slice"], expected[:, 1:, 1:3])

    def test_finite_independent_readers_join_by_position(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.holo"
            write_holo(path, frames=8, width=8, height=8)
            expected = np.frombuffer(path.read_bytes(), dtype=np.uint16, offset=64)
            expected = expected.reshape(8, 8, 8)[:6].astype(np.float32) * 2
            expected = np.concatenate((expected[:3], expected[3:]), axis=1)

            def graph(separate_sections):
                source = hf.sources.holofile(path, batch_size=1, loop=False)
                x = source.to("device").astype(hf.float32)
                branch, direct = hf.multi_reader_batch_queue(x, 3, 3, 3, 2, tail="drop")
                paired = hf.batch_queue(hf.copy(branch), 3, 3, 3) if separate_sections else branch
                return hf.sinks.numpy(direct + paired, axis=1)

            for separate_sections in (False, True):
                with self.subTest(separate_sections=separate_sections):
                    with hf.trace(graph, separate_sections).compile(capture=False) as run:
                        run.start()
                        np.testing.assert_array_equal(run.result(), expected)

    def test_numpy_style_matmul_and_eigh(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.holo"
            write_holo(path, frames=2, width=8, height=8)
            raw = np.frombuffer(path.read_bytes(), dtype=np.uint16, offset=64)
            matrix = raw.reshape(2, 8, 8).astype(np.float32) / 128

            def graph():
                x = hf.sources.holofile(path, batch_size=2, loop=False).to("device")
                x = x.astype(hf.float32) / 128
                gram = x @ x.transpose(0, 2, 1)
                half = x.astype(hf.float16)
                values_l, vectors_l = hf.linalg.eigh(x)
                values_u, vectors_u = hf.linalg.eigh(x, UPLO="U")
                singleton_values, _ = hf.linalg.eigh(x[0, :, :])
                return tuple(hf.sinks.numpy(y) for y in
                             (gram, (half @ half.transpose(0, 2, 1)).astype(hf.float32),
                              values_l, vectors_l, values_u, vectors_u, singleton_values))

            with hf.trace(graph).compile(capture=False) as run:
                run.start()
                gram, half_gram, values_l, vectors_l, values_u, vectors_u, singleton_values = run.result()
            np.testing.assert_allclose(singleton_values, values_l[0], rtol=1e-4, atol=2e-5)
            np.testing.assert_allclose(gram, matrix @ matrix.transpose(0, 2, 1), rtol=1e-5)
            half = matrix.astype(np.float16)
            np.testing.assert_allclose(half_gram, half @ half.transpose(0, 2, 1), rtol=2e-3)
            for triangle, values, vectors in (("L", values_l, vectors_l), ("U", values_u, vectors_u)):
                np.testing.assert_allclose(values, np.linalg.eigvalsh(matrix, UPLO=triangle),
                                           rtol=1e-4, atol=2e-5)
                triangle_values = np.tril(matrix) if triangle == "L" else np.triu(matrix)
                symmetric = triangle_values + triangle_values.transpose(0, 2, 1)
                diagonal = np.arange(8)
                symmetric[:, diagonal, diagonal] = matrix[:, diagonal, diagonal]
                np.testing.assert_allclose(symmetric @ vectors, vectors * values[:, None, :],
                                           rtol=1e-4, atol=2e-5)

    @_legacy_operations()
    def test_complete_aberration_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.holo"
            write_holo(path, frames=4096, width=20, height=20)
            graph = hf.trace(pipeline, str(path), 0, 4096).to_json()
            kinds = [node["type"] for node in graph["nodes"].values()]
            self.assertEqual(kinds.count("ArrayCollector"), 4)
            for kind in ("ShortTimeFresnelDiffraction", "CausalSlidingAverage", "Argmax",
                         "Solve", "ZernikePhase", "CorrectPhase", "Slice", "Transpose", "FFT2"):
                self.assertIn(kind, kinds)
            result = collect_frames(str(path), 0, 4096, 1)
            self.assertEqual(result["xy"].shape, (1, 20, 20))
            self.assertEqual(result["shack_hartmann"].shape, (128, 20, 20))
            self.assertEqual(result["coefficients"].shape, (128, 3))
            self.assertEqual(result["phase"].shape, (128, 20, 20))
            self.assertTrue(np.isfinite(result["coefficients"]).all())
            self.assertTrue(np.isfinite(result["phase"]).all())

    def test_dashboard_mapping(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.backend_bases import KeyEvent
        except ImportError:
            self.skipTest("Matplotlib is required for dashboard tests")
        count = XY_OFFSET + 3
        result = {"xy": np.zeros((3, 4, 4), np.uint8),
                  "shack_hartmann": np.arange(count, dtype=np.uint8)[:, None, None] * np.ones((count, 4, 4), np.uint8),
                  "coefficients": np.zeros((count, 3), np.float32),
                  "phase": np.zeros((count, 4, 4), np.float32)}
        result["coefficients"][:63] = 1e9
        fig, slider = create_viewer(result, xy_offset=XY_OFFSET, discard_first=63, zernike_modes=[4, 5, 6])
        self.addCleanup(plt.close, fig)
        coefficient_axes = fig.axes[3]
        for line in coefficient_axes.lines[:3]:
            self.assertEqual(line.get_xdata()[0], 63)
            np.testing.assert_array_equal(line.get_ydata(), 0)
        self.assertLess(max(abs(v) for v in coefficient_axes.get_ylim()), 1)
        np.testing.assert_array_equal(result["coefficients"][:63], 1e9)
        slider.set_val(1)
        np.testing.assert_array_equal(fig.axes[1].images[0].get_array(), result["shack_hartmann"][XY_OFFSET+1])
        for _ in range(4):
            fig.canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", fig.canvas, key="right"))
        self.assertEqual(slider.val, 2)


class HolographyDemoTest(unittest.TestCase):
    @staticmethod
    def scaled_uint8(images):
        minimum = images.min(axis=(-2, -1), keepdims=True)
        maximum = images.max(axis=(-2, -1), keepdims=True)
        return ((images - minimum) * (255.0 / (maximum - minimum)) + 0.5).astype(np.uint8)

    def setUp(self):
        # This demo verifies the original FP16 and specialized fusion recipes.
        self.enterContext(_legacy_operations())
        try:
            import yaml
        except ImportError:
            self.skipTest("Install the examples dependency group to test the YAML demo")
        self.yaml = yaml
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        write_holo(self.root / "input.holo", frames=35, width=20, height=20)

    def config(self, **sections):
        from holography_demo.config import load_config

        settings = {"input": {"path": "input.holo", "batch_size": 8},
                    "time": {"method": "pca", "window_frames": 4, "component_end": 2},
                    "metrics": {"interval_ms": 10}}
        for name, section in sections.items():
            settings.setdefault(name, {}).update(section)
        path = self.root / "demo.yaml"
        path.write_text(self.yaml.safe_dump(settings), encoding="utf-8")
        return load_config(path)

    def test_processing_paths_and_exact_latency_counts(self):
        from holography_demo.pipeline import pipeline

        cases = [
            ({"time": {"method": "none"}, "space": {"method": "none"}}, 32),
            ({}, 8),
            ({"aberration": {"enabled": True}, "postprocessing": {"average_window": 3}}, 4),
        ]
        for sections, expected in cases:
            with self.subTest(sections=sections):
                config = self.config(**sections, viewer={"enabled": True, "max_frames": 32})
                graph = hf.trace(pipeline, config)
                spec = graph.to_json()
                self.assertEqual(spec["nodes"]["host_output"]["type"], "BatchQueue")
                self.assertEqual(spec["nodes"]["xy_output"]["type"], "ArrayCollector")
                self.assertNotIn("Void", {node["type"] for node in spec["nodes"].values()})
                with graph.compile() as run:
                    run.start()
                    result = run.result()
                    stats = run.latency("latency")
                self.assertEqual(config.input["end_frame"], 32)
                self.assertEqual(result.shape, (expected, 20, 20))
                self.assertEqual(result.dtype, np.uint8)
                self.assertTrue(np.isfinite(result).all())
                self.assertEqual(stats["matched_outputs"], expected)
                self.assertEqual(stats["unmatched_outputs"], 0)
                self.assertGreaterEqual(stats["oldest_ms"]["mean"], stats["newest_ms"]["mean"])
                if sections.get("time", {}).get("method") == "none":
                    raw = np.frombuffer((self.root / "input.holo").read_bytes(), np.uint16, offset=64)
                    frames = raw.reshape(35, 20, 20)[:32].astype(np.float32)
                    np.testing.assert_allclose(result, self.scaled_uint8(frames), atol=1, rtol=0)

    def test_cao_reference_processing_and_dashboard_alignment(self):
        from holography_demo.aberration import correct_aberration_native
        from holography_demo.pipeline import pipeline

        def trace_reference(config):
            with (patch("holography_demo.pipeline.correct_aberration", correct_aberration_native),
                  patch("holography_demo.postprocessing.flatfield_decomposed", hf.flatfield)):
                return hf.trace(pipeline, config)

        reference = Path(__file__).resolve().parents[2] / "example/python/holography_cao.yaml"
        write_holo(self.root / "input.holo", frames=35, width=30, height=20)
        settings = self.yaml.safe_load(reference.read_text(encoding="utf-8"))
        settings["input"].update(path="input.holo", batch_size=8, end_frame=32)
        settings["time"].update(precision="fp32", window_frames=4, component_end=2)
        settings["postprocessing"]["average_window"] = 3
        settings["viewer"].update(cao_diagnostics=True, cao_coefficients_only=False,
                                  cao_compare_modes=False)
        config = self.config(**settings)
        graph = trace_reference(config)
        spec = graph.to_json()
        nodes = spec["nodes"]
        self.assertTrue(any(e["from"] == "spatial_filter" and e["to"] == "correction_input"
                            for e in spec["edges"]))
        self.assertEqual(nodes["latency"]["params"]["window_frames"], 20)
        flatfields = [n["params"] for n in nodes.values() if n["type"] == "Flatfield"]
        scale = 0.187 * 0.01 * config.space["pixel_pitch_m"] / (
            config.space["wavelength_m"] * config.space["distance_m"])
        np.testing.assert_allclose(sorted((n["sigma_y"], n["sigma_x"]) for n in flatfields),
                                   [(4 * scale, 6 * scale), (20 * scale, 30 * scale)], rtol=1e-6)
        self.assertNotIn("pca_windows", nodes)
        self.assertTrue(any(nodes[e["from"]]["type"] == "Reshape" and nodes[e["to"]]["type"] == "Pca"
                            for e in spec["edges"]))
        self.assertEqual(nodes["correction_input"]["type"], "DualReaderBatchQueue")
        self.assertEqual(nodes["corrected_windows"]["type"], "BatchQueue")
        self.assertIn("PctClip", {node["type"] for node in nodes.values()})
        for name in ("shack_hartmann", "phase", "coefficients"):
            self.assertEqual(nodes[name + "_queue_device"]["type"], "BatchQueue")
        with graph.compile(log_dir=self.root / "compiled", capture=False) as run:
            run.start()
            images = run.result()
            self.assertEqual(run.latency("latency")["matched_outputs"], 4)
        self.assertIn("cluster_section_", run.artifacts.compiled_dot.read_text(encoding="utf-8"))
        sections = json.loads((run.artifacts.directory / "section_cuda_graphs.json").read_text(encoding="utf-8"))
        correction, = [section for section in sections
                       if any(task["kind"] == "ShortTimeFresnelDiffraction" for task in section["tasks"])]
        self.assertEqual(correction["launches"], config.temporal_count)
        self.assertNotIn("Memcpy", {task["kind"] for task in correction["tasks"]})
        self.assertEqual(images["xy"].dtype, np.uint8)
        self.assertEqual(images["xy"].shape, (4, 20, 30))
        self.assertEqual(images["coefficients"].shape, (8, 3))
        self.assertEqual(images["phase"].shape, (8, 20, 30))
        self.assertEqual(images["shack_hartmann"].shape, (8, 20, 30))
        import matplotlib.pyplot as plt
        fig, slider = create_viewer(images, xy_offset=4, discard_first=2, zernike_modes=[4, 5, 6])
        self.addCleanup(plt.close, fig)
        slider.set_val(3)
        np.testing.assert_array_equal(fig.axes[2].images[0].get_array(), images["phase"][7])

        from holography_demo.cli import create_coefficient_viewer

        settings["viewer"].update(cao_diagnostics=False, cao_coefficients_only=True)
        config = self.config(**settings)
        graph = trace_reference(config)
        nodes = graph.to_json()["nodes"]
        self.assertEqual(nodes["xy_output"]["type"], "Void")
        self.assertEqual(sum(node["type"] == "ArrayCollector" for node in nodes.values()), 1)
        self.assertNotIn("phase_queue_device", nodes)
        self.assertNotIn("shack_hartmann_queue_device", nodes)
        with graph.compile(log_dir=self.root / "coefficients", capture=False) as run:
            run.start()
            result = run.result()
            self.assertEqual(run.latency("latency")["matched_outputs"], 4)
            self.assertEqual(run.progress()["successful_emissions"]["output_fps"], 4)
        sections = json.loads((run.artifacts.directory / "section_cuda_graphs.json").read_text(encoding="utf-8"))
        correction, = [section for section in sections
                       if any(task["kind"] == "ShortTimeFresnelDiffraction" for task in section["tasks"])]
        self.assertEqual(correction["launches"], config.temporal_count)
        self.assertEqual(set(result), {"coefficients"})
        np.testing.assert_allclose(result["coefficients"], images["coefficients"], rtol=1e-5, atol=1e-6)
        reordered = result["coefficients"][:, [2, 0, 1]]
        figure = create_coefficient_viewer(reordered, [6, 4, 5], discard_first=2)
        self.addCleanup(plt.close, figure)
        self.assertEqual(len(figure.axes), 3)
        for index, axis in enumerate(figure.axes):
            self.assertEqual(axis.get_ylabel(), f"a{index + 4} (rad)")
            np.testing.assert_array_equal(axis.lines[0].get_xdata(), np.arange(2, 8))
            np.testing.assert_array_equal(axis.lines[0].get_ydata(), result["coefficients"][2:, index])

        from holography_demo.cli import run_demo

        settings["viewer"]["cao_compare_modes"] = True
        settings["graph"].update(enabled=True, open_browser=False, log_dir="comparison")
        config = self.config(**settings)
        with redirect_stdout(StringIO()) as terminal:
            histories = run_demo(config)
        self.assertIn("Single reference (fresh compile)", terminal.getvalue())
        self.assertIn("Full-pairwise Laplacian (graph update)", terminal.getvalue())
        self.assertEqual(terminal.getvalue().count("Latency: 4 matched, 0 unmatched"), 2)
        np.testing.assert_allclose(histories["full_pairwise"], result["coefficients"],
                                   rtol=1e-5, atol=1e-6)
        settings["aberration"]["slope_mode"] = "single_reference"
        settings["viewer"]["cao_compare_modes"] = False
        single = self.config(**settings)
        with hf.trace(pipeline, single).compile() as run:
            run.start()
            expected = run.result()["coefficients"]
        np.testing.assert_allclose(histories["single_reference"], expected, rtol=1e-5, atol=1e-6)
        reports = list((self.root / "comparison").glob("*/section_cuda_graphs.json"))
        self.assertEqual(len(reports), 2)
        sections = [json.loads(report.read_text(encoding="utf-8")) for report in reports]
        self.assertEqual({section[0]["compilation_generation"] for section in sections}, {1, 2})
        figure = create_coefficient_viewer(histories["full_pairwise"], [4, 5, 6], 2,
                                           single_reference=histories["single_reference"])
        self.addCleanup(plt.close, figure)
        for col, axis in enumerate(figure.axes):
            self.assertEqual([line.get_color() for line in axis.lines], ["#808080", "black"])
            self.assertEqual([line.get_linewidth() for line in axis.lines], [0.6, 0.6])
            for line, history in zip(axis.lines, histories.values()):
                np.testing.assert_array_equal(line.get_xdata(), np.arange(2, 8))
                np.testing.assert_array_equal(line.get_ydata(), history[2:, col])

        from holography_demo.cli import comparison_figures

        original, robust, convergence = comparison_figures(histories, [4, 5, 6], 2)
        for plot in (original, robust, convergence):
            self.addCleanup(plt.close, plot)
        for col, (left, right) in enumerate(zip(original.axes, robust.axes)):
            self.assertEqual(left.get_ylim(), right.get_ylim())
            np.testing.assert_array_equal(left.lines[1].get_data(), right.lines[0].get_data())
            np.testing.assert_array_equal(right.lines[1].get_ydata(), histories["transync"][2:, col])
            self.assertIsNotNone(right.get_legend())
        self.assertEqual(histories["convergence"][0, 0], 1)
        self.assertIn("TranSync solve time", terminal.getvalue())

    def test_transync_edge_selection_and_rollback(self):
        from holography_demo.config import AberrationConfig
        from holography_demo.transync import measurements, synchronize, weighted_slopes

        settings = AberrationConfig()
        truth = np.arange(10.).reshape(5, 2) - [4, 5]
        i, j = np.triu_indices(5, 1)
        clean = truth[i] - truth[j]
        matrix = measurements(clean, 5)
        np.testing.assert_array_equal(matrix, -matrix.swapaxes(0, 1))
        exact = synchronize(matrix, truth + 11, settings)
        np.testing.assert_array_equal(exact.slopes, truth)
        self.assertEqual(exact.stop, "threshold")
        self.assertTrue(exact.retained.all())
        clean[0, 0] += 10  # Corrupt x only. Both components must lose this edge.
        matrix = measurements(clean, 5)
        full = matrix.mean(axis=1)
        first = synchronize(matrix, full, replace(settings, transync_max_iterations=1))
        self.assertFalse(first.retained[0])
        self.assertTrue(first.retained[1:].all())
        np.testing.assert_allclose(first.slopes, truth, atol=1e-12)
        start = synchronize(matrix, full, replace(settings, transync_max_iterations=0))
        np.testing.assert_allclose(start.slopes, weighted_slopes(matrix, ~np.eye(5, dtype=bool)), atol=1e-12)
        self.assertTrue(start.retained.all())
        # All three residuals tie at delta. Strict truncation disconnects all vertices.
        triangle = measurements(np.array([[3., 0.], [0., 0.], [0., 0.]]), 3)
        tied = synchronize(triangle, triangle.mean(axis=1), settings)
        self.assertEqual(tied.stop, "disconnected")
        self.assertEqual(len(tied.history), 1)
        self.assertTrue(tied.retained.all())
        np.testing.assert_array_equal(tied.slopes, triangle.mean(axis=1))
        # A later disconnected trial must retain the last accepted mask as well as its fit.
        rng = np.random.default_rng(42)
        noisy = measurements(clean + rng.normal(0, 0.1, clean.shape), 5)
        fast_decay = replace(settings, transync_c=1e-10, transync_min_threshold=0)
        first = synchronize(noisy, noisy.mean(axis=1), replace(fast_decay, transync_max_iterations=1))
        stopped = synchronize(noisy, noisy.mean(axis=1), fast_decay)
        self.assertEqual(stopped.stop, "disconnected")
        self.assertEqual(len(stopped.history), 2)
        np.testing.assert_array_equal(stopped.retained, first.retained)
        np.testing.assert_array_equal(stopped.slopes, first.slopes)

        # An excluded edge can agree with a later estimate on the original candidate graph.
        matrix = measurements(np.random.default_rng(39).normal(size=(15, 2)), 6)
        settings = replace(settings, transync_c=0.95, transync_max_iterations=10)
        before = synchronize(matrix, matrix.mean(axis=1), settings)
        after = synchronize(matrix, matrix.mean(axis=1), replace(settings, transync_max_iterations=11))
        self.assertFalse(before.retained[0])
        self.assertTrue(after.retained[0])

    def test_transync_settings(self):
        for key, value in (("transync_c", 0), ("transync_c", 1), ("transync_max_iterations", -1),
                           ("transync_max_iterations", True), ("transync_min_threshold", -1),
                           ("transync_min_threshold", float("nan"))):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                self.config(aberration={key: value})
        config = self.config(aberration={"transync_max_iterations": 0})
        self.assertEqual(config.aberration.transync_max_iterations, 0)

    def test_transync_synthetic_corruption(self):
        import matplotlib.pyplot as plt
        from holography_demo.config import AberrationConfig
        from holography_demo.transync_study import synthetic_study

        with redirect_stdout(StringIO()):
            figure, scores = synthetic_study(AberrationConfig())
        self.addCleanup(plt.close, figure)
        self.assertEqual(len(scores), 4)
        for methods in scores.values():
            self.assertTrue(np.isfinite(list(methods.values())).all())
        sparse = scores["Sparse gross outliers"]
        self.assertLess(sparse["TranSync"][0], sparse["Full-pairwise Laplacian"][0])
        systematic = scores["Subaperture offset"]
        self.assertGreater(systematic["TranSync"][0], 0)
        np.testing.assert_allclose(systematic["TranSync"], systematic["Full-pairwise Laplacian"])

    def test_output_sliding_average_matches_numpy(self):
        from holography_demo.pipeline import pipeline

        config = self.config(time={"method": "none"}, space={"method": "none"},
                             postprocessing={"average_window": 3}, viewer={"enabled": True})
        graph = hf.trace(pipeline, config)
        self.assertEqual(graph.to_json()["nodes"]["latency"]["params"]["window_frames"], 3)
        with graph.compile() as run:
            run.start()
            result = run.result()
            self.assertEqual(run.latency("latency")["matched_outputs"], 30)
        raw = np.frombuffer((self.root / "input.holo").read_bytes(), np.uint16, offset=64)
        frames = raw.reshape(35, 20, 20)[:32].astype(np.float32)
        expected = (frames[:-2] + frames[1:-1] + frames[2:]) / 3
        np.testing.assert_allclose(result, self.scaled_uint8(expected), rtol=0, atol=1)

    def test_config_validation(self):
        config = self.config(
            input={"end_frame": 24, "tail": "error"},
            time={"batch_windows": 4},
            queues={"preprocessing_windows": 8},
        )
        self.assertEqual(config.input["end_frame"], 24)
        self.assertEqual(config.temporal_count, 6)

        for sections, key in [
            ({"viewer": {"enabled": True, "max_frames": 7}}, "viewer.max_frames"),
            ({"input": {"tail": "error"}}, "input.tail"),
            ({"time": {"method": "fft"}}, "time.method"),
            ({"space": {"method": "angular"}}, "space.method"),
            ({"postprocessing": {"average_window": 0}}, "postprocessing.average_window"),
        ]:
            with self.subTest(sections=sections), self.assertRaisesRegex(ValueError, key):
                self.config(**sections)

    def test_spatial_filter_and_flatfield_without_cao(self):
        from holography_demo.pipeline import pipeline

        spatial_filter = {"enabled": True, "r_inner": 0, "r_outer": 16, "s_inner": 0, "s_outer": 1}
        for method in ("none", "fresnel"):
            with self.subTest(method=method):
                config = self.config(space={"method": method}, spatial_filter=spatial_filter,
                                     postprocessing={"flatfield_cutoff_m": 0.001},
                                     viewer={"enabled": True})
                with patch.object(hf, "filter2d", side_effect=AssertionError):
                    graph = hf.trace(pipeline, config)
                spec = graph.to_json()
                self.assertEqual(spec["nodes"]["spatial_filter"]["params"]["_slope_recipe"]["kind"],
                                 "Filter2D")
                self.assertTrue({"RFFT2", "IRFFT2", "Multiply"} <=
                                {n["type"] for n in spec["nodes"].values()})
                self.assertTrue(any(e["from"] == "spatial_filter" and e["to"] == "propagation_windows"
                                    for e in spec["edges"]))
                self.assertNotIn("Flatfield", {n["type"] for n in spec["nodes"].values()})
                pads = [n["params"]["pad_width"] for n in spec["nodes"].values() if n["type"] == "Pad"]
                pitch = config.space["pixel_pitch_m"]
                if method == "fresnel":
                    pitch = config.space["wavelength_m"] * config.space["distance_m"] / (20 * pitch)
                radius = int(np.ceil(3 * 0.187 * 0.001 / pitch))
                self.assertEqual(sorted(widths[-2:] for widths in pads),
                                 [[[0, 0], [radius, radius]], [[radius, radius], [0, 0]]])
                with graph.compile() as run:
                    run.start()
                    self.assertEqual(run.result().shape, (8, 20, 20))

    def test_decomposed_flatfield_matches_native_and_numpy(self):
        from holography_demo.postprocessing import flatfield_decomposed

        cases = ((16, 21, 0.75, 10.2, False), (16, 21, 1.25, 10.5, True),
                 (15, 20, 12, 4, True), (1, 12, 11, 0.75, False))
        for height, width, sy, sx, fft in cases:
            with self.subTest(shape=(height, width), sigmas=(sy, sx)):
                path = self.root / f"flatfield_{height}_{width}.holo"
                write_holo(path, frames=6, width=width, height=height)
                impulse = np.zeros((height, width), dtype="<u2")
                impulse[0, 0] = 4096
                with path.open("r+b") as source:
                    source.seek(64)
                    source.write(impulse.tobytes())

                def pipeline():
                    x = hf.sources.holofile(path, batch_size=2, loop=False).to("device").astype(hf.float32)
                    return tuple(hf.sinks.numpy(out) for out in
                                 (x, hf.flatfield(x, sy, sx), flatfield_decomposed(x, sy, sx)))

                graph = hf.trace(pipeline)
                kinds = {node["type"] for node in graph.to_json()["nodes"].values()}
                self.assertEqual("RFFT2" in kinds, fft)
                self.assertEqual("SlidingWindowView" in kinds, not fft)
                results = []
                for enabled in (False, True):
                    with graph.compile(log_dir=self.root / "flatfield_compare", capture=False,
                                       fuse_tasks=enabled) as run:
                        run.start()
                        results.append(run.result())
                        compiled_dot = run.artifacts.compiled_dot
                    dot = compiled_dot.read_text(encoding="utf-8")
                    self.assertEqual("(FusedSpatialFlatfield)" in dot, enabled and not fft)
                    if fft:
                        self.assertIn("(IRFFT2)", dot)
                x, native, actual = results[1]
                decomposed = results[0][2]
                if fft:
                    np.testing.assert_array_equal(actual, decomposed)
                    fx = np.fft.rfftfreq(width)
                    fy = np.fft.fftfreq(height)[:, None]
                    gain = 1 - np.exp(-2 * np.pi**2 * ((sx * fx)**2 + (sy * fy)**2))
                    expected = np.fft.irfft2(np.fft.rfft2(x) * gain, s=(height, width), axes=(-2, -1))
                else:
                    # The spatial fusion sums rounded products serially. The primitive Sum can
                    # merge them in a tree. Subtracting the background can leave a near-zero
                    # result, so measure their difference in units of each input frame's scale.
                    for frame, fused, separate in zip(x, actual, decomposed, strict=True):
                        eps = np.finfo(np.float32).eps
                        np.testing.assert_allclose(fused, separate, rtol=0,
                                                   atol=4 * eps * np.max(np.abs(frame)))
                    background = x.astype(np.float64)
                    for axis, sigma in ((-1, sx), (-2, sy)):
                        radius = int(np.ceil(3 * sigma))
                        weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma)**2)
                        weights /= weights.sum()
                        background = np.apply_along_axis(
                            lambda row: np.convolve(np.pad(row, radius, mode="edge"), weights, "valid"),
                            axis, background)
                    expected = x - background
                np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=0.004)
                np.testing.assert_allclose(decomposed, expected, rtol=2e-4, atol=0.004)
                np.testing.assert_allclose(actual, native, rtol=2e-4, atol=0.004)

    def test_spatial_flatfield_fusion_keeps_shared_horizontal_output(self):
        from holography_demo.postprocessing import flatfield_decomposed

        path = self.root / "shared_flatfield.holo"
        write_holo(path, frames=6, width=21, height=16)
        primitive_sum = hf.sum

        def pipeline():
            x = hf.sources.holofile(path, batch_size=2, loop=False).to("device").astype(hf.float32)
            passes = []

            def collect_pass(value, *args, **kwargs):
                out = primitive_sum(value, *args, **kwargs)
                if len(out.shape) == len(x.shape):
                    passes.append(out)
                return out

            with patch.object(hf, "sum", collect_pass):
                corrected = flatfield_decomposed(x, 0.75, 1.25)
            return hf.sinks.numpy(corrected), hf.sinks.numpy(passes[0])

        with hf.trace(pipeline).compile(log_dir=self.root / "shared_flatfield", capture=False) as run:
            run.start()
            corrected, horizontal = run.result()
        # Closing the executable flushes the background diagnostics writer.
        dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
        self.assertNotIn("(FusedSpatialFlatfield)", dot)
        self.assertEqual(corrected.shape, horizontal.shape)

    def test_real_fft_preserves_shared_spectrum(self):
        path = self.root / "odd_fft.holo"
        write_holo(path, frames=6, width=21, height=16)

        def pipeline():
            x = hf.sources.holofile(path, batch_size=2, loop=False).to("device").astype(hf.float32)
            spectrum = hf.fft.rfft2(x)
            restored = hf.fft.irfft2(spectrum, s=(16, 21))
            return tuple(hf.sinks.numpy(out) for out in (restored, spectrum, x))

        with hf.trace(pipeline).compile() as run:
            run.start()
            restored, spectrum, x = run.result()
        np.testing.assert_allclose(restored, x, rtol=1e-5, atol=0.002)
        np.testing.assert_allclose(spectrum, np.fft.rfft2(x), rtol=2e-4, atol=0.01)

    def test_decomposed_aberration_matches_native_stages(self):
        from holography_demo import aberration_ops

        path = self.root / "aberration.holo"
        write_holo(path, frames=18, width=21, height=16)
        modes = [10, 4, 2, 7, 6, 9, 3, 8, 5]

        def compare():
            real = hf.sources.holofile(path, batch_size=9, loop=False).to("device").astype(hf.float32)
            coefficients = hf.mean(real, axis=(-2, -1)) * 1e-4
            phase = aberration_ops.zernike_phase(coefficients, modes, 16, 21)
            native_phase = hf.zernike_phase(coefficients, modes, 16, 21, dx=1.0, dy=1.0)
            outputs = [
                native_phase.reshape((1, 16, 21)),
                phase.reshape((1, 16, 21)),
            ]
            half = real.astype(hf.float16)
            for field in (real, real * (1 + 0.5j), half):
                args = (field, 851e-9, 20e-6, 20e-6, 0.49, 5, 6, 5, 6)
                outputs.extend((
                    hf.short_time_fresnel_diffraction(*args),
                    aberration_ops.subaperture_fresnel(*args),
                    hf.correct_phase(field, phase),
                    aberration_ops.apply_phase(field, phase),
                ))
            outputs.extend((
                hf.correct_phase(half, phase, output_cf16=True).astype(hf.complex64),
                aberration_ops.apply_phase(half, phase, output_cf16=True).astype(hf.complex64),
            ))
            return tuple(hf.sinks.numpy(output) for output in outputs)

        with hf.trace(compare).compile() as run:
            run.start()
            outputs = run.result()
        self.assertEqual(outputs[3].shape, (18, 3, 3, 5, 6))
        for native, decomposed in zip(outputs[::2], outputs[1::2]):
            np.testing.assert_allclose(decomposed, native, rtol=2e-4,
                                       atol=2e-6 * np.max(np.abs(native)))

    def test_phase_fusion_matches_primitives(self):
        from holography_demo import aberration_ops

        path = self.root / "phase_fusion.holo"
        write_holo(path, frames=18, width=21, height=16)

        def pipeline(modes, shared):
            x = hf.sources.holofile(path, batch_size=9, loop=False).to("device").astype(hf.float32)
            coefficients = hf.mean(x, axis=(-2, -1))[:len(modes)] * 1e-4
            outputs = []
            for field in (x, x * (1 + 0.5j)):
                phase = aberration_ops.zernike_phase(coefficients, modes, 16, 21)
                outputs.append(hf.sinks.numpy(aberration_ops.apply_phase(field, phase)))
                if shared:
                    outputs.append(hf.sinks.numpy(phase.reshape((1, 16, 21))))
            return tuple(outputs)

        cases = [([4], False), ([6, 4, 5], False), (list(range(2, 11)), False), ([4, 5, 6], True)]
        for modes, shared in cases:
            with self.subTest(modes=modes, shared=shared):
                graph = hf.trace(pipeline, modes, shared)
                results = []
                for enabled in (False, True):
                    with graph.compile(log_dir=self.root / "phase", capture=False,
                                       fuse_tasks=enabled) as run:
                        run.start()
                        results.append(run.result())
                    dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
                    self.assertEqual(dot.count("(FusedPhaseCorrection)"), 2 if enabled and not shared else 0)
                for expected, actual in zip(*results, strict=True):
                    np.testing.assert_allclose(actual, expected, rtol=2e-4,
                                               atol=2e-6 * np.max(np.abs(expected)))

    def test_phase_fusion_absorbs_half_conversions(self):
        from holography_demo import aberration_ops

        path = self.root / "half_phase.holo"
        write_holo(path, frames=6, width=21, height=16)

        def pipeline(output_cf16, shared):
            x = hf.sources.holofile(path, batch_size=3, loop=False).to("device").astype(hf.float16)
            widened = x.astype(hf.float32, node_id="phase_widen")
            coefficients = hf.mean(widened if shared == "input" else x.astype(hf.float32),
                                   axis=(-2, -1)) * 1e-4
            phase = aberration_ops.zernike_phase(coefficients, [4, 5, 6], 16, 21)
            corrected = aberration_ops.apply_phase(widened, phase)
            out = corrected
            if output_cf16:
                out = out.astype(hf.DType.complex32, node_id="phase_narrow").astype(hf.complex64)
            outputs = [hf.sinks.numpy(out)]
            if shared == "output":
                outputs.append(hf.sinks.numpy(corrected))
            return tuple(outputs)

        for output_cf16, shared in ((False, None), (True, None), (True, "input"), (True, "output")):
            with self.subTest(output_cf16=output_cf16, shared=shared):
                graph = hf.trace(pipeline, output_cf16, shared)
                results = []
                for enabled in (False, True):
                    with graph.compile(log_dir=self.root / "half_phase", capture=False,
                                       fuse_tasks=enabled) as run:
                        run.start()
                        results.append(run.result())
                    dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
                    self.assertEqual("(FusedPhaseCorrection)" in dot, enabled)
                    self.assertEqual(r'phase_widen\n{' in dot, not enabled or shared == "input")
                    if output_cf16:
                        self.assertEqual(r'phase_narrow\n{' in dot, True)
                        self.assertEqual(r'\"output_cf16\": true' in dot, enabled and shared is None)
                for expected, actual in zip(*results, strict=True):
                    np.testing.assert_allclose(actual, expected, rtol=1e-3,
                                               atol=2e-6 * np.max(np.abs(expected)))

    def test_tiled_fft_fusion_matches_primitives(self):
        from holography_demo.aberration_ops import subaperture_fresnel

        def trace_tiles(path, win_h, win_w):
            field = hf.sources.holofile(path, batch_size=2, loop=False).to("device")
            real = field.astype(hf.float32)
            return tuple(
                hf.sinks.numpy(subaperture_fresnel(
                    value, 851e-9, 20e-6, 20e-6, 0.49, win_h, win_w, win_h, win_w
                ))
                for value in (real, real.astype(hf.float16), real * (1 + 0.5j))
            )

        for height, width, win_h, win_w in ((16, 21, 5, 6), (320, 512, 64, 102),
                                             (5, 263, 2, 131)):
            with self.subTest(tile=(win_h, win_w)):
                path = self.root / f"tiles_{width}.holo"
                write_holo(path, frames=4, width=width, height=height)
                graph = hf.trace(trace_tiles, path, win_h, win_w)
                results = []
                for enabled in (False, True):
                    with graph.compile(log_dir=self.root / "tiles", fuse_tasks=enabled) as run:
                        run.start()
                        results.append(run.result())
                    dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
                    self.assertEqual(dot.count("tiled cuFFT callbacks"), 3 if enabled else 0)
                for expected, actual in zip(*results, strict=True):
                    np.testing.assert_allclose(actual, expected, rtol=2e-4,
                                               atol=2e-6 * np.max(np.abs(expected)))

    def test_tiled_fft_fusion_leaves_shared_pack_available(self):
        from holography_demo.propagation import quadratic_lens

        def trace_tiles():
            field = hf.sources.holofile(self.root / "input.holo", batch_size=5, loop=False)
            field = field.to("device").astype(hf.float32)
            phased = field * quadratic_lens(20, 20, 851e-9, 20e-6, 20e-6, 0.49)
            tiles = phased.reshape((5, 4, 5, 4, 5), copy=False).transpose(0, 1, 3, 2, 4)
            packed = tiles.reshape(tiles.shape, copy=True)
            return hf.sinks.numpy(hf.abs(hf.fft.fft2(packed))), hf.sinks.numpy(packed)

        with hf.trace(trace_tiles).compile(log_dir=self.root / "shared_tiles") as run:
            run.start()
            magnitude, packed = run.result()
        dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
        self.assertNotIn("tiled cuFFT callbacks", dot)
        np.testing.assert_allclose(magnitude, np.abs(np.fft.fft2(packed)), rtol=2e-4,
                                   atol=2e-6 * np.max(magnitude))

    def test_decomposed_normalization_matches_native(self):
        from holography_demo.aberration_ops import normalize

        def compare():
            image = hf.sources.holofile(self.root / "input.holo", batch_size=5, loop=False)
            image = image.to("device").astype(hf.float32).reshape((5, 2, 4, 5, 10))
            return tuple(
                hf.sinks.numpy(result)
                for scale in (0, 1, 1e-10)
                for result in (
                    hf.normalize(image * scale, axes=(-2, -1), lo=-2, hi=3),
                    normalize(image * scale, axes=(-2, -1), lo=-2, hi=3),
                )
            )

        with hf.trace(compare).compile() as run:
            run.start()
            results = run.result()
        np.testing.assert_array_equal(results[1], np.full((35, 2, 4, 5, 10), -2))
        for reference, result in zip(results[::2], results[1::2], strict=True):
            np.testing.assert_allclose(result, reference, rtol=1e-6, atol=1e-6)

    def test_decomposed_aberration_in_both_slope_modes(self):
        from holography_demo.pipeline import pipeline

        for mode in ("single_reference", "full_pairwise"):
            with self.subTest(mode=mode):
                config = self.config(
                    aberration={"enabled": True, "slope_mode": mode, "zernike_modes": [6, 4, 5]},
                    postprocessing={"average_window": 3},
                    viewer={"enabled": True, "cao_diagnostics": True},
                )
                with patch("holography_demo.pipeline.fresnel_diffraction", hf.fresnel_diffraction), \
                        patch.object(hf, "shack_hartmann_slopes", side_effect=AssertionError), \
                        patch.object(hf, "zernike_from_slopes", side_effect=AssertionError):
                    graph = hf.trace(pipeline, config)
                nodes = graph.to_json()["nodes"].values()
                kinds = {node["type"] for node in nodes}
                self.assertTrue({"FFT2", "Exp", "Argmax", "Roll", "Solve"} <= kinds)
                self.assertTrue({"ShackHartmannSlopes", "ZernikeFromSlopes"}.isdisjoint(kinds))
                self.assertTrue({"ShortTimeFresnelDiffraction", "ZernikePhase", "CorrectPhase"}.isdisjoint(kinds))
                self.assertIn("Remainder", kinds)
                self.assertNotIn("Wrap2Pi", kinds)
                self.assertTrue({"Min", "Max", "Subtract", "Divide"} <= kinds)
                self.assertNotIn("Normalize", kinds)
                fit, = (node["params"]["_slope_recipe"] for node in nodes
                        if node["params"].get("_slope_recipe", {}).get("kind") == "ZernikeFromSlopes")
                self.assertEqual(fit["params"]["indexes"], [6, 4, 5])
                with graph.compile(log_dir=self.root / mode, capture=False) as run:
                    run.start()
                    images = run.result()
                    self.assertEqual(run.latency("latency")["matched_outputs"], config.output_count)
                    dot = run.artifacts.compiled_dot
                self.assertEqual(images["xy"].shape, (config.output_count, 20, 20))
                self.assertEqual(images["coefficients"].shape, (config.temporal_count, 3))
                for name in ("phase", "shack_hartmann"):
                    self.assertEqual(images[name].shape, (config.temporal_count, 20, 20))
                report = dot.read_text(encoding="utf-8")
                self.assertIn("(FusedShackHartmannSlopes)", report)
                self.assertIn("(FusedZernikeFromSlopes)", report)
                self.assertGreaterEqual(report.count("\\n(Exp)\\nConstant (runs once per scheduler)"), 1)
                self.assertGreaterEqual(report.count("\\n(Square)\\nConstant (runs once per scheduler)"), 4)

    def test_decomposed_fresnel_matches_fused_magnitude(self):
        from holography_demo.propagation import fresnel_diffraction_decomposed

        def compare(path, complex_input, distance, shared):
            field = hf.sources.holofile(path, batch_size=2, loop=False).to("device")
            field = field.astype(hf.float32)
            if complex_input:
                field = hf.multiply(field, hf.asarray(1 + 0.5j))
            field = field.reshape((1, *field.shape), copy=False)
            args = (field, 851e-9, 20e-6, 20e-6, distance)
            if shared:
                from holography_demo.propagation import quadratic_lens
                spectrum = hf.fft.fft2(field * quadratic_lens(*field.shape[-2:], *args[1:]))
                return hf.sinks.numpy(hf.abs(spectrum)), hf.sinks.numpy(spectrum)
            return (
                hf.sinks.numpy(hf.fresnel_diffraction(*args, output_magnitude=True)),
                hf.sinks.numpy(fresnel_diffraction_decomposed(*args, output_magnitude=True)),
            )

        for width, height, complex_input, distance in (
            (20, 20, False, 0.49),
            (21, 16, True, -0.49),
            (16, 21, False, -0.49),
        ):
            with self.subTest(width=width, height=height, complex_input=complex_input):
                path = self.root / "fresnel.holo"
                write_holo(path, frames=4, width=width, height=height)
                graph = hf.trace(compare, path, complex_input, distance, False)
                self.assertIn("FFT2", {node["type"] for node in graph.to_json()["nodes"].values()})
                for enabled in (True, False):
                    with graph.compile(self.root / "fft32", fuse_tasks=enabled) as run:
                        run.start()
                        fused, decomposed = run.result()
                        dot = run.artifacts.compiled_dot
                    self.assertEqual("(FusedFFT2)" in dot.read_text(encoding="utf-8"), enabled)
                    self.assertEqual(decomposed.shape, (2, 2, height, width))
                    self.assertEqual(decomposed.dtype, np.float32)
                    np.testing.assert_allclose(decomposed, fused, rtol=2e-4,
                                               atol=2e-6 * fused.max())

        graph = hf.trace(compare, path, False, .49, True)
        with graph.compile(self.root / "shared_fft", fuse_tasks=False) as run:
            run.start()
            _, reference_fft = run.result()
        with graph.compile(self.root / "shared_fft") as run:
            run.start()
            actual, raw_fft = run.result()
            dot = run.artifacts.compiled_dot
        report = dot.read_text(encoding="utf-8")
        self.assertIn("(FusedFFT2)", report)
        self.assertIn("(Abs)", report)
        np.testing.assert_allclose(raw_fft, reference_fft, rtol=2e-4,
                                   atol=2e-6 * np.abs(reference_fft).max())
        np.testing.assert_allclose(actual, np.abs(raw_fft), rtol=2e-4)

    def test_demo_with_decomposed_fresnel(self):
        from holography_demo.pipeline import pipeline
        from holography_demo.propagation import fresnel_diffraction_decomposed

        config = self.config(viewer={"enabled": True})
        with patch("holography_demo.pipeline.fresnel_diffraction", fresnel_diffraction_decomposed):
            graph = hf.trace(pipeline, config)
        spec = graph.to_json()
        nodes = spec["nodes"]
        kinds = {node["type"] for node in nodes.values()}
        self.assertTrue({"Arange", "Meshgrid", "Exp", "FFT2", "Abs"} <= kinds)
        self.assertNotIn("FresnelDiffraction", kinds)
        with graph.compile(log_dir=self.root / "decomposed_graph", fuse_tasks=False) as run:
            run.start()
            self.assertEqual(run.result().shape, (config.output_count, 20, 20))
            dot = run.artifacts.compiled_dot

        labels = dot.read_text(encoding="utf-8").splitlines()
        lens, = (name for name, node in nodes.items() if node["type"] == "Exp")
        field_multiply, = (edge["to"] for edge in spec["edges"] if edge["from"] == lens)
        marker = "Constant (runs once per scheduler)"
        for name, node in nodes.items():
            kind = node["type"]
            if kind in {"Arange", "Meshgrid", "Exp", "FFT2", "Abs"} or name == field_multiply:
                label, = (line for line in labels if f'label="{name}\\n' in line)
                self.assertIn(f"\\n({kind})\\n", label)
                self.assertEqual(marker in label, kind in {"Arange", "Meshgrid", "Exp"}, name)

    def write_fp16_fixture(self, frames):
        import struct

        width, height = 512, 320
        size = frames * width * height
        header = struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 8, width, height, frames,
                             size, 0, bytes(35))
        with (self.root / "fp16.holo").open("wb") as fixture:
            fixture.write(header)
            fixture.truncate(len(header) + size)

    def test_fp16_demo_traces_decomposed_pipeline(self):
        from dataclasses import replace
        from holography_demo.pipeline import pipeline

        self.write_fp16_fixture(128)
        config = self.config(
            input={"path": "fp16.holo", "mode": "looping", "load_kind": "cpu_cached",
                   "batch_size": 32},
            time={"precision": "fp16", "window_frames": 32, "component_end": 16},
            postprocessing={"average_window": 64},
        )
        nodes = hf.trace(pipeline, config).to_json()["nodes"].values()
        by_type = {node["type"]: node["params"] for node in nodes}
        self.assertNotIn("Pca", by_type)
        queue = by_type["MultiReaderBatchQueue"]
        self.assertEqual((queue["reader_count"], queue["output_stride"]), (2, 128))
        self.assertEqual(sum(node["type"] == "Matmul" for node in nodes), 2)
        self.assertEqual(by_type["Eigh"]["uplo"], "U")
        self.assertNotIn("PcaProjection", by_type)
        self.assertTrue(by_type["FFT2"]["prefer_fp16"])
        self.assertEqual(by_type["DualReaderBatchQueue"]["window_size"], 64)
        self.assertEqual(by_type["Memcpy"]["target"], "Device")

        filtered = replace(config, spatial_filter={**config.spatial_filter, "enabled": True})
        corrected = replace(
            filtered, aberration={**filtered.aberration, "enabled": True}, correction_window=64
        )
        for settings, sm120 in ((filtered, True), (corrected, True), (corrected, False)):
            with self.subTest(aberration=settings.aberration["enabled"], sm120=sm120):
                with patch("holoflow._native.supports_sm120", return_value=sm120):
                    nodes = hf.trace(pipeline, settings).to_json()["nodes"].values()
                by_type = {node["type"]: node["params"] for node in nodes}
                filter_params, = (n["params"]["_slope_recipe"]["params"] for n in nodes
                                  if n["params"].get("_slope_recipe", {}).get("kind") == "Filter2D")
                self.assertTrue(filter_params["normalize"])
                self.assertEqual(filter_params["use_fused_f16"], sm120)
                self.assertEqual(any(node["type"] == "FFT2" and node["params"].get("prefer_fp16")
                                     for node in nodes), sm120 or not settings.aberration["enabled"])
                if settings.aberration["enabled"]:
                    fused_kinds = {"ShortTimeFresnelDiffraction", "ZernikePhase", "CorrectPhase"}
                    self.assertTrue(fused_kinds.isdisjoint(by_type))
                    self.assertIn("Exp", by_type)
                    self.assertEqual(any(node["type"] == "Conversion" and node["params"]["target"] == "CF16"
                                         for node in nodes), sm120)

    def test_fp16_finite_aberration_output_counts(self):
        from holography_demo.pipeline import pipeline

        self.write_fp16_fixture(128)
        config = self.config(
            input={"path": "fp16.holo", "batch_size": 32, "end_frame": 128},
            time={"precision": "fp16", "window_frames": 32, "component_end": 4},
            aberration={"enabled": True},
            postprocessing={"average_window": 2},
            viewer={"enabled": True, "cao_diagnostics": True},
        )
        with hf.trace(pipeline, config).compile(log_dir=self.root / "fp16_tiles", capture=False) as run:
            run.start()
            outputs = run.result()
            self.assertTrue(run.completed())
        dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
        self.assertIn("tiled cuFFT callbacks", dot)
        if hf._native.supports_sm120():
            self.assertIn("SM120 cuFFTDx", dot)
        self.assertEqual(outputs["xy"].shape, (2, 320, 512))
        self.assertEqual(outputs["coefficients"].shape, (4, 3))
        self.assertEqual(outputs["phase"].shape, (4, 320, 512))
        self.assertEqual(outputs["shack_hartmann"].shape, (4, 320, 510))

        from dataclasses import replace

        headless = replace(config, viewer={**config.viewer, "enabled": False, "cao_diagnostics": False})
        with hf.trace(pipeline, headless).compile(log_dir=self.root / "fp16_phase", capture=False) as run:
            run.start()
            run.wait()
            self.assertTrue(run.completed())
        dot = run.artifacts.compiled_dot.read_text(encoding="utf-8")
        self.assertIn("(FusedPhaseCorrection)", dot)
        self.assertIn("tiled cuFFT callbacks", dot)
        self.assertIn(r'\"target\": \"F32\"', dot)
        if hf._native.supports_sm120():
            self.assertIn("SM120 cuFFTDx", dot)
            self.assertIn(r'\"output_cf16\": true', dot)
            self.assertNotIn(r'\"target\": \"CF16\"', dot)

    def test_fused_matmul_returns_full_gram(self):
        self.write_fp16_fixture(32)

        def graph(shared, smaller):
            x = hf.sources.holofile(self.root / "fp16.holo", batch_size=32, loop=False)
            x = x.to("device").reshape((1, 32, 320 * 512), copy=False)
            x = x.astype(hf.float32, node_id="gram_cast")
            a = x[:, :, :1024] if smaller else x
            gram = hf.sinks.numpy(a @ a.transpose(0, 2, 1))
            return (gram, hf.sinks.numpy(x[:, :1, :1])) if shared else gram

        outputs = []
        for fuse_tasks, shared, smaller, cooperative_only in (
            (False, False, False, False), (True, False, False, False),
            (True, True, False, False), (True, False, True, False),
            (True, False, False, True),
        ):
            with self.subTest(fuse_tasks=fuse_tasks, shared=shared, smaller=smaller,
                              cooperative_only=cooperative_only):
                with hf.trace(graph, shared, smaller).compile(
                    self.root / "gram", fuse_tasks=fuse_tasks,
                    cooperative_fusion=cooperative_only, fuse_specialized_tasks=not cooperative_only,
                ) as run:
                    run.start()
                    result = run.result()
                    matrix = result[0] if shared else result
                    if not smaller:
                        outputs.append(matrix)
                compiled = run.artifacts.compiled_dot.read_text(encoding="utf-8")
                fused = fuse_tasks and not smaller and not cooperative_only
                self.assertEqual("FusedMatmul" in compiled, fused)
                self.assertEqual("gram_cast" in compiled, shared or not fused)
                np.testing.assert_allclose(matrix, matrix.transpose(0, 2, 1), rtol=2e-5)
        for actual in outputs[1:]:
            np.testing.assert_allclose(actual, outputs[0], rtol=2e-5)

    def test_fp16_finite_playback_drains_and_trims_complete_windows(self):
        from holography_demo.pipeline import pipeline

        self.write_fp16_fixture(224)
        for remainder, load_kind in enumerate(("live", "cpu_cached", "gpu_cached"), 1):
            with self.subTest(load_kind=load_kind):
                with self.assertWarnsRegex(UserWarning, f"dropped {remainder} .*{remainder * 32} frames") as warning:
                    config = self.config(
                        input={"path": "fp16.holo", "load_kind": load_kind, "batch_size": 32,
                               "end_frame": 128 + 32 * remainder, "tail": "error"},
                        time={"precision": "fp16", "window_frames": 32, "component_end": 4},
                        viewer={"enabled": True},
                    )
                self.assertEqual(len(warning.warnings), 1)
                self.assertEqual(config.input["end_frame"], 128)
                self.assertEqual((config.temporal_count, config.output_count), (4, 4))
                outputs = []
                for fuse_tasks in (False, True):
                    with hf.trace(pipeline, config).compile(
                        log_dir=self.root / "matmul", fuse_tasks=fuse_tasks,
                    ) as run:
                        run.start()
                        outputs.append(run.result())
                        self.assertEqual(outputs[-1].shape, (4, 320, 512))
                        self.assertTrue(run.completed())
                    compiled = run.artifacts.compiled_dot.read_text(encoding="utf-8")
                    self.assertEqual("FusedMatmul" in compiled, fuse_tasks)
                    for name in ("pca_gram_cast", "pca_vector_cast", "pca_input_cast"):
                        self.assertEqual(name in compiled, not fuse_tasks)
                np.testing.assert_allclose(*outputs, rtol=1e-2, atol=2e-3)

    def test_fp16_fresnel_fuses_and_matches_coarse(self):
        if not hf._native.supports_sm120():
            self.skipTest("Requires SM120")
        from holography_demo.propagation import quadratic_lens

        self.write_fp16_fixture(128)
        args = (8.51e-7, 2e-5, 2e-5, .49)

        def graph(complex_input):
            frames = hf.sources.holofile(self.root / "fp16.holo", batch_size=4, loop=False,
                                         end_frame=8).to("device")
            value = (frames.astype(hf.float32) + 32768).astype(hf.float16)
            if complex_input:
                value = (value.astype(hf.float32) * hf.asarray(1 + .25j)).astype(hf.DType.complex32)
            lens = quadratic_lens(320, 512, *args)
            spectrum = hf.fft.fft2(value.astype(hf.complex64 if complex_input else hf.float32) * lens,
                                   prefer_fp16=True)
            magnitude = hf.mean(hf.abs(spectrum), axis=-3, keepdims=not complex_input)
            coarse = hf.fresnel_diffraction(
                value, *args, output_magnitude=True, use_fused_f16=True, reduce_magnitude=True
            )
            if complex_input:
                coarse = coarse.reshape(coarse.shape[1:])
            return hf.sinks.numpy(magnitude), hf.sinks.numpy(coarse)

        for complex_input in (False, True):
            traced = hf.trace(graph, complex_input)
            for enabled in (True, False):
                with self.subTest(complex=complex_input, fusion=enabled):
                    with traced.compile(self.root / "fft_fusion", fuse_tasks=enabled) as run:
                        run.start()
                        actual, coarse = run.result()
                        compiled = run.artifacts.compiled_dot
                    self.assertEqual("(FusedFFT2)" in compiled.read_text(encoding="utf-8"), enabled)
                    self.assertTrue(np.isfinite(actual).all())
                    relative_error = np.linalg.norm(actual - coarse) / np.linalg.norm(coarse)
                    self.assertLess(relative_error, .01)

    def test_fp16_finite_playback_requires_one_group(self):
        self.write_fp16_fixture(96)
        with self.assertRaisesRegex(ValueError, "requires at least four PCA windows"):
            self.config(input={"path": "fp16.holo", "batch_size": 32},
                        time={"precision": "fp16", "window_frames": 32, "component_end": 4})

    def test_looping_cli_reports_summary(self):
        from holography_demo.cli import run_demo

        config = self.config(input={"mode": "looping", "load_kind": "gpu_cached",
                                    "max_fps": 320, "duration_seconds": 0.2},
                             time={"method": "none"}, space={"method": "none"})
        with redirect_stdout(StringIO()) as capture:
            self.assertIsNone(run_demo(config))
        self.assertRegex(capture.getvalue(), r"Latency: [1-9][0-9,]* matched, 0 unmatched")
        self.assertIn("Trace-to-drain wall time", capture.getvalue())
        self.assertFalse((self.root / "logs").exists())

    def test_cli_exports_perfetto_when_enabled(self):
        from holoflow import _native
        from holography_demo.cli import run_demo

        if not _native.perfetto_available():
            self.skipTest("Perfetto support is disabled")
        config = self.config(
            time={"method": "none"}, space={"method": "none"},
            graph={"enabled": True, "perfetto": True, "log_dir": "traces",
                   "open_browser": False},
        )
        with patch("holography_demo.graph.shutil.which", return_value=None), \
                redirect_stdout(StringIO()) as output:
            run_demo(config)
        trace, = (self.root / "traces").glob("*/trace_events.perfetto-trace")
        self.assertGreater(trace.stat().st_size, 0)
        self.assertIn(str(trace.resolve()), output.getvalue())

    def test_compiled_graph_report_with_viewer_and_without_graphviz(self):
        from holography_demo.cli import run_demo

        config = self.config(time={"method": "none"}, space={"method": "none"},
                             viewer={"enabled": True},
                             graph={"enabled": True, "log_dir": "reports", "open_browser": False})
        with patch("holography_demo.graph.shutil.which", return_value=None), \
                patch("holography_demo.graph.webbrowser.open") as browser, \
                redirect_stdout(StringIO()) as output:
            images = run_demo(config)
        self.assertEqual(images.shape, (32, 20, 20))
        browser.assert_not_called()
        dot, = (self.root / "reports").glob("*/compilation_success.dot")
        self.assertIn("cluster_section_", dot.read_text(encoding="utf-8"))
        self.assertFalse(dot.with_name("trace_events.perfetto-trace").exists())
        report = dot.with_name("compiled_graph.html").read_text(encoding="utf-8")
        self.assertIn("Copy DOT", report)
        self.assertIn("Graphviz rendering is unavailable", report)
        self.assertIn("cluster_section_", report)
        self.assertIn(str(dot.resolve()), output.getvalue())
        descriptor = dot.with_name("descriptor.dot")
        report = dot.with_name("descriptor_graph.html").read_text(encoding="utf-8")
        self.assertIn("Declarative Holoflow graph", report)
        self.assertIn('href="descriptor.dot"', report)
        self.assertIn("Copy DOT", report)
        self.assertIn(str(descriptor.resolve()), output.getvalue())

        config = replace(config, graph=replace(config.graph, open_browser=True))
        with patch("holography_demo.graph.shutil.which", return_value=None), \
                patch("holography_demo.graph.webbrowser.open", return_value=True) as browser, \
                redirect_stdout(StringIO()):
            run_demo(config)
        self.assertEqual(browser.call_count, 2)
        self.assertTrue(browser.call_args_list[0].args[0].endswith("/compiled_graph.html"))
        self.assertTrue(browser.call_args_list[1].args[0].endswith("/descriptor_graph.html"))
        self.assertTrue(all(call.kwargs == {"new": 2} for call in browser.call_args_list))

        with patch("holography_demo.graph.shutil.which", return_value="dot"), \
                patch("holography_demo.graph.subprocess.run") as render:
            from holography_demo.graph import write_graph_report

            full_dot = descriptor.read_bytes()
            self.assertIn(b"batch_size", full_dot)
            report_path = write_graph_report(descriptor, descriptor=True)
            preview = render.call_args.kwargs["input"]
            self.assertIn(b"Holofile", preview)
            self.assertNotIn(b"batch_size", preview)
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("batch_size", report)
            self.assertIn('id="zoom-fit"', report)
            self.assertIn('href="descriptor_graph.svg"', report)
            self.assertEqual(full_dot, descriptor.read_bytes())
            compiled = write_graph_report(dot).read_text(encoding="utf-8")
            self.assertIn('id="zoom-in"', compiled)
            self.assertIn('href="compiled_graph.svg"', compiled)


if __name__ == "__main__":
    unittest.main()
