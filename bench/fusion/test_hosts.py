# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Exercise accepted host recipes on the real compiler and resident CUDA graph runner."""

import sys
import unittest
from pathlib import Path

import numpy as np
from compiler_check import check_compiler
from corpus import Graph, generate
from study import add_host_offers, load_gpu
from workload import download, inputs_for, mismatch, prepare, reference


class CooperativeExecutionTest(unittest.TestCase):
    def test_reduction_graph_rebinds_input_and_output(self):
        # A long row crosses a tile boundary. The two graph slots have different winners.
        n = 8201
        x = np.full((2, n), complex(-0., 1), dtype="c8")
        x[:, 4096] = complex(0., -3)
        x[:, -1] = complex(0., 4)
        y = x[:, ::-1].copy()
        y.imag += 1
        for operation, dtype, reference in (("Min", "c8", np.min), ("Max", "c8", np.max),
                                            ("Argmax", "u2", np.argmax)):
            with self.subTest(operation=operation):
                a, b = [self.gpu.upload(t.shape, "CF32", t.tobytes()) for t in (x, y)]
                program = self.gpu.Program()
                out, _ = program.min_schedule(a, x.shape, x.strides, 0, [1], False, "factory", operation)
                program.prepare()
                inputs, outputs = self.gpu.Ring(a, 2, b), self.gpu.Ring(out, 2)
                program.prepare_ring([inputs, outputs])
                for slot, data in enumerate((x, y)):
                    np.testing.assert_array_equal(np.frombuffer(outputs.download(slot), dtype),
                                                  reference(data, axis=1))

    def test_norm_extreme_finite_scales(self):
        x = np.array([[1e30, 2e30], [1e-30, 2e-30], [0., 0.]], dtype="f4")
        buf = self.gpu.upload(x.shape, "F32", x.tobytes())
        for order in (2, 3.5):
            with self.subTest(order=order):
                p = self.gpu.Program()
                out, _ = p.min_schedule(buf, x.shape, x.strides, 0, [1], False, "factory", "Norm",
                                        '{"ord":' + str(order) + '}')
                p.prepare()
                expected = np.linalg.norm(x.astype("f8"), ord=order, axis=1)
                np.testing.assert_allclose(np.frombuffer(out.download(), "f4"), expected,
                                           rtol=2e-6, atol=0)

    def test_min_study_physical_views(self):
        from min_study import Fixture, TYPES, check, input_data

        for dtype, code in TYPES.items():
            item = np.dtype(code).itemsize
            for layout, axes in (("padded", (2,)), ("swapped", (0, 2)), ("step2", (0, 1, 2)),
                                 ("offset", (0, 1, 2))):
                f = Fixture("test", (3, 5, 277), axes, layout)
                data, expected = input_data(f, dtype, 0)
                source = self.gpu.upload([data.size], dtype, data.tobytes())
                strides, offset, _ = f.storage(item)
                for schedule in f.schedules(item):
                    with self.subTest(dtype=dtype, layout=layout, schedule=schedule):
                        program = self.gpu.Program()
                        out, _ = program.min_schedule(source, f.shape, strides, offset, axes, False, schedule)
                        program.prepare()
                        check(out, expected)

    def test_masked_block_strides_and_zero_mean(self):
        from doppler_cases import cases
        case = next(c for c in cases(17) if c["lineage"] == "doppler-masked-mean")
        for height, width in [(3, 5), (16, 16), (19, 47)]:
            yy, xx = np.ogrid[:height, :width]
            inside = ((xx-width/2)/(width/2))**2 + ((yy-height/2)/(height/2))**2 <= 1
            data = np.full((3, height, width), 12, dtype="f4")
            data[0, inside] = np.nan
            data[1, inside] = 0
            data[2, inside] = np.nan
            data[2].flat[np.flatnonzero(inside)[-1]] = 3
            inputs = {"x": self.gpu.upload(data.shape, "F32", data.tobytes())}
            oracle = reference(case["x"], {"x": data})
            for candidate in case["candidates"]:
                with self.subTest(shape=data.shape, backend=candidate["backend"]):
                    program, outputs = prepare(self.gpu, case, candidate, inputs, oracle)
                    result = download(outputs["compensated"])
                    np.testing.assert_array_equal(result, oracle["compensated"])
                    self.assertTrue(np.isnan(result[0]).all())
                    self.assertTrue(np.isposinf(result[1, ~inside]).all())
                    np.testing.assert_array_equal(result[2, ~inside], 4)

    def test_upstream_doppler_schedules(self):
        from doppler_cases import PATTERNS, cases

        seen = set()
        for case in cases(17):
            desc = case["x"]
            pattern, variant = desc["doppler"], desc["variant"]
            seen.add(pattern)
            arrays, logical = inputs_for(desc)
            expected = reference(desc, logical)
            inputs = {}
            for key, array in arrays.items():
                kind = desc["inputs"][key]["dtype"]
                inputs[key] = self.gpu.upload(array.shape, "CF32" if kind == "F64" else kind, array.tobytes())
            for schedule in case["candidates"]:
                with self.subTest(pattern=pattern, variant=variant, backend=schedule["backend"]):
                    program, outputs = prepare(self.gpu, case, schedule, inputs, expected)
                    self.assertEqual(list(outputs), desc["outputs"])
                    for name, buf in outputs.items():
                        got = download(buf, desc["output_dtypes"][name])
                        want = expected[name]
                        self.assertEqual(got.dtype, want.dtype)
                        if want.dtype.kind in "ui" or pattern == "cumulative-frequency":
                            np.testing.assert_array_equal(got, want)
                        else:
                            np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-6)
                    if pattern == "cumulative-frequency":
                        np.testing.assert_array_equal(expected["frequency"].flat[:6],
                                                      [0, 0, (len(arrays["x"])//2)*100, 0, 0, 0])
                    if pattern == "pca-rank":
                        uniform = 26 if variant == "fraction" else 32
                        np.testing.assert_array_equal(expected["rank"][:3], [0, uniform, 1])
                    if pattern == "band-ratio" and variant == "empty-band":
                        self.assertTrue(np.isnan(expected["last"]).all())
                        self.assertFalse(expected["ratio"].any())
                    if pattern == "histogram-stretch":
                        np.testing.assert_array_equal(got[0], arrays["x"][0])
                        np.testing.assert_array_equal(got[2], arrays["x"][2])
                    if pattern == "gaussian-width":
                        np.testing.assert_allclose(got.flat[1], 300 * 2 * np.sqrt(2*np.log(2)), rtol=2e-6)
                        np.testing.assert_array_equal(got.flat[[0,2,3,4]], [0]*4)
                    if pattern == "joint-moments":
                        self.assertEqual(expected["m1"].flat[0], 0)
                    if pattern == "nyquist-score" and variant == "even":
                        self.assertEqual(expected["score"][2], .25)
                        self.assertEqual(expected["rejected"][2], 1)
        self.assertEqual(seen, set(PATTERNS))

    def test_reduction_matrix_outputs(self):
        from reduction_samples import PATTERNS

        for case in generate():
            if case["lineage"] not in {"reduce-" + p for p in PATTERNS}:
                continue
            x = case["x"]
            physical, logical = inputs_for(x)
            a = physical["x"]
            inputs = {"x": self.gpu.upload(a.shape, "F32", a.tobytes())}
            oracle = reference(x, logical)
            expected = {name: oracle[name] for name in x["outputs"]}
            for candidate in case["candidates"]:
                with self.subTest(case=case["lineage"], axis=case["variation"], backend=candidate["backend"]):
                    program, outputs = prepare(self.gpu, case, candidate, inputs, oracle)
                    self.assertEqual(list(outputs), x["outputs"])
                    self.assertIsNone(mismatch({n: download(b) for n, b in outputs.items()},
                                               expected, x["accuracy"], False))

    def test_block_abs_max_includes_every_warp_and_tail(self):
        from reduction_samples import block_abs_max

        # A distinct output for each warp's last lane and for the final partial iteration.
        data = np.zeros((10, 259), dtype="f4")
        for row, col in enumerate([31, 63, 95, 127, 159, 191, 223, 255, 258]):
            data[row, col] = -(row + 1)
        source = self.gpu.upload(data.shape, "F32", data.tobytes())
        program = self.gpu.Program()
        output = block_abs_max(self.gpu, program, source, [-1], (len(data),))
        program.prepare()
        np.testing.assert_array_equal(download(output), np.max(np.abs(data), axis=-1))

    def test_device_stats_finalize_three_scalar_outputs(self):
        for values in ([7], [-8, -4, -1], [1, 3, 5], [-2, 0, 2] * 8193 + [6]):
            data = np.asarray(values, dtype="f4")
            source = self.gpu.upload(data.shape, "F32", data.tobytes())
            program = self.gpu.Program()
            outputs = program.cub_min_max_mean(source)
            program.prepare()
            for output, ref in zip(outputs, (data.min(), data.max(), data.mean()), strict=True):
                actual = download(output)
                self.assertEqual(actual.shape, ())
                np.testing.assert_allclose(actual, ref, rtol=2e-6)

    def test_device_abs_max_uses_magnitude_and_writes_scalar(self):
        for count in (1, 257, 39664):
            values = np.ones(count, dtype="f4")
            values[-1] = -9
            source = self.gpu.upload(values.shape, "F32", values.tobytes())
            for use_iterator in (False, True):
                with self.subTest(count=count, iterator=use_iterator):
                    program = self.gpu.Program()
                    out = program.cub_abs_max(source, use_iterator)
                    program.prepare()
                    actual = download(out)
                    self.assertEqual(actual.shape, ())
                    self.assertEqual(actual.item(), 9.0)

    def test_pctclip_rank_rules_and_output_bytes(self):
        for name in ("lsci", "display"):
            case = next(c for c in generate() if c["lineage"] == "pctclip-" + name)
            x = case["x"]
            # Only the middle column lies in the ellipse. The high outlier in
            # the other column must still be clamped with the pooled bounds.
            a = np.array([[[0, 1, 200], [2, 1, 5]], [[-30, 7, 9], [9, 3, 10]]], dtype="f4")
            p = x["graph"]["nodes"]["clipped"]["params"]
            p.update(min_pct=25.0, max_pct=75.0)
            p["roi"].update(rx=0.1, ry=1.0)
            bounds = np.percentile(a, [25,75]) if name == "lsci" else (1, 3)
            want = np.clip(a, *bounds).astype("f4")
            inputs = {"x": self.gpu.upload(a.shape, "F32", a.tobytes())}
            oracle = reference(x, {"x": a})
            program, out = prepare(self.gpu, case, case["candidates"][0], inputs, oracle)
            np.testing.assert_array_equal(download(out["clipped"]), want)
            if name == "display":
                expected_bytes = np.where(want == 3, 255, np.where(want == 2, 128, 0)).astype("u1")
                np.testing.assert_array_equal(download(out["display"]), expected_bytes)
                for candidate in case["candidates"][1:]:
                    with self.subTest(backend=candidate["backend"]):
                        program, out = prepare(self.gpu, case, candidate, inputs, oracle)
                        np.testing.assert_array_equal(download(out["clipped"]), want)
                        np.testing.assert_array_equal(download(out["display"]), expected_bytes)

    def test_pctclip_u8_only_equal_ranks(self):
        case = self.fixture("pctclip-display", "u8-only")
        x = case["x"]
        a = np.full((2, 5, 7), -3, dtype="f4")
        a[:, 0, 0], a[:, -1, -1] = -100, 100
        inputs = {"x": self.gpu.upload(a.shape, "F32", a.tobytes())}
        oracle = reference(x, {"x": a})
        for candidate in case["candidates"]:
            with self.subTest(backend=candidate["backend"]):
                program, out = prepare(self.gpu, case, candidate, inputs, oracle)
                self.assertEqual(list(out), ["display"])
                np.testing.assert_array_equal(download(out["display"]), np.zeros_like(a, dtype="u1"))

    def test_pctclip_tails_keep_both_ranks_across_partial_blocks(self):
        case = self.fixture("pctclip-display", "base")
        x = case["x"]
        settings = x["graph"]["nodes"]["clipped"]["params"]
        settings["roi"].update(rx=1, ry=1)
        a = (np.arange(2*33*69, dtype="i4") // 7).reshape(2, 33, 69).astype("f4") - 300
        # Put the lowest samples in the short last tile and ties at both bounds.
        a = np.ascontiguousarray(a[::-1, ::-1, ::-1])
        inputs = {"x": self.gpu.upload(a.shape, "F32", a.tobytes())}
        tail = next(c for c in case["candidates"] if c["backend"] == "pctclip-tail-u8")
        for low, high in [(0, 100), (12, 88), (48, 52)]:
            with self.subTest(low=low, high=high):
                settings.update(min_pct=low, max_pct=high)
                oracle = reference(x, {"x": a})
                program, outputs = prepare(self.gpu, case, tail, inputs, oracle)
                for name in x["outputs"]:
                    np.testing.assert_array_equal(download(outputs[name]), oracle[name])

    def test_axis_reduction_prologues_and_epilogues(self):
        from tile_study import fixture, offers, prepare as run_fixture, regions_for

        for kind in ("Mean", "Sum"):
            for axis, keep, placement in [(0, False, "both"), (1, True, "before"),
                                         (-1, False, "after"), (-3, True, "both")]:
                with self.subTest(kind=kind, axis=axis, keep=keep, placement=placement):
                    g = Graph()
                    a = np.arange(21, dtype="f4").reshape(3, 1, 7) - 8
                    v = g.input("x", a.shape, "F32", "signed")
                    values = a
                    if placement != "after":
                        v = g.op("power", "Square", v)
                        values = a*a
                    v = g.op("reduced", kind, v, axis=[axis], keepdims=keep)
                    expected = getattr(values, kind.lower())(axis=axis, keepdims=keep)
                    if placement != "before":
                        v = g.op("post", "Square", v)
                        expected = expected**2
                    x = fixture(g, [v])
                    selected = regions_for(offers(self.gpu, x), "fused")
                    self.assertEqual(selected[0]["recipe"]["absorbed"], list(g.nodes))
                    _, out, paths, _ = run_fixture(self.gpu, x, {"x": a}, selected)
                    self.assertEqual(paths, ["cuda-transform-" + kind.lower()])
                    np.testing.assert_allclose(download(out[v]), expected, rtol=2e-6)

    def test_doppler_power_sum(self):
        from tile_study import fixture, offers, prepare as run_fixture, regions_for

        g = Graph()
        rng = np.random.default_rng(42)
        spectrum = (rng.standard_normal((7, 9, 13)) + 1j*rng.standard_normal((7, 9, 13))).astype("c8")
        x = g.input("spectrum", spectrum.shape, "CF32", "complex")
        power = g.op("power", "Square", g.op("amplitude", "Abs", x))
        moment = g.op("moment", "Sum", power, axis=[-3], keepdims=True)
        graph = fixture(g, [moment])
        chosen = regions_for(offers(self.gpu, graph), "fused")
        self.assertEqual(chosen[0]["recipe"]["absorbed"], ["amplitude", "power", "moment"])
        _, out, paths, _ = run_fixture(self.gpu, graph, {x: spectrum}, chosen)
        self.assertEqual(paths, ["cuda-transform-sum"])
        np.testing.assert_allclose(download(out[moment]), (abs(spectrum.astype("c16"))**2).sum(0, keepdims=True),
                                   atol=1e-6, rtol=2e-6)

    def test_clipped_moment_tiles(self):
        from tile_study import clipped, offers, prepare as run_fixture, reference, regions_for

        rng = np.random.default_rng(42)
        for h, w, width, pattern in [(1, 1, 5, "zero"), (1, 7, 3, "max"),
                                     (7, 1, 5, "corner"), (3, 7, 5, "near"),
                                     (33, 65, 3, "checker"), (33, 65, 5, "seam"),
                                     (17, 35, 5, "random")]:
            with self.subTest(shape=(h, w), width=width, pattern=pattern):
                a = np.zeros((16, h, w), dtype="u1")
                if pattern in ("max", "near"):
                    a.fill(255)
                    if pattern == "near":
                        a[0, 0, 0] = 254
                elif pattern == "corner":
                    a[0, -1, 0] = 255
                elif pattern == "checker":
                    a[:] = 255*(np.indices((h, w)).sum(0) % 2)
                elif pattern == "seam":
                    a[:, 15:17, 31:33] = 231
                elif pattern == "random":
                    a[:] = rng.integers(0, 256, a.shape, dtype="u1")
                x, arrays = clipped(a, width)
                ref = reference(a, width, "clipped")[0]
                direct = self.gpu.Program()
                raw = self.gpu.upload(list(a.shape), "U8", a.tobytes())
                direct_out = direct.direct_contrast(raw, width)
                direct.prepare()
                tolerance = 4e-4 if pattern == "near" else 3e-6
                np.testing.assert_allclose(download(direct_out), ref, rtol=3e-6, atol=tolerance)
                rows = offers(self.gpu, x)
                for mode in ("primitive", "fused", "materialized"):
                    _, outputs, paths, _ = run_fixture(self.gpu, x, arrays, regions_for(rows, mode))
                    if mode == "fused":
                        self.assertEqual(paths, ["cuda-temporal-box"])
                    if mode == "materialized":
                        self.assertEqual(paths, ["cuda-paired-reduction", "cuda-box"])
                    np.testing.assert_allclose(download(outputs["contrast"]), ref, rtol=3e-6,
                                               atol=tolerance)

    def test_clipped_integer_spatial_moments_and_counts(self):
        from tile_study import clipped, offers, prepare as run_fixture, regions_for

        # Every sum of squares in this fixture fits in the exact F32 integer range.
        a = np.random.default_rng(16).integers(0, 64, (16, 3, 7), dtype="u1")
        x, inputs = clipped(a)
        x["outputs"] = ["qx", "sx", "contrast"]
        _, out, paths, _ = run_fixture(self.gpu, x, inputs, regions_for(offers(self.gpu, x), "fused"))
        self.assertEqual(paths, ["cuda-temporal-box"])
        q, s = download(out["qx"]), download(out["sx"])
        for y, col in np.ndindex(a.shape[1:]):
            block = a[:, max(0, y-2):y+3, max(0, col-2):col+3].astype("uint64")
            self.assertEqual(inputs["counts"][y, col], block.size)
            self.assertEqual(s[y, col], block.sum())
            self.assertEqual(q[y, col], (block*block).sum())

    def test_cache_sensitive_schedule_on_measured_target(self):
        from tile_study import clipped, offers, regions_for

        device = self.gpu.target()
        if (device["sm"], device["l2_bytes"]) != (120, 96 * 1024**2):
            self.skipTest("Schedule crossover measured on SM120 with 96 MiB L2")
        for h, w, expect in [(1080, 1920, "materialized"), (2160, 3840, "tiled")]:
            x, _ = clipped(np.zeros((16, 1, 1), dtype="u1"))
            descriptors = Graph()
            for name, d in x["inputs"].items():
                shape = (16, h, w) if name == "raw" else (h, w)
                descriptors.input(name, shape, d["dtype"], d["values"])
            x["inputs"] = descriptors.inputs
            rows = offers(self.gpu, x)
            selected = regions_for(rows, "fused")
            self.assertEqual({tuple(r["recipe"]["absorbed"]) for r in selected},
                             {tuple(r["recipe"]["absorbed"]) for r in regions_for(rows, expect)})

    def test_compiled_clipped_graph_keeps_output_order(self):
        import struct
        from tempfile import TemporaryDirectory
        import holoflow as hf
        from holoflow._graph import _legacy_operations, operation
        from tile_study import clipped, reference
        from workload import operands, topological

        a = np.random.default_rng(16).integers(0, 256, (16, 11, 13), dtype="u1")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "frames.holo"
            path.write_bytes(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 8, 13, 11, 16, a.nbytes,
                                         0, bytes(35)) + a.tobytes())
            for observed in (False, True):
                x, arrays = clipped(a, observe=observed)

                def pipeline():
                    values = {k: hf.asarray(v) for k, v in arrays.items() if k != "raw"}
                    values["raw"] = hf.sources.holofile(path, batch_size=16, loop=False).to("device")
                    for name in topological(x):
                        node = x["graph"]["nodes"][name]
                        values[name] = operation(node["type"], tuple(values[k] for k in operands(x, name)),
                                                 node["params"], node_id=name)
                    return tuple(hf.sinks.numpy(values[n], length=11) for n in x["outputs"])

                with _legacy_operations():
                    trace = hf.trace(pipeline)
                for fused in (False, True):
                    with trace.compile(capture=False, fuse_tasks=fused, cooperative_fusion=True) as run:
                        paths = run.cooperative_paths.values()
                        self.assertEqual("cuda-temporal-box" in paths, fused and not observed)
                        self.assertEqual("cuda-paired-reduction" in paths, fused and observed)
                        run.start()
                        outputs = run.result()
                    self.assertEqual(len(outputs), len(x["outputs"]))
                    for got, want in zip(outputs, reference(a, 5, "clipped")[:len(outputs)], strict=True):
                        np.testing.assert_allclose(got, want, atol=3e-6, rtol=3e-6)

    def test_observed_moments_and_layout_rejections(self):
        from tile_study import clipped, offers, prepare as run_fixture, regions_for

        a = np.random.default_rng(7).integers(0, 256, (16, 3, 7), dtype="u1")
        x, arrays = clipped(a, observe=True)
        rows = offers(self.gpu, x)
        self.assertTrue(any("materialization" in r["rejection"] for r in rows))
        _, out, paths, _ = run_fixture(self.gpu, x, arrays, regions_for(rows, "fused"))
        self.assertEqual(list(out), ["contrast", "second", "first"])
        self.assertIn("cuda-paired-reduction", paths)
        self.assertNotIn("cuda-temporal-box", paths)
        wide = a.astype("uint64")
        np.testing.assert_array_equal(download(out["first"]), wide.sum(0))
        np.testing.assert_array_equal(download(out["second"]), (wide*wide).sum(0))
        # Divide accepts a strided count image. A tile must leave that epilogue to the primitive.
        x["inputs"]["counts"]["strides"] = [s * 2 for s in x["inputs"]["counts"]["strides"]]
        self.assertTrue(any("contiguous device inputs" in r["rejection"] for r in offers(self.gpu, x)
                            if r["recipe"]["host"] == "tile" and "counts" in r["inputs"]))
        for mode, origin in [("wrap", 0), ("constant", 1)]:
            for node in x["graph"]["nodes"].values():
                if node["type"] == "Correlate1d":
                    node["params"].update(mode=mode, origin=origin)
            self.assertFalse(any(s.get("phase") == "horizontal" for r in offers(self.gpu, x)
                                 for s in r["recipe"]["stages"]))

    def test_scalar_rms_without_keepdims(self):
        from tile_study import offers, prepare as run_fixture, reference, regions_for, residual

        a = np.arange(63, dtype="f4").reshape(7, 9)
        x, inputs = residual(a)
        x["graph"]["nodes"]["mean"]["params"]["keepdims"] = False
        for mode in ("primitive", "fused"):
            _, out, paths, _ = run_fixture(self.gpu, x, inputs, regions_for(offers(self.gpu, x), mode))
            self.assertEqual(paths, [] if mode == "primitive" else ["cuda-box-partials"])
            value = download(out["rms"])
            self.assertEqual(value.shape, ())
            np.testing.assert_allclose(value, reference(a, 5, "rms")[0].item(), atol=1e-5)

    def test_residual_normalization_waits_for_global_rms(self):
        from tile_study import offers, prepare as run_fixture, reference, regions_for, residual

        a = np.random.default_rng(26).standard_normal((17, 35), dtype="f4")
        x, inputs = residual(a, observe=True)
        x["graph"]["nodes"]["normalized"] = {"type": "Divide", "params": {}}
        for port, source in enumerate(("residual", "rms")):
            x["graph"]["edges"].append({"from": source, "out": 0, "to": "normalized", "in": port})
        x["outputs"] = ["normalized"]
        chosen = regions_for(offers(self.gpu, x), "fused")
        self.assertNotIn("normalized", chosen[0]["recipe"]["absorbed"])
        _, out, paths, _ = run_fixture(self.gpu, x, inputs, chosen)
        self.assertEqual(paths, ["cuda-box-partials"])
        rms, residual_image = reference(a, 5, "rms")
        np.testing.assert_allclose(download(out["normalized"]), residual_image/rms, atol=1e-6, rtol=2e-6)

    def test_tile_setup_falls_back_to_primitives(self):
        import json
        from tile_study import offers, reference, regions_for, residual

        a = np.arange(93, dtype="f4").reshape(3, 31)
        x, _ = residual(a, observe=True)
        (chosen,) = regions_for(offers(self.gpu, x), "fused")
        program = self.gpu.Program()
        field = self.gpu.upload(list(a.shape), "F32", a.tobytes())
        recipe = chosen["recipe"]
        control = self.gpu.Program()
        control.host(json.dumps(recipe), [field])
        self.assertEqual(control.observed_host, "cuda-box-partials")
        # Corrupt only the fused scalar. The primitive remains executable.
        square, = (s for s in recipe["stages"] if s["kind"] == "Square")
        square["kind"] = "UncompilableSquare"
        ports = program.host(json.dumps(recipe), [field])
        self.assertEqual(program.observed_host, "tile-primitive-fallback")
        program.prepare()
        out = {recipe["absorbed"][i]: buf for i, buf in zip(recipe["exports"], ports, strict=True)}
        for name, want in zip(x["outputs"], reference(a, 5, "rms"), strict=True):
            buf = out[name]
            np.testing.assert_allclose(download(buf), want, atol=1e-5, rtol=2e-6)

    def test_rectangular_stencil_and_runtime_weights(self):
        from tile_study import fixture, offers, prepare as run_fixture, regions_for

        a = np.arange(35, dtype="f4").reshape(5, 7)
        a[0, -1] = -21
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                g = Graph()
                image = g.input("image", a.shape, "F32", "signed")
                y = g.op("vertical", "Correlate1d", image, axis=0, origin=0, mode="symmetric",
                         weights=[-.5]*3)
                weights = np.array([1, 2, 0, -1, 3] if dynamic else [.25]*5, dtype="f4")
                inputs = {image: a}
                args = [y]
                settings = {}
                if dynamic:
                    args.append(g.input("weights", weights.shape, "F32", "weights"))
                    inputs["weights"] = weights
                else:
                    settings["weights"] = list(map(float, weights))
                result = g.op("result", "Correlate1d", *args, axis=1, origin=0, mode="symmetric", **settings)
                x = fixture(g, [result])
                chosen = regions_for(offers(self.gpu, x), "fused")
                _, out, paths, _ = run_fixture(self.gpu, x, inputs, chosen)
                self.assertEqual(paths, [] if dynamic else ["cuda-box"])
                padded = np.pad(a.astype("f8"), ((1, 1), (2, 2)), mode="symmetric")
                expected = sum(-.5 * w * padded[i:i+5, j:j+7]
                               for i in range(3) for j, w in enumerate(weights))
                np.testing.assert_array_equal(download(out[result]), expected)

    def test_reflected_residual_rms_and_capture_rebinding(self):
        from tile_study import offers, prepare as run_fixture, reference, regions_for, residual

        rng = np.random.default_rng(26)
        for shape, width in [((1, 1), 5), ((1, 7), 3), ((3, 1), 5), ((33, 65), 5)]:
            a = rng.standard_normal(shape, dtype="f4")
            b = np.zeros_like(a)
            b[-1, -1] = 3
            for observed in (False, True):
                with self.subTest(shape=shape, observed=observed):
                    x, inputs = residual(a, width, observed)
                    rows = offers(self.gpu, x)
                    p, out, paths, bindings = run_fixture(self.gpu, x, inputs, regions_for(rows, "fused"))
                    self.assertEqual(paths, ["cuda-box-partials"])
                    _, materialized, _, _ = run_fixture(self.gpu, x, inputs, [])
                    alt = self.gpu.upload(list(shape), "F32", b.tobytes())
                    rings = {k: self.gpu.Ring(v, 2) for k, v in out.items()}
                    p.prepare_ring([self.gpu.Ring(bindings["image"], 2, alt), *rings.values()])
                    for slot, sample in enumerate((a, b)):
                        for (name, ring), want in zip(rings.items(), reference(sample, width, "rms")):
                            got = np.frombuffer(ring.download(slot), dtype="f4").reshape(want.shape)
                            np.testing.assert_allclose(got, want, atol=1e-6, rtol=1e-5)
                            if slot == 0:
                                np.testing.assert_allclose(download(materialized[name]), want, atol=1e-6, rtol=1e-5)

    def test_pipeline_cooperative_acceptance(self):
        examples = [
            ("xy-moment-0", ["magnitude", "moment"], "cuda-transform-mean"),
            ("registration-phase-multiply", ["product", "fft", "projected"], "cufft2-load-store-callbacks"),
        ]
        for lineage, stages, path in examples:
            with self.subTest(lineage=lineage):
                case = self.fixture(lineage, "base")
                (selected,) = [c for c in case["candidates"] if c.get("host_offer", {}).get("selected")]
                self.assertEqual(selected["host_offer"]["recipe"]["absorbed"], stages)
                x = case["x"]
                _, inputs = inputs_for(x)
                oracle = reference(x, inputs)
                checks = check_compiler(case, inputs, {n: oracle[n] for n in x["outputs"]})
                self.assertEqual(checks["cooperative"]["absorbed"][stages[-1]], stages)
                self.assertEqual(checks["cooperative"]["host_paths"][stages[-1]], path)
                for check in checks.values():
                    self.assertIsNone(check["witness"])

    def test_lsci_paired_moments_dashboard_candidate(self):
        from report import candidate_layout

        case = self.fixture("lsci-paired-moments", "base")
        c3 = case["candidates"][2]
        self.assertTrue(c3["host_offer"]["selected"])
        self.assertEqual(c3["fusion_kinds"], ["Combined reductions"])
        layout = candidate_layout(case, c3)
        for expression in ("first=Mean(x)", "squared=Square(x)", "second=Mean(squared)"):
            self.assertIn(expression, layout)

        x = case["x"]
        physical, logical = inputs_for(x)
        data = physical["x"]
        inputs = {"x": self.gpu.upload(data.shape, x["inputs"]["x"]["dtype"], data.tobytes())}
        oracle = reference(x, logical)
        program, outputs = prepare(self.gpu, case, c3, inputs, oracle)
        self.assertEqual(program.observed_host, "cuda-paired-reduction")
        self.assertEqual(list(outputs), ["first", "second"])
        actual = {name: download(buf) for name, buf in outputs.items()}
        self.assertIsNone(mismatch(actual, {name: oracle[name] for name in outputs}, x["accuracy"], False))

    def test_mean_host_preserves_shared_magnitude_and_rejects_multiple_axes(self):
        for shared, axes, reason in [(True, [-3], "intermediate"), (False, [1, 2], "one reduction axis")]:
            with self.subTest(shared=shared, axes=axes):
                case = next(c for c in generate() if c["lineage"] == "xy-moment-0")
                x = case["x"]
                x["graph"]["nodes"]["moment"]["params"]["axis"] = axes
                if shared:
                    x["outputs"].append("magnitude")
                add_host_offers(self.gpu, case)
                (offer,) = [c["host_offer"] for c in case["candidates"] if "host_offer" in c]
                self.assertFalse(offer["selected"])
                self.assertIn(reason, offer["rejection"])

    def test_inverse_phase_projection_fallback(self):
        case = next(c for c in generate() if c["lineage"] == "registration-phase-multiply")
        x = case["x"]
        x["graph"]["nodes"]["fft"]["params"]["norm"] = "ortho"
        add_host_offers(self.gpu, case)
        pick = next(c for c in case["candidates"] if c.get("host_offer", {}).get("selected"))
        recipe = pick["host_offer"]["recipe"]
        recipe["stages"][recipe["anchor"]]["settings"]["allow_store_callback"] = False
        physical, logical = inputs_for(x)
        buffers = {k: self.gpu.upload(a.shape, x["inputs"][k]["dtype"], a.tobytes())
                   for k, a in physical.items()}
        oracle = reference(x, logical)
        program, outputs = prepare(self.gpu, case, pick, buffers, oracle)
        self.assertEqual(program.observed_host, "fft2-separate-map")
        expected = {"projected": oracle["projected"]}
        self.assertIsNone(mismatch({"projected": download(outputs["projected"])}, expected,
                                   x["accuracy"], False))

    def test_pipeline_fragments_and_native_alternatives(self):
        for case in generate():
            if not case.get("pipeline_sites") or case["lineage"] == "fresnel-diffraction":
                continue
            x = case["x"]
            physical, logical = inputs_for(x)
            oracle = reference(x, logical)
            expected = {k: oracle[k] for k in x["outputs"]}
            inputs = {k: self.gpu.upload(a.shape, x["inputs"][k]["dtype"], a.tobytes())
                      for k, a in physical.items()}
            for candidate in case["candidates"]:
                if candidate["backend"] == "proposed":
                    continue
                with self.subTest(case=case["lineage"], backend=candidate["backend"]):
                    program, outputs = prepare(self.gpu, case, candidate, inputs, oracle)
                    actual = {k: download(buffer) for k, buffer in outputs.items()}
                    self.assertIsNone(mismatch(actual, expected, x["accuracy"], False))

    def fixture(self, lineage, variation):
        case = next(
            c
            for c in generate()
            if (c["lineage"], c["variation"]) == (lineage, variation)
        )
        add_host_offers(self.gpu, case)
        return case

    def test_selected_hosts_compile_and_preserve_published_order(self):
        for lineage, variation in [
            ("fft-host-root", "base"),
            ("fft-host-root", "intermediate"),
            ("reduce-host-sum", "chain"),
            ("reduce-host-sum", "shared"),
        ]:
            with self.subTest(lineage=lineage, variation=variation):
                case = self.fixture(lineage, variation)
                x = case["x"]
                _, inputs = inputs_for(x)
                expected = reference(x, inputs)
                evidence = check_compiler(
                    case, inputs, {n: expected[n] for n in x["outputs"]}
                )
                for mode, check in evidence.items():
                    self.assertIsNone(check["witness"], mode)
                    self.assertFalse(check["missing_selected_hosts"], mode)
                self.assertTrue(evidence["cooperative"]["host_paths"])
                self.assertFalse(evidence["false"]["host_paths"])
                self.assertIn(
                    "CooperativeFusion", evidence["cooperative"]["compiled_markers"]
                )
                self.assertNotIn(
                    "CooperativeFusion", evidence["false"]["compiled_markers"]
                )

    def test_shared_contracts_and_dashboard_port_order(self):
        from report import candidate_layout

        fft = self.fixture("fft-host-root", "base")
        (pick,) = (
            c for c in fft["candidates"] if c.get("host_offer", {}).get("selected")
        )
        self.assertEqual(
            candidate_layout(fft, pick),
            "[FFT → Abs → Sqrt] · host ports fft → 0, root → 1",
        )
        self.assertEqual(fft["x"]["outputs"], ["root", "fft"])

        reduction = self.fixture("reduce-host-sum", "shared")
        for c in reduction["candidates"]:
            if c["backend"] == "host-Sum":
                self.assertEqual(c["eligibility"], "invalid")
                self.assertIn("intermediate", c["reason"])
        (pick,) = (
            c
            for c in reduction["candidates"]
            if c.get("host_offer", {}).get("selected")
        )
        self.assertEqual(pick["backend"], "host-cuda-map")
        self.assertIn("[Abs → Square] [Sum]", candidate_layout(reduction, pick))

    def test_fresnel_input_kinds_and_compiler_paths(self):
        from report import candidate_layout

        for kind in ("u8", "u16", "f32", "cf32", "f16"):
            with self.subTest(kind=kind):
                case = self.fixture("fresnel-diffraction", kind)
                x = case["x"]
                self.assertEqual(x["inputs"]["x"]["shape"], [32, 320, 512])
                self.assertEqual(x["inputs"]["x"]["dtype"], kind.upper())
                manual = next(c for c in case["candidates"] if c["backend"] == "fresnel-manual")
                widen = "[Conversion] " if kind in ("u8", "u16", "f16") else ""
                (selected,) = [c["host_offer"]["recipe"] for c in case["candidates"]
                               if c.get("host_offer", {}).get("selected")]
                self.assertEqual(selected["host"], "FFT2")
                self.assertEqual(selected["absorbed"], (["widen"] if widen else [])
                                 + ["product", "fft", "magnitude"])
                self.assertEqual(selected["exports"], [len(selected["absorbed"]) - 1])
                self.assertEqual(candidate_layout(case, manual), widen + "[FresnelDiffraction]")
                _, inputs = inputs_for(x)
                expected = {"magnitude": reference(x, inputs)["magnitude"]}
                checks = check_compiler(case, inputs, expected)
                self.assertEqual(set(checks), {"decomposed", "cooperative", "compiled", "manual"})
                for mode, check in checks.items():
                    self.assertIsNone(check["witness"], mode)

    def test_fresnel_shared_value_and_nontrailing_broadcast(self):
        case = next(c for c in generate() if c["lineage"] == "fresnel-diffraction"
                    and c["variation"] == "f32")
        x = case["x"]
        x["outputs"].append("product")
        add_host_offers(self.gpu, case)
        offers = [c["host_offer"] for c in case["candidates"] if "host_offer" in c]
        self.assertTrue(any(o["selected"] and o["recipe"]["absorbed"] == ["fft", "magnitude"]
                            for o in offers))
        full = next(o for o in offers if o["recipe"]["absorbed"] == ["product", "fft", "magnitude"])
        self.assertIn("terminal", full["rejection"])

        x["outputs"].remove("product")
        side = Graph()
        side.input("lens", [320, 1], "CF32", "quadratic_lens")
        x["inputs"]["lens"] = side.inputs["lens"]
        case["candidates"] = [c for c in case["candidates"] if "host_offer" not in c]
        add_host_offers(self.gpu, case)
        full = next(c["host_offer"] for c in case["candidates"] if "host_offer" in c
                    and c["host_offer"]["recipe"]["absorbed"] == ["product", "fft", "magnitude"])
        self.assertIn("trailing", full["rejection"])

    def test_fft2_side_operand_rebinding_and_fallback(self):
        # A varying per-column gain and an extra sqrt use the same host contract.
        case = next(c for c in generate() if (c["lineage"], c["variation"])
                    == ("fresnel-diffraction", "f16"))
        small = Graph()
        small.input("x", [2, 8, 16], "F16", "camera")
        small.input("lens", [16], "CF32", "unit_phase")
        x = case["x"]
        x["inputs"] = small.inputs
        x["graph"]["nodes"]["fft"]["params"]["norm"] = "ortho"
        x["graph"]["nodes"]["root"] = {"type": "Sqrt", "params": {}}
        x["graph"]["edges"].append({"from": "magnitude", "out": 0, "to": "root", "in": 0})
        x["outputs"] = ["root"]
        add_host_offers(self.gpu, case)
        pick = next(c for c in case["candidates"] if c.get("host_offer", {}).get("selected"))
        recipe = pick["host_offer"]["recipe"]
        self.assertEqual(recipe["absorbed"], ["widen", "product", "fft", "magnitude", "root"])
        self.assertEqual(pick["host_offer"]["inputs"], ["x", "lens"])
        settings = recipe["stages"][recipe["anchor"]]["settings"]
        frames = [inputs_for({**x, "input_seed": seed})[1] for seed in (17, 18)]
        buffers = [
            {k: self.gpu.upload(v.shape, x["inputs"][k]["dtype"], v.tobytes())
             for k, v in frame.items()} for frame in frames
        ]
        oracles = [reference(x, frame) for frame in frames]
        for callbacks in (True, False):
            settings["allow_store_callback"] = callbacks
            program, outputs = prepare(self.gpu, case, pick, buffers[0], oracles[0])
            self.assertEqual(program.observed_host, "cufft2-load-store-callbacks" if callbacks
                             else "fft2-separate-map")
            inputs = [self.gpu.Ring(buffers[0][k], 2, buffers[1][k]) for k in ("x", "lens")]
            ring = self.gpu.Ring(outputs["root"], 2)
            program.prepare_ring([*inputs, ring])
            for slot, oracle in enumerate(oracles):
                want = oracle["root"]
                got = np.frombuffer(ring.download(slot), dtype=want.dtype).reshape(want.shape)
                np.testing.assert_allclose(got, want, atol=2e-5, rtol=2e-5)

    def test_forced_normalized_fft_fallback(self):
        for lineage, variation, ports in [
            ("fft-host-root", "base", [0, 2]),
            ("fft-power", "ortho", [2]),
        ]:
            with self.subTest(lineage=lineage, variation=variation):
                self.check_fallback(self.fixture(lineage, variation), ports)

    def check_fallback(self, case, ports):
        x = case["x"]
        candidate = next(
            c for c in case["candidates"] if c.get("host_offer", {}).get("selected")
        )
        self.assertEqual(candidate["host_offer"]["recipe"]["exports"], ports)
        candidate["host_offer"]["recipe"]["stages"][0]["settings"][
            "allow_store_callback"
        ] = False
        _, inputs = inputs_for(x)
        oracle = reference(x, inputs)
        buffer = self.gpu.upload(inputs["x"].shape, "CF32", inputs["x"].tobytes())
        program, outputs = prepare(self.gpu, case, candidate, {"x": buffer}, oracle)
        self.assertEqual(program.observed_host, "fft-separate-map")
        for name, result in outputs.items():
            np.testing.assert_allclose(
                download(result), oracle[name], atol=2e-5, rtol=2e-5
            )

        # The second replay has different input and output addresses.
        _, alternate = inputs_for({**x, "input_seed": x["input_seed"] + 1})
        other = self.gpu.upload(alternate["x"].shape, "CF32", alternate["x"].tobytes())
        input_ring = self.gpu.Ring(buffer, 2, other)
        rings = {name: self.gpu.Ring(result, 2) for name, result in outputs.items()}
        program.prepare_ring([input_ring, *rings.values()])
        for slot, frame in enumerate((inputs, alternate)):
            expected = reference(x, frame)
            for name, ring in rings.items():
                target = expected[name]
                actual = np.frombuffer(ring.download(slot), dtype=target.dtype).reshape(
                    target.shape
                )
                np.testing.assert_allclose(actual, target, atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    CooperativeExecutionTest.gpu = load_gpu(Path(sys.argv.pop(1)))
    unittest.main()
