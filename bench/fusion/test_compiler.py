# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Verify compiler pass isolation and resident replay of the emitted task instances."""
import json
import itertools
import math
import sys
from pathlib import Path
import unittest

import numpy as np

import mean_abs
import numpy_pca
import numpy_spectral
import numpy_flatfield
import map_display
from percentile_clip import PercentileClip
from imaging_recipes import PhaseCorrection, Projection
import fresnel_const
import fresnel_mean_abs
import fresnel_recomputed
import fresnel_const_phase
import fresnel_recomputed_phase
import square_abs
from volume import measure
from study import load_gpu


class CompilerTest(unittest.TestCase):
    def test_packed_spatial_pair(self):
        rng = np.random.default_rng(42)
        op = numpy_pca.op
        callback, separate = "cufft-rfft2-irfft2-load", "fft-rfft2-irfft2-separate"
        for scenario, shape, norm, expected in (
            ("batch", (2, 3, 32, 64), "forward", callback),
            ("reverse", (5, 7), "backward", callback),
            ("offset", (5, 7), "forward", callback),
            ("disabled", (3, 15, 17), "ortho", separate),
            ("protected", (2, 12, 16), "forward", separate),
            ("tap", (2, 8, 8), "backward", None),
            ("tap-mask", (2, 8, 8), "backward", None),
            ("scaled-forward", (2, 8, 8), "backward", None),
            ("shorter-inverse", (2, 8, 9), "backward", None),
            ("broadcast-row", (2, 8, 8), "backward", None),
            ("bad-control", (2, 8, 8), "backward", None),
        ):
            with self.subTest(scenario=scenario):
                h, w = shape[-2:]
                frames = [rng.normal(size=shape).astype("f4") for _ in range(2)]
                radius = np.hypot((np.fft.fftfreq(h) * h)[:, None], np.arange(w // 2 + 1))
                if scenario == "broadcast-row":
                    radius = radius[:1]
                weights = [np.exp(-radius**2 / n).astype("f4") for n in (19, 51)]
                if scenario == "shorter-inverse":
                    for weight in weights:
                        weight[:, -1] = 0  # The last column becomes the even inverse's Nyquist bin.
                forward = "ortho" if scenario == "scaled-forward" else "backward"
                inverse_width = w - 1 if scenario == "shorter-inverse" else w
                operands = ("w", "freq") if scenario == "reverse" else ("freq", "w")
                graph = [op("freq", "fft.rfft2", "x", axes=[-2, -1], norm=forward),
                         op("weighted", "multiply", *operands),
                         op("filtered", "fft.irfft2", "weighted", s=[h, inverse_width], axes=[-2, -1],
                            norm=norm, allow_load_callback=scenario != "disabled")]
                if scenario == "bad-control":
                    graph[-1]["settings"]["allow_load_callback"] = 1
                if scenario == "offset":
                    graph[0]["inputs"] = ["image"]
                    graph[:0] = [op("view", "slice", "x", slices=[dict(start=1)]),
                                 op("image", "reshape", "view", shape=list(shape), copy=False)]
                exports = [("filtered", 0)]
                if scenario == "protected":
                    graph.append(op("finite", "isfinite", "filtered"))
                    exports.append(("finite", 0))
                if scenario.startswith("tap"):
                    exports.append(("freq" if scenario == "tap" else "weighted", 0))
                def upload(a):
                    return gpu.upload(a.shape, "F32", a.tobytes())
                raw_frames = ([np.pad(frame.ravel(), (1, 0)) for frame in frames]
                              if scenario == "offset" else frames)
                inputs = {"x": upload(raw_frames[0]), "w": upload(weights[0])}
                p = gpu.Program()
                outputs, raw = p.compiled_outputs(inputs, json.dumps(graph), exports,
                                                  True, True, set(), joint=True)
                pairs = [s.get("backend") for s in json.loads(raw)["stages"]
                         if s["settings"].get("schedule") == "packed_pair"]
                self.assertEqual(pairs, [] if expected is None else [expected])
                p.prepare()
                rings = [gpu.Ring(buf, 2) for buf in outputs]
                p.prepare_ring([gpu.Ring(inputs["x"], 2, upload(raw_frames[1])),
                                gpu.Ring(inputs["w"], 2, upload(weights[1])), *rings])
                for slot, (frame, weight) in enumerate(zip(frames, weights, strict=True)):
                    freq = np.fft.rfft2(frame.astype("f8"), norm=forward)
                    weighted = freq * weight
                    filtered = np.fft.irfft2(weighted, s=(h, inverse_width), axes=(-2, -1), norm=norm)
                    refs = dict(filtered=filtered, freq=freq, weighted=weighted,
                                finite=np.isfinite(filtered))
                    for ring, (name, _) in zip(rings, exports, strict=True):
                        ref = refs[name]
                        dtype = np.uint8 if name == "finite" else "c8" if np.iscomplexobj(ref) else "f4"
                        actual = np.frombuffer(ring.download(slot), dtype).reshape(ref.shape)
                        np.testing.assert_allclose(actual, ref, rtol=2e-5, atol=2e-5 * np.abs(ref).max())

    def test_product_fft_scoped_rounding(self):
        from families import product_fft_cases
        from inventory import stages
        from workload import inputs_for

        op = numpy_pca.op
        case = next(product_fft_cases(sizes=("camera",)))
        x = case["x"]
        inputs = {n: gpu.upload(v.shape, x["inputs"][n]["dtype"], v.tobytes())
                  for n, v in inputs_for(x)[0].items()}
        inputs["one"] = gpu.upload((1,), "F32", np.ones(1, np.float32).tobytes())
        hint = {"_allow_product_fft_rounding": True}
        for variant in ("float", "no-product", "no-divide", "no-select", "byte", "mask", "no-load"):
            with self.subTest(variant=variant):
                graph = stages(case)
                matrix = next(s for s in graph if s["name"] == "matrix")
                matrix["settings"] = {} if variant == "no-product" else hint
                if variant == "no-load":
                    graph[-1]["settings"] = dict(graph[-1]["settings"], allow_load_callback=False)
                graph.extend([
                    op("denom", "abs", "fft"),
                    op("ratio", "divide", "one", "denom", **({} if variant == "no-divide" else hint)),
                    op("value", "where", "denom", "ratio", "denom", **({} if variant == "no-select" else hint)),
                ])
                if variant == "byte":
                    graph.append(op("byte", "astype", "value", target="U8"))
                if variant == "mask":
                    graph.append(op("mask", "greater", "value", "one"))
                p = gpu.Program()
                (output,), raw = p.compiled_outputs(inputs, json.dumps(graph), [(graph[-1]["name"], 0)],
                                                    False, True, set())
                regions = [s for s in json.loads(raw)["stages"] if "algorithm" in s]
                expected = variant == "float" and gpu.target()["sm"] == 86
                path = "cufftdx-product-fft2" if expected else "cuda-u8-projection"
                self.assertEqual([s["backend"] for s in regions], [path])
                self.assertEqual(regions[0]["algorithm"], "FP32 FMA" if expected else "source SGEMM")
                if variant == "float":
                    # Two equal frames cancel exactly. A unit impulse in their
                    # difference has unit magnitude at every Fourier bin.
                    p.prepare()
                    coeff = np.zeros((32, 32), np.float32)
                    coeff[:2, 31] = (1, -1)
                    frames = np.full((32, 320 * 512), 127, np.uint8)
                    inputs["coeff"].overwrite(coeff.tobytes())
                    inputs["weight"].overwrite(np.ones((320, 512), np.complex64).tobytes())
                    for impulse in (0, 1, 0):
                        frames[0, 0] = 127 + impulse
                        inputs["x"].overwrite(frames.tobytes())
                        p.sample(1)
                        actual = np.frombuffer(output.download(), np.float32)
                        np.testing.assert_array_equal(actual, impulse)

    def test_product_fft_keeps_intervening_probe(self):
        from families import product_fft_cases
        from inventory import stages
        from workload import inputs_for

        case = next(product_fft_cases(sizes=("camera",)))
        graph, x = stages(case), case["x"]
        index = next(i for i, stage in enumerate(graph) if stage["name"] == "planes")
        graph[index]["inputs"] = ["probe"]
        graph.insert(index, dict(name="probe", kind="LatencyStart", inputs=["matrix"], settings={}))
        inputs = {n: gpu.upload(v.shape, x["inputs"][n]["dtype"], v.tobytes())
                  for n, v in inputs_for(x)[0].items()}
        p = gpu.Program()
        _, raw = p.compiled_outputs(inputs, json.dumps(graph), [("fft", 0)], True, True, set(), joint=True)
        physical = json.loads(raw)["stages"]
        self.assertIn(("probe", "LatencyStart"), [(s["name"], s["kind"]) for s in physical])
        self.assertNotIn("cufftdx-product-fft2", [s.get("backend") for s in physical])

    def test_product_fft_composition_and_boundaries(self):
        from families import product_fft_cases
        from inventory import stages
        from precision import evaluate_wide
        from workload import inputs_for

        supported = gpu.target()["sm"] == 86
        groups = {"one": 1, "partial-four": 4, "partial-eight": 8, "ortho": 8, "multi-group": 8,
                  "four-windows": 8}
        for case in product_fft_cases(sizes=("camera", "odd", "large")):
            variant = case["variation"]
            if case["size"] != "camera" and variant != "one":
                continue
            with self.subTest(variant=variant, size=case["size"]):
                x = case["x"]
                frames = [inputs_for(dict(x, input_seed=seed))[0] for seed in (17, 18)]
                inputs = {n: gpu.upload(v.shape, x["inputs"][n]["dtype"], v.tobytes())
                          for n, v in frames[0].items()}
                p = gpu.Program()
                outputs, raw = p.compiled_outputs(inputs, json.dumps(stages(case)),
                                                  [(name, 0) for name in x["outputs"]],
                                                  True, True, set(), joint=True)
                regions = [s for s in json.loads(raw)["stages"]
                           if s.get("backend") == "cufftdx-product-fft2"]
                expected = supported and variant in groups and case["size"] != "odd"
                self.assertEqual(len(regions), int(expected))
                if expected:
                    self.assertEqual(regions[0]["settings"]["group"], groups[variant])
                    self.assertEqual(regions[0]["settings"]["estimated_launches"], 2)
                p.prepare()
                if expected:
                    self.assertEqual(p.kernel_count(), 2)
                for frame in frames:
                    for name, array in frame.items():
                        inputs[name].overwrite(array.tobytes())
                    p.sample(1)
                    for out, ref in zip(outputs, evaluate_wide(case, frame).values(), strict=True):
                        dtype = np.float32 if out.dtype == "F32" else np.complex64
                        actual = np.frombuffer(out.download(), dtype).reshape(out.shape)
                        np.testing.assert_allclose(actual, ref, rtol=2e-5, atol=2e-5 * np.abs(ref).max())

    def test_isfinite_rechecks_nonfinite_inputs_on_replay(self):
        op = numpy_pca.op
        x = np.arange(257, dtype=np.float32)
        x[[0, 7, 256]] = np.nan, np.inf, -np.inf
        for copy_input, algebra, fusion in itertools.product((False, True), repeat=3):
            with self.subTest(copy_input=copy_input, algebra=algebra, fusion=fusion):
                graph = ([op("value", "copy", "x"), op("mask", "isfinite", "value")]
                         if copy_input else [op("mask", "isfinite", "x"),
                                             op("value", "astype", "mask", target="F32", strategy="Real")])
                source = gpu.upload(x.shape, "F32", x.tobytes())
                p = gpu.Program()
                outputs, raw = p.compiled_outputs({"x": source}, json.dumps(graph),
                                                   [(graph[-1]["name"], 0)], algebra, fusion, set(),
                                                   joint=algebra and fusion)
                info = json.loads(raw)
                if not fusion:
                    self.assertFalse(info["cooperative_region_selected"])
                elif not copy_input:
                    region, = info["stages"]
                    self.assertEqual(region["backend"], "cuda-map")
                    self.assertEqual(region["settings"]["absorbed"], ["mask", "value"])
                p.prepare()
                for frame in (x, np.roll(x, 101), np.ones_like(x), x):
                    source.overwrite(frame.tobytes())
                    p.sample(1)
                    dtype = np.uint8 if copy_input else np.float32
                    result = np.frombuffer(outputs[0].download(), dtype).reshape(outputs[0].shape)
                    np.testing.assert_array_equal(result, np.isfinite(frame).astype(dtype))

    def test_strided_correlation_halos_and_replay(self):
        rng = np.random.default_rng(42)
        # Cover both tilings, incomplete sectors and rows, repeated reflections,
        # singleton axes, small filters and shared-memory overflow.
        cases = [
            ((2, 37, 43), 1, 281, 7, "symmetric"),
            ((3, 259), -1, 280, -140, "reflect"),
            ((2, 777), -1, 281, 140, "symmetric"),
            ((39, 3, 5), 0, 32, 15, "edge"),
            ((2, 257), 1, 53, -9, "constant"),
            ((35, 7), 0, 73, 2, "wrap"),
            ((2, 1, 7), 1, 37, 0, "reflect"),
            ((2, 35, 9), 1, 1337, 0, "wrap"),
            ((2, 35, 9), 1, 1338, 0, "wrap"),
            ((2, 513), 1, 5889, 0, "wrap"),
            ((4, 17), 1, 5, 0, "constant"),
        ]
        for shape, axis, taps, origin, mode in cases:
            with self.subTest(shape=shape, taps=taps, origin=origin, mode=mode):
                settings = dict(axis=axis, origin=origin, mode=mode, cval=-0.375)
                graph = [numpy_pca.op("w", "slice", "weights", slices=[dict(start=1, step=2)]),
                         dict(name="y", kind="scipy.ndimage.correlate1d",
                              inputs=["x", "w"], settings=settings)]
                inputs = {k: gpu.upload(d, "F32", np.zeros(d, np.float32).tobytes())
                          for k, d in (("x", shape), ("weights", (taps * 2,)))}
                program = gpu.Program()
                out, _ = program.compiled_graph(inputs, json.dumps(graph), True, set())
                program.prepare()
                self.assertEqual(program.kernel_count(), 1)
                for _ in range(2):
                    # Dyadic samples allow exact double intermediates with one
                    # float32 rounding per fused multiply-add.
                    x = rng.integers(-8192, 8192, shape).astype(np.float32) / np.float32(4096)
                    w = rng.integers(-8192, 8192, 2 * taps).astype(np.float32) / np.float32(8192)
                    inputs["x"].overwrite(x.tobytes())
                    inputs["weights"].overwrite(w.tobytes())
                    program.sample(1)
                    actual = np.frombuffer(out.download(), np.float32).reshape(out.shape)
                    pad = [(0, 0)] * x.ndim
                    left = taps // 2 + origin
                    pad[axis] = (left, taps - 1 - left)
                    fill = dict(constant_values=settings["cval"]) if mode == "constant" else {}
                    padded = np.pad(x.astype(np.float64), pad, mode, **fill)
                    windows = np.lib.stride_tricks.sliding_window_view(padded, taps, axis=axis)
                    expected = np.zeros_like(x)
                    for k, coefficient in enumerate(w[1::2]):
                        expected[:] = windows[..., k] * coefficient + expected
                    np.testing.assert_array_equal(actual, expected)

    def test_sibling_maps_compete_with_disjoint_reductions(self):
        op = numpy_pca.op
        x = (np.arange(35 * 67, dtype=np.float32).reshape(35, 67) % 7 - 3) / 2
        for count in (2, 3):
            with self.subTest(count=count):
                branches = ("abs", "square", "floor")[:count]
                maps = [op(kind, kind, "x") for kind in branches]
                # Different reduction domains cannot share the same tree.
                axes = {"abs": [0, 1], "square": [1], "floor": [1]}
                sums = [op("sum_" + kind, "sum", kind, axis=axes[kind], keepdims=True)
                        for kind in branches]
                source = gpu.upload(x.shape, "F32", x.tobytes())
                p = gpu.Program()
                outputs, encoded = p.compiled_outputs(
                    {"x": source}, json.dumps(maps + sums),
                    [(s["name"], 0) for s in sums], True, True, set(), joint=True)
                stages = [s for s in json.loads(encoded)["stages"] if s["kind"] == "CooperativeFusion"]
                self.assertCountEqual([s["settings"]["absorbed"] for s in stages],
                                      [[kind, "sum_" + kind] for kind in branches])
                p.prepare()
                for frame in (x, x + np.float32(0.5)):
                    source.overwrite(frame.tobytes())
                    p.sample(1)
                    for kind, buffer in zip(branches, outputs, strict=True):
                        actual = np.frombuffer(buffer.download(), np.float32).reshape(buffer.shape)
                        expected = getattr(np, kind)(frame).sum(axis=tuple(axes[kind]), keepdims=True)
                        np.testing.assert_array_equal(actual, expected)

    def test_sibling_cover_keeps_independent_components(self):
        op = numpy_pca.op
        x = (np.arange(35 * 67, dtype=np.float32).reshape(35, 67) % 7 - 3) / 2
        sources, graph, exports, expected = {}, [], [], []
        # A conflicting pair and more independent pairs than the single-change
        # search budget. Putting disjoint reductions first must keep all seven.
        for i in range(8):
            name, frame = f"x{i}", x + i
            sources[name] = gpu.upload(frame.shape, "F32", frame.tobytes())
            for kind, axes in (("abs", [0, 1]), ("square", [1])):
                node = f"{kind}{i}"
                graph.append(op(node, kind, name))
                result = getattr(np, kind)(frame)
                if not i:
                    graph.append(op(node + "_sum", "sum", node, axis=axes, keepdims=True))
                    node += "_sum"
                    result = result.sum(axis=tuple(axes), keepdims=True)
                exports.append((node, 0))
                expected.append(result)
        p = gpu.Program()
        outputs, encoded = p.compiled_outputs(sources, json.dumps(graph), exports,
                                              True, True, set(), joint=True)
        stages = json.loads(encoded)["stages"]
        groups = [s for s in stages if s["settings"].get("horizontal")]
        self.assertEqual(len(groups), 7)
        self.assertEqual(len([s for s in stages if s["kind"] == "CooperativeFusion"]), 9)
        p.prepare()
        p.sample(1)
        for out, reference in zip(outputs, expected, strict=True):
            np.testing.assert_array_equal(np.frombuffer(out.download(), np.float32).reshape(out.shape),
                                          reference)

    def test_joint_sums_preserve_primitive_tree(self):
        op = numpy_pca.op
        # Deliberate cancellation, partial tiles and a grid-stride iteration.
        samples = np.array([1e10, 1, -1e10, -2, 0.125, -3, 0.5], np.float32)
        for n, lanes in ((19, 2), (257, 3), (262177, 4)):
            with self.subTest(n=n, lanes=lanes):
                x = np.resize(samples, n)
                frames = (x, np.roll(x, 17) + np.float32(0.125))
                graph = [op("shift", "subtract", "x", "bias"),
                         op("scaled", "multiply", "shift", "factor")]
                if lanes >= 3:
                    graph.append(op("magnitude", "abs", "scaled"))
                if lanes == 4:
                    graph.append(op("energy", "square", "scaled"))
                paths = ("x", "scaled", "magnitude", "energy")[:lanes]
                graph.extend(op("sum_" + name, "sum", name, axis=[0], keepdims=bool(i % 2))
                             for i, name in enumerate(paths))
                exports = [("sum_" + name, 0) for name in reversed(paths)] + [("scaled", 0)]
                if lanes == 4:
                    graph.append(op("post", "abs", "sum_scaled"))
                    exports.append(("post", 0))
                inputs = {"x": gpu.upload(x.shape, "F32", x.tobytes()),
                          "bias": gpu.upload((1,), "F32", np.float32(0.25).tobytes()),
                          "factor": gpu.upload((1,), "F32", np.float32(-0.75).tobytes())}
                reference = []
                for enabled in (False, True):
                    p = gpu.Program()
                    outputs, encoded = p.compiled_outputs(
                        inputs, json.dumps(graph), exports, enabled, enabled, {"bias", "factor"},
                        joint=enabled)
                    if enabled:
                        region, = [s for s in json.loads(encoded)["stages"]
                                   if s.get("backend") == "cuda-map-sums"]
                        recipe = region["settings"]
                        self.assertEqual(recipe["joint_sums"], lanes)
                        self.assertEqual(recipe["estimated_launches"], 2)
                        self.assertEqual(recipe["scratch_bytes"], lanes * 4 * min((n + 255) // 256, 1024))
                    p.prepare()
                    if enabled:
                        self.assertEqual(p.kernel_count(), 2 + (lanes == 4))
                    for index, frame in enumerate(frames):
                        inputs["x"].overwrite(frame.tobytes())
                        p.sample(1)
                        actual = [np.frombuffer(b.download(), np.uint32).reshape(b.shape) for b in outputs]
                        if enabled:
                            for got, expected in zip(actual, reference[index], strict=True):
                                np.testing.assert_array_equal(got, expected)
                        else:
                            reference.append(actual)

    def compare_primitive_bits(self, graph, names, frames, fp64=None, constants=()):
        types = {np.dtype(np.float32): "F32", np.dtype(np.complex64): "CF32"}
        inputs = {k: gpu.upload(v.shape, types[v.dtype], v.tobytes()) for k, v in frames[0].items()}
        reference = []
        for enabled in (False, True):
            p = gpu.Program()
            outputs, encoded = p.compiled_outputs(
                inputs, json.dumps(graph), [(name, 0) for name in names],
                enabled, enabled, set(constants), joint=enabled)
            p.prepare()
            for index, frame in enumerate(frames):
                for k, v in frame.items():
                    if k not in constants:
                        inputs[k].overwrite(v.tobytes())
                p.sample(1)
                actual = {name: (tuple(b.shape), b.download())
                          for name, b in zip(names, outputs, strict=True)}
                if fp64:
                    for name, (expected, max_error) in fp64(frame).items():
                        shape, data = actual[name]
                        dtype = np.complex64 if np.iscomplexobj(expected) else np.float32
                        got = np.frombuffer(data, dtype).reshape(shape).astype(np.asarray(expected).dtype)
                        error = np.abs(got - expected)
                        self.assertLessEqual(error.max(), max_error,
                                             f"{name}, packet {index}, optimized={enabled}")
                if enabled:
                    for name, (shape, raw) in actual.items():
                        self.assertEqual(shape, reference[index][name][0])
                        np.testing.assert_array_equal(np.frombuffer(raw, np.uint8),
                                                      np.frombuffer(reference[index][name][1], np.uint8),
                                                      err_msg=f"output {name}, packet {index}")
                else:
                    reference.append(actual)
        return json.loads(encoded)["stages"], reference

    def test_sensitive_fft_sum_keeps_source_order(self):
        op = numpy_pca.op
        threshold = np.array([2**24], np.float32)
        for n, callback in itertools.product((10, 16, 32), (False, True)):
            with self.subTest(n=n, callback=callback):
                x = np.zeros((n, 2, 2), np.complex64)
                x[[0, 1, 9], 0, 0] = [2**24, 1, 1]
                y = x.copy()
                y[[1, 9]] = 0
                frames = [dict(x=v, threshold=threshold) for v in (x, y)]
                graph = [op("fft", "fft.fft2", "x", axes=[-2, -1], inverse=False,
                            norm="backward", allow_store_callback=callback, allow_atomic_sum=True),
                         op("mag", "abs", "fft"),
                         op("total", "sum", "mag", axis=[0], keepdims=False),
                         op("alias", "copy", "total"),
                         op("mask", "greater", "alias", "threshold")]
                stages, packets = self.compare_primitive_bits(graph, ["mask"], frames)
                paths = {s.get("backend") for s in stages}
                self.assertTrue(paths.isdisjoint({"fft2-separate-sum", "cufft2-atomic-sum"}))
                for frame, packet in zip(frames, packets, strict=True):
                    ref = np.abs(np.fft.fft2(frame["x"].astype(np.complex128))).sum(axis=0)
                    shape, data = packet["mask"]
                    np.testing.assert_array_equal(np.frombuffer(data, np.uint8).reshape(shape),
                                                  ref > 2**24)

    def test_terminal_fft_sum_preserves_finite_results(self):
        op = numpy_pca.op
        scale = float(2**104)
        for n, callback in itertools.product((26, 32), (False, True)):
            with self.subTest(n=n, callback=callback):
                x = np.zeros((n, 2, 2), np.complex64)
                x[0, 0, 0] = (2**24 - 4) * scale
                x[[1, 9, 17, 25], 0, 0] = 0.625 * scale
                graph = [op("fft", "fft.fft2", "x", axes=[-2, -1], inverse=False,
                            norm="backward", allow_store_callback=callback),
                         op("mag", "abs", "fft"),
                         op("image", "sum", "mag", axis=[0], keepdims=False)]

                def fp64(frame):
                    mag = np.abs(np.fft.fft2(frame["x"].astype(np.complex128)))
                    return {"image": (mag.sum(axis=0), 2 * scale)}

                stages, _ = self.compare_primitive_bits(
                    graph, ["image"], [dict(x=x), dict(x=x * 0.5)], fp64)
                paths = {s.get("backend") for s in stages}
                self.assertTrue(paths.isdisjoint({"fft2-separate-sum", "cufft2-atomic-sum"}))
                self.assertIn("cufft2-store-callback" if callback else "fft2-separate-map", paths)

    def test_fft_sum_followed_by_large_constant_scaling(self):
        op = numpy_pca.op
        scale = float((2**24 - 7) * 2**80)
        for n, callback in itertools.product((26, 32), (False, True)):
            with self.subTest(n=n, callback=callback):
                x = np.zeros((n, 2, 2), np.complex64)
                x[0, 0, 0] = 2**24
                x[[1, 9, 17, 25], 0, 0] = 1.25
                graph = [op("fft", "fft.fft2", "x", axes=[-2, -1], inverse=False,
                            norm="backward", allow_store_callback=callback, allow_atomic_sum=True),
                         op("mag", "abs", "fft"),
                         op("total", "sum", "mag", axis=[0], keepdims=False),
                         op("image", "multiply", "total", "scale")]

                def fp64(frame):
                    mag = np.abs(np.fft.fft2(frame["x"].astype(np.complex128)))
                    # The true total is halfway between adjacent F32 values.
                    return {"image": (mag.sum(axis=0) * scale, float(2**105))}

                frames = [dict(x=v, scale=np.array([scale], np.float32)) for v in (x, x * 0.5)]
                stages, _ = self.compare_primitive_bits(graph, ["image"], frames, fp64, {"scale"})
                paths = {s.get("backend") for s in stages}
                self.assertTrue(paths.isdisjoint({"fft2-separate-sum", "cufft2-atomic-sum"}))

    def test_cancellation_rejects_reassociated_global_hosts(self):
        op = numpy_pca.op
        x = np.array([2**24, 1, -(2**24)], np.float32)
        for shape, lanes in (((3,), 1), ((3,), 2), ((1, 3), 2), ((3, 1), 2)):
            with self.subTest(shape=shape, lanes=lanes):
                graph, outputs = [], []
                for kind in ("floor", "abs")[:lanes]:
                    result = "total_" + kind
                    graph += [op(kind, kind, "x"),
                              op(result, "sum", kind, axis=[shape.index(3)], keepdims=False)]
                    outputs.append(result)
                def fp64(frame):
                    values = frame["x"].astype(np.float64)
                    result = {"total_floor": (np.floor(values).sum(), 0)}
                    if lanes == 2:
                        # 33,554,433 is one above the nearest representable result.
                        result["total_abs"] = (np.abs(values).sum(), 1)
                    return result

                stages, ref = self.compare_primitive_bits(
                    graph, outputs, [dict(x=x.reshape(shape)), dict(x=-x.reshape(shape))], fp64)
                region, = [s for s in stages if s.get("backend") == "cuda-map-sums"]
                self.assertEqual(region["settings"]["joint_sums"], lanes)
                for i, value in enumerate((1, -1)):
                    self.assertEqual(np.frombuffer(ref[i][outputs[0]][1], np.float32)[0], value)

    def test_partial_sum_order_belongs_to_the_factory(self):
        op = numpy_pca.op
        for n in (3, 15, 37):
            x = np.zeros((2, n, 2), np.float32)
            x[:, :3] = np.array([2**24, 1, -(2**24)], np.float32)[:, None]
            for kind, error in (("Sum", 1), ("numpy.sum", 0)):
                with self.subTest(n=n, kind=kind):
                    graph = [op("rounded", "floor", "x"),
                             dict(op("total", "sum", "rounded", axis=[1], keepdims=True), kind=kind)]

                    def fp64(frame):
                        value = np.floor(frame["x"].astype(np.float64)).sum(1, keepdims=True)
                        return {"total": (value, error)}

                    stages, ref = self.compare_primitive_bits(
                        graph, ["total"], [dict(x=x), dict(x=-x)], fp64)
                    self.assertIn("cuda-transform-sum", [s.get("backend") for s in stages])
                    self.assertEqual(abs(np.frombuffer(ref[0]["total"][1], np.float32)[0] - 1), error)

    def test_partial_sum_tree_boundaries(self):
        op = numpy_pca.op
        samples = np.array([2**24, 1, -(2**24), 2, -3, -4, -5, 7, 8], np.float32)
        for shape, axis in [((9, 37), 0), ((37, 17), 1), ((37, 33), 1),
                            ((3, 257, 5), 1), ((513, 7, 11), 0)]:
            with self.subTest(shape=shape, axis=axis):
                x = np.resize(samples, shape)
                graph = [op("negative", "floor", "x"),
                         op("total", "sum", "negative", axis=[axis], keepdims=True)]
                stages, _ = self.compare_primitive_bits(graph, ["total"], [dict(x=x), dict(x=-x)])
                self.assertEqual(sum(s["kind"] == "CooperativeFusion" for s in stages), 1)

    def test_joint_sum_offset_and_strided_fallback(self):
        op = numpy_pca.op
        x = np.resize(np.array([2**24, 1, -(2**24), 7, -3], np.float32), 516)
        for step in (1, 2):
            with self.subTest(step=step):
                graph = [op("view", "slice", "x", slices=[dict(start=1, stop=1 + 257*step, step=step)]),
                         op("square", "square", "view"),
                         op("sum", "sum", "view", axis=[0], keepdims=False),
                         op("power", "sum", "square", axis=[0], keepdims=True)]
                stages, _ = self.compare_primitive_bits(
                    graph, ["power", "square", "sum"], [dict(x=x), dict(x=np.roll(x, 1))])
                groups = [s["settings"]["joint_sums"] for s in stages if s.get("backend") == "cuda-map-sums"]
                # The raw strided reduction must retain its primitive warp order.
                self.assertEqual(groups, [2] if step == 1 else [1])

    def test_overlapping_siblings_without_ordinary_offers(self):
        op = numpy_pca.op
        kinds = ["add", "subtract", "multiply", "divide", "greater"]
        graph = [op(name, name, "x", "b") for name in kinds]
        graph += [op("sum_" + name, "sum", name, axis=[0], keepdims=False) for name in kinds[:2]]
        x = np.arange(257, dtype=np.float32) - 128
        frames = [dict(x=x, b=np.array([2], np.float32)), dict(x=-x, b=np.array([-3], np.float32))]
        stages, _ = self.compare_primitive_bits(
            graph, ["sum_add", "sum_subtract", *kinds[2:]], frames)
        region, = [s for s in stages if s.get("backend") == "cuda-map-sums"]
        self.assertEqual(region["settings"]["joint_sums"], 2)

    def test_complex_contraction_and_sum_replay(self):
        op = numpy_pca.op
        offset = lambda name: op("view_" + name, "slice", name, slices=[dict(start=1, stop=258)])
        x = np.full(259, 4097+4097j, np.complex64)
        x[0] = x[-1] = 0
        graph = [offset("x"), op("q", "square", "view_x"), op("exp", "exp", "q"),
                 op("magnitude", "abs", "exp"), op("initial", "abs", "view_x"),
                 op("total", "sum", "magnitude", axis=[0], keepdims=False),
                 op("control", "sum", "initial", axis=[0], keepdims=False)]
        def fp64(frame):
            view = frame["x"][1:258].astype(np.complex128)
            q = view * view
            # The imaginary part of q is halfway between float32 values.
            return {"q": (q, 2), "total": (np.abs(np.exp(q)).sum(), 1e-4),
                    "control": (np.abs(view).sum(), 0.25)}

        stages, ref = self.compare_primitive_bits(
            graph, ["q", "total", "control"], [dict(x=x), dict(x=x.conj())], fp64)
        self.assertIn("cuda-map-sums", [s.get("backend") for s in stages])
        self.assertEqual(np.frombuffer(ref[0]["q"][1], np.complex64)[0].real, 0)
        self.assertAlmostEqual(np.frombuffer(ref[0]["total"][1], np.float32)[0], 257, places=4)

        graph = [offset("x"), offset("y"), op("q", "square", "view_x"),
                 op("xy", "multiply", "view_x", "view_y"),
                 op("yx", "multiply", "view_y", "view_x"),
                 op("scaled", "multiply", "scale", "view_x")]
        # A rounded intermediate and its compensation can each be finite
        # while their sum incorrectly crosses the float32 overflow threshold.
        edge = complex(0.5 - 21*2.0**-25, 1 + 3*2.0**-23)
        limit = complex(1.5*2.0**127, 2.0**127)
        tiny = (1+1j)*2.**-75
        u, s = 2.**-23, 2.**-63
        a = np.array([4097+4097j, 4097+4096j, -0j, np.inf, np.nan, 1e-38j, 1e30+1e30j,
                      edge, tiny, 1+4097j, s*complex(1+2*u, 1+3*u)], np.complex64)
        b = np.array([4097+4097j, 4096-4097j, 1-0j, 1j, 2j, 1+1j, 1e30+1e30j,
                      limit, tiny, 4097+1j, s*complex(1.25, 1.25-2*u)], np.complex64)
        frames = [dict(x=np.resize(a, 259), y=np.resize(b, 259), scale=np.array([2], np.float32)),
                  dict(x=np.resize(b, 259), y=np.resize(a, 259), scale=np.array([-3], np.float32))]
        stages, ref = self.compare_primitive_bits(graph, ["q", "xy", "yx", "scaled"], frames)
        self.assertIn("cuda-map", [s.get("backend") for s in stages])
        xy, yx = (np.frombuffer(ref[0][name][1], np.complex64) for name in ("xy", "yx"))
        self.assertEqual((xy[0].imag, yx[0].imag, xy[len(a)-1].real), (-8193, -8193, 0))
        self.assertEqual(xy[6].imag, np.finfo(np.float32).max)
        self.assertEqual(yx[6].imag, np.finfo(np.float32).max)
        self.assertEqual(xy[7].imag, np.finfo(np.float32).smallest_subnormal)
        self.assertEqual((xy[8].imag, yx[8].imag), (16785410, 16785410))
        self.assertEqual((xy[9].real, yx[9].real), (np.finfo(np.float32).smallest_subnormal,)*2)
        for frame, outputs in zip(frames, ref, strict=True):
            x, y = (frame[k][1:258].astype(np.complex128) for k in ("x", "y"))
            # NumPy's exceptional complex multiplication can replace a NaN
            # component with infinity. Compare finite operands component-wise
            # and check nonfinite propagation separately.
            with np.errstate(over="ignore", invalid="ignore"):
                for name, result in (("q", x*x), ("xy", x*y), ("yx", y*x)):
                    finite = np.isfinite(x) if name == "q" else np.isfinite(x) & np.isfinite(y)
                    actual = np.frombuffer(outputs[name][1], np.complex64)
                    expected = result.astype(np.complex64)
                    np.testing.assert_array_equal(actual.real[finite], expected.real[finite])
                    np.testing.assert_array_equal(actual.imag[finite], expected.imag[finite])
                    self.assertFalse(np.isfinite(actual[~finite]).any())

    def test_hermitian_complex_product_cancellation(self):
        x = np.zeros((4, 2, 2), np.float32)
        x[:, 0, 0] = [4097, -4096.5, 0, 0]
        lens = np.full((2, 2), 4097+4097.5j, np.complex64)
        op = numpy_pca.op
        for callbacks, paired, store in ((True, False, True), (True, True, True),
                                         (True, True, False), (False, False, True)):
            with self.subTest(callbacks=callbacks, paired=paired, store=store):
                graph = [op("temporal", "fft.fft", "input", axis=0, inverse=False, norm="backward",
                            pair_products=paired, allow_load_callback=callbacks,
                            allow_store_callback=store)]
                data = "temporal"
                if not callbacks:
                    # Selecting planes also makes explicit expansion competitive.
                    graph += [op("a", "slice", data, slices=[dict(start=0, stop=2)]),
                              op("b", "slice", data, slices=[dict(start=2, stop=4)]),
                              op("selected", "concatenate", "a", "b", axis=0)]
                    data = "selected"
                graph += [op("weighted", "multiply", "lens", data),
                          op("field", "fft.fft2", "weighted", axes=[-2, -1], inverse=False,
                             norm="ortho")]
                frames = [dict(input=x, lens=lens), dict(input=-x, lens=lens)]
                stages, packets = self.compare_primitive_bits(graph, ["field"], frames)
                expected = "cufft-hermitian-paired" if paired and store else "cufft-hermitian-load"
                paths = [s.get("backend") for s in stages]
                self.assertIn("fft-hermitian-separate" if not callbacks else expected, paths)
                for frame, packet in zip(frames, packets, strict=True):
                    temporal = np.fft.fft(frame["input"].astype(np.float64), axis=0)
                    reference = np.fft.fft2(lens*temporal, norm="ortho")
                    actual = np.frombuffer(packet["field"][1], np.complex64).reshape(x.shape)
                    self.assertAlmostEqual(actual[1, 0, 0].real, reference[1, 0, 0].real)
                    np.testing.assert_allclose(actual, reference, rtol=2e-7)

    def test_normalized_fft2_callbacks_and_overflow(self):
        op = numpy_pca.op
        x = np.zeros((2, 3), np.complex64)
        x[0, 0] = np.nextafter(np.float32(2**64*np.sqrt(6)), np.float32(0))
        for store in (False, True):
            with self.subTest(store=store):
                graph = [op("fft", "fft.fft2", "x", axes=[-2, -1], inverse=False,
                            norm="ortho", allow_store_callback=store),
                         op("amp", "abs", "fft"), op("power", "square", "amp")]

                def fp64(frame):
                    ref = np.abs(np.fft.fft2(frame["x"].astype(np.complex128), norm="ortho"))**2
                    return {"power": (ref, 2e-7*ref.max())}

                stages, _ = self.compare_primitive_bits(
                    graph, ["power"], [dict(x=x), dict(x=x/np.float32(2))], fp64)
                self.assertIn("cufft2-store-callback" if store else "fft2-separate-map",
                              [s.get("backend") for s in stages])
        for load in (True, False):
            with self.subTest(load=load):
                graph = [op("field", "multiply", "x", "lens"),
                         op("fft", "fft.fft2", "field", axes=[-2, -1], inverse=False,
                            norm="backward", allow_load_callback=load)]
                frames = [dict(x=np.full((2, 3), v, np.float32),
                               lens=np.ones((2, 3), np.complex64)) for v in (2., -3.)]
                stages, _ = self.compare_primitive_bits(graph, ["fft"], frames)
                self.assertIn("cufft2-load-callback" if load else "fft2-separate-map",
                              [s.get("backend") for s in stages])

    def test_legacy_fft2_ignores_json_scale_override(self):
        x = np.zeros((3, 4), np.complex64)
        x[0, 0] = 1
        for store, injected in itertools.product((False, True), (0., "legacy")):
            with self.subTest(store=store, injected=injected):
                settings = dict(axes=[-2, -1], inverse=False, norm="backward",
                                allow_store_callback=store, _normalization=injected)
                graph = [dict(name="fft", kind="FFT2", inputs=["x"], settings=settings),
                         numpy_pca.op("amp", "abs", "fft")]
                packets = [dict(x=x), dict(x=x * -2)]

                def fp64(frame):
                    return {"amp": (np.abs(np.fft.fft2(frame["x"].astype(np.complex128))), 1e-6)}

                stages, _ = self.compare_primitive_bits(graph, ["amp"], packets, fp64)
                self.assertIn("cufft2-store-callback" if store else "fft2-separate-map",
                              [s.get("backend") for s in stages])

    def test_temporal_fft_argmax_preserves_discrete_decision(self):
        op = numpy_pca.op
        for n in (15, 16, 32):
            with self.subTest(n=n):
                graph = [op("fft", "fft.fft", "x", axis=0, inverse=False, norm="ortho"),
                         op("amp", "abs", "fft"),
                         op("row", "reshape", "amp", shape=[1, 15*n], copy=False),
                         op("index", "argmax", "row", axis=1)]
                rng = np.random.default_rng(42)
                frames = [dict(x=rng.uniform(-1, 1, (n, 3, 5)).astype(np.float32)) for _ in range(9)]

                def fp64(frame):
                    return {"amp": (np.abs(np.fft.fft(frame["x"].astype(np.float64), axis=0,
                                                       norm="ortho")), 1e-6)}

                stages, packets = self.compare_primitive_bits(graph, ["amp", "index"], frames, fp64)
                self.assertIn("numpy.fft.fft", [s["kind"] for s in stages])
                for packet in packets:
                    amp = np.frombuffer(packet["amp"][1], np.float32)
                    index = np.frombuffer(packet["index"][1], np.uint32)
                    self.assertEqual(int(index[0]), np.argmax(amp))

    def test_temporal_fft_respects_threshold_after_shared_magnitude(self):
        op = numpy_pca.op
        graph = [op("fft", "fft.fft", "x", axis=0, inverse=False, norm="ortho"),
                 op("amp", "abs", "fft"), op("mask", "greater", "amp", "threshold")]
        for n in (15, 16, 32):
            with self.subTest(n=n):
                x = np.random.default_rng(42).uniform(-1, 1, (n, 3, 5)).astype(np.float32)
                inputs = {"x": gpu.upload(x.shape, "F32", x.tobytes()),
                          "threshold": gpu.upload(x.shape, "F32", np.zeros_like(x).tobytes())}
                programs = []
                for algebra, fusion in itertools.product((False, True), repeat=2):
                    p = gpu.Program()
                    out, info = p.compiled_outputs(inputs, json.dumps(graph), [("amp", 0), ("mask", 0)],
                                                   algebra, fusion, set(), joint=algebra and fusion)
                    self.assertIn("numpy.fft.fft", [s["kind"] for s in json.loads(info)["stages"]])
                    p.prepare()
                    programs.append((p, out))
                for samples in (x, x**2):
                    inputs["x"].overwrite(samples.tobytes())
                    programs[0][0].sample(1)
                    amplitude = np.frombuffer(programs[0][1][0].download(), np.float32).reshape(x.shape)
                    ref = np.abs(np.fft.fft(samples.astype(np.float64), axis=0, norm="ortho"))
                    np.testing.assert_allclose(amplitude, ref, rtol=2e-6, atol=1e-6)
                    threshold = amplitude.copy()
                    threshold[::2] = np.nextafter(threshold[::2], np.float32(-1))
                    inputs["threshold"].overwrite(threshold.tobytes())
                    for p, out in programs:
                        p.sample(1)
                        np.testing.assert_array_equal(np.frombuffer(out[0].download(), np.float32),
                                                      amplitude.ravel())
                        np.testing.assert_array_equal(np.frombuffer(out[1].download(), np.uint8),
                                                      (amplitude > threshold).ravel())

    def test_fft_wrapping_byte_cast_is_a_precision_boundary(self):
        op = numpy_pca.op
        graph = [op("fft", "fft.fft", "x", axis=0, inverse=False, norm="ortho"),
                 op("amp", "abs", "fft"), op("shifted", "subtract", "amp", "bias"),
                 op("byte", "astype", "shifted", target="U8"),
                 op("float", "astype", "byte", target="F32", strategy="Real")]
        for n in (15, 16, 32):
            x = np.random.default_rng(42).uniform(-512, 512, (n, 3, 5)).astype(np.float32)
            inputs = {k: gpu.upload(x.shape, "F32", v.tobytes())
                      for k, v in dict(x=x, bias=np.zeros_like(x)).items()}
            programs = []
            for algebra, fusion in itertools.product((False, True), repeat=2):
                p = gpu.Program()
                out, info = p.compiled_outputs(inputs, json.dumps(graph), [("amp", 0), ("float", 0)],
                                               algebra, fusion, set(), joint=algebra and fusion)
                self.assertIn("numpy.fft.fft", [s["kind"] for s in json.loads(info)["stages"]])
                p.prepare()
                programs.append((p, out))
            for samples in (x, x / np.float32(2)):
                inputs["x"].overwrite(samples.tobytes())
                programs[0][0].sample(1)
                amp = np.frombuffer(programs[0][1][0].download(), np.float32).reshape(x.shape)
                ref = np.abs(np.fft.fft(samples.astype(np.float64), axis=0, norm="ortho"))
                np.testing.assert_allclose(amp, ref, rtol=3e-5, atol=2e-4)
                bias = amp - np.float32(256)
                bias[::2] += np.float32(2.**-11)
                expected = np.trunc(amp - bias) % 256
                self.assertEqual(set(expected.ravel()), {0, 255})
                inputs["bias"].overwrite(bias.tobytes())
                for p, out in programs:
                    p.sample(1)
                    np.testing.assert_array_equal(np.frombuffer(out[0].download(), np.float32), amp.ravel())
                    np.testing.assert_array_equal(np.frombuffer(out[1].download(), np.float32),
                                                  expected.ravel())

    def test_fft_division_guards_only_the_denominator(self):
        op = numpy_pca.op
        shape = (16, 5, 11)
        rng = np.random.default_rng(42)
        raw = rng.integers(0, 511, (2, *shape), dtype=np.uint16)
        frames = (raw.astype(np.float32) - 256) * 512
        base = [op("fft", "fft.fft", "x", axis=0, inverse=False, norm="ortho"),
                op("amp", "abs", "fft")]
        x = gpu.upload(shape, "F32", frames[0].tobytes())
        two = gpu.upload((1,), "F32", np.array([2.], np.float32).tobytes())
        one = gpu.upload((1,), "F32", np.array([1.], np.float32).tobytes())
        bias = gpu.upload(shape, "F32", np.zeros(shape, np.float32).tobytes())
        for kind, positive in (("numpy.divide", False), ("Divide", False), ("Divide", True)):
            def divide(name, a, b):
                settings = {"positive_only": True} if positive else {}
                return dict(op(name, "divide", a, b, **settings), kind=kind)

            # Division by an unrelated positive input leaves the numerator's
            # real-FFT load and optional normalization callback available.
            p = gpu.Program()
            normalized = base + [divide("normalized", "amp", "two")]
            (out,), info = p.compiled_outputs({"x": x, "two": two}, json.dumps(normalized),
                                               [("normalized", 0)], False, True, set())
            paths = [s.get("backend") for s in json.loads(info)["stages"]]
            self.assertTrue({"cufft-f32-load-store", "fft-f32-convert"} & set(paths), paths)
            p.prepare()
            graph = base + [op("d", "subtract", "amp", "bias"),
                            divide("self", "d", "d"), divide("inverse", "one", "d")]
            programs = []
            for algebra, fusion in itertools.product((False, True), repeat=2):
                trial = gpu.Program()
                outputs, encoded = trial.compiled_outputs(
                    {"x": x, "bias": bias, "one": one}, json.dumps(graph),
                    [("amp", 0), ("self", 0), ("inverse", 0)], algebra, fusion, set(),
                    joint=algebra and fusion)
                self.assertIn("numpy.fft.fft", [s["kind"] for s in json.loads(encoded)["stages"]])
                trial.prepare()
                programs.append((trial, outputs))
            for i, frame in enumerate(frames):
                with self.subTest(kind=kind, positive=positive, packet=i):
                    x.overwrite(frame.tobytes())
                    p.sample(1)
                    candidate = np.frombuffer(out.download(), np.float32).reshape(shape) * 2
                    wide = np.abs(np.fft.fft(frame.astype(np.float64), axis=0, norm="ortho"))
                    np.testing.assert_allclose(candidate, wide, rtol=3e-5, atol=5e-5)
                    programs[0][0].sample(1)
                    amp = np.frombuffer(programs[0][1][0].download(), np.float32).reshape(shape)
                    np.testing.assert_allclose(amp, wide, rtol=3e-5, atol=5e-5)
                    # The old path could turn a nonzero residual into zero.
                    # Include exact zero and both adjacent floats on every GPU.
                    threshold = candidate.copy()
                    threshold[::4] = amp[::4]
                    threshold[1::4] = np.nextafter(amp[1::4], -np.float32(np.inf))
                    threshold[2::4] = np.nextafter(amp[2::4], np.float32(np.inf))
                    bias.overwrite(threshold.tobytes())
                    d = amp - threshold
                    valid = d > 0 if positive else True
                    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                        same = np.divide(d, d, out=np.zeros_like(d), where=valid)
                        inverse = np.divide(np.float32(1), d, out=np.zeros_like(d), where=valid)
                    for trial, outputs in programs:
                        trial.sample(1)
                        for output, expected in zip(outputs, (amp, same, inverse), strict=True):
                            actual = np.frombuffer(output.download(), np.float32).reshape(shape)
                            np.testing.assert_array_equal(actual, expected)

    def test_matmul_sum_cancellation(self):
        op = numpy_pca.op
        x = np.ones((2, 1), np.float32)
        for n in (3, 7, 9, 16, 17, 31, 32):
            with self.subTest(n=n):
                y = np.zeros((1, n), np.float32)
                y[0, :3] = [2**24, 1, -(2**24)]
                graph = [op("product", "matmul", "x", "y"),
                         op("total", "sum", "product", axis=[1], keepdims=True)]

                def fp64(frame):
                    product = frame["x"].astype(np.float64) @ frame["y"].astype(np.float64)
                    return {"total": (product.sum(axis=1, keepdims=True), 0)}

                stages, _ = self.compare_primitive_bits(
                    graph, ["total"], [dict(x=x, y=y), dict(x=x, y=-y)], fp64)
                self.assertIn("cuda-matmul-transform-reduce", [s.get("backend") for s in stages])

    def test_legacy_additive_schedules(self):
        op = numpy_pca.op
        # A serial accumulation overflows before the last contribution.
        # The second packet loses a unit under the same change of order.
        limit = np.finfo(np.float32).max
        for rows, n in ((2, 9), (256, 9), (256, 16), (256, 32), (256, 33),
                        (2, 257), (2, 4096), (2, 4097)):
            for kind, product in (("Mean", True), ("Mean", False), ("Sum", False)):
                if product and n > 32:
                    continue
                with self.subTest(rows=rows, n=n, kind=kind, product=product):
                    graph = [op("value", "matmul", "x", "y") if product else op("value", "floor", "y"),
                             dict(op("total", "sum", "value", axis=[1], keepdims=True), kind=kind)]
                    frames = []
                    for values in ([limit, limit, -limit], [2**24, 1, -(2**24)]):
                        y = np.zeros((1 if product else rows, n), np.float32)
                        y[:, [0, 5, 7]] = values
                        frames.append(dict(x=np.ones((rows, 1), np.float32), y=y) if product else
                                      dict(y=y))

                    def fp64(frame):
                        values = frame["y"].astype(np.float64)
                        if product:
                            values = frame["x"].astype(np.float64) @ values
                        result = values.sum(axis=1, keepdims=True)
                        if kind == "Mean":
                            result /= n
                        return {"total": (result.astype(np.float32).astype(np.float64), 0)}

                    stages, _ = self.compare_primitive_bits(graph, ["total"], frames, fp64)
                    backend = ("cuda-matmul-transform-reduce" if product else
                               "cuda-transform-" + kind.lower())
                    self.assertEqual(backend in [s.get("backend") for s in stages], n <= 4096)

    def test_split_inner_products_against_double(self):
        op = numpy_pca.op
        limit = np.finfo(np.float32).max
        for kind, dtype in itertools.product(("Mean", "numpy.sum"), ("F32", "CF32")):
            with self.subTest(kind=kind, dtype=dtype):
                graph = [op("left", "transpose", "a", axes=[1, 0]),
                         op("product", "matmul", "left", "b", math_mode="default")]
                if dtype == "CF32":
                    graph.append(op("amplitude", "abs", "product"))
                graph.append(dict(op("z", "sum", graph[-1]["name"], axis=[1], keepdims=True),
                                  kind=kind))
                samples = np.float32 if dtype == "F32" else np.complex64
                a = np.ones((16, 2), samples)
                b = np.zeros_like(a)
                inputs = {k: gpu.upload(v.shape, dtype, v.tobytes()) for k, v in dict(a=a, b=b).items()}
                programs = []
                for enabled in (False, True):
                    program = gpu.Program()
                    out, info = program.compiled_outputs(inputs, json.dumps(graph), [("z", 0)],
                                                         enabled, enabled, set(), joint=enabled)
                    if enabled:
                        paths = [s.get("backend") for s in json.loads(info)["stages"]]
                        self.assertIn("cuda-matmul-transform-reduce", paths)
                    program.prepare()
                    programs.append((program, out[0]))
                for values, offset in (([limit, limit, -limit], 0), ([2**24, 1, -(2**24)], 0),
                                       ([2**24, 1, -(2**24)+256], -256)):
                    b[[0, 4, 5], 0] = values
                    b[0, 1] = offset
                    inputs["b"].overwrite(b.tobytes())
                    dense = a.astype(np.complex128).T @ b.astype(np.complex128)
                    terms = np.abs(dense) if dtype == "CF32" else dense.real
                    divisor = 2 if kind == "Mean" else 1
                    expected = terms.sum(axis=1) / divisor
                    for enabled, (program, output) in enumerate(programs):
                        program.sample(1)
                        got = np.frombuffer(output.download(), np.float32)
                        self.assertEqual(got.shape, expected.shape)
                        if enabled:
                            np.testing.assert_array_equal(got, expected)
                        elif values[0] == limit:
                            # Only this packet can overflow in a vendor GEMM split.
                            self.assertTrue(np.all((got == expected) | ~np.isfinite(got)), got)
                        else:
                            # Adding 1 to 2**24 before cancellation can only lose that unit.
                            self.assertTrue(np.isfinite(got).all(), got)
                            self.assertTrue(np.all((got == expected) | (got == expected - 1/divisor)), got)

    def test_repeated_tie_losses_in_projected_sum(self):
        op = numpy_pca.op
        for n, component in itertools.product((16, 32, 64), (1., 1.+0j, 1.+1j)):
            complex_input = np.iscomplexobj(component)
            dtype = "CF32" if complex_input else "F32"
            graph = [op("left", "transpose", "a", axes=[1, 0]),
                     op("dot", "matmul", "left", "b", math_mode="default")]
            if complex_input:
                graph.append(op("amplitude", "abs", "dot"))
            graph.append(op("total", "sum", graph[-1]["name"], axis=[1], keepdims=True))
            a = np.ones((n, 2), np.complex64 if complex_input else np.float32)
            b = np.zeros_like(a)
            inputs = {k: gpu.upload(v.shape, dtype, v.tobytes()) for k, v in dict(a=a, b=b).items()}
            for enabled in (False, True):
                prog = gpu.Program()
                out, encoded = prog.compiled_outputs(inputs, json.dumps(graph), [("total", 0)],
                                                     enabled, enabled, set(), joint=enabled)
                if enabled:
                    self.assertIn("cuda-matmul-transform-reduce",
                                  [s.get("backend") for s in json.loads(encoded)["stages"]])
                prog.prepare()
                for residual in (128, 512, 1024, 2048, 8192, 32768, 131072):
                    b[:, 0] = np.asarray([2**24] + [1]*(n-2) + [-(2**24)+residual]) * component
                    inputs["b"].overwrite(b.tobytes())
                    prog.sample(1)
                    got = np.frombuffer(out[0].download(), np.float32)
                    wide = a.astype(np.complex128).T @ b.astype(np.complex128)
                    expected = np.abs(wide).sum(axis=1)
                    if enabled:
                        if component == 1:
                            np.testing.assert_array_equal(got, expected)
                        else:
                            np.testing.assert_allclose(got, expected, rtol=2e-7)
                    else:
                        allowance = n - 2 if component == 1 else abs(component) * (n - 2) + .03
                        self.assertLessEqual(np.abs(got-expected).max(), allowance)

    def test_projection_retry_near_rounding_and_range_boundaries(self):
        op = numpy_pca.op
        n = 16
        tie = np.asarray([2**24] + [1]*(n-2) + [-2**24 + 2**19], np.float64)
        above = tie.copy()
        above[-1] -= 4
        boundary = np.zeros(n, np.float64)
        boundary[0] = (2**24 - 1) * 2.**40
        boundary[1:5] = 2.**38
        for dtype, squared, kind in itertools.product(("F32", "CF32"), (False, True),
                                                      ("numpy.sum", "Mean")):
            graph = [op("left", "transpose", "a", axes=[1, 0]),
                     op("dot", "matmul", "left", "b", math_mode="default")]
            if dtype == "CF32":
                graph.append(op("amplitude", "abs", "dot"))
            if squared:
                graph.append(op("power", "square", graph[-1]["name"]))
            graph.append(dict(op("total", "sum", graph[-1]["name"], axis=[1], keepdims=True),
                              kind=kind))
            a = np.ones((n, 2), np.float32 if dtype == "F32" else np.complex64)
            b = np.zeros_like(a)
            buffers = {k: gpu.upload(v.shape, dtype, v.tobytes()) for k, v in dict(a=a, b=b).items()}
            program = gpu.Program()
            out, info = program.compiled_outputs(buffers, json.dumps(graph), [("total", 0)],
                                                  True, True, set(), joint=True)
            self.assertIn("cuda-matmul-transform-reduce",
                          [s.get("backend") for s in json.loads(info)["stages"]])
            program.prepare()
            # The exact square can cross FLT_MAX even when the fast F32
            # accumulator is finite. A mean must divide before narrowing.
            cases = [(1., tie)]
            if squared:
                cases += [(1., above * 2.**45), (1., boundary), (1., np.full(n, 2.**-76))]
            else:
                cases.append((2.**-75, np.full(n, 2.**-75)))
            for frame, (left, right) in enumerate(cases):
                with self.subTest(dtype=dtype, squared=squared, kind=kind, frame=frame):
                    a.fill(left)
                    b[:, 0] = right
                    buffers["a"].overwrite(a.tobytes())
                    buffers["b"].overwrite(b.tobytes())
                    program.sample(1)
                    actual = np.frombuffer(out[0].download(), np.float32)
                    dot = a.astype(np.complex128).T @ b.astype(np.complex128)
                    values = np.abs(dot) if dtype == "CF32" else dot.real
                    if squared:
                        values = np.square(values)
                    wide = (values.mean if kind == "Mean" else values.sum)(axis=1)
                    with np.errstate(over="ignore"):
                        expected = wide.astype(np.float32)
                    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=0)

    def test_complex_projection_repeated_ties_in_both_components(self):
        op = numpy_pca.op
        for n, squared in itertools.product((16, 64), (False, True)):
            graph = [op("left", "transpose", "a", axes=[1, 0]),
                     op("dot", "matmul", "left", "b", math_mode="default"),
                     op("amplitude", "abs", "dot")]
            if squared:
                graph.append(op("energy", "square", "amplitude"))
            graph.append(op("total", "sum", graph[-1]["name"], axis=[1], keepdims=True))
            a = np.full((n, 2), 1+1j, np.complex64)
            b = np.zeros_like(a)
            inputs = {k: gpu.upload(v.shape, "CF32", v.tobytes()) for k, v in dict(a=a, b=b).items()}
            p = gpu.Program()
            out, info = p.compiled_outputs(inputs, json.dumps(graph), [("total", 0)], True, True,
                                           set(), joint=True)
            self.assertIn("cuda-matmul-transform-reduce",
                          [s.get("backend") for s in json.loads(info)["stages"]])
            p.prepare()
            vectors = [(1+1j)*np.asarray([8.] + [2.**-20]*(n-2) + [-5. if squared else -6.25]),
                       np.asarray([2**24] + [1-1j]*(n-2) + [-2**24 + 2**(21 if squared else 20)])]
            for frame, vector in enumerate(vectors):
                if frame == 1:
                    a[[0, -1], :] = 1
                    inputs["a"].overwrite(a.tobytes())
                b[:, 0] = vector
                inputs["b"].overwrite(b.tobytes())
                p.sample(1)
                rows = np.abs(a.astype(np.complex128).T @ b.astype(np.complex128))
                expected = (np.square(rows) if squared else rows).sum(axis=1)
                np.testing.assert_allclose(np.frombuffer(out[0].download(), np.float32), expected,
                                           rtol=2e-5, atol=2e-5)

    def test_product_epilogue_guards_amplifying_consumers(self):
        op = numpy_pca.op
        n = 16
        a = np.ones((n, 2), np.float32)
        for reduction, squares, reciprocal in itertools.product(("Mean", "numpy.sum"), (0, 4, 16), (False, True)):
            graph = [op("left", "transpose", "a", axes=[1, 0]),
                     op("dot", "matmul", "left", "b", math_mode="default")]
            for i in range(squares):
                graph.append(op(f"power{i}", "square", graph[-1]["name"]))
            graph.append(dict(op("total", "sum", graph[-1]["name"], axis=[1], keepdims=True),
                              kind=reduction))
            if not squares:
                graph += [op("offset", "subtract", "total", "bias")]
            if reciprocal:
                graph += [op("inverse", "divide", "one", graph[-1]["name"])]
            factor = 2 if reduction == "Mean" else 1
            results = []
            for enabled in (False, True):
                b = np.zeros_like(a)
                values = dict(a=a, b=b)
                if not squares:
                    values["bias"] = np.array([2**19 / factor], np.float32)
                if reciprocal:
                    values["one"] = np.ones(1, np.float32)
                inputs = {k: gpu.upload(v.shape, "F32", v.tobytes()) for k, v in values.items()}
                program = gpu.Program()
                outputs, encoded = program.compiled_outputs(
                    inputs, json.dumps(graph), [(graph[-1]["name"], 0)], enabled, enabled, set(), joint=enabled)
                self.assertNotIn("cuda-matmul-transform-reduce",
                                 [s.get("backend") for s in json.loads(encoded)["stages"]])
                program.prepare()
                measured = []
                for term in (1, 3):
                    b[:, 0] = [2**24] + [term]*(n-2) + [2**19-2**24]
                    if squares:
                        b /= 2**19
                    inputs["b"].overwrite(b.tobytes())
                    program.sample(1)
                    actual = np.frombuffer(outputs[0].download(), np.float32)
                    exact = (a.astype(np.float64).T @ b.astype(np.float64)) ** (2**squares)
                    exact = exact.sum(axis=1)/factor
                    if not squares:
                        exact -= 2**19/factor
                    if reciprocal:
                        exact = 1/exact
                    self.assertTrue(np.all(np.isfinite(exact)))
                    self.assertTrue(np.all(np.isfinite(actual)))
                    measured.append((actual, np.abs(actual - exact)))
                results.append(measured)
            for (plain, plain_error), (optimized, optimized_error) in zip(*results, strict=True):
                np.testing.assert_array_equal(plain, optimized)
                np.testing.assert_array_equal(plain_error, optimized_error)

    def test_wide_retry_retains_residual_below_double_precision(self):
        op = numpy_pca.op
        graph = [op("left", "transpose", "a", axes=[1, 0]),
                 op("dot", "matmul", "left", "b", math_mode="default"),
                 op("total", "sum", "dot", axis=[1], keepdims=True)]
        a = np.ones((16, 2), np.float32)
        b = np.zeros((16, 5), np.float32)
        b[0] = [2**110, 2**56, 1, -2**56, -2**110]
        inputs = {k: gpu.upload(v.shape, "F32", v.tobytes()) for k, v in dict(a=a, b=b).items()}
        program = gpu.Program()
        out, info = program.compiled_outputs(inputs, json.dumps(graph), [("total", 0)],
                                             True, True, set(), joint=True)
        self.assertIn("cuda-matmul-transform-reduce",
                      [s.get("backend") for s in json.loads(info)["stages"]])
        program.prepare()
        for residual in (1, -3):
            b[0, 2] = residual
            inputs["b"].overwrite(b.tobytes())
            program.sample(1)
            dots = a.astype(np.float64).T @ b.astype(np.float64)
            gold = [math.fsum(row) for row in dots]
            np.testing.assert_array_equal(gold, [residual, residual])
            np.testing.assert_array_equal(np.frombuffer(out[0].download(), np.float32), gold)

    def test_wide_retry_includes_epilogue_and_final_reduction(self):
        op = numpy_pca.op
        # Rounding one column to F32 can turn a cancellation into a large
        # residual or cross the overflow boundary of the next operation.
        cases = [
            ("F32", (), 48, 4),
            ("F32", ("square",), 40, 2),
            ("CF32", ("abs", "square"), 40, 2),
            ("CF32", ("square", "abs"), 40, 2),
            ("CF32", ("abs",), 104, 2),
        ]
        for (dtype, maps, exponent, columns), kind in itertools.product(cases, ("Mean", "numpy.sum")):
            with self.subTest(dtype=dtype, maps=maps, kind=kind):
                graph = [op("left", "transpose", "a", axes=[1, 0]),
                         op("dot", "matmul", "left", "b", math_mode="default")]
                for name in maps:
                    graph.append(op(name, name, graph[-1]["name"]))
                graph.append(dict(op("total", "sum", graph[-1]["name"], axis=[1], keepdims=True),
                                  kind=kind))
                scale = 1 + (13 if maps else 1)/4096
                a = np.full((16, 2), scale * 2.**exponent, np.float32 if dtype == "F32" else np.complex64)
                b = np.zeros((16, columns), a.dtype)
                if maps:
                    b[:3, 0] = 5574712
                    b[:2, 1] = [1, -1]
                else:
                    y = 1 + 7 * 2.**-15
                    b[:3, 0] = y
                    b[0, 1] = b[1, 2] = b[2, 3] = -y
                inputs = {k: gpu.upload(v.shape, dtype, v.tobytes()) for k, v in dict(a=a, b=b).items()}
                for enabled in (False, True):
                    program = gpu.Program()
                    out, info = program.compiled_outputs(inputs, json.dumps(graph), [("total", 0)],
                                                         enabled, enabled, set(), joint=enabled)
                    if enabled:
                        self.assertIn("cuda-matmul-transform-reduce",
                                      [s.get("backend") for s in json.loads(info)["stages"]])
                    program.prepare()
                    frames = [b, b / np.float32(2)]
                    if maps == ("abs",):
                        frames.append(np.nextafter(b.real, np.float32(0)).astype(a.dtype))
                    if dtype == "CF32" and "square" in maps:
                        high = b.copy()
                        high[:2, 1] = [2**24, -2**24]
                        frames.append(high)
                    for frame in frames:
                        inputs["b"].overwrite(frame.tobytes())
                        program.sample(1)
                        got = np.frombuffer(out[0].download(), np.float32)
                        values = a.astype(np.complex128).T @ frame.astype(np.complex128)
                        for name in maps:
                            values = getattr(np, name)(values)
                        exact = values.real.sum(axis=1) / (columns if kind == "Mean" else 1)
                        self.assertTrue(np.all(np.isfinite(exact)))
                        with np.errstate(over="ignore"):
                            rounded = exact.astype(np.float32)
                        if np.isposinf(rounded).all():
                            # The exact norm at this scale rounds outside
                            # F32. An earlier GEMM rounding may stay at MAX.
                            self.assertEqual((maps, kind), (("abs",), "numpy.sum"))
                            if enabled:
                                np.testing.assert_array_equal(got, rounded)
                            else:
                                self.assertTrue(np.all(np.isposinf(got) | (got == np.finfo(np.float32).max)))
                        else:
                            self.assertTrue(np.all(np.isfinite(got)))
                            np.testing.assert_allclose(got, exact, rtol=2e-6, atol=0)

    def test_dot_rounding_before_square_can_overflow(self):
        op = numpy_pca.op
        a = np.ones((16, 2), np.float32)
        b = np.zeros_like(a)
        for kind in ("Mean", "numpy.sum"):
            graph = [op("left", "transpose", "a", axes=[1, 0]),
                     op("dot", "matmul", "left", "b", math_mode="default"),
                     op("power", "square", "dot"),
                     dict(op("total", "sum", "power", axis=[1], keepdims=True), kind=kind)]
            inputs = {k: gpu.upload(v.shape, "F32", v.tobytes()) for k, v in dict(a=a, b=b).items()}
            for enabled in (False, True):
                prog = gpu.Program()
                out, encoded = prog.compiled_outputs(inputs, json.dumps(graph), [("total", 0)],
                                                     enabled, enabled, set(), joint=enabled)
                if enabled:
                    self.assertIn("cuda-matmul-transform-reduce",
                                  [s.get("backend") for s in json.loads(encoded)["stages"]])
                prog.prepare()
                for scale in (256, 1024):
                    b[[0, 4, 5], 0] = np.asarray([2**24+2, 1, -(2**24)+scale-4], np.float32) * (2.**64/scale)
                    inputs["b"].overwrite(b.tobytes())
                    prog.sample(1)
                    got = np.frombuffer(out[0].download(), np.float32)
                    expected = np.square(a.astype(np.float64).T @ b.astype(np.float64)).sum(axis=1)
                    if kind == "Mean":
                        expected /= 2
                    self.assertTrue(np.all(np.isfinite(expected.astype(np.float32))))
                    # SGEMM can split the reduction differently by device.
                    if enabled or np.isfinite(got).all():
                        np.testing.assert_array_equal(got, expected.astype(np.float32))
                    else:
                        self.assertTrue(np.isposinf(got).all())

    def test_tiled_reductions_decline_incompatible_source_trees(self):
        op = numpy_pca.op
        limit = np.finfo(np.float32).max
        for shape, indices in (((1, 9), (0, 1, 2)), ((33, 2, 2), (0, 5, 7)),
                               ((2, 257), (0, 32, 256))):
            image = shape == (1, 9)
            paired = len(shape) == 3
            frames = []
            for large, small in ((limit, limit), (2**24, 1)):
                x = np.zeros(shape, np.float32)
                values = np.asarray([large, small, -large], np.float32)
                if paired:
                    x[list(indices)] = values[:, None, None]
                else:
                    x[:, indices] = values[[0, 2, 1]] if image else values
                frames.append(dict(x=x))
            for methods in ([("Sum", "Mean")] if paired else [("Mean",), ("Sum",)]):
                with self.subTest(shape=shape, methods=methods):
                    axis = [0] if paired else [0, 1] if image else [1]
                    graph = [] if paired else [op("value", "floor", "x")]
                    graph += [dict(op(k, "sum", "x" if paired else "value", axis=axis,
                                      keepdims=not paired), kind=k) for k in methods]

                    def fp64(frame):
                        return {k: ((np.mean if k == "Mean" else np.sum)(
                            frame["x"].astype(np.float64), axis=tuple(axis), keepdims=not paired
                        ).astype(np.float32).astype(np.float64), 0) for k in methods}

                    stages, _ = self.compare_primitive_bits(graph, methods, frames, fp64)
                    paths = {stage.get("backend") for stage in stages}
                    self.assertFalse(paths & {"cuda-paired-reduction", "cuda-image-partials"})

    def test_matmul_sum_zero_sign(self):
        op = numpy_pca.op
        x = np.full((2, 1), 2.**-100, np.float32)
        graph = [op("product", "matmul", "x", "y"),
                 op("total", "sum", "product", axis=[1], keepdims=True)]
        for n in (1, 2, 31, 32):
            with self.subTest(n=n):
                y = np.full((1, n), -2.**-100, np.float32)
                stages, packets = self.compare_primitive_bits(
                    graph, ["total"], [dict(x=x, y=y), dict(x=x, y=-y)])
                self.assertIn("cuda-matmul-transform-reduce", [s.get("backend") for s in stages])
                for packet in packets:
                    self.assertFalse(any(packet["total"][1]))

    def test_legacy_sum_does_not_inherit_the_warp_epilogue(self):
        op = numpy_pca.op
        x = np.ones((2, 1), np.float32)
        limit = np.finfo(np.float32).max
        for product in (False, True):
            with self.subTest(product=product):
                graph = [op("value", "matmul", "x", "y") if product else op("value", "floor", "y"),
                         dict(op("total", "sum", "value", axis=[1], keepdims=True), kind="Sum")]
                frames = []
                for values in ([limit, -limit, limit], [2**24, -(2**24), 1]):
                    y = np.array([values], np.float32)
                    frames.append(dict(x=x, y=y) if product else dict(y=np.repeat(y, 2, axis=0)))

                def fp64(frame):
                    field = frame["y"].astype(np.float64)
                    if product:
                        field = frame["x"].astype(np.float64) @ field
                    return {"total": (field.sum(axis=1, keepdims=True), 0)}

                stages, _ = self.compare_primitive_bits(graph, ["total"], frames, fp64)
                self.assertNotIn("cuda-matmul-transform-reduce", [s.get("backend") for s in stages])

    def test_byte_product_checks_physical_orientation_through_views(self):
        op = numpy_pca.op
        x = np.random.default_rng(814).integers(0, 8, (32, 320 * 512), dtype=np.uint8)
        for compatible in (False, True):
            with self.subTest(compatible=compatible):
                samples = x if compatible else x.T.copy()
                graph = [op("float", "astype", "pixels", target="F32", strategy="Real"),
                         op("swap", "transpose", "float", axes=[-1, -2]),
                         op("restore", "transpose", "swap", axes=[1, 0]),
                         op("columns", "transpose", "float", axes=[1, 0])]
                args = ["restore", "columns"]
                graph.append(op("gram", "matmul", *(args if compatible else args[::-1])))
                p = gpu.Program()
                source = gpu.upload(samples.shape, "U8", samples.tobytes())
                outputs, encoded = p.compiled_outputs({"pixels": source}, json.dumps(graph),
                                                      [("gram", 0)], False, True, set())
                paths = [s.get("backend") for s in json.loads(encoded)["stages"]]
                self.assertEqual("cuda-u8-gram" in paths, compatible)
                p.prepare()
                for values in (samples, 7 - samples):
                    source.overwrite(values.tobytes())
                    p.sample(1)
                    reference = (values if compatible else values.T).astype(np.float64)
                    actual = np.frombuffer(outputs[0].download(), np.float32).reshape(32, 32)
                    np.testing.assert_array_equal(actual, reference @ reference.T)

    def test_batched_byte_products_with_partial_tiles_and_offset_coefficients(self):
        rng = np.random.default_rng(815)
        op = numpy_pca.op
        # Exercise a padded final WMMA tile, non-vector-aligned rows and batches,
        # both coefficient orientations and a projection spanning two output tiles.
        for rows, columns, modes in ((19, 529, 17), (32, 2049, 10), (33, 513, 15)):
            shape = (3, rows, columns)
            for algebra, fusion, transpose in itertools.product((False, True), repeat=3):
                with self.subTest(shape=shape, algebra=algebra, fusion=fusion, transpose=transpose):
                    direct = fusion and rows <= 32
                    basis = rng.integers(-16, 16, (3, rows, modes + 3), dtype=np.int16).astype(np.float32)
                    coeff = basis[:, :, 2:2 + modes].transpose(0, 2, 1)
                    supplied = basis if transpose else np.ascontiguousarray(coeff)
                    graph = [
                        op("gram_float", "astype", "pixels", target="F32", strategy="Real"),
                        op("columns", "transpose", "gram_float", axes=[0, 2, 1]),
                        op("gram", "matmul", "gram_float", "columns"),
                        op("sample_float", "astype", "pixels", target="F32", strategy="Real"),
                    ]
                    if transpose:
                        graph += [op("window", "slice", "basis", slices=[{}, {}, dict(start=2, stop=modes+2)]),
                                  op("coeff", "transpose", "window", axes=[0, 2, 1])]
                    graph.append(op("projection", "matmul", "coeff" if transpose else "basis", "sample_float"))
                    frames = [rng.integers(0, 32, shape, dtype=np.uint8),
                              np.full(shape, 255 if direct else 63, np.uint8)]
                    inputs = dict(pixels=gpu.upload(shape, "U8", frames[0].tobytes()),
                                  basis=gpu.upload(supplied.shape, "F32", supplied.tobytes()))
                    p = gpu.Program()
                    outputs, raw = p.compiled_outputs(inputs, json.dumps(graph), [("gram", 0), ("projection", 0)],
                                                       algebra, fusion, set(), joint=algebra and fusion)
                    stages = json.loads(raw)["stages"]
                    paths = [s.get("backend") for s in stages]
                    self.assertEqual("cuda-u8-gram" in paths, direct)
                    self.assertEqual("cuda-u8-projection" in paths, direct)
                    if direct:
                        self.assertFalse(any(s["kind"] == "numpy.astype" for s in stages))
                        self.assertFalse(any(s.get("algorithm") == "source SGEMM" for s in stages))
                    p.prepare()
                    for frame in (*frames, frames[0]):
                        inputs["pixels"].overwrite(frame.tobytes())
                        p.sample(1)
                        x = frame.astype(np.float64)
                        reference = (x @ x.transpose(0, 2, 1), coeff.astype(np.float64) @ x)
                        for output, expected in zip(outputs, reference, strict=True):
                            actual = np.frombuffer(output.download(), np.float32).reshape(output.shape)
                            np.testing.assert_array_equal(actual, expected.astype(np.float32))

    def test_upstream_rounding_for_sensitive_consumers(self):
        op = numpy_pca.op
        rng = np.random.default_rng(42)
        shape = (32, 320 * 512)
        frames = [rng.integers(0, 256, shape, dtype=np.uint8) for _ in range(2)]
        source = gpu.upload(shape, "U8", frames[0].tobytes())
        gram = [op("float", "astype", "pixels", target="F32", strategy="Real"),
                op("rows", "transpose", "float", axes=[1, 0]),
                op("covariance", "matmul", "float", "rows")]
        graph = gram + [op("view", "reshape", "covariance", shape=[32, 32], copy=False),
                        op("eigen", "linalg.eigh", "view", uplo="L")]
        exports = [("covariance", 0), ("eigen", 0), ("eigen", 1)]
        primitive = []
        # A tapped product must preserve source rounding through an intervening
        # view when even one branch consumes the weak eigenspace.
        for algebra, fusion in itertools.product((False, True), repeat=2):
            p = gpu.Program()
            outputs, encoded = p.compiled_outputs({"pixels": source}, json.dumps(graph), exports,
                                                  algebra, fusion, set(), joint=algebra and fusion)
            if fusion:
                region, = [s for s in json.loads(encoded)["stages"] if s.get("backend") == "cuda-u8-gram"]
                recipe = region["settings"]
                self.assertEqual(region["algorithm"], "source SGEMM")
                self.assertEqual(recipe["annotations"][region["backend"]]["summary"], region["algorithm"])
                self.assertEqual(recipe["scratch_bytes"], frames[0].size * 4)
                self.assertEqual(recipe["extra_bytes"], 3 * recipe["scratch_bytes"])
                self.assertEqual(recipe["extra_launches"], 1)
            p.prepare()
            for index, frame in enumerate(frames):
                source.overwrite(frame.tobytes())
                p.sample(1)
                actual = [np.frombuffer(b.download(), np.float32).reshape(b.shape) for b in outputs]
                if not algebra and not fusion:
                    primitive.append(actual)
                else:
                    for got, expected in zip(actual, primitive[index], strict=True):
                        np.testing.assert_array_equal(got, expected)
        # The same standalone product retains its exact integer implementation.
        p = gpu.Program()
        outputs, encoded = p.compiled_outputs({"pixels": source}, json.dumps(gram), exports[:1],
                                              False, True, set())
        region, = [s for s in json.loads(encoded)["stages"] if s.get("backend") == "cuda-u8-gram"]
        self.assertEqual(region["algorithm"], "wide integer")
        p.prepare()
        thresholds = []
        for frame, (product, _, _) in zip(frames, primitive, strict=True):
            source.overwrite(frame.tobytes())
            p.sample(1)
            actual = np.frombuffer(outputs[0].download(), np.float32).reshape(32, 32)
            expected = np.einsum("ik,jk->ij", frame, frame, dtype=np.float64).astype(np.float32)
            np.testing.assert_array_equal(actual, expected)
            self.assertTrue(np.any(expected != product))
            thresholds.append(np.minimum(expected, product))

        # A one-ULP difference can invert a boolean result. Use the actual
        # two implementations to construct a threshold that distinguishes them.
        threshold = gpu.upload((32, 32), "F32", thresholds[0].tobytes())
        decisions = gram + [op("mask", "greater", "covariance", "threshold")]
        p = gpu.Program()
        outputs, encoded = p.compiled_outputs(
            {"pixels": source, "threshold": threshold}, json.dumps(decisions),
            [("mask", 0)], True, True, set(), joint=True)
        region, = [s for s in json.loads(encoded)["stages"] if s.get("backend") == "cuda-u8-gram"]
        self.assertEqual(region["algorithm"], "source SGEMM")
        p.prepare()
        for frame, cutoff, (product, _, _) in zip(frames, thresholds, primitive, strict=True):
            source.overwrite(frame.tobytes())
            threshold.overwrite(cutoff.tobytes())
            p.sample(1)
            mask = np.frombuffer(outputs[0].download(), np.uint8).reshape(32, 32)
            np.testing.assert_array_equal(mask, (product > cutoff).astype(np.uint8))

    def test_projection_offset_before_discrete_decision(self):
        rng = np.random.default_rng(42)
        basis = rng.normal(size=(32, 32)).astype(np.float32)
        frames = [rng.integers(0, 256, (32, 320 * 512), dtype=np.uint8) for _ in range(2)]
        op = numpy_pca.op
        graph = [op("window", "slice", "basis", slices=[{}, dict(start=7, stop=23)]),
                 op("coefficients", "transpose", "window", axes=[1, 0]),
                 op("samples", "astype", "pixels", target="F32", strategy="Real"),
                 op("projection", "matmul", "coefficients", "samples"),
                 op("head", "slice", "projection", slices=[{}, dict(stop=17)]),
                 op("mask", "greater", "head", "cutoff")]
        inputs = dict(pixels=gpu.upload(frames[0].shape, "U8", frames[0].tobytes()),
                      basis=gpu.upload(basis.shape, "F32", basis.tobytes()),
                      cutoff=gpu.upload((16, 17), "F32", bytes(16 * 17 * 4)))
        reference = []
        for enabled in (False, True):
            p = gpu.Program()
            outputs, encoded = p.compiled_outputs(inputs, json.dumps(graph),
                                                  [("projection", 0), ("mask", 0)],
                                                  enabled, enabled, set(), joint=enabled)
            if enabled:
                region, = [s for s in json.loads(encoded)["stages"]
                           if s.get("backend") == "cuda-u8-projection"]
                self.assertEqual(region["algorithm"], "source SGEMM")
                self.assertEqual(region["settings"]["extra_bytes"], 2 * frames[0].size * 4)
            p.prepare()
            for i, frame in enumerate(frames):
                inputs["pixels"].overwrite(frame.tobytes())
                if enabled:
                    cutoff = reference[i][:, :17].copy()
                    cutoff[::2] = np.nextafter(cutoff[::2], np.float32(-np.inf))
                    inputs["cutoff"].overwrite(cutoff.tobytes())
                p.sample(1)
                result = np.frombuffer(outputs[0].download(), np.float32).reshape(outputs[0].shape)
                if not enabled:
                    reference.append(result)
                    continue
                np.testing.assert_array_equal(result, reference[i])
                actual = np.frombuffer(outputs[1].download(), np.uint8).reshape(16, 17)
                np.testing.assert_array_equal(actual, (reference[i][:, :17] > cutoff).astype(np.uint8))

    def test_horizontal_views_and_mixed_exports(self):
        x = np.arange(-17, 18, dtype=np.float32).reshape(5, 7)
        frames = (x, -x - 3)
        source, alternate = [gpu.upload(a.shape, "F32", a.tobytes()) for a in frames]
        zero = gpu.upload([1], "F32", bytes(4))
        op = numpy_pca.op
        graph = [op("view", "transpose", "x", axes=[1, 0]),
                 op("positive", "greater", "view", "zero"), op("power", "square", "view")]
        p = gpu.Program()
        outputs, encoded = p.compiled_outputs({"x": source, "zero": zero}, json.dumps(graph),
                                              [("power", 0), ("positive", 0)], False, True, {"zero"})
        stages = json.loads(encoded)["stages"]
        fused, = [s for s in stages if s["kind"] == "CooperativeFusion"]
        self.assertEqual(fused["backend"], "cuda-map")
        self.assertCountEqual(fused["settings"]["absorbed"], ["positive", "power"])
        self.assertEqual(fused["settings"]["estimated_bytes"], 9 * x.size + 4)
        self.assertEqual([o.dtype for o in outputs], ["F32", "U8"])
        p.prepare()
        self.assertEqual(p.kernel_count(), 1)
        rings = [gpu.Ring(o, 2) for o in outputs]
        p.prepare_ring([gpu.Ring(source, 2, alternate), *rings])
        for index, frame in enumerate(frames):
            refs = (np.square(frame.T), (frame.T > 0).astype(np.uint8))
            for ring, expected in zip(rings, refs, strict=True):
                actual = np.frombuffer(ring.download(index), expected.dtype).reshape(expected.shape)
                np.testing.assert_array_equal(actual, expected)

    def test_shared_exports_and_downstream_reader(self):
        op = numpy_pca.op
        x = np.arange(-17, 18, dtype=np.float32).reshape(5, 7)
        graph = [op("left", "abs", "x"), op("right", "square", "x"),
                 op("joined", "add", "left", "right"), op("twice", "add", "joined", "joined"),
                 op("total", "sum", "left", axis=[0], keepdims=False)]
        exports = [("twice", 0), ("left", 0), ("total", 0)]
        signatures = []
        for _ in range(2):
            p = gpu.Program()
            source = gpu.upload(x.shape, "F32", x.tobytes())
            outputs, encoded = p.compiled_outputs({"x": source}, json.dumps(graph), exports, False, True, set())
            stages = json.loads(encoded)["stages"]
            fused, = [s for s in stages if s["kind"] == "CooperativeFusion"]
            recipe = fused["settings"]
            self.assertCountEqual(recipe["absorbed"], ["left", "right", "joined", "twice"])
            self.assertEqual(len(recipe["exports"]), 2)
            self.assertEqual(recipe["estimated_bytes"], 3 * x.nbytes)
            self.assertEqual(recipe["original_bytes"], 9 * x.nbytes)
            self.assertEqual(recipe["original_launches"], 4)
            signatures.append(recipe)
            p.prepare()
            for data in (x, -x - 3):
                source.overwrite(data.tobytes())
                p.sample(1)
                left = np.abs(data)
                for buffer, ref in zip(outputs, (2 * (left + data**2), left, left.sum(axis=0)), strict=True):
                    actual = np.frombuffer(buffer.download(), ref.dtype).reshape(buffer.shape)
                    np.testing.assert_array_equal(actual, ref)
        self.assertEqual(*signatures)

    def test_horizontal_group_cannot_cross_external_dependency(self):
        op = numpy_pca.op
        x = np.arange(-12, 13, dtype=np.float32).reshape(5, 5)
        graph = [op("left", "square", "x"), op("t", "transpose", "left", axes=[1, 0]),
                 op("right", "add", "t", "x")]
        p = gpu.Program()
        outputs, encoded = p.compiled_outputs({"x": gpu.upload(x.shape, "F32", x.tobytes())},
                                              json.dumps(graph), [("right", 0), ("left", 0)],
                                              False, True, set())
        for stage in json.loads(encoded)["stages"]:
            self.assertFalse({"left", "right"}.issubset(stage["settings"].get("absorbed", [])))
        p.prepare()
        for output, ref in zip(outputs, (x.T**2 + x, x**2), strict=True):
            np.testing.assert_array_equal(np.frombuffer(output.download(), np.float32).reshape(x.shape), ref)

    def test_materialized_exports_survive_double_conjugation(self):
        x = (np.arange(15).reshape(3, 5) + 2j).astype(np.complex64)
        op = numpy_pca.op
        for tap, fusion in itertools.product((False, True), repeat=2):
            with self.subTest(tap=tap, fusion=fusion):
                graph = [op("power", "square", "x")] if tap else []
                graph += [op("left", "conj", "power" if tap else "x"), op("right", "conj", "left")]
                exports = [("power", 0), ("right", 0)] if tap else [("right", 0)]
                source = gpu.upload(x.shape, "CF32", x.tobytes())
                p = gpu.Program()
                outputs, _ = p.compiled_outputs({"x": source}, json.dumps(graph), exports, True,
                                                fusion, set(), joint=fusion)
                self.assertEqual(len(outputs), len(exports))
                p.prepare()
                for frame in (x, x + np.complex64(3 - 1j)):
                    source.overwrite(frame.tobytes())
                    p.sample(1)
                    for buffer in outputs:
                        actual = np.frombuffer(buffer.download(), np.complex64).reshape(x.shape)
                        np.testing.assert_array_equal(actual, np.square(frame) if tap else frame)

    def test_second_fft_needs_its_own_symmetry_eligibility(self):
        op = numpy_pca.op
        x = np.zeros((16, 3, 5), np.float32)
        x[0] = 0.125
        graph = [op("first", "fft.fft", "x", axis=0, inverse=False, norm="backward"),
                 op("mag", "abs", "first"),
                 op("second", "fft.fft", "mag", axis=0, inverse=False, norm="backward",
                    allow_hermitian=False),
                 op("out", "abs", "second")]
        name = "out"
        for i in range(3):
            graph.append(op(f"power{i}", "square", name))
            name = f"power{i}"
        source = gpu.upload(x.shape, "F32", x.tobytes())
        p = gpu.Program()
        outputs, encoded = p.compiled_outputs({"x": source}, json.dumps(graph),
                                              [("first", 0), (name, 0)], True, False, set())
        second = [s for s in json.loads(encoded)["stages"] if s["kind"] == "numpy.fft.fft"
                  and s["settings"].get("allow_hermitian") is False]
        self.assertEqual(len(second), 1)
        p.prepare()
        for frame in (x, -2*x):
            source.overwrite(frame.tobytes())
            p.sample(1)
            first = np.fft.fft(frame.astype(np.float64), axis=0)
            last = np.abs(np.fft.fft(np.abs(first), axis=0))**8
            for b, t, ref in zip(outputs, (np.complex64, np.float32), (first, last), strict=True):
                np.testing.assert_allclose(np.frombuffer(b.download(), t).reshape(b.shape), ref)

    def test_unsupported_host_hints_keep_legal_source(self):
        op = numpy_pca.op
        x = np.arange(64, dtype=np.float32).reshape(16, 2, 2)
        a = np.ones((2, 1), np.float32)
        b = np.array([[1, 2, -3]], np.float32)
        for key in ("allow_hermitian", "allow_load_callback", "pair_products"):
            with self.subTest(key=key):
                graph = [op("f", "fft.fft", "x", axis=0, inverse=False, norm="backward",
                            **{key: "unsupported"}), op("m", "abs", "f")]
                stages, _ = self.compare_primitive_bits(graph, ["f", "m"], [dict(x=x), dict(x=-x)])
                self.assertIn("numpy.fft.fft", [s["kind"] for s in stages])
        z = x.astype(np.complex64)
        for key in ("allow_store_callback", "allow_atomic_sum", "prefer_fp16"):
            with self.subTest(key=key):
                graph = [op("f", "fft.fft2", "x", axes=[-2, -1], inverse=False,
                            norm="backward", **{key: "unsupported"}), op("m", "abs", "f"),
                         op("s", "sum", "m", axis=[0], keepdims=False)]
                stages, _ = self.compare_primitive_bits(graph, ["s"], [dict(x=z), dict(x=-z)])
                self.assertIn("numpy.fft.fft2", [s["kind"] for s in stages])
        graph = [op("p", "matmul", "a", "b", math_mode=1),
                 op("s", "sum", "p", axis=[1], keepdims=True)]
        stages, _ = self.compare_primitive_bits(graph, ["s"], [dict(a=a, b=b), dict(a=a, b=-b)])
        self.assertIn("numpy.matmul", [s["kind"] for s in stages])

    def test_temporal_float_load_and_replay(self):
        op = numpy_pca.op
        rng = np.random.default_rng(814)
        cases = [(15, 6, 0, True, True), (16, 5, 0, True, True),
                 (31, 6, 0, True, True), (32, 5, 0, False, True),
                 (15, 5, 0, True, True), (16, 5, 1, True, True), (32, 5, 0, True, False)]
        for norm, (n, width, offset, callbacks, store) in itertools.product(
                ("backward", "ortho", "forward"), cases):
            with self.subTest(norm=norm, n=n, width=width, offset=offset, callbacks=callbacks, store=store):
                shape = n+offset, 3, width
                graph = [op("view", "slice", "x", slices=[dict(start=offset)])] if offset else []
                graph += [op("f", "fft.fft", "view" if offset else "x", axis=-3, norm=norm,
                             inverse=False, allow_load_callback=callbacks, allow_store_callback=store)]
                data = gpu.upload(shape, "F32", np.zeros(shape, np.float32).tobytes())
                p = gpu.Program()
                (output,), raw = p.compiled_outputs({"x": data}, json.dumps(graph), [("f", 0)],
                                                    False, True, set())
                stage = json.loads(raw)["stages"][-1]
                if not callbacks:
                    self.assertEqual(stage["callback_status"], "disabled")
                elif offset or (n*width) % 2:
                    self.assertEqual(stage["callback_status"], "ineligible-layout")
                else:
                    self.assertIn(stage["callback_status"], ("active", "fallback"))
                active = stage["callback_status"] == "active"
                callback_path = "cufft-f32-load-store" if store and norm != "backward" else "cufft-f32-load"
                self.assertEqual(stage["backend"], callback_path if active else "fft-f32-convert")
                p.prepare()
                for _ in range(2):
                    frame = rng.normal(size=shape).astype(np.float32)
                    data.overwrite(frame.tobytes())
                    p.sample(1)
                    expected = np.fft.fft(frame[offset:].astype(np.float64), axis=0, norm=norm)
                    actual = np.frombuffer(output.download(), np.complex64).reshape(output.shape)
                    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6 * abs(expected).max())

    def primitive_fft(self, inputs, graph, exports, constants=()):
        program = gpu.Program()
        outputs, raw = program.compiled_outputs(inputs, json.dumps(graph), exports, False, False, set(constants))
        self.assertEqual([s["kind"] for s in json.loads(raw)["stages"]], [s["kind"] for s in graph])
        program.prepare()
        return program, outputs

    def check_fft_export(self, output, primitive, expected, *, atol):
        complex_result = np.iscomplexobj(expected)
        self.assertEqual(expected.dtype, np.complex128 if complex_result else np.float64)
        kind, dtype = ("CF32", np.complex64) if complex_result else ("F32", np.float32)

        def read(buffer):
            self.assertEqual((tuple(buffer.shape), buffer.dtype), (expected.shape, kind))
            return np.frombuffer(buffer.download(), dtype).reshape(buffer.shape)

        actual, control = read(output), read(primitive)
        np.testing.assert_allclose(control, expected, rtol=2e-5, atol=atol)
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=atol)
        np.testing.assert_allclose(actual, control, rtol=2e-5, atol=atol)

    def test_shared_fft_reprices_sensor_and_real_inputs(self):
        op = numpy_pca.op
        for dtype, n, norm, callbacks, image, winner in (
                ("U8", 16, "backward", True, (5, 7), "original"),
                ("U8", 16, "backward", False, (5, 7), "original"),
                ("U8", 15, "backward", True, (5, 7), "original"),
                ("U8", 15, "backward", True, (333, 359), "heuristic"),
                ("U8", 15, "backward", False, (5, 7), "original"),
                ("F32", 15, "ortho", True, (5, 7), "original"),
                ("F32", 15, "ortho", True, (97, 129), "heuristic")):
            with self.subTest(dtype=dtype, n=n, callbacks=callbacks, image=image):
                graph = [op("samples", "astype", "x", target="F32", strategy="Real")] if dtype == "U8" else []
                source = "samples" if graph else "x"
                graph += [op("fft", "fft.fft", source, axis=0, norm=norm, inverse=False,
                             allow_load_callback=callbacks),
                          op("magnitude", "abs", "fft")]
                for i in range(4):
                    graph.append(op(f"square{i}", "square", graph[-1]["name"]))
                frames = np.zeros((2, n, *image), np.uint8 if dtype == "U8" else np.float32)
                frames[0, 0] = 1 if dtype == "U8" else np.sqrt(n) * 0.75
                frames[1, 3] = 2 if dtype == "U8" else np.sqrt(n) * 1.125
                x = gpu.upload(frames[0].shape, dtype, frames[0].tobytes())
                exports = [("fft", 0), ("square3", 0)]
                control, primitive = self.primitive_fft({"x": x}, graph, exports)
                p = gpu.Program()
                outputs, raw = p.compiled_outputs({"x": x}, json.dumps(graph), exports,
                                                  True, True, set(), joint=True)
                info = json.loads(raw)
                report = info["joint_selection"]
                self.assertEqual(report["selected"], winner)
                forms = {r["label"]: r for r in report["forms"]}
                self.assertEqual(report["launch_bytes"], 1 << 20)
                for form in forms.values():
                    self.assertEqual(form["score"], form["bytes"] + (form["launches"] << 20))
                # The two unaligned normalized float shapes require a complex
                # conversion round trip and a separate scaling pass.
                dense = 56
                if dtype == "U8":
                    dense = 21 if callbacks and frames[0].nbytes % 8 == 0 else 37
                    # The packed plan always launches a binding or staging kernel.
                    self.assertEqual(forms["heuristic"]["launches"], 5)
                self.assertEqual(forms["original"]["bytes"], dense * frames[0].size)
                stages = info["stages"]
                self.assertEqual(any(s["kind"] == "numpy._expand" for s in stages), winner == "heuristic")
                if winner == "original" and dtype == "U8":
                    sensor, = [s for s in stages if s["settings"].get("schedule") == "sensor"]
                    self.assertFalse(any("_outputs" in s["settings"] for s in stages))
                    if not callbacks:
                        self.assertEqual(sensor["backend"], "fft-sensor-convert")
                        self.assertEqual(sensor["callback_status"], "disabled")
                    elif n == 16:
                        self.assertIn(sensor["callback_status"], ("active", "fallback"))
                        self.assertEqual(sensor["callback_status"] == "active",
                                         sensor["backend"] == "cufft-sensor-load")
                if dtype == "U8" and n == 15 and callbacks:
                    # The dense form must use the conversion kernel.
                    _, raw = gpu.Program().compiled_outputs({"x": x}, json.dumps(graph), exports,
                                                             False, True, set())
                    dense, = [s for s in json.loads(raw)["stages"] if s["settings"].get("schedule") == "sensor"]
                    self.assertEqual(dense["backend"], "fft-sensor-convert")
                    self.assertEqual(dense["callback_status"], "ineligible-layout")
                p.prepare()
                for frame in frames:
                    x.overwrite(frame.tobytes())
                    control.sample(1)
                    p.sample(1)
                    f = np.fft.fft(frame.astype(np.float64), axis=0, norm=norm)
                    power = np.abs(f)
                    for _ in range(4):
                        power = np.square(power)
                    for buffer, plain, ref in zip(outputs, primitive, (f, power), strict=True):
                        self.check_fft_export(buffer, plain, ref, atol=2e-6)

    def test_joint_policy_and_deduplication(self):
        x = (np.arange(35).reshape(5, 7) + 2j).astype(np.complex64)
        bindings = {"x": gpu.upload(x.shape, "CF32", x.tobytes())}
        op = numpy_pca.op
        for graph, labels in (
            ([op("value", "abs", "x")], ["heuristic"]),
            ([op("phase", "conj", "x"), op("value", "abs", "phase")], ["heuristic", "original"]),
        ):
            p = gpu.Program()
            result, raw = p.compiled_outputs(bindings, json.dumps(graph), [("value", 0)],
                                             True, True, set(), joint=True)
            info = json.loads(raw)
            report = info["joint_selection"]
            self.assertEqual(info["cooperative_pass_calls"], len(labels))
            self.assertEqual([form["label"] for form in report["forms"]], labels)
            self.assertEqual(report["fusion_trials"], len(labels))
            self.assertIn("canonical", report["pruned"])
            self.assertEqual(report["selected"], "heuristic")
            self.assertEqual(report["forms"][0]["bytes"], x.nbytes + np.abs(x).nbytes)
            p.prepare()
            np.testing.assert_allclose(np.frombuffer(result[0].download(), np.float32).reshape(x.shape),
                                       np.abs(x), rtol=2e-6)
            _, frozen = gpu.Program().compiled_outputs(bindings, json.dumps(graph), [("value", 0)],
                                                       True, True, set())
            self.assertNotIn("joint_selection", json.loads(frozen))
            with self.assertRaisesRegex(ValueError, "both algebra and fusion"):
                gpu.Program().compiled_outputs(bindings, json.dumps(graph), [("value", 0)],
                                               False, True, set(), joint=True)

    def test_joint_form_identity(self):
        op = numpy_pca.op

        def ids(a="a", b="b", *, swap=False, reverse=False, shape=(5, 7)):
            data = np.arange(35, dtype=np.float32).reshape(shape)
            inputs = {name: gpu.upload(shape, "F32", data.tobytes()) for name in ("left", "right")}
            args = ("right", "left") if swap else ("left", "right")
            graph = [op(a, "subtract", *args), op(b, "square", a)]
            outputs = [(a, 0), (b, 0)]
            _, raw = gpu.Program().compiled_outputs(
                inputs, json.dumps(graph), outputs[::-1] if reverse else outputs,
                True, True, set(), joint=True)
            form = json.loads(raw)["joint_selection"]["forms"][0]
            return form["id"], form["fused_id"]

        baseline = ids()
        self.assertEqual(ids("node_874", "node_9"), baseline)
        self.assertNotEqual(baseline[0], baseline[1])
        for other in (ids(swap=True), ids(reverse=True), ids(shape=(7, 5))):
            self.assertNotEqual(other[0], baseline[0])
            self.assertNotEqual(other[1], baseline[1])

    def test_joint_matrix_and_conjugation(self):
        op = numpy_pca.op
        x = (np.arange(35).reshape(5, 7) + 2j).astype(np.complex64)
        y = (np.arange(15).reshape(5, 3) - 1j).astype(np.complex64)
        graph = [op("view", "transpose", "x", axes=[1, 0]), op("left", "conj", "view"),
                 op("product", "matmul", "left", "y"), op("right", "conj", "product"),
                 op("value", "abs", "right")]
        bindings = {k: gpu.upload(a.shape, "CF32", a.tobytes()) for k, a in {"x": x, "y": y}.items()}
        program = gpu.Program()
        outputs, encoded = program.compiled_outputs(bindings, json.dumps(graph), [("value", 0)],
                                                    True, True, set(), joint=True)
        report = json.loads(encoded)["joint_selection"]
        self.assertEqual([form["label"] for form in report["forms"]], ["heuristic", "original", "canonical"])
        winner = min(report["forms"], key=lambda form: (form["score"], form["bytes"], form["launches"]))
        self.assertEqual(report["selected"], winner["label"])
        program.prepare()
        for data in (x, x + np.complex64(1 - 2j)):
            bindings["x"].overwrite(data.tobytes())
            program.sample(1)
            actual = np.frombuffer(outputs[0].download(), np.float32).reshape(outputs[0].shape)
            np.testing.assert_allclose(actual, np.abs(data.T.conj() @ y), rtol=2e-5, atol=2e-5)

    def test_ordered_outputs_and_view_rebinding(self):
        x = np.arange(-7, 8, dtype=np.float32).reshape(3, 5)
        frames = (x, x + 3)
        op = numpy_pca.op
        graph = [op("power", "square", "x"), op("t", "transpose", "power", axes=[1, 0]),
                 op("twice", "add", "t", "t")]
        exports = [("twice", 0), ("power", 0)]
        for algebra, fusion in itertools.product((False, True), repeat=2):
            with self.subTest(algebra=algebra, fusion=fusion):
                p = gpu.Program()
                inputs = [gpu.upload(a.shape, "F32", a.tobytes()) for a in frames]
                outputs, raw = p.compiled_outputs({"x": inputs[0]}, json.dumps(graph), exports,
                                                   algebra, fusion, set())
                evidence = json.loads(raw)
                self.assertEqual(evidence["algebraic_pass_calls"], int(algebra))
                self.assertEqual(evidence["cooperative_pass_calls"], int(fusion))
                self.assertEqual(evidence["requested_outputs"], [list(e) for e in exports])
                self.assertEqual([tuple(o.shape) for o in outputs], [x.T.shape, x.shape])
                p.prepare()
                rings = [gpu.Ring(o, 2) for o in outputs]
                p.prepare_ring([gpu.Ring(inputs[0], 2, inputs[1]), *rings])
                for slot, frame in enumerate(frames):
                    for ring, expected in zip(rings, (2 * frame.T**2, frame**2), strict=True):
                        actual = np.frombuffer(ring.download(slot), np.float32).reshape(expected.shape)
                        np.testing.assert_array_equal(actual, expected)

    def test_invalid_export_boundaries(self):
        x = np.arange(15, dtype=np.float32).reshape(3, 5)
        source = gpu.upload(x.shape, "F32", x.tobytes())
        op = numpy_pca.op
        graph = [op("power", "square", "x")]
        for exports in ([], [("power", 0)] * 2, [("x", 0)], [("power", -1)], [("unknown", 0)]):
            with self.subTest(exports=exports), self.assertRaises(ValueError):
                gpu.Program().compiled_outputs({"x": source}, json.dumps(graph), exports,
                                               False, False, set())
        with self.assertRaisesRegex(ValueError, "distinct resident buffers"):
            gpu.Program().compiled_outputs({"x": source, "y": source}, json.dumps(graph),
                                           [("power", 0)], False, False, set())
        boundary = dict(name="bad", kind="FrameBoundary", inputs=["x"], settings={})
        with self.assertRaisesRegex(ValueError, "reserved"):
            gpu.Program().compiled_graph({"x": source}, json.dumps([boundary]), False, set())
        for stages in (
            [op("view", "transpose", "x", axes=[1, 0])],
            [*graph, op("view", "transpose", "power", axes=[1, 0])],
            [*graph, op("view", "slice", "power", slices=[dict(start=1, stop=3, step=1)])],
        ):
            with self.subTest(stages=stages), self.assertRaisesRegex(ValueError, "Study exports"):
                gpu.Program().compiled_outputs({"x": source}, json.dumps(stages), [("view", 0)],
                                               False, False, set())

    def test_legacy_repeated_mutable_buffer(self):
        x = np.arange(15, dtype=np.float32).reshape(3, 5)
        source = gpu.upload(x.shape, "F32", x.tobytes())
        graph = json.dumps([numpy_pca.op("twice", "add", "x", "y")])
        bindings = {"x": source, "y": source}
        with self.assertRaisesRegex(ValueError, "distinct resident buffers"):
            gpu.Program().compiled_graph(bindings, graph, True, {"x"})
        for enabled in (False, True):
            program = gpu.Program()
            out, _ = program.compiled_graph(bindings, graph, enabled, set())
            program.prepare()
            for data in (x, x + 3):
                source.overwrite(data.tobytes())
                program.sample(1)
                np.testing.assert_array_equal(np.frombuffer(out.download(), np.float32).reshape(x.shape),
                                              data + data)

    def test_center_short_sensor_packet(self):
        x = np.arange(16*5*7, dtype=np.uint8).reshape(16, 5, 7)
        stages = [
            numpy_pca.op("samples", "astype", "input", target="F32", strategy="Real"),
            dict(name="mean", kind="Mean", inputs=["samples"], settings=dict(axis=[0], keepdims=True)),
            numpy_pca.op("centered", "subtract", "samples", "mean"),
        ]
        program = gpu.Program()
        source = gpu.upload(x.shape, "U8", x.tobytes())
        out, raw = program.compiled_graph({"input": source}, json.dumps(stages), True, set())
        self.assertEqual([s.get("backend") for s in json.loads(raw)["stages"]], ["cuda-reduce-broadcast"])
        program.prepare()
        for frame in (x, x[::-1]):
            source.overwrite(frame.tobytes())
            program.sample(1)
            actual = np.frombuffer(out.download(), np.float32).reshape(out.shape)
            np.testing.assert_array_equal(actual, frame - frame.mean(axis=0, keepdims=True))

    def test_byte_broadcast_uses_additive_reduction_capability(self):
        op = numpy_pca.op
        x = np.arange(16*5*7, dtype=np.uint8).reshape(16, 5, 7)
        for kind in ("Mean", "Sum", "numpy.sum"):
            with self.subTest(kind=kind):
                stages = [op("samples", "astype", "input", target="F32", strategy="Real"),
                          dict(op("reduce", "sum", "samples", axis=[0], keepdims=True), kind=kind),
                          op("difference", "subtract", "reduce", "samples")]
                p = gpu.Program()
                source = gpu.upload(x.shape, "U8", x.tobytes())
                out, encoded = p.compiled_graph({"input": source}, json.dumps(stages), True, set())
                paths = [s.get("backend") for s in json.loads(encoded)["stages"]]
                self.assertEqual(paths, ["cuda-reduce-broadcast"])
                p.prepare()
                for frame in (x, x[::-1]):
                    source.overwrite(frame.tobytes())
                    p.sample(1)
                    actual = np.frombuffer(out.download(), np.float32).reshape(out.shape)
                    statistic = np.mean if kind == "Mean" else np.sum
                    expected = statistic(frame.astype(np.float64), axis=0, keepdims=True) - frame
                    np.testing.assert_array_equal(actual, expected)

    def test_packet_hermitian_signed_bands(self):
        op = numpy_pca.op
        for n, axis in ((15, 1), (16, -3)):
            with self.subTest(n=n, axis=axis):
                x = np.arange(n*3*5, dtype=np.uint8).reshape(1, n, 3, 5)
                source = gpu.upload(x.shape, "U8", x.tobytes())
                p = gpu.Program()
                graph = [op("float", "astype", "x", target="F32", strategy="Real"),
                         op("fft", "fft.fft", "float", axis=axis, inverse=False, norm="backward"),
                         op("lo", "slice", "fft", slices=[{}, dict(start=0, stop=4)]),
                         op("hi", "slice", "fft", slices=[{}, dict(start=n-4, stop=n)]),
                         op("bins", "concatenate", "lo", "hi", axis=1),
                         op("out", "fft.fft2", "bins", axes=[-2, -1], inverse=False, norm="ortho")]
                (output,), encoded = p.compiled_outputs({"x": source}, json.dumps(graph),
                                                       [("out", 0)], True, True, set(), joint=False)
                plan, = [s["settings"]["plan"] for s in json.loads(encoded)["stages"]
                         if s["settings"].get("schedule") == "hermitian"]
                self.assertEqual(plan["representatives"], 5)
                p.prepare()
                for frame in (x, 255-x):
                    source.overwrite(frame.tobytes())
                    p.sample(1)
                    fft = np.fft.fft(frame.astype(np.float64), axis=1)
                    ref = np.fft.fft2(fft[:, [0, 1, 2, 3, n-4, n-3, n-2, n-1]], norm="ortho")
                    actual = np.frombuffer(output.download(), np.complex64).reshape(output.shape)
                    np.testing.assert_allclose(actual, ref, rtol=2e-5, atol=2e-6 * abs(ref).max())

    def test_packet_hermitian_product_replay(self):
        op = numpy_pca.op
        rng = np.random.default_rng(42)
        def field(shape):
            return (rng.normal(size=shape) + 1j*rng.normal(size=shape)).astype(np.complex64)
        x, lens = field((2, 4, 5, 7)), field((5, 7))
        for paired, callbacks in itertools.product((False, True), repeat=2):
            with self.subTest(paired=paired, callbacks=callbacks):
                graph = [op("expand", "_expand", "x", spatial=False, lookup=[1, 3, -4, -3, -2],
                            pair_products=paired),
                         op("weighted", "multiply", "expand", "lens"),
                         op("out", "fft.fft2", "weighted", axes=[-2, -1], inverse=False,
                            norm="ortho", allow_load_callback=callbacks)]
                inputs = {k: gpu.upload(v.shape, "CF32", v.tobytes())
                          for k, v in (("x", x), ("lens", lens))}
                p = gpu.Program()
                (output,), encoded = p.compiled_outputs(inputs, json.dumps(graph), [("out", 0)],
                                                       True, True, set())
                stage, = [s for s in json.loads(encoded)["stages"]
                          if s["settings"].get("schedule") == "hermitian"]
                self.assertEqual(stage["settings"]["plan"]["paired"], paired)
                backend = "cufft-hermitian-paired-store" if paired else "cufft-hermitian-load"
                self.assertEqual(stage["backend"], backend if callbacks else "fft-hermitian-separate")
                self.assertEqual(stage["callback_status"], "active" if callbacks else "disabled")
                p.prepare()
                for frame, weight in ((x, lens), (x.conj(), -lens)):
                    inputs["x"].overwrite(frame.tobytes())
                    inputs["lens"].overwrite(weight.tobytes())
                    p.sample(1)
                    expanded = np.concatenate((frame[:, [0, 2]], frame[:, [3, 2, 1]].conj()), 1)
                    ref = np.fft.fft2(expanded.astype(np.complex128)*weight, norm="ortho")
                    actual = np.frombuffer(output.download(), np.complex64).reshape(output.shape)
                    np.testing.assert_allclose(actual, ref, rtol=2e-5, atol=2e-6 * abs(ref).max())

    def test_composed_plane_maps_and_observed_intermediate(self):
        op = numpy_pca.op
        x = np.arange(16*3*5, dtype=np.float32).reshape(16, 3, 5) % 17 - 8
        graph = [op("fft", "fft.fft", "x", axis=0, inverse=False, norm="backward"),
                 op("lo", "slice", "fft", slices=[dict(start=1, stop=6, step=2)]),
                 op("hi", "slice", "fft", slices=[dict(start=15, stop=10, step=-2)]),
                 op("stack", "concatenate", "hi", "lo", axis=0),
                 op("a", "slice", "stack", slices=[dict(start=0, stop=2)]),
                 op("b", "slice", "stack", slices=[dict(start=3, stop=5)]),
                 op("bands", "concatenate", "a", "b", axis=-3),
                 op("reverse", "slice", "bands", slices=[dict(step=-1)]),
                 op("result", "copy", "reverse")]
        final, intermediate = [3, 1, 13, 15], [15, 13, 11, 1, 3, 5]
        for tap, joint in itertools.product((False, True), repeat=2):
            with self.subTest(tap=tap, joint=joint):
                source = gpu.upload(x.shape, "F32", x.tobytes())
                p = gpu.Program()
                exports = [("result", 0), ("stack", 0)] if tap else [("result", 0)]
                outputs, encoded = p.compiled_outputs({"x": source}, json.dumps(graph), exports,
                                                      True, True, set(), joint=joint)
                info = json.loads(encoded)
                stages = info["stages"]
                if tap and joint:
                    self.assertEqual(info["joint_selection"]["selected"], "original")
                    dense, = [s for s in stages if s["settings"].get("schedule") == "sensor"]
                    self.assertIn(dense["backend"], ("cufft-f32-load", "fft-f32-convert"))
                else:
                    plan, = [s["settings"]["plan"] for s in stages
                             if s["settings"].get("schedule") == "hermitian"]
                    self.assertEqual(plan["bins"], intermediate if tap else final)
                p.prepare()
                for frame in (x, np.roll(-x, 1, axis=0)):
                    source.overwrite(frame.tobytes())
                    p.sample(1)
                    fft = np.fft.fft(frame.astype(np.float64), axis=0)
                    for buf, bins in zip(outputs, [final, intermediate][:len(outputs)], strict=True):
                        actual = np.frombuffer(buf.download(), np.complex64).reshape(buf.shape)
                        np.testing.assert_allclose(actual, fft[bins], rtol=2e-6, atol=4e-6)

    def test_map_plane_sum_preserves_tree_broadcasts_and_taps(self):
        op = numpy_pca.op
        for prefix, reverse, tap, sliced in (((), False, True, False), ((), True, True, True),
                                             ((1,), True, True, False), ((1,), False, False, False),
                                             ((2,), True, False, False)):
            with self.subTest(prefix=prefix, reverse=reverse, tap=tap, sliced=sliced):
                shape = (*prefix, 16 if sliced else 14, 5, 7)
                rng = np.random.default_rng(814)
                x = rng.standard_normal(shape, dtype=np.float32)
                weights = rng.standard_normal((*prefix, 14, 1, 1), dtype=np.float32)
                depth = np.array(14., dtype=np.float32)
                left, right = ("w", "samples") if reverse else ("samples", "w")
                graph = [op("samples", "abs", "view" if sliced else "x"),
                         op("terms", "subtract", left, right),
                         op("total", "sum", "terms", axis=[-3], keepdims=bool(prefix)),
                         op("image", "divide", "total", "d")]
                if sliced:
                    graph.insert(0, op("view", "slice", "x",
                                       slices=[dict(start=1, stop=15), {}, dict(step=-1)]))
                frames = [dict(x=x, w=weights, d=depth), dict(x=x*0.5, w=-weights, d=depth)]
                names = ["image", "total", "samples"] if tap else ["image"]

                def fp64(frame):
                    x = frame["x"][1:15, :, ::-1] if sliced else frame["x"]
                    samples = np.abs(x.astype(np.float64))
                    values = (samples - frame["w"]) * (-1. if reverse else 1.)
                    total = values.sum(axis=-3, keepdims=bool(prefix))
                    expected = {"samples": samples, "total": total, "image": total/14.}
                    return {name: (expected[name], 4e-6) for name in names}

                stages, _ = self.compare_primitive_bits(graph, names, frames, fp64, constants=("d",))
                paths = [s.get("backend") for s in stages]
                if sliced:
                    self.assertIn("cuda-map-plane-sum", paths)
                    reduction = stages[paths.index("cuda-map-plane-sum")]
                    self.assertIn("samples", reduction["settings"]["absorbed"])
                    self.assertEqual(len([s for s in stages if s["kind"] == "CooperativeFusion"]), 1)
                elif prefix == (2,):
                    self.assertNotIn("cuda-map-plane-sum", paths)
                else:
                    self.assertEqual(paths, ["cuda-map-plane-sum"])

    def test_mixed_plane_reductions_and_multiple_lane_groups(self):
        op = numpy_pca.op
        x = np.arange(9*3*7, dtype=np.float32).reshape(9, 3, 7) % 19 - 9
        inputs = {"x": gpu.upload(x.shape, "F32", x.tobytes())}
        graph, weights = [], {}
        for i in range(5):
            data = "x"
            if i:
                w = np.arange(9, dtype=np.float32).reshape(9, 1, 1) - i
                weights[i] = w
                inputs[f"w{i}"] = gpu.upload(w.shape, "F32", w.tobytes())
                args = ["x", f"w{i}"]
                graph.append(op(f"scaled{i}", "multiply", *(args if i%2 else args[::-1])))
                data = f"scaled{i}"
                if i == 2:
                    graph.append(op("materialized", "copy", data))
                    data = "materialized"
            graph.append(op(f"total{i}", "sum", data, axis=[-3], keepdims=bool(i%2)))
        order = [4, 1, 0, 3, 2]
        p = gpu.Program()
        outputs, encoded = p.compiled_outputs(inputs, json.dumps(graph),
                                              [(f"total{i}", 0) for i in order],
                                              True, True, set(inputs) - {"x"}, joint=True)
        stages = json.loads(encoded)["stages"]
        counts = [len(s["settings"]["exports"]) for s in stages
                  if s.get("backend") == "cuda-weighted-sums"]
        self.assertCountEqual(counts, [2, 3])
        p.prepare()
        for frame in (x, 2 - x):
            inputs["x"].overwrite(frame.tobytes())
            p.sample(1)
            for buf, i in zip(outputs, order, strict=True):
                expected = (frame.astype(np.float64)*weights.get(i, 1)).sum(0, keepdims=bool(i%2))
                actual = np.frombuffer(buf.download(), np.float32).reshape(buf.shape)
                np.testing.assert_array_equal(actual, expected)

    def test_spectral_operand_order(self):
        for case in numpy_spectral.CASES:
            with self.subTest(experiment=case.ID):
                rows = measure(case, Path(gpu.__file__).parent, case.FREQUENCIES[0], 5, 7,
                               "same", validate_only=True)
                self.assertEqual([row["candidate"] for row in rows],
                                 ["decomposed", "volume-first", "cooperative"])
                for row in rows:
                    self.assertEqual(len(row["evidence"]["max_abs_errors"]), 2)

    def test_evaluated_scalar_in_broadcast(self):
        x = np.arange(60, dtype=np.float32).reshape(4, 3, 5)
        op = numpy_pca.op
        stages = [
            dict(name="mean", kind="Mean", inputs=["input"], settings=dict(axis=[0], keepdims=True)),
            op("minus_one", "scalar", value=-1., dtype="F32", device="Device"),
            op("neg", "multiply", "mean", "minus_one"),
            op("center", "add", "input", "neg"),
        ]
        p = gpu.Program()
        inputs = {"input": gpu.upload(x.shape, "F32", x.tobytes())}
        out, raw = p.compiled_graph(inputs, json.dumps(stages), True, set())
        self.assertIn("cuda-map", [s.get("backend") for s in json.loads(raw)["stages"]])
        p.prepare()
        p.sample(2)
        actual = np.frombuffer(out.download(), np.float32).reshape(out.shape)
        np.testing.assert_array_equal(actual, x - x.mean(axis=0, keepdims=True))

    def test_flatfield_boundaries_and_zero_background(self):
        ff = numpy_flatfield
        shape = ff.IMAGES[0]
        image = np.ones(shape, np.float32)
        image[:12, -9:] = 10
        aux = ff.prepare_inputs(shape)
        params = {name: gpu.upload(v.shape, "F32", v.tobytes()) for name, v in aux.items()}
        reflected = ff.python_reference(image, **aux)
        periodic = ff.python_reference(image, mode="wrap", **aux)
        self.assertGreater(np.max(np.abs(reflected - periodic)), 0.1)
        for key in ("spatial", "fft-periodic", "fft-reflect"):
            with self.subTest(candidate=key):
                source = gpu.upload(shape, "F32", image.tobytes())
                p = gpu.Program()
                out, _ = ff.local_candidate(p, source, params, key)
                p.prepare()
                expected = periodic if key == "fft-periodic" else reflected
                np.testing.assert_allclose(np.frombuffer(out.download(), np.float32).reshape(shape),
                                           expected, rtol=2e-5, atol=2e-5)
                source.overwrite(bytes(image.nbytes))
                self.assertEqual(source.download(), bytes(image.nbytes))
                p.sample(1)
                np.testing.assert_array_equal(np.frombuffer(out.download(), np.float32), 0)

    def test_pca_projection_boundaries(self):
        recipe = numpy_pca.Projection()
        # A partial final block also exercises the shared-memory transpose.
        rng = np.random.default_rng(42)
        x = (rng.normal(size=(32, 257)) + 1j * rng.normal(size=(32, 257))).astype(np.complex64)
        vectors = recipe.prepare_inputs(x.shape)["vectors"]
        vectors[:, 16:] = np.nan  # Catch compact indexing of the strided coefficient view.
        expected = recipe.python_reference(x, vectors)
        inputs = {k: gpu.upload(v.shape, "CF32", v.tobytes()) for k, v in dict(input=x, vectors=vectors).items()}
        for candidate in recipe.CANDIDATES:
            key = candidate["id"]
            with self.subTest(candidate=key):
                p = gpu.Program()
                if candidate["role"] == "local":
                    out, info = recipe.local_candidate(p, inputs["input"], inputs, key)
                else:
                    out, raw = p.compiled_graph(inputs, json.dumps(recipe.STAGES), key == "cooperative", set())
                    info = json.loads(raw)
                evidence = recipe.execution_evidence(key, x.shape, info)
                self.assertEqual(evidence["intermediate_bytes"] == 0, key in ("projection-abs-sum", "handwritten", "cooperative"))
                self.assertEqual((tuple(out.shape), out.dtype), ((257,), "F32"))
                p.prepare()
                p.sample(2)
                np.testing.assert_allclose(np.frombuffer(out.download(), np.float32), expected,
                                           rtol=2e-5, atol=2e-5)
                if key == "cooperative":
                    vectors[:, :16] *= 0.25
                    inputs["vectors"].overwrite(vectors.tobytes())
                    p.sample(1)
                    np.testing.assert_allclose(np.frombuffer(out.download(), np.float32), expected * 0.25,
                                               rtol=2e-5, atol=2e-5)

    def test_numpy_matmul_epilogue_selection(self):
        rng = np.random.default_rng(814)
        op = numpy_pca.op
        for variant in ("offset", "fewer", "packed", "row-major", "axis", "keepdims",
                        "shared-product", "shared-magnitude"):
            with self.subTest(variant=variant):
                def values(shape):
                    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)

                x = values((32, 16))
                v = values((32, 16 if variant == "packed" else 32))
                start, count = (4 if variant == "offset" else 0), (8 if variant == "fewer" else 16)
                axis, keep = (0 if variant == "axis" else -1), variant == "keepdims"
                a = x.T if variant == "row-major" else x
                inputs = {k: gpu.upload(t.shape, "CF32", t.tobytes()) for k, t in dict(input=a, rhs=v).items()}
                stages = [] if variant == "row-major" else [op("left", "transpose", "input", axes=[1, 0])]
                left = "left" if stages else "input"
                stages.extend([op("right", "slice", "rhs", slices=[{}, dict(start=start, stop=start+count)]),
                               op("product", "matmul", left, "right", math_mode="default"),
                               op("abs", "abs", "product"),
                               op("result", "sum", "abs", axis=[axis], keepdims=keep)])
                product = x.T @ v[:, start:start+count]
                expected = np.abs(product).sum(axis=axis, keepdims=keep)
                if variant.startswith("shared"):
                    shared = "product" if variant == "shared-product" else "abs"
                    stages.append(op("mix", "add", shared, "result"))
                    expected = (product if shared == "product" else np.abs(product)) + expected
                p = gpu.Program()
                out, raw = p.compiled_graph(inputs, json.dumps(stages), True, set())
                emitted = json.loads(raw)["stages"]
                paths = [s.get("backend") for s in emitted]
                fused = variant in ("offset", "fewer", "packed", "keepdims")
                self.assertEqual("cuda-matmul-transform-reduce" in paths, fused)
                self.assertEqual(any(s["kind"] == "numpy.matmul" for s in emitted), not fused)
                if variant in ("row-major", "shared-product"):
                    self.assertIn("cuda-transform-sum-row8", paths)
                p.prepare()
                actual = np.frombuffer(out.download(), expected.dtype).reshape(out.shape)
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)

    def test_generated_matmul_reductions(self):
        rng = np.random.default_rng(815)
        case = numpy_pca.MatmulReduction
        for recipe in (*numpy_pca.MATMUL_CASES,
                       case("complex64", 19, 7, ("conj", "abs", "square"), "mean", 3),
                       case("float32", 11, 5, (), "mean"),
                       case("float32", 65, 8, ("square",), "sum"),
                       case("complex64", 17, 33, ("abs",), "sum")):
            inner = recipe.IMAGES[0][0]
            with self.subTest(case=recipe.ID):
                x = rng.normal(size=(inner, 259))
                if recipe.INPUT_DTYPE == "complex64":
                    x = x + 1j * rng.normal(size=x.shape)
                x = x.astype(recipe.INPUT_DTYPE)
                aux = recipe.prepare_inputs(x.shape)
                expected = recipe.python_reference(x, **aux)
                dtype = "CF32" if np.iscomplexobj(x) else "F32"
                inputs = {k: gpu.upload(v.shape, dtype, v.tobytes()) for k, v in dict(input=x, **aux).items()}
                p = gpu.Program()
                out, raw = p.compiled_graph(inputs, json.dumps(recipe.STAGES), True, set())
                info = json.loads(raw)
                evidence = recipe.execution_evidence("cooperative", x.shape, info)
                fused = inner <= 64 and recipe.width <= 32
                self.assertEqual(evidence["intermediate_bytes"] == 0, fused)
                self.assertEqual(info["stages"][-1].get("backend") == "cuda-matmul-transform-reduce", fused)
                self.assertEqual((tuple(out.shape), out.dtype), (expected.shape, "F32"))
                p.prepare()
                p.sample(1)
                np.testing.assert_allclose(np.frombuffer(out.download(), np.float32), expected,
                                           rtol=2e-5, atol=2e-5)

    def test_joint_fft2_prices_maps_bindings_and_normalization(self):
        op = numpy_pca.op
        x = np.arange(16, dtype=np.float32).reshape((4, 2, 2)).astype(np.complex64)
        lens = np.array([[1, 1j], [-1, -1j]], np.complex64)
        for callbacks, load, post in itertools.product((False, True), repeat=3):
            if not (load or post):
                continue
            with self.subTest(callbacks=callbacks, load=load, post=post):
                bindings = {"x": gpu.upload(x.shape, "CF32", x.tobytes())}
                graph = []
                if load:
                    bindings["q"] = gpu.upload(lens.shape, "CF32", lens.tobytes())
                    graph.append(op("field", "multiply", "x", "q"))
                graph.append(op("fft", "fft.fft2", "field" if load else "x", axes=[-2, -1],
                                inverse=False, norm="ortho", allow_store_callback=callbacks))
                if post:
                    graph.append(op("result", "abs", "fft"))
                p = gpu.Program()
                outputs, encoded = p.compiled_outputs(
                    bindings, json.dumps(graph), [("result" if post else "fft", 0)],
                    True, True, {"q"} if load else set(), joint=True)
                info = json.loads(encoded)
                stage, = info["stages"]
                work = stage["settings"]["fft2_work"]
                self.assertEqual(work, dict(load=load, project=post, callbacks=callbacks,
                                            reduction=False, scale=not post))
                trial, = info["joint_selection"]["forms"]
                # The two transform axes include one additional complex
                # round trip. A standalone output scale is another pass.
                maps = 0 if callbacks else int(load) + int(post)
                traffic = x.nbytes + (lens.nbytes if load else 0)
                traffic += x.real.nbytes if post else x.nbytes
                traffic += 2 * x.nbytes * (1 + maps + int(not post))
                self.assertEqual(trial["bytes"], traffic)
                self.assertEqual(trial["launches"], 1 + maps + int(callbacks) + int(not post))
                p.prepare()
                for values in (x, x * 2):
                    bindings["x"].overwrite(values.tobytes())
                    p.sample(1)
                    field = (values * lens if load else values).astype(np.complex128)
                    expected = np.fft.fft2(field, norm="ortho")
                    dtype = np.float32 if post else np.complex64
                    actual = np.frombuffer(outputs[0].download(), dtype).reshape(x.shape)
                    np.testing.assert_allclose(actual, np.abs(expected) if post else expected,
                                               rtol=2e-6, atol=1e-6)

    def test_fft_store_sum(self):
        op = numpy_pca.op
        rng = np.random.default_rng(814)
        shape = (5, 16, 32)
        x = rng.standard_normal(shape).astype(np.float32)
        lens = np.exp(1j * rng.standard_normal(shape[-2:])).astype(np.complex64)
        frames = [(frame, frame.astype(np.float64) * lens.astype(np.complex128))
                  for frame in (x, np.roll(x, 1, axis=-1))]
        inputs = dict(input=gpu.upload(shape, "F32", x.tobytes()),
                      lens=gpu.upload(lens.shape, "CF32", lens.tobytes()))
        for mode, norm, axis in (("automatic", "backward", 0), ("atomic", "backward", 0),
                                 ("atomic", "ortho", -3), ("fallback", "ortho", 0),
                                 ("automatic-fallback", "ortho", 0),
                                 ("compact", "backward", 0), ("wrong-axis", "backward", 1),
                                 ("inverse", "ortho", 0), ("shared", "backward", 0),
                                 ("legacy", "backward", 0), ("legacy-opt-in", "backward", 0)):
            with self.subTest(mode=mode, norm=norm):
                inputs["input"].overwrite(x.tobytes())
                fft = op("fft", "fft.fft2", "lens_load", axes=[-2, -1],
                         inverse=mode == "inverse", norm=norm)
                if mode in ("legacy", "legacy-opt-in"):
                    fft["kind"] = "FFT2"
                if mode in ("atomic", "legacy-opt-in", "compact", "fallback", "wrong-axis"):
                    fft["settings"]["allow_atomic_sum"] = mode != "compact"
                if mode in ("fallback", "automatic-fallback"):
                    fft["settings"]["allow_store_callback"] = False
                stages = [op("lens_load", "multiply", "input", "lens"),
                          fft, op("mag", "abs", "fft"), op("energy", "square", "mag"),
                          op("image", "sum", "energy", axis=[axis], keepdims=True)]
                if mode == "shared":
                    stages.append(op("mix", "add", "energy", "image"))
                exports = [(stages[-1]["name"], 0)]
                control, (primitive,) = self.primitive_fft(inputs, stages, exports, {"lens"})
                programs = []
                for joint in (False, True):
                    program = gpu.Program()
                    if joint:
                        (out,), raw = program.compiled_outputs(inputs, json.dumps(stages), exports,
                                                               True, True, {"lens"}, joint=True)
                    else:
                        out, raw = program.compiled_graph(inputs, json.dumps(stages), True, {"lens"})
                    info = json.loads(raw)
                    if joint:
                        self.assertEqual(info["joint_selection"]["status"], "completed")
                    else:
                        self.assertNotIn("joint_selection", info)
                    paths = [s.get("backend") for s in info["stages"]]
                    self.assertEqual("cufft2-atomic-sum" in paths, mode in ("atomic", "legacy-opt-in"))
                    self.assertEqual("fft2-separate-sum" in paths, mode == "fallback")
                    if mode in ("automatic", "compact"):
                        self.assertIn("cufft2-load-store-callbacks", paths)
                    elif mode == "automatic-fallback":
                        self.assertIn("fft2-separate-map", paths)
                    program.prepare()
                    programs.append((program, out))
                transform = np.fft.ifft2 if mode == "inverse" else np.fft.fft2
                for frame, field in frames:
                    inputs["input"].overwrite(frame.tobytes())
                    energy = np.square(np.abs(transform(field, norm=norm)))
                    expected = energy.sum(axis, keepdims=True)
                    if mode == "shared":
                        expected = energy + expected
                    control.sample(3)
                    for program, out in programs:
                        program.sample(3)
                        self.check_fft_export(out, primitive, expected, atol=2e-5*expected.max())
                inputs["input"].overwrite(bytes(x.nbytes))
                for trial, buffer in ((control, primitive), *programs):
                    trial.sample(1)
                    np.testing.assert_array_equal(np.frombuffer(buffer.download(), np.float32), 0)

    def test_fft_store_sum_subnormal_contributions(self):
        op = numpy_pca.op
        x = np.zeros((4, 16, 32), np.complex64)
        x[:, 0, 0] = 2.0**-64
        # Each impulse contributes 2^-128 in every bin. The four terms sum
        # exactly to the smallest positive normal float32.
        expected = np.full(x.shape[-2:], np.finfo(np.float32).tiny, np.float32)
        for settings, backend in (({}, None),
                                  (dict(allow_atomic_sum=True), "cufft2-atomic-sum"),
                                  (dict(allow_atomic_sum=True, allow_store_callback=False), "fft2-separate-sum"),
                                  (dict(allow_store_callback=False), None),
                                  (dict(allow_atomic_sum=False), None)):
            with self.subTest(settings=settings):
                stages = [op("fft", "fft.fft2", "input", axes=[-2, -1], inverse=False,
                             norm="backward", **settings),
                          op("mag", "abs", "fft"), op("energy", "square", "mag"),
                          op("image", "sum", "energy", axis=[0], keepdims=False)]
                inputs = dict(input=gpu.upload(x.shape, "CF32", x.tobytes()))
                program = gpu.Program()
                out, raw = program.compiled_graph(inputs, json.dumps(stages), True, set())
                paths = [s.get("backend") for s in json.loads(raw)["stages"]]
                for path in ("cufft2-atomic-sum", "fft2-separate-sum"):
                    self.assertEqual(path in paths, path == backend)
                self.assertEqual((tuple(out.shape), out.dtype), (expected.shape, "F32"))
                program.prepare()
                program.sample(3)
                np.testing.assert_array_equal(np.frombuffer(out.download(), np.float32), expected.ravel())
                inputs["input"].overwrite(bytes(x.nbytes))
                program.sample(1)
                np.testing.assert_array_equal(np.frombuffer(out.download(), np.float32), 0)

    def magnitude_placement(self, inputs, stages, expected):
        # Two independent magnitude readers prove the phase unobservable
        # without cancelling a sole trailing conjugation before placement.
        names = ("amp", "check")
        graph = stages + [numpy_pca.op(name, "abs", stages[-1]["name"]) for name in names]
        p = gpu.Program()
        outputs, encoded = p.compiled_outputs(inputs, json.dumps(graph), [(k, 0) for k in names],
                                               True, True, set())
        lowered = json.loads(encoded)["stages"]
        p.prepare()
        p.sample(2)
        for out in outputs:
            np.testing.assert_allclose(np.frombuffer(out.download(), np.float32).reshape(out.shape),
                                       np.abs(expected), rtol=2e-5, atol=2e-5)
        regions = [s for s in lowered if s["kind"] == "CooperativeFusion"
                   and "transforms" in s["settings"]]
        if regions:
            region, = regions
            return region

        # A map can conjugate in registers and feed both magnitudes, saving
        # the materialized output pass of the otherwise valid cuBLAS host.
        product, = (s for s in lowered if s["kind"] == "numpy._matmul")
        mapped, = (s for s in lowered if s.get("backend") == "cuda-map")
        plan = product["settings"]["_alternative"]["recipe"]
        self.assertTrue(plan["transforms"] & 4)
        self.assertEqual(product["settings"]["conjugations"], plan["transforms"] & plan["absorbable"])
        self.assertCountEqual(mapped["settings"]["absorbed"], [stages[-1]["name"], *names])
        self.assertEqual([s["kind"] for s in mapped["settings"]["stages"]],
                         ["numpy.conj", "numpy.abs", "numpy.abs"])
        self.assertLess(mapped["settings"]["estimated_bytes"], mapped["settings"]["original_bytes"])

        # Also execute the proposed materialized placement in isolation,
        # using its original operands and checking the same magnitude.
        original = {s["name"]: s for s in stages}
        ports = {}
        for name, stage in zip(plan["absorbed"], plan["stages"], strict=True):
            for value, ref in zip(original[name]["inputs"], stage["args"], strict=True):
                if ref < 0:
                    self.assertEqual(ports.setdefault(-1-ref, value), value)
        explicit = [s for s in stages if s["name"] not in plan["absorbed"]]
        explicit += [dict(name="materialized", kind="CooperativeFusion", settings=plan,
                          inputs=[ports[i] for i in range(len(ports))]),
                     numpy_pca.op("amplitude", "abs", "materialized")]
        direct = gpu.Program()
        out, info = direct.compiled_graph(inputs, json.dumps(explicit), False, set())
        region, = (s for s in json.loads(info)["stages"] if s["kind"] == "CooperativeFusion")
        self.assertEqual(region["backend"], "cublas-conjugate-output")
        self.assertEqual(region["settings"], plan)
        direct.prepare()
        direct.sample(2)
        np.testing.assert_allclose(np.frombuffer(out.download(), np.float32).reshape(out.shape),
                                   np.abs(expected), rtol=2e-5, atol=2e-5)
        return region

    def test_numpy_pca_regions(self):
        rng = np.random.default_rng(42)
        for recipe, shape in ((numpy_pca.Fresnel(), (3, 5, 7)),
                              (numpy_pca.Gram(), (5, 37)),
                              (numpy_pca.MagnitudeSum(), (33, 13)),
                              (numpy_pca.MagnitudeSum(), (257, 16))):
            with self.subTest(region=recipe.ID, shape=shape):
                if isinstance(recipe, numpy_pca.Fresnel):
                    x = rng.integers(0, 256, shape, dtype=np.uint8)
                    aux = recipe.prepare_inputs(shape)
                else:
                    x = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
                    aux = {}
                inputs = {k: gpu.upload(v.shape, "CF32" if np.iscomplexobj(v) else "U8", v.tobytes())
                          for k, v in dict(input=x, **aux).items()}
                for enabled in (False, True):
                    p = gpu.Program()
                    out, raw = p.compiled_graph(inputs, json.dumps(recipe.STAGES), enabled, set(aux))
                    stages = json.loads(raw)["stages"]
                    regions = [s for s in stages if s["kind"] == "CooperativeFusion"]
                    expected = recipe.python_reference(x, **aux)
                    if enabled and isinstance(recipe, numpy_pca.Gram):
                        self.assertFalse(regions)
                        self.assertIn("numpy.matmul", [s["kind"] for s in stages])
                        regions = [self.magnitude_placement(inputs, recipe.STAGES, expected)]
                        self.assertEqual(regions[0]["backend"], "cublas-conjugate-output")
                    self.assertEqual(len(regions), int(enabled))
                    if enabled:
                        names = [s["name"] for s in recipe.STAGES if s["kind"] != "numpy.transpose"]
                        self.assertEqual(regions[0]["settings"]["absorbed"], names)
                        self.assertTrue(regions[0]["backend"])
                        if isinstance(recipe, numpy_pca.MagnitudeSum):
                            self.assertEqual(regions[0]["backend"], "cuda-transform-sum-row8")
                    p.prepare()
                    p.sample(2)
                    self.assertEqual(tuple(out.shape), expected.shape)
                    actual = np.frombuffer(out.download(), expected.dtype).reshape(out.shape)
                    np.testing.assert_allclose(actual, expected, rtol=2e-5,
                                               atol=2e-5 * max(1, abs(expected).max()))

    def test_numpy_conjugation_keeps_cheaper_original(self):
        x = np.array([[1+2j, 2+3j], [3-1j, -4j]], np.complex64)
        source = gpu.upload(x.shape, "CF32", x.tobytes())
        _, conj, product = numpy_pca.Gram.STAGES
        p = gpu.Program()
        out, raw = p.compiled_region(source, json.dumps([conj, dict(product, inputs=["conjugated", "input"])]), True)
        self.assertFalse(json.loads(raw)["cooperative_region_selected"])
        p.prepare()
        np.testing.assert_allclose(np.frombuffer(out.download(), np.complex64).reshape(x.shape), x.conj() @ x)

    def test_terminal_product_conjugations_preserve_zero_sign(self):
        op = numpy_pca.op
        for mask, (m, k, n), transpose in itertools.product((3, 7), ((1, 1, 1), (3, 29, 5)),
                                                            (False, True)):
            stages = [op("va", "transpose", "a", axes=[1, 0]),
                      op("vb", "transpose", "b", axes=[1, 0])] if transpose else []
            stages += [op("left", "conj", "va" if transpose else "a"),
                       op("right", "conj", "vb" if transpose else "b"),
                       op("dot", "matmul", "left", "right", math_mode="default")]
            if mask & 4:
                stages.append(op("result", "conj", "dot"))
            a = np.full((m, k), 1+1j, np.complex64)
            b = np.full((k, n), -1+1j, np.complex64)
            bindings = dict(a=a.T, b=b.T) if transpose else dict(a=a, b=b)
            inputs = {key: gpu.upload(v.shape, "CF32", v.tobytes()) for key, v in bindings.items()}
            for algebra, fusion in itertools.product((False, True), repeat=2):
                with self.subTest(mask=mask, k=k, transpose=transpose, algebra=algebra, fusion=fusion):
                    p = gpu.Program()
                    out, info = p.compiled_outputs(inputs, json.dumps(stages), [(stages[-1]["name"], 0)],
                                                   algebra, fusion, set(), joint=algebra and fusion)
                    if transpose and k > 1 and algebra and fusion:
                        region = json.loads(info)["stages"][-1]
                        self.assertEqual(region["settings"]["transforms"], mask)
                        self.assertEqual(region["backend"], "cublas-conjugate-output" if mask & 4
                                         else "cublas-transform")
                    p.prepare()
                    for frame in (a, a*2):
                        inputs["a"].overwrite((frame.T if transpose else frame).tobytes())
                        p.sample(1)
                        expected = frame.astype(np.complex128).conj() @ b.astype(np.complex128).conj()
                        if mask & 4:
                            expected = expected.conj()
                        actual = np.frombuffer(out[0].download(), np.complex64).reshape(m, n)
                        np.testing.assert_array_equal(actual, expected)
                        np.testing.assert_array_equal(np.signbit(actual.imag), bool(mask & 4))

    def test_numpy_conjugation_with_distinct_operands(self):
        rng = np.random.default_rng(814)
        a, b = [(rng.normal(size=(n, 29)) + 1j * rng.normal(size=(n, 29))).astype(np.complex64)
                for n in (3, 5)]
        inputs = {k: gpu.upload(v.shape, "CF32", v.tobytes()) for k, v in {"input": a, "rhs": b}.items()}
        view, conj, product = numpy_pca.Gram.STAGES
        p = gpu.Program()
        stages = [dict(view, inputs=["rhs"]), conj, product]
        out, raw = p.compiled_graph(inputs, json.dumps(stages), True, set())
        self.assertIn("numpy.matmul", [s["kind"] for s in json.loads(raw)["stages"]])
        plan = self.magnitude_placement(inputs, stages, a.conj() @ b.T)["settings"]
        self.assertEqual(plan["transforms"], 6)
        self.assertEqual(plan["extra_bytes"], 2 * 3 * 5 * a.itemsize)
        self.assertEqual(plan["original_bytes"], 2 * a.nbytes)
        self.assertEqual(plan["extra_launches"], 1)
        p.prepare()
        np.testing.assert_allclose(np.frombuffer(out.download(), np.complex64).reshape(3, 5),
                                   a.conj() @ b.T, rtol=2e-5, atol=2e-5)

    def test_numpy_transform_placement(self):
        op = numpy_pca.op
        rng = np.random.default_rng(815)
        a, b = [(rng.normal(size=(9, n)) + 1j * rng.normal(size=(9, n))).astype(np.complex64)
                for n in (3, 5)]
        inputs = {k: gpu.upload(v.shape, "CF32", v.tobytes()) for k, v in {"input": a, "rhs": b}.items()}
        view = op("t", "transpose", "input", axes=[1, 0])
        product = op("m", "matmul", "t", "rhs")
        for stages, expected, mask in (
            ([op("c", "conj", "input"), dict(view, inputs=["c"]), product], a.conj().T @ b, 1),
            ([view, op("c", "conj", "rhs"), dict(product, inputs=["t", "c"])], a.T @ b.conj(), 5),
            ([view, op("c", "conj", "t"), op("d", "conj", "rhs"),
              op("m", "matmul", "c", "d"), op("result", "conj", "m")], a.T @ b, 0),
        ):
            with self.subTest(mask=mask):
                p = gpu.Program()
                out, raw = p.compiled_graph(inputs, json.dumps(stages), True, set())
                self.assertEqual(self.magnitude_placement(inputs, stages, expected)["settings"]["transforms"],
                                 mask)
                evidence = json.loads(raw)["stages"]
                if mask == 5:
                    self.assertIn("numpy.matmul", [s["kind"] for s in evidence])
                else:
                    # The transposed left operand still absorbs its conjugation.
                    self.assertEqual(evidence[-1]["settings"]["transforms"], 7 if mask == 0 else mask)
                p.prepare()
                np.testing.assert_allclose(np.frombuffer(out.download(), np.complex64).reshape(expected.shape),
                                           expected, rtol=2e-5, atol=2e-5)

    def test_numpy_conjugation_two_smaller_transforms(self):
        op = numpy_pca.op
        x = np.arange(221, dtype=np.float32).reshape(13, 17) + np.complex64(2j)
        b = np.arange(34, dtype=np.float32).reshape(17, 2) - np.complex64(1j)
        inputs = {k: gpu.upload(v.shape, "CF32", v.tobytes()) for k, v in {"input": x, "rhs": b}.items()}
        stages = [op("c", "conj", "input"), op("m", "matmul", "c", "rhs")]
        p = gpu.Program()
        out, raw = p.compiled_graph(inputs, json.dumps(stages), True, set())
        self.assertIn("numpy.matmul", [s["kind"] for s in json.loads(raw)["stages"]])
        plan = self.magnitude_placement(inputs, stages, x.conj() @ b)["settings"]
        self.assertEqual(plan["extra_launches"], 2)
        self.assertLess(plan["extra_bytes"], plan["original_bytes"])
        p.prepare()
        p.sample(2)
        np.testing.assert_array_equal(np.frombuffer(out.download(), np.complex64).reshape(13, 2),
                                      x.conj() @ b)

    def test_numpy_wrapping_cast_in_map(self):
        op = numpy_pca.op
        x = np.array([np.nan, np.inf, -np.inf, -259.5, 257.75, 2**31 - 128, -(2**31), 2**32], np.float32)
        stages = [op("add", "add", "input", "zero"), op("cast", "astype", "add", target="U8")]
        inputs = {"input": gpu.upload(x.shape, "F32", x.tobytes()),
                  "zero": gpu.upload((1,), "F32", np.zeros(1, np.float32).tobytes())}
        p = gpu.Program()
        out, raw = p.compiled_graph(inputs, json.dumps(stages), True, set())
        self.assertEqual(json.loads(raw)["stages"][0]["backend"], "cuda-map")
        p.prepare()
        np.testing.assert_array_equal(np.frombuffer(out.download(), np.uint8), [0, 0, 0, 253, 1, 128, 0, 0])

    def test_numpy_pointwise_symmetry_through_view(self):
        op = numpy_pca.op
        x = np.arange(15, dtype=np.float32).reshape(3, 5) + np.complex64(2j)
        stages = [op("c", "conj", "input"), op("t", "transpose", "c", axes=[1, 0]),
                  op("sq", "square", "t"), op("m", "abs", "sq")]
        p = gpu.Program()
        out, raw = p.compiled_region(gpu.upload(x.shape, "CF32", x.tobytes()), json.dumps(stages), True)
        self.assertEqual(len(json.loads(raw)["stages"]), 1)
        p.prepare()
        np.testing.assert_allclose(np.frombuffer(out.download(), np.float32).reshape(5, 3),
                                   np.abs(x.conj().T ** 2), rtol=2e-6)

    def test_numpy_shared_extrema_and_broadcast(self):
        op = numpy_pca.op
        a = np.arange(15, dtype=np.float32).reshape(3, 5)
        a[1, 0] = np.nan
        a[1, 1] = np.inf
        b = np.array([0, 1, 2, 4, 8], np.float32)
        inputs = {k: gpu.upload(v.shape, "F32", v.tobytes()) for k, v in {"input": a, "rhs": b}.items()}
        stages = [op("sq", "square", "rhs"), op("s", "add", "input", "sq"),
                  op("valid", "isfinite", "s"),
                  op("low", "min", "s", "valid", initial=1000.0),
                  op("high", "max", "s", "valid", initial=-1000.0),
                  op("span", "subtract", "high", "low"),
                  op("shift", "subtract", "s", "low"),
                  op("unit", "divide", "shift", "span"),
                  op("result", "where", "valid", "unit", "rhs")]
        x = a + b**2
        finite = x[np.isfinite(x)]
        expected = np.where(np.isfinite(x), (x - finite.min()) / np.ptp(finite), b)
        for enabled in (False, True):
            p = gpu.Program()
            out, raw = p.compiled_graph(inputs, json.dumps(stages), enabled, set())
            if enabled:
                emitted = json.loads(raw)["stages"]
                self.assertEqual(len(emitted), 1)
                self.assertIn(emitted[0]["backend"], ("extrema-grid", "extrema-two-pass"))
                cost = emitted[0]["settings"]
                self.assertLess(cost["estimated_bytes"], cost["original_bytes"])
                self.assertEqual(cost["estimated_launches"], 1)
            p.prepare()
            p.sample(2)
            np.testing.assert_array_equal(np.frombuffer(out.download(), np.float32).reshape(a.shape), expected)

    def test_numpy_axis_and_masked_extrema(self):
        op = numpy_pca.op
        x = np.array([[np.inf, np.nan, -np.inf], [3, 2, 5], [-8, 8, 1]], np.float32)
        source = gpu.upload(x.shape, "F32", x.tobytes())
        for name, reduce, initial in (("min", np.min, 4.0), ("max", np.max, -7.0)):
            for masked in (False, True):
                stages = [op("view", "transpose", "input", axes=[1, 0])]
                options = dict(axis=[0], keepdims=True)
                args = ["view"]
                if masked:
                    stages.append(op("valid", "isfinite", "view"))
                    args.append("valid")
                    options["initial"] = initial
                stages.append(op("reduced", name, *args, **options))
                p = gpu.Program()
                out, _ = p.compiled_region(source, json.dumps(stages), True)
                p.prepare()
                kwargs = dict(where=np.isfinite(x.T), initial=initial) if masked else {}
                expected = reduce(x.T, axis=0, keepdims=True, **kwargs)
                np.testing.assert_array_equal(np.frombuffer(out.download(), np.float32).reshape(out.shape), expected)

    def test_numpy_extrema_independent_masks(self):
        op = numpy_pca.op
        x = np.arange(15, dtype=np.float32).reshape(3, 5)
        mask = np.array([0, 1, 0, 1, 0], np.uint8)
        inputs = {"input": gpu.upload(x.shape, "F32", x.tobytes()),
                  "mask": gpu.upload(mask.shape, "U8", mask.tobytes())}
        stages = [op("lo", "min", "input", "mask", initial=20),
                  op("hi", "max", "input"), op("width", "subtract", "hi", "lo"),
                  op("result", "add", "input", "width")]
        for enabled in (False, True):
            p = gpu.Program()
            out, raw = p.compiled_graph(inputs, json.dumps(stages), enabled, set())
            self.assertGreater(len(json.loads(raw)["stages"]), 1)
            p.prepare()
            np.testing.assert_array_equal(np.frombuffer(out.download(), np.float32).reshape(x.shape), x + 13)

    def test_numpy_global_max_broadcast(self):
        op = numpy_pca.op
        for size in (32769, 262145):
            x = np.arange(size, dtype=np.float32)
            source = gpu.upload(x.shape, "F32", x.tobytes())
            stages = [op("maximum", "max", "input"), op("shifted", "subtract", "input", "maximum")]
            p = gpu.Program()
            out, raw = p.compiled_region(source, json.dumps(stages), True)
            emitted = json.loads(raw)["stages"]
            self.assertEqual(len(emitted), 1)
            if size > 262144:
                self.assertEqual(emitted[0]["backend"], "extrema-two-pass")
                self.assertEqual(emitted[0]["settings"]["estimated_launches"], 2)
            p.prepare()
            np.testing.assert_array_equal(np.frombuffer(out.download(), np.float32), x - x.max())
            x[0] = np.nan
            source.overwrite(x.tobytes())
            p.sample(1)
            self.assertTrue(np.isnan(np.frombuffer(out.download(), np.float32)).all())

    def test_numpy_ternary_broadcast(self):
        op = numpy_pca.op
        a = np.array([[-4.5, 0, np.nan], [1.9, np.inf, -np.inf]], np.float32)
        lo = np.array([[-3.1], [1.5]], np.float32)
        hi = np.array([4.1, 2, 0], np.float32)
        inputs = {k: gpu.upload(v.shape, "F32", v.tobytes()) for k, v in {"input": a, "lo": lo, "hi": hi}.items()}
        stages = [op("clip", "clip", "input", "lo", "hi"), op("rounded", "floor", "clip"),
                  op("result", "where", "input", "rounded", "hi")]
        for enabled in (False, True):
            p = gpu.Program()
            out, raw = p.compiled_graph(inputs, json.dumps(stages), enabled, set())
            if enabled:
                self.assertEqual(len(json.loads(raw)["stages"]), 1)
            p.prepare()
            expected = np.where(a, np.floor(np.clip(a, lo, hi)), hi)
            np.testing.assert_array_equal(np.frombuffer(out.download(), np.float32).reshape(a.shape), expected)

    def test_numpy_reduction_preserves_shared_magnitude(self):
        x = np.arange(21, dtype=np.float32).reshape(3, 7).astype(np.complex64)
        source = gpu.upload(x.shape, "CF32", x.tobytes())
        magnitude, total = numpy_pca.MagnitudeSum.STAGES
        stages = [magnitude, dict(total, settings=dict(axis=[-1], keepdims=True)),
                  numpy_pca.op("combined", "add", "magnitude", "total")]
        p = gpu.Program()
        out, raw = p.compiled_region(source, json.dumps(stages), True)
        self.assertFalse(json.loads(raw)["cooperative_region_selected"])
        p.prepare()
        np.testing.assert_array_equal(np.frombuffer(out.download(), np.float32).reshape(x.shape),
                                      abs(x) + abs(x).sum(axis=-1, keepdims=True))

    def test_phase_views_follow_coefficient_updates_on_replay(self):
        recipe = PhaseCorrection()
        shape = (2, 5, 7)
        field = np.full(shape, 2-3j, np.complex64)
        arrays = recipe.prepare_inputs(shape)
        source = gpu.upload(shape, "CF32", field.tobytes())
        for candidate in recipe.CANDIDATES:
            with self.subTest(candidate=candidate["id"]):
                arrays["coefficients"][:] = [0.75, -1.25, 0.4]
                params = {k: gpu.upload(v.shape, "CF32" if np.iscomplexobj(v) else "F32", v.tobytes())
                          for k, v in arrays.items()}
                p = gpu.Program()
                if candidate["role"] == "local":
                    out, _ = recipe.local_program(p, source, params)
                else:
                    out, _ = p.compiled_graph(dict(input=source, **params), json.dumps(recipe.STAGES),
                                              candidate["role"] == "compiler", recipe.CONSTANT_INPUTS)
                p.prepare()
                arrays["coefficients"][:] = [-0.5, 0.25, 1.]
                params["coefficients"].overwrite(arrays["coefficients"].tobytes())
                self.assertEqual(params["coefficients"].download(), arrays["coefficients"].tobytes())
                p.sample(2)
                actual = np.frombuffer(out.download(), np.complex64).reshape(shape)
                np.testing.assert_allclose(actual, recipe.python_reference(field, **arrays), rtol=2e-5, atol=2e-5)

    def test_projection_reference_selects_columns_after_cast(self):
        frames = np.ones((1, 32, 7), np.uint8)
        vectors = np.zeros((1, 32, 32), np.float32)
        vectors[0, 3, 1:7] = [100, 1.5, 2, -3, 4, 200]
        p = gpu.Program()
        source = gpu.upload(frames.shape, "U8", frames.tobytes())
        coeff = gpu.upload(vectors.shape, "F32", vectors.tobytes())
        out, _ = p.compiled_graph(dict(input=source, vectors=coeff), json.dumps(Projection.STAGES), False, set())
        p.prepare()
        self.assertEqual(out.dtype, "F16")
        expected = np.broadcast_to(np.array([1.5, 2, -3, 4], np.float16)[None, :, None], (1, 4, 7))
        np.testing.assert_array_equal(np.frombuffer(out.download(), np.float16).reshape(out.shape), expected)

    def test_percentile_clipping_applies_roi_bounds_to_every_pixel(self):
        shape = (1, 9, 13)
        y, x = np.indices(shape[1:])
        inside = ((x - 6) / (13 * 0.45))**2 + ((y - 4) / (9 * 0.45))**2 <= 1
        image = np.where(inside, 10 * (x % 2), 20 * (2 * (x % 2) - 1)).astype(np.float32)[None]
        image[0, 0, 0] = 5  # Outside the ellipse, halfway between its two bounds.
        for ellipse in (False, True):
            experiment = PercentileClip(ellipse)
            arrays = experiment.prepare_inputs(shape)
            if ellipse:
                np.testing.assert_array_equal(arrays["roi_indices"], np.flatnonzero(inside))
            oracle = experiment.python_reference(image, **arrays)
            self.assertEqual(oracle[0, 0, 0], 128 if ellipse else 159)
            inputs = {k: gpu.upload(v.shape, "U32" if v.dtype == np.uint32 else "F32", v.tobytes())
                      for k, v in arrays.items()}
            for candidate in experiment.CANDIDATES:
                with self.subTest(ellipse=ellipse, candidate=candidate["id"]):
                    source = gpu.upload(shape, "F32", image.tobytes())
                    p = gpu.Program()
                    if candidate["role"] == "local":
                        out, _ = experiment.local_program(p, source, inputs)
                    else:
                        out, _ = p.compiled_graph(dict(input=source, **inputs), json.dumps(experiment.STAGES),
                                                  candidate["role"] == "compiler", experiment.CONSTANT_INPUTS)
                    self.assertEqual(out.dtype, "U8")
                    self.assertEqual(tuple(out.shape), shape)
                    p.prepare()
                    np.testing.assert_array_equal(np.frombuffer(out.download(), np.uint8).reshape(shape), oracle)
                    # Equal percentile bounds, even if pixels outside the ROI have different values.
                    flat = image.copy()
                    if ellipse:
                        flat[0, inside] = 5
                    else:
                        flat.fill(5)
                    source.overwrite(flat.tobytes())
                    self.assertEqual(source.download(), flat.tobytes())
                    p.sample(2)
                    self.assertEqual(out.download(), bytes(image.size))

    def test_map_display_threshold_midpoint_and_saturation(self):
        # Choose magnitudes for which the amplified signal is 1, giving log(2)/log(4).
        delta = (0.35 + np.sqrt(1 / 2.5)) ** 2
        x = (0.125 + np.array([-9, -delta, -0.01, 0, 0.01, delta, 9], np.float32)).reshape(1, 1, 7)
        expected = np.array([1, np.sqrt(0.5), 0, 0, 0, np.sqrt(0.5), 1])
        scalars = map_display.prepare_inputs(x.shape)
        np.testing.assert_allclose(map_display.python_reference(x, **scalars).ravel(), expected, atol=2e-6)
        source = gpu.upload(x.shape, "F32", x.tobytes())
        params = {k: gpu.upload(v.shape, "F32", v.tobytes()) for k, v in scalars.items()}
        for candidate in map_display.CANDIDATES:
            with self.subTest(candidate=candidate["id"]):
                p = gpu.Program()
                if candidate["role"] == "local":
                    output, _ = map_display.local_program(p, source, params)
                else:
                    output, raw = p.compiled_graph(dict(input=source, **params), json.dumps(map_display.STAGES),
                                                   candidate["role"] == "compiler", map_display.CONSTANT_INPUTS)
                    if candidate["role"] == "reference":
                        self.assertEqual(len(json.loads(raw)["stages"]), 12)
                p.prepare()
                self.assertEqual(tuple(output.shape), x.shape)
                np.testing.assert_allclose(np.frombuffer(output.download(), np.float32), expected, atol=2e-6)

    def test_fresnel_depth_reduction_tail_and_replay(self):
        # Opposite phases cancel if the kernels reduce before taking magnitudes.
        for depth, dtype in itertools.product((7, 9), (np.float32, np.complex64)):
            shape = (depth, 24, 32)
            field = np.zeros(shape, dtype)
            unit = 1j if dtype == np.complex64 else 1
            field[:, 3, 5] = [1, -1, 2*unit, -2*unit, 3, -3, 0, 4*unit, -4*unit][:depth]
            expected = np.abs(field[:, 3, 5]).mean()
            lens = fresnel_mean_abs.prepare_inputs(shape)["lens"]
            resident = {"lens": gpu.upload(lens.shape, "CF32", lens.tobytes())}
            for candidate in fresnel_mean_abs.CANDIDATES:
                with self.subTest(depth=depth, dtype=dtype, strategy=candidate["id"]):
                    source = gpu.upload(shape, "CF32" if np.iscomplexobj(field) else "F32", field.tobytes())
                    program = gpu.Program()
                    if candidate["role"] == "local":
                        try:
                            output, _ = fresnel_mean_abs.local_candidate(program, source, resident, candidate["id"])
                        except ValueError as error:
                            if "Reconfigure FRESNEL_BENCH_CUDA_ARCH" in str(error):
                                self.skipTest(str(error))
                            raise
                    else:
                        output, _ = program.compiled_graph(dict(input=source, **resident),
                            json.dumps(fresnel_mean_abs.STAGES), candidate["role"] == "compiler", {"lens"})
                    self.assertEqual(tuple(output.shape), (1, 24, 32))
                    self.assertEqual(output.dtype, "F32")
                    program.prepare()
                    np.testing.assert_allclose(np.frombuffer(output.download(), np.float32), expected, rtol=2e-5)
                    payload = (field * 3).tobytes()
                    source.overwrite(payload)
                    self.assertEqual(source.download(), payload)
                    program.sample(3)
                    np.testing.assert_allclose(np.frombuffer(output.download(), np.float32), 3 * expected, rtol=2e-5)

    def test_fresnel_lens_lifetime_on_graph_replay(self):
        rng = np.random.default_rng(42)
        shape = (2, 15, 17)
        field = rng.standard_normal(shape + (2,), dtype=np.float32).view(np.complex64).reshape(shape)
        for samples in (field, field.real.copy()):
            with self.subTest(dtype=samples.dtype):
                self.check_fresnel_lens_replay(samples)

    def check_fresnel_lens_replay(self, field):
        shape = field.shape
        lens = fresnel_const.prepare_inputs(shape)["lens"]
        initial = fresnel_const.python_reference(field, lens)
        shifted = initial * lens
        self.assertGreater(np.max(np.abs(initial - shifted)), 0.1)
        for experiment in (fresnel_const, fresnel_recomputed, fresnel_const_phase, fresnel_recomputed_phase):
            reference = shifted if experiment.METADATA.get("output_phase") else initial
            for candidate in experiment.CANDIDATES:
                with self.subTest(lens=experiment.ID, candidate=candidate["id"]):
                    program = gpu.Program()
                    source = gpu.upload(shape, "CF32" if np.iscomplexobj(field) else "F32", field.tobytes())
                    aux = experiment.prepare_inputs(shape)
                    buffers = {k: gpu.upload(v.shape, "CF32" if np.iscomplexobj(v) else "F32", v.tobytes())
                               for k, v in aux.items()}
                    if candidate["role"] == "local":
                        output, _ = experiment.local_program(program, source, buffers)
                    else:
                        output, raw = program.compiled_graph(dict(input=source, **buffers),
                                json.dumps(experiment.STAGES), candidate["role"] == "compiler",
                                experiment.CONSTANT_INPUTS)
                        info = json.loads(raw)
                        self.assertEqual(set(info["constant_inputs"]), experiment.CONSTANT_INPUTS)
                        if candidate["role"] == "reference":
                            self.assertCountEqual([s["name"] for s in info["stages"]],
                                                  [s["name"] for s in experiment.STAGES])
                    self.assertEqual(tuple(output.shape), shape)
                    self.assertEqual(output.dtype, "CF32")
                    program.prepare()
                    np.testing.assert_allclose(np.frombuffer(output.download(), np.complex64).reshape(shape),
                                               reference, rtol=2e-5, atol=2e-4)
                    if "x_m" in aux:
                        # A cached lens would incorrectly reproduce the first result.
                        aux["x_m"] *= 5
                        payload = aux["x_m"].tobytes()
                        buffers["x_m"].overwrite(payload)
                        self.assertEqual(buffers["x_m"].download(), payload)
                        expected = experiment.python_reference(field, **aux)
                        self.assertGreater(float(np.max(np.abs(expected - reference))), 0.1)
                        program.sample(1)
                        np.testing.assert_allclose(np.frombuffer(output.download(), np.complex64).reshape(shape),
                                                   expected, rtol=2e-5, atol=2e-4)

    def test_paired_mean_handles_odd_planes_and_partial_warps(self):
        rng = np.random.default_rng(42)
        for shape in [(9, 3, 5), (9, 7, 10)]:
            x = rng.standard_normal(shape + (2,), dtype=np.float32).view(np.complex64).reshape(shape)
            expected = mean_abs.python_reference(x)
            for schedule in ("pair", "pair-z4"):
                with self.subTest(shape=shape, schedule=schedule):
                    source = gpu.upload(shape, "CF32", x.tobytes())
                    output = gpu.upload(expected.shape, "F32", bytes(expected.nbytes))
                    program = gpu.Program()
                    mean_abs.local_kernel(program, source, output, schedule)
                    program.prepare()
                    actual = np.frombuffer(output.download(), np.float32).reshape(output.shape)
                    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)

    def test_square_abs_graph_preserves_volume(self):
        x = np.array([3+4j, -4+3j, -2j, 0j, -1-1j, 1j], np.complex64).reshape(1, 2, 3)
        expected = np.array([25, 25, 4, 0, 2, 1], np.float32).reshape(x.shape)
        for coop in (False, True):
            p = gpu.Program()
            source = gpu.upload(x.shape, "CF32", x.tobytes())
            output, details = p.compiled_region(source, json.dumps(square_abs.STAGES), coop)
            info = json.loads(details)
            self.assertEqual(info["enabled_rewrites"], ["algebraic_simplification", "cooperative"] if coop else [])
            if not coop:
                self.assertEqual([s["kind"] for s in info["stages"]], ["Abs", "Square"])
            self.assertEqual(tuple(output.shape), x.shape)
            self.assertEqual(output.dtype, "F32")
            p.prepare()
            p.sample(2)
            np.testing.assert_allclose(np.frombuffer(output.download(), np.float32).reshape(x.shape), expected)

    def test_algebraic_then_cooperative_or_no_rewrites(self):
        x = np.arange(33 * 3 * 5, dtype=np.float32).reshape(33, 3, 5)
        x = (1j * x).astype(np.complex64)
        for coop in (False, True):
            p = gpu.Program()
            source = gpu.upload(x.shape, "CF32", x.tobytes())
            output, encoded = p.compiled_region(source, json.dumps(mean_abs.STAGES), coop)
            info = json.loads(encoded)
            self.assertEqual(info["enabled_rewrites"], ["algebraic_simplification", "cooperative"] if coop else [])
            self.assertEqual(info["cooperative_pass_calls"], int(coop))
            self.assertEqual(info["algebraic_pass_calls"], int(coop))
            self.assertEqual(info["input_graph"], mean_abs.STAGES)
            if info["cooperative_region_selected"]:
                self.assertTrue(coop)
                self.assertEqual([s["kind"] for s in info["stages"]], ["CooperativeFusion"])
                self.assertEqual(info["stages"][0]["settings"]["absorbed"], ["magnitude", "moment"])
                self.assertTrue(info["stages"][0]["backend"])
            else:
                self.assertEqual([s["kind"] for s in info["stages"]], ["Abs", "Mean"])
            p.prepare()
            p.sample(2)
            self.assertEqual(output.dtype, "F32")
            self.assertEqual(tuple(output.shape), (1, 3, 5))
            np.testing.assert_allclose(np.frombuffer(output.download(), np.float32).reshape(output.shape),
                                       np.abs(x).mean(axis=0, keepdims=True))

    def test_no_offer_preserves_primitive(self):
        p = gpu.Program()
        values = np.array([3 + 4j, -1j], dtype=np.complex64)
        source = gpu.upload(values.shape, "CF32", values.tobytes())
        output, encoded = p.compiled_region(source, json.dumps(mean_abs.STAGES[:1]), True)
        self.assertEqual([s["kind"] for s in json.loads(encoded)["stages"]], ["Abs"])
        p.prepare()
        np.testing.assert_array_equal(np.frombuffer(output.download(), np.float32), [5, 1])


if __name__ == "__main__":
    gpu = load_gpu(Path(sys.argv.pop(1)))
    unittest.main()
