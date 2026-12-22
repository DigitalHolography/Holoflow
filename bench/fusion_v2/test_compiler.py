# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Verify compiler pass isolation and resident replay of the emitted task instances."""
import json
import itertools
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
from volume import V1, measure
sys.path.insert(0, str(V1))
from study import load_gpu


class CompilerTest(unittest.TestCase):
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

    def test_fft_store_sum(self):
        op = numpy_pca.op
        rng = np.random.default_rng(814)
        shape = (5, 16, 32)
        x = rng.standard_normal(shape).astype(np.float32)
        lens = np.exp(1j * rng.standard_normal(shape[-2:])).astype(np.complex64)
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
                program = gpu.Program()
                out, raw = program.compiled_graph(inputs, json.dumps(stages), True, {"lens"})
                paths = [s.get("backend") for s in json.loads(raw)["stages"]]
                self.assertEqual("cufft2-atomic-sum" in paths, mode in ("automatic", "atomic", "legacy-opt-in"))
                self.assertEqual("fft2-separate-sum" in paths, mode in ("fallback", "automatic-fallback"))
                transform = np.fft.ifft2 if mode == "inverse" else np.fft.fft2
                energy = np.square(np.abs(transform(x*lens, norm=norm)))
                expected = energy.sum(axis, keepdims=True)
                if mode == "shared":
                    expected = energy + expected
                self.assertEqual((tuple(out.shape), out.dtype), (expected.shape, "F32"))
                program.prepare()
                program.sample(3)
                np.testing.assert_allclose(np.frombuffer(out.download(), np.float32), expected.ravel(),
                                           rtol=2e-5, atol=2e-5*expected.max())
                inputs["input"].overwrite(bytes(x.nbytes))
                program.sample(1)
                np.testing.assert_array_equal(np.frombuffer(out.download(), np.float32), 0)

    def test_fft_store_sum_subnormal_contributions(self):
        op = numpy_pca.op
        x = np.zeros((4, 16, 32), np.complex64)
        x[:, 0, 0] = 2.0**-64
        # Each impulse contributes 2^-128 in every bin. The four terms sum
        # exactly to the smallest positive normal float32.
        expected = np.full(x.shape[-2:], np.finfo(np.float32).tiny, np.float32)
        for settings, backend in (({}, "cufft2-atomic-sum"),
                                  (dict(allow_store_callback=False), "fft2-separate-sum"),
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
                    self.assertEqual(len(regions), int(enabled))
                    if enabled:
                        names = [s["name"] for s in recipe.STAGES if s["kind"] != "numpy.transpose"]
                        self.assertEqual(regions[0]["settings"]["absorbed"], names)
                        self.assertTrue(regions[0]["backend"])
                        if isinstance(recipe, numpy_pca.MagnitudeSum):
                            self.assertEqual(regions[0]["backend"], "cuda-transform-sum-row8")
                    p.prepare()
                    p.sample(2)
                    expected = recipe.python_reference(x, **aux)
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

    def test_numpy_conjugation_with_distinct_operands(self):
        rng = np.random.default_rng(814)
        a, b = [(rng.normal(size=(n, 29)) + 1j * rng.normal(size=(n, 29))).astype(np.complex64)
                for n in (3, 5)]
        inputs = {k: gpu.upload(v.shape, "CF32", v.tobytes()) for k, v in {"input": a, "rhs": b}.items()}
        view, conj, product = numpy_pca.Gram.STAGES
        p = gpu.Program()
        out, raw = p.compiled_graph(inputs, json.dumps([dict(view, inputs=["rhs"]), conj, product]), True, set())
        plan = json.loads(raw)["stages"][-1]["settings"]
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
                self.assertEqual(json.loads(raw)["stages"][-1]["settings"]["transforms"], mask)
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
        plan = json.loads(raw)["stages"][-1]["settings"]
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
