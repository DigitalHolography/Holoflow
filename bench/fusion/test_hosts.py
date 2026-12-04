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
