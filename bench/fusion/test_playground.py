# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests of the compiler study's reference, gates and checkpoints."""

from contextlib import closing, redirect_stderr
from io import StringIO
from itertools import chain
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from archive import digest
import compare_schedules as comparator
from conditions import time_programs
from explicit_schedules import make_plan, index, Unsupported
from families import mixed_cases, sensor_cases
from generated_graphs import generated_cases
from inventory import small_cases, stages
from precision import error_metrics, references, validate, valid_metrics
from pair_cases import frame as pair_frame, inventory as pairs
from pair_rejections import confirmed
from playground import (
    ABI, PASSES, arguments, build_options, cases, complete, evaluate, frames, generate_code, journal, native_identity,
    require_matching_protocol, resume, rows, store,
)
from sibling_reductions import cases as sibling_cases
from workload import inputs_for
from test_playground_report import ReportTest


class FixtureTest(unittest.TestCase):
    def test_angular_oracle_uses_signed_bins_and_physical_settings(self):
        optics = {"lambda": 852e-9, "dx": 6.75e-6, "dy": 20e-6, "z": -.1}
        transfer = dict(values="angular_transfer", dtype="CF32", shape=[3, 5], strides=[40, 8],
                        optics=optics)
        lens = inputs_for(dict(input_seed=1, inputs={"lens": transfer}))[1]["lens"]
        wavelength, dx, dy, z = (float(np.float32(optics[k])) for k in ("lambda", "dx", "dy", "z"))
        for i, ky in enumerate((0, 1, -1)):
            for j, kx in enumerate((0, 1, 2, -2, -1)):
                axial = np.sqrt(wavelength**-2 - (ky/(3*dy))**2 - (kx/(5*dx))**2)
                self.assertLess(abs(complex(lens[i, j]) - np.exp(2j*np.pi*z*axial)), 6e-8)

    def test_typed_pair_witnesses(self):
        inventory = list(pairs("all", None, "small"))
        self.assertEqual(len({case["pair"] for case in inventory}), 36 * 36)
        legal = [case for case in inventory if case["classification"] == "probe"]
        self.assertEqual(len(legal), 1068)
        for case in legal:
            graph, inputs, exports = pair_frame(case, 0)
            self.assertIn("p", graph[1]["inputs"], case["pair"])
            self.assertEqual(graph[0]["kind"], "numpy." + case["producer"])
            self.assertEqual(graph[1]["kind"], "numpy." + case["consumer"])
            self.assertTrue(exports and all(v.size and np.isfinite(v).all() for v in exports.values()))
            if case["route"] == "resident":
                updated, second, _ = pair_frame(case, 1)
                self.assertEqual(updated, graph)
                self.assertTrue(any(not np.array_equal(v, second[k]) for k, v in inputs.items()))
        rejection = dict(reason="unsupported operand dtype", dtype="uint8", shape=[2], strides=[1],
                         producer_port=0, consumer_port=0, control_arity=2)
        self.assertFalse(confirmed([rejection]))
        self.assertTrue(confirmed([rejection, dict(rejection, consumer_port=1)]))

    def test_explicit_schedule_inventory_and_pilot(self):
        for case in chain(mixed_cases(sizes=["tile"]), generated_cases(sizes=["tile"])):
            plan = make_plan(case)
            self.assertEqual(plan.evidence()["exports"], case["x"]["outputs"])
            self.assertTrue(plan.steps)
            self.assertTrue(set(case["x"]["outputs"]).issubset(plan.buffers))
        with self.assertRaises(Unsupported):
            index((4, 8), (2, 8))
        pilot = comparator.arguments(["--out", ".", "--suite", "mixed", "--pilot"])
        cases = list(comparator.bundles(pilot))
        self.assertEqual(len(cases), 8)
        for group in cases:
            self.assertEqual([c["size"] for c in group], ["odd", "even", "tile"])
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            comparator.arguments(["--out", ".", "--suite", "mixed", "--split", "held-out"])

    def test_all_small_mixed_references(self):
        count = 0
        for case in chain(mixed_cases(), generated_cases(), sensor_cases()):
            x = case["x"]
            values, expected, dynamic, slots, size = frames(x, 1 << 20)
            self.assertEqual(list(expected[0]), x["outputs"])
            self.assertEqual(len(stages(case)), len(x["graph"]["nodes"]))
            self.assertGreater(slots * size, 2 << 20)
            high = references(case, values[0])
            failure, errors = validate(case, expected[0], expected[0], high, None)
            self.assertIsNone(failure, (case["id"], failure))
            self.assertTrue(valid_metrics(errors, x["outputs"]))
            for name in values[0]:
                self.assertEqual(np.array_equal(values[0][name], values[1][name]), name not in dynamic)
            for name, output in expected[0].items():
                self.assertIn(output.dtype, (np.float32, np.complex64, np.uint8))
                self.assertEqual(output.shape, expected[1][name].shape)
                self.assertTrue(np.all(np.isfinite(output)))
                self.assertFalse(np.array_equal(output, expected[1][name]), (case["id"], name))
            count += 1
        self.assertEqual(count, 14 * 32 * 2)

    def test_signed_bias_and_zero_energy(self):
        examples = np.array([3+5j, 1-2j], np.complex64)
        metric = error_metrics(examples, np.array([2+3j, 1-2j], np.complex128))
        self.assertEqual((metric["bias_real"], metric["bias_imag"]), (.5, 1.))
        self.assertAlmostEqual(metric["rmse"], np.sqrt(5/2))
        self.assertAlmostEqual(metric["relative_l2"], np.sqrt(5/18))
        self.assertIsNone(error_metrics(examples, np.zeros(2, np.complex128))["relative_l2"])

    def test_rounding_is_distinct_from_unrounded_accuracy(self):
        case = next(c for c in small_cases(1) if stages(c)[0]["kind"] == "numpy.square")
        data, expected, *_ = frames(case["x"], 1 << 20)
        checked, full = references(case, data[0])
        self.assertEqual(stages(case)[0]["kind"], "numpy.square")
        self.assertFalse(np.array_equal(checked["v1"], full["v1"], equal_nan=True))
        metric = error_metrics(expected[0]["v1"], full["v1"])
        self.assertEqual((metric["count"], metric["finite"]), (16, 15))
        self.assertGreater(metric["max_abs"], 0)

    def test_sibling_pixels_require_exact_f32_squares(self):
        case = next(c for c in sibling_cases() if c["lineage"] == "pixels")
        data, expected, *_ = frames(case["x"], 1 << 20)
        high = references(case, data[0])
        failure, errors = validate(case, expected[0], expected[0], high, None)
        self.assertIsNone(failure)
        self.assertGreater(errors["energy"]["max_abs"], 0)

        # Isolate the rounded FP64 check by making NumPy agree with a one-ULP error.
        energy = expected[0]["energy"].copy()
        energy.flat[0] = np.nextafter(energy.flat[0], np.float32(np.inf))
        changed = dict(expected[0], energy=energy)
        failure, _ = validate(case, changed, changed, high, None)
        self.assertEqual((failure["reference"], failure["output"], failure["index"]),
                         ("fp64-rounded-at-ports", "energy", 0))

    def test_filters(self):
        args = arguments(["--out", ".", "--suite", "mixed", "--family", "shared-moments",
                          "--split", "held-out", "--size", "odd"])
        self.assertEqual(len(list(cases(args))), 32)
        for invalid in (["--suite", "mixed", "--family", "shared-moments"],
                        ["--suite", "sensor", "--split", "held-out"],
                        ["--suite", "sensor", "--family", "weighted-reduction"],
                        ["--suite", "mixed", "--mode", "rotating"], ["--limit", "0"]):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                arguments(["--out", ".", *invalid])


class CheckpointTest(unittest.TestCase):
    def test_baseline_carries_native_provenance_only(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            binary, header = path / "module", path / "manifest.json"
            binary.write_bytes(b"frozen")
            native = dict(abi=ABI, binary=digest(binary), commit="base",
                          build_options=dict(configuration="Release", CMAKE_GENERATOR="Ninja Multi-Config",
                                             generate_code=dict.fromkeys(("numpy", "scipy", "_fusion_gpu"),
                                                                         [["arch=compute_86,code=[sm_86]"]])),
                          native_sources={"gpu.cc": "source"})
            spec = dict(**native, scripts={"run": "before"}, driver="a", target={"gpu": "b"},
                        device_mask=None, python="p", numpy="np", passes=PASSES, mode="rotating",
                        suite="mixed", split="development", selection="heuristic", inventory={"digest": "xyz"})
            header.write_text(json.dumps(spec), encoding="utf-8")
            self.assertEqual(native_identity(binary, header), native)
            require_matching_protocol(spec, dict(spec, binary="another", commit="new"))
            unknown = dict(spec, build_options=build_options(binary))
            with self.assertRaisesRegex(ValueError, "configuration"):
                require_matching_protocol(unknown, unknown)
            (path / "CMakeCache.txt").write_text(
                "CMAKE_CONFIGURATION_TYPES:STRING=Debug;Release\n"
                "CMAKE_GENERATOR:INTERNAL=Ninja Multi-Config\n", encoding="utf-8")
            for config in ("Debug", "Release"):
                self.assertEqual(build_options(path / config / "module")["configuration"], config)
            with self.assertRaisesRegex(ValueError, "configured"):
                build_options(path / "other" / "module")
            for key in ("scripts", "driver", "target", "passes", "mode", "selection", "inventory", "build_options"):
                with self.assertRaisesRegex(ValueError, key):
                    require_matching_protocol(spec, dict(spec, **{key: "changed"}))
            binary.write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                native_identity(binary, header)

    def test_target_architecture_overrides(self):
        with TemporaryDirectory() as directory:
            commands = Path(directory) / "compile_commands.json"
            commands.write_text(json.dumps([
                dict(file="f.cu", command=f'nvcc "--generate-code=arch=compute_{arch},code=[sm_{arch}]"',
                     output=f"src/{name}/CMakeFiles/{name}.dir/{config}/f.cu.obj")
                for name, config, arch in (("numpy", "Release", 86), ("numpy", "Debug", 75),
                                           ("scipy", "Release", 89), ("other", "Release", 120))
            ]), encoding="utf-8")
            self.assertEqual(generate_code(commands, "Release", True),
                             {"numpy": [("arch=compute_86,code=[sm_86]",)],
                              "scipy": [("arch=compute_89,code=[sm_89]",)]})

    def test_resume_only_identical_complete_prefix(self):
        first, second, _ = small_cases(1)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            spec = dict(binary="a", passes=PASSES)
            record = evaluate(SimpleNamespace(Program=Program, upload=Buffer), first, 1 << 20)
            self.assertTrue(record["passed"])
            with closing(journal(path, spec)) as db:
                store(db, 1, record)
                db.commit()
                store(db, 2, dict(record, case=second))
                # Simulate interruption before the next commit.
            with self.assertRaisesRegex(ValueError, "changed"):
                journal(path, dict(spec, binary="b"))
            with closing(journal(path, spec)) as db:
                stream = small_cases(1)
                self.assertEqual(resume(db, stream), 1)
                self.assertEqual(next(stream)["id"], second["id"])
                with self.assertRaisesRegex(ValueError, "prefix"):
                    resume(db, iter([second]))
                store(db, 2, dict(record, case=second, results=dict.fromkeys(PASSES)))
                self.assertEqual(len(list(rows(db))), 2)
                with self.assertRaisesRegex(RuntimeError, "Failed checkpoint"):
                    resume(db, small_cases(1))


class Buffer:
    dtype = "F32"

    def __init__(self, shape, dtype, data):
        self.shape = shape
        self.overwrite(data)

    def overwrite(self, data):
        self.array = np.frombuffer(data, np.float32).reshape(self.shape)

    def download(self):
        return self.array.tobytes()


class Program:
    """Deliberately narrow stand-in to inject a stale replay or a skipped pass."""
    stale = False
    skip = False

    def compiled_outputs(self, inputs, graph, exports, algebra, fusion, constants, joint=False):
        self.source = inputs["x"]
        self.result = Buffer(self.source.shape, "F32", self.source.download())
        rewrites = (["algebraic_simplification"] if algebra else []) + (["cooperative"] if fusion else [])
        evidence = dict(
            algebraic_pass_calls=int(algebra), cooperative_pass_calls=int(fusion and not self.skip),
            input_graph=json.loads(graph), stages=json.loads(graph), enabled_rewrites=rewrites,
            requested_outputs=exports, cooperative_region_selected=False, constant_inputs=sorted(constants))
        if joint:
            form = dict(label="heuristic", id="v1-0123456789abcdef", fused_id="v1-0123456789abcdef",
                        bytes=128, launches=1, regions=0, fusion_us=1.,
                        score=(1 << 20) + 128)
            evidence["joint_selection"] = dict(forms=[form], fusion_trials=1, selected="heuristic",
                                                schema=2, status="completed", launch_bytes=1 << 20,
                                                pruned=dict(original="duplicate", canonical="unchanged"))
        return [self.result], json.dumps(evidence)

    def prepare(self):
        self.result.array = np.abs(self.source.array)

    def sample(self, count):
        if not self.stale:
            self.prepare()

    def kernel_count(self):
        return 1


class GateTest(unittest.TestCase):
    def test_isolated_joint_and_heuristic_controls(self):
        case = next(small_cases(1))
        record = evaluate(SimpleNamespace(Program=Program, upload=Buffer), case, 1 << 20, selection="ablation")
        self.assertTrue(record["passed"])
        self.assertFalse(complete(record, case, None, "heuristic"))
        self.assertNotIn("joint_selection", record["results"]["heuristic"]["compiler"])
        selection = record["results"]["both"]["compiler"]["joint_selection"]
        selection["forms"][0]["score"] -= 1
        self.assertFalse(complete(record, case, None, "ablation"))
        selection["forms"][0]["score"] += 1
        selection["selected"] = "original"
        self.assertFalse(complete(record, case, None, "ablation"))

    def test_replay_and_pass_gates(self):
        case = next(small_cases(1))
        self.assertEqual(stages(case)[0]["kind"], "numpy.abs")
        for stale, skip in ((False, False), (True, False), (False, True)):
            program = type("Injected", (Program,), dict(stale=stale, skip=skip))
            result = evaluate(SimpleNamespace(Program=program, upload=Buffer), case, 1 << 20)
            self.assertEqual(result["passed"], not stale and not skip)
            if stale:
                self.assertEqual(result["results"]["primitive"]["witness"]["replay"], "updated")
                self.assertEqual(list(result["results"]), ["primitive"])
            if skip:
                self.assertEqual(result["results"]["fusion"]["status"], "execution-error")

    def test_incomplete_replays_and_measurements(self):
        case = next(small_cases(1))
        record = evaluate(SimpleNamespace(Program=Program, upload=Buffer), case, 1 << 20)
        self.assertTrue(complete(record, case, None))
        self.assertFalse(complete(dict(record, results=dict.fromkeys(PASSES)), case, None))
        self.assertFalse(complete(dict(record, slot_bytes=0), case, None))
        both = record["results"]["both"]
        for field in ({"kernels": 0}, {"validated": ["initial"]},
                      {"fp64_errors": {}}, {"fp64_errors": dict(both["fp64_errors"], updated={})},
                      {"compiler": dict(both["compiler"], stages=[])},
                      {"compiler": dict(both["compiler"], cooperative_region_selected=True)}):
            damaged = dict(record, results=dict(record["results"], both=dict(both, **field)))
            self.assertFalse(complete(damaged, case, None))
        record["mode"] = "rotating"
        record["slots"] = 2
        for result in record["results"].values():
            result.update(samples_us=[1.] * 7, repetitions=[20000] * 7)
        self.assertFalse(complete(record, case, "rotating"))
        for result in record["results"].values():
            result["validated"].extend(("slot-1", "slot-0"))
        self.assertFalse(complete(record, case, "rotating"))
        for result in record["results"].values():
            e = result["fp64_errors"]
            e["slot-1"], e["slot-0"] = e["updated"], e["initial"]
        self.assertTrue(complete(record, case, "rotating"))
        self.assertFalse(complete(dict(record, slots=1), case, "rotating"))
        damaged = json.loads(json.dumps(record))
        damaged["results"]["fusion"]["fp64_errors"]["slot-1"]["v1"]["rmse"] = float("nan")
        self.assertFalse(complete(damaged, case, "rotating"))
        record["results"]["both"]["samples_us"][-1] = float("nan")
        self.assertFalse(complete(record, case, "rotating"))

    def test_paired_timing_alternates_first_job(self):
        order = []

        def sample(key):
            order.append(key)
            return 25, 0

        jobs = {k: SimpleNamespace(sample_mode=lambda *args, key=k: sample(key)) for k in "ab"}
        results = {"same": {k: dict(status="validated", samples_us=[]) for k in jobs}}
        time_programs(jobs, results, ["same"], None)
        self.assertEqual(order, list("abbaabbaabbaab"))

    def test_invalid_timer_aborts_adaptive_repetition(self):
        for times in ((np.nan, 0), (np.inf, 0), (10., np.nan), (0., 0.), (100., -1.)):
            program = SimpleNamespace(sample_mode=lambda *args: times)
            row = dict(status="validated", samples_us=[])
            time_programs({"compiler": program}, {"evicted": {"compiler": row}}, ["evicted"], object())
            self.assertEqual(row["status"], "execution-error")
            self.assertEqual(row["samples_us"], [])


if __name__ == "__main__":
    unittest.main()
