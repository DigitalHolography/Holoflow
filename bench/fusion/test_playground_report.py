# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Portable checks of compiler evidence, cohort denominators and report publication."""

import base64
from contextlib import closing
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import playground as pg
from inventory import manifest, small_cases
from pair_probe import POLICIES, REPLAYS
from playground_metrics import choice, cohort, fastest, measured, outcome
from playground_report import (APP_LABELS, Journal, Publisher, application_rows, audit_precision,
                               baseline_identity, fingerprint, joined, pair_evidence, public, public_run,
                               unique_trials)


def times(joint=10, control=10):
    return dict(medians=dict(primitive=14, algebra=13, fusion=13, heuristic=control, both=joint))


def alternative(joint=10, control=10):
    return dict(medians=dict(primitive=15, handwritten=control, both=joint))


def older(joint=10):
    return dict(medians=dict(primitive=14, algebra=13, fusion=13, both=joint))


def reserved(index, *, old=True, independent=True, **options):
    record = dict(id=f"x-{index}", structure=f"graph-{index}", split="held-out", series="run",
                  status="validated", run="study", lineage="held", size="tile", cache="rotating",
                  validation=2, policy="ablation", **times())
    record.update(fastest(record, alternative() if independent else None, older() if old else None,
                          [times()], [alternative()], [older()]))
    record.update(options)
    return record


class ReportTest(unittest.TestCase):
    def test_paired_rounds_and_identity(self):
        for value, expected in ((9.89, "win"), (10.11, "loss"), (10., "tie"), (9.9, "tie"),
                                (10.1, "tie"), (float("nan"), "missing"), (0., "missing")):
            self.assertEqual(outcome([value]*7, [10.]*7), expected)
        self.assertEqual(outcome([9.]*6+[11.], [10.]*7), "uncertain")
        self.assertEqual(outcome([9.]*6, [10.]*7), "missing")
        heuristic = dict(label="heuristic", id="a", fused_id="b", score=3, bytes=2, launches=1)
        original = dict(heuristic, label="original", id="c", score=2)
        selected = choice(dict(selected="original", forms=[heuristic, original], fusion_trials=2))
        self.assertEqual((selected["forms"], selected["change"], selected["fusedChange"]),
                         (2, "changed", "unchanged"))
        trial = dict(seq=1, seconds=4., results={"both": dict(samples_us=[12.]*7)})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            unique_trials([trial, dict(trial, seq=7)])
        unique_trials([trial, dict(trial, seconds=5., results={"both": dict(samples_us=[11.]*7)})])

    def test_repeated_tails_have_their_own_anchors(self):
        for role, key in (("primary", "primary:heuristic"), ("old", "old:both"),
                          ("independent", "independent:handwritten")):
            for repeated, status in ((None, "unattempted"), (12, "confirmed"), (10, "reversed")):
                options = {}
                initial = times(12, 10 if role == "primary" else 13)
                if role == "old":
                    options["baseline"] = older()
                    if repeated:
                        options["baseline_repeats"] = [older()]
                        options["repeats"] = [times(repeated, 13)]
                elif role == "independent":
                    # The joint anchor from the primary does not price this arm.
                    initial = times(10, 13)
                    options["independent"] = alternative(12)
                    if repeated:
                        options["independent_repeats"] = [alternative(repeated)]
                elif repeated:
                    options["repeats"] = [times(repeated)]
                with self.subTest(role=role, repeated=repeated):
                    measured = fastest(initial, **options)
                    self.assertEqual(measured["tails"], {key: status})
                    self.assertEqual(measured["repeated"], status == "confirmed")
                    self.assertEqual(measured["unresolved"], status == "unattempted")
                    self.assertEqual(measured["reversed"], status == "reversed")

    def test_all_old_arms_are_controls(self):
        old = older(11)
        old["medians"]["fusion"] = 8
        measured = fastest(times(), baseline=old)
        self.assertEqual((measured["worst"], measured["fastest"]), (1.25, "old:fusion"))
        self.assertEqual(measured["baselineRatio"], 10/11)
        self.assertEqual(measured["oldDefaultRatio"], 10/14)

    def test_primary_coverage_and_late_spikes_are_separate(self):
        first = times()
        late = fastest(first, alternative(), older(), [times(12)], [alternative(12, 12)], [older(12)])
        self.assertTrue(late["within"] and late["tail"] and late["unresolved"])
        self.assertFalse(late["repeated"])
        confirmed = fastest(first, alternative(), older(), [times(12)]*2, [alternative(12, 12)]*2, [older(12)]*2)
        self.assertTrue(confirmed["within"] and confirmed["repeated"])
        rows = [reserved(i) for i in range(32)]
        rows[0].update(late)
        self.assertEqual(cohort(rows)["status"], "unresolved")
        rows[0].update(confirmed)
        self.assertEqual(cohort(rows)["status"], "miss")
        self.assertEqual(cohort(rows)["within"], 32)
        for key, options in (("old:both", dict(baseline=older(), baseline_repeats=[older()]*2,
                                               repeats=[times(12, 13)]*2)),
                             ("independent:handwritten", dict(independent=alternative(),
                                                              independent_repeats=[alternative(12)]*2))):
            self.assertEqual(fastest(first, **options)["tails"], {key: "confirmed"})

    def test_matched_complete_repeat_is_required_for_credit(self):
        rows = [reserved(i) for i in range(32)]
        for trials in ((), ([times()],), ([times()], [alternative()]),
                       ([times(), times()], [None, alternative()], [older(), None]),
                       ([None], [alternative()], [older(8)])):
            rows[0].update(fastest(times(), alternative(), older(), *trials))
            result = cohort(rows)
            self.assertEqual((result["status"], result["within"], result["missingRepeats"]),
                             ("incomplete", 32, 1))
        latest = rows[0]["trialsByProcess"][-1]
        self.assertEqual(latest["baseline"]["both"], 8)
        self.assertNotIn("old:both", latest["comparisons"])
        self.assertNotIn("old:both", rows[0]["repeatedRatios"])

    def test_anchor_drift_preserves_both_process_medians(self):
        row = fastest(times(), alternative(8, 8), older(), [times()], [alternative()], [older()])
        self.assertEqual((row["worst"], row["rawWorst"], row["anchor"]), (1., 1.25, .8))
        self.assertEqual(row["rawFastest"], "independent:handwritten")
        self.assertTrue(row["drift"])
        rows = [reserved(i) for i in range(32)]
        rows[0].update(row)
        result = cohort(rows)
        self.assertEqual((result["drift"], result["within"], result["status"]), (1, 31, "inconclusive"))
        row = fastest(times(), independent=alternative(12), baseline=older(),
                      repeats=[times()], independent_repeats=[alternative(12)])
        rows[0].update(row)
        self.assertEqual(cohort(rows)["status"], "miss")
        clean = fastest(times(), alternative(10.5), older(), repeats=[times()], independent_repeats=[alternative(9.5)])
        self.assertFalse(clean["drift"])

    def test_break_even_and_precision_completeness(self):
        case = next(small_cases(1))
        arm = dict(samples_us=[12.]*7, kernels=1, compile_ms=1., capture_launch_ms=1., compiler=dict(stages=[]))
        record = dict(seconds=1., slot_bytes=64, slots=1, results=dict(
            primitive=arm, heuristic=arm, both=dict(arm, samples_us=[10.]*7, compile_ms=2., capture_launch_ms=3.)))
        fields = measured(case, record)
        self.assertEqual((fields["compileBreakEven"], fields["breakEven"]), (500, 1500))
        metric = dict(count=16, finite=15, max_abs=.01, peak=1.)
        replay = {"c": metric}
        evidence = dict(results=dict(primitive=dict(fp64_errors={"initial": replay, "slot-0": replay})))
        audit_precision(case, evidence)  # Exact maps include intentional nonfinite inputs.
        continuous = dict(case, lineage="continuous", family="reduction")
        with self.assertRaisesRegex(ValueError, "finite"):
            audit_precision(continuous, evidence)
        metric["finite"] = 16
        with self.assertRaisesRegex(ValueError, "tolerance"):
            audit_precision(continuous, evidence)
        metric["max_abs"] = 0.
        evidence["results"]["primitive"]["fp64_errors"]["slot-0"] = {"c": dict(metric, peak=2.)}
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            audit_precision(continuous, evidence)

    def test_verdict_requires_entire_unfiltered_population(self):
        passing = [reserved(i) for i in range(32)]
        self.assertEqual(cohort(passing)["status"], "met")
        self.assertEqual(cohort(passing[:31])["status"], "subset")
        self.assertEqual(cohort([*passing[:31], passing[0]])["status"], "subset")
        for missing in ("independent", "old"):
            partial = [*passing[:31], reserved(31, **{missing: False})]
            self.assertEqual(cohort(partial)["status"], "incomplete")
        for option in (dict(series="screen"), dict(series="history"), dict(cache="same"),
                       dict(size="camera"), dict(policy="joint-vs-handwritten")):
            self.assertEqual(cohort([dict(r, **option) for r in passing])["status"], "exploratory")
        missed = dict(passing[31], within=False, tail=True, repeated=True, worst=1.2)
        rows = [*passing[:31], missed]
        self.assertEqual(cohort(rows)["status"], "miss")
        self.assertEqual(cohort([r for r in rows if r["within"]])["status"], "subset")
        with TemporaryDirectory() as temp:
            path = Path(temp)
            writer = Publisher(path)
            unsafe = "</script><script>window.injected=true"
            for row in rows:
                writer.add("compiler", row, {"description": unsafe})
            summary = writer.publish()
            target = summary["cohorts"][0]["target"]
            self.assertEqual((target["n"], target["confirmed"], target["status"]), (32, 1, "miss"))
            self.assertEqual(target["worst"], "x-31")
            for name in ("index.html", "data/overview.js", "data/part-0.js"):
                self.assertNotIn(unsafe, (path / name).read_text(encoding="utf-8"))
            script = (path / "data/part-0.js").read_text(encoding="utf-8")
            details = json.loads(gzip.decompress(base64.b64decode(script.split('"')[1])))
            self.assertEqual(details[0]["description"], unsafe)
        missed["comparisonGap"] = True
        self.assertEqual((cohort(rows)["status"], cohort(rows)["confirmed"]), ("miss", 1))
        missed.update(comparisonGap=False, repeated=False, unresolved=True)
        self.assertEqual(cohort(rows)["status"], "unresolved")
        missed.update(unresolved=False, reversed=True)
        self.assertEqual(cohort(rows)["status"], "met")

    def test_application_diagnostics_are_excluded_from_comparisons(self):
        record = dict.fromkeys(APP_LABELS, "present")
        metric = dict(name="L2", unit="relative", lower=True, baseline=.02827, candidate=.02393)
        record.update(seconds=None, metrics=[metric, dict(metric, baseline=0), dict(metric, candidate=None),
                                             dict(metric, candidate=1e-8)], detail={"outliers": 2_922_682})
        with TemporaryDirectory() as temp:
            path = Path(temp) / "application.json"
            path.write_text(json.dumps([dict(record, status=status) for status in ("failed", "validated")]))
            (failed, detail), (passed, _) = application_rows(path)
        self.assertGreater(failed["metrics"][0]["gain"], 0)
        self.assertFalse(any(m["eligible"] for m in failed["metrics"]))
        self.assertEqual(detail["outliers"], 2_922_682)
        self.assertEqual([m["eligible"] for m in passed["metrics"]], [True, False, False, True])
        self.assertEqual(passed["metrics"][-1]["candidate"], 1e-8)

    def test_registry_requires_real_numerics_and_seven_timings(self):
        pair = dict(id="x", pair="abs:square", route="resident", classification="probe")
        run = dict(driver="GPU-secret, GPUname, 621", role="timing", passes=list(POLICIES))
        self.assertNotIn("GPU-secret", json.dumps(public_run(run)))
        self.assertNotIn("Users", public(r"C:\Users\Me\private\work"))
        metric = dict(count=2, finite=2, peak=1., bias_real=0., bias_imag=0., relative_l2=0.,
                      max_abs=0., exact=True, rmse=0.)
        check = dict(outputs=dict(c=dict(dtype="F32", shape=[2], sha256="a"*64)),
                     oracle=dict(c=metric), primitive=dict(c=metric))
        policy = dict(checks=len(REPLAYS), checked_exports=len(REPLAYS), pair_fused=False,
                      checks_by_replay=dict.fromkeys(REPLAYS, check), compile_ms=1., backends=[],
                      max_abs=0., max_rel_l2=0., samples_us=[10.]*7, repetitions=[2000]*7, median_us=10.)
        row = dict(status="validated", run="p", id="x", pair=pair["pair"], exports={"c": ["F32", [2]]},
                   policies=dict.fromkeys(POLICIES, policy))
        pair_evidence(row, pair, {"p": run}, True, timed=True)
        for incomplete in ({}, dict(policy, checks_by_replay={}), dict(policy, repetitions=[2000]*6),
                           dict(policy, samples_us=[10.]*6), dict(policy, samples_us=[-1.]*7)):
            with self.assertRaises(ValueError):
                pair_evidence(dict(row, policies=dict(row["policies"], joint=incomplete)),
                              pair, {"p": run}, True, timed=True)
        with self.assertRaises(ValueError):
            pair_evidence(dict(row, status="failed"), pair, {"p": run}, True, timed=True)

    def test_immutable_identity_and_missing_journal_rows(self):
        native = {"gpu.cc": "a"*64}
        binary = "b"*64
        build = dict(configuration="Release", CMAKE_GENERATOR="Ninja",
                     generate_code=dict.fromkeys(("numpy", "scipy", "_fusion_gpu"), [["sm_86"]]))
        spec = dict(abi=pg.ABI, binary=binary, commit="base", build_options=build, native_schema=2,
                    native_sources=native, scripts=pg.script_hashes(), validation_schema=2,
                    driver="GPU-secret, Product, 621", target={"gpu": "Product"}, device_mask=None,
                    python="3", numpy="2", mode=None, suite="small", split="development",
                    selection="ablation", passes=pg.requested_passes("ablation"),
                    scope=dict(families=[], sizes=[], max_operations=1), inventory=manifest(small_cases(1)))
        with TemporaryDirectory() as temp:
            path = Path(temp)
            with closing(pg.journal(path, spec)):
                pass
            self.assertEqual(Journal(path, "small", "run").info["role"], "screen")
            with self.assertRaisesRegex(ValueError, "snapshot"):
                Journal(path, "small", "run", ("a"*64, fingerprint(native)))
            with self.assertRaisesRegex(ValueError, "snapshot"):
                Journal(path, "small", "run", (binary, fingerprint({"changed": "a"*64})))
            verified = Journal(path, "small", "run", (binary, fingerprint(native)))
            baseline = baseline_identity(spec, binary)
            for role in ("baseline", "baseline_repeat"):
                Journal(path, "small", role, baseline=baseline)
                for different in (dict(binary="c"*64), dict(commit="other"), dict(driver="changed"),
                                  dict(native_sources={"gpu.cc": "c"*64})):
                    changed = dict(spec, **different)
                    pin = baseline_identity(changed, changed["binary"])
                    with self.assertRaisesRegex(ValueError, "baseline snapshot"):
                        Journal(path, "small", role, baseline=pin)
            with self.assertRaisesRegex(ValueError, "baseline binary"):
                baseline_identity(spec, "c"*64)
            self.assertNotIn("GPU-secret", json.dumps(verified.info))
            results = list(joined(verified, []))
            self.assertEqual(len(results), 3)
            self.assertEqual({row["status"] for row, _ in results}, {"missing"})
            old = dict(spec, binary="c"*64, commit="previous", selection="heuristic",
                       passes=pg.requested_passes("heuristic"))
            previous = path / "old"
            previous.mkdir()
            with closing(pg.journal(previous, old)):
                pass
            archived = Journal(previous, "small", "baseline", baseline=baseline_identity(old, old["binary"]))
            self.assertEqual(len(archived.spec["passes"]), 4)
            checks = list(joined(verified, [archived]))
            self.assertEqual(len(checks), 3)
            self.assertTrue(all(r["baselineStatus"] == "missing" and "worst" not in r for r, _ in checks))
            header = path / "manifest.json"
            header.write_text(json.dumps(dict(spec, scripts={"run": "c"*64})), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Non-current"):
                Journal(path, "stale", "run")
            with self.assertRaisesRegex(ValueError, "manifest"):
                list(Journal(path, "old", "history").entries())


if __name__ == "__main__":
    unittest.main()
