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

"""Portable regression checks for the dataset and its labels."""

import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from corpus import HERE, canonical, generate
from conditions import MODES, TIERS, ring_count, sized_cases, time_programs
from types import SimpleNamespace
from study import ranking, read_lines, run, write_lines


class FusionCorpusTest(unittest.TestCase):
    def setUp(self):
        self.cases = list(generate())

    def case(self, lineage, variation):
        return next(
            c
            for c in self.cases
            if (c["lineage"], c["variation"]) == (lineage, variation)
        )

    def test_reference(self):
        selected = [self.case("map-lsci", "base"), self.case("fft-power", "shared")]
        self.assertEqual(list(read_lines(HERE / "reference.jsonl")), selected)

    def test_cache_size_geometry(self):
        l2 = 96 << 20
        for case in self.cases:
            original, *scaled = sized_cases(case, l2, TIERS)
            self.assertEqual(original["id"], case["id"])
            self.assertEqual(original["candidates"], case["candidates"])
            for cell in scaled:
                self.assertEqual(cell["parent_id"], case["id"])
                self.assertEqual(cell["x"]["graph"], case["x"]["graph"])
                axis = cell["size"]["axis"]
                p, q = (c["x"]["inputs"]["x"] for c in (case, cell))
                self.assertEqual(
                    p["shape"][:axis] + p["shape"][axis + 1 :],
                    q["shape"][:axis] + q["shape"][axis + 1 :],
                )
                self.assertEqual(q["strides"][-1], p["strides"][-1])
                if case["variation"] == "odd":
                    self.assertEqual(q["shape"][axis] % 2, 1)
                for k, d in case["x"]["inputs"].items():
                    if k == "lens" or d["shape"] == [1]:
                        self.assertEqual(d, cell["x"]["inputs"][k])
                fft = cell["x"]["graph"]["nodes"].get("fft")
                if fft:
                    params = fft["params"]
                    axes = params.get("axes", [params.get("axis")])
                    self.assertNotIn(axis, [i % len(q["shape"]) for i in axes])
        case = self.case("map-abs-power", "base")
        (cell,) = sized_cases(case, 65536 * 4, ["original", "near"])
        self.assertEqual(cell["size"]["tiers"], ["original", "near"])

    def test_ring_counts_logical_dynamic_io(self):
        case = self.case("map-lsci", "stride")
        x = case["x"]
        buffers = {
            k: SimpleNamespace(nbytes=256) for k in [*x["inputs"], *x["outputs"]]
        }
        dynamic, slots, size = ring_count(x, buffers, 1024)
        self.assertEqual((dynamic, slots, size), (["x"], 5, 512))
        self.assertEqual(ring_count(x, buffers, 8)[1], 2)

    def test_eviction_time_is_excluded(self):
        class FakeProgram:
            def sample_mode(self, n, rotate, sweep):
                return (n * (2 if rotate else 1), n * 10 if sweep else 0)

        results = {m: {"c": dict(status="validated", samples_us=[])} for m in MODES}
        time_programs({"c": FakeProgram()}, results, MODES, True)
        self.assertEqual(results["evicted"]["c"]["samples_us"], [1000] * 7)
        self.assertEqual(results["evicted"]["c"]["sweep_us"], [10000] * 7)
        self.assertEqual(results["rotating"]["c"]["samples_us"], [2000] * 7)

    def test_matrix_report_ranks_each_mode_against_its_own_baseline(self):
        from report import render

        (case,) = sized_cases(self.case("map-abs-power", "base"), 1 << 20, ["original"])
        base, fused = [c["id"] for c in case["candidates"]]
        rows = []
        for mode, times in (("same", (10, 20)), ("evicted", (50, 25))):
            results = {
                cid: dict(
                    status="validated",
                    samples_us=[time] * 7,
                    repetitions=[16] * 7,
                    paired_wins_vs_primitive=int(time < times[0]) * 7,
                )
                for cid, time in zip((base, fused), times, strict=True)
            }
            rows.append(
                {
                    **case,
                    "y": dict(
                        mode=mode,
                        results=results,
                        ranking=ranking(case, results),
                        run_id="test",
                        metadata=dict(
                            target=dict(gpu="GPU", l2_bytes=1 << 20), cache_control={}
                        ),
                    ),
                }
            )
        page = render(rows)
        self.assertIn("20.00 µs · 0.50×", page)
        self.assertIn("25.00 µs · 2.00×<br><strong>Retained", page)
        self.assertEqual(page.count("<section"), 1)

    def test_reproducibility_and_split(self):
        a, b = list(generate(3, 3)), list(generate(3, 3))
        self.assertEqual(canonical(a), canonical(b))
        self.assertEqual(len(a), len({c["id"] for c in a}))
        self.assertNotEqual(a, list(generate(4, 3)))
        for c in a:
            ids = [row["id"] for row in c["candidates"]]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(c["candidates"][0]["backend"], "primitive")
            if any(n["type"] == "Sqrt" for n in c["x"]["graph"]["nodes"].values()):
                self.assertEqual(c["split"], "held-out")

    def test_shared_spectrum(self):
        for variation, status in [("base", "eligible"), ("shared", "invalid")]:
            c = self.case("fft-power", variation)
            self.assertEqual(
                {row["backend"]: row["eligibility"] for row in c["candidates"]},
                {
                    "primitive": "eligible",
                    "cuda-map": "eligible",
                    "cufft-callback": status,
                },
            )

    def test_half_round_trip_allows_both_schedules(self):
        case = self.case("map-abs-power", "half")
        full_chain = [
            c
            for c in case["candidates"]
            if len(c["regions"]) == 1 and c["eligibility"] == "eligible"
        ]
        self.assertCountEqual(
            [c["options"] for c in full_chain], [{}, {"elide_half": True}]
        )
        self.assertEqual(case["x"]["accuracy"], {"rtol": 2e-3, "peak_atol": 2**-38})
        self.assertEqual(self.case("map-abs-power", "base")["x"]["accuracy"]["rtol"], 0)

    def test_map_labels_show_singletons_casts_and_extra_branches(self):
        from report import candidate_layout

        half = self.case("map-abs-power", "half")
        layouts = [candidate_layout(half, c) for c in half["candidates"]]
        self.assertEqual(len(set(layouts)), 9)
        self.assertEqual(layouts[3], "[Abs → FP16] [FP32 → Square]")
        self.assertEqual(layouts[8], "[Abs → Square] · FP16 rounding skipped")
        branch = self.case("map-power-chain", "branch")
        self.assertEqual(
            candidate_layout(branch, branch["candidates"][0]),
            "[Add] [Abs] [Square] [branch = Square(m0)]",
        )

    def test_branch_and_partitions(self):
        c = self.case("map-power-chain", "branch")
        self.assertEqual(len(c["candidates"]), 4)
        self.assertEqual(sum(r["eligibility"] == "invalid" for r in c["candidates"]), 2)
        for r in c["candidates"]:
            if r["eligibility"] == "invalid":
                self.assertIn("m0", r["reason"])

    def test_ranking(self):
        case = self.case("fft-power", "base")
        base, other, third = [row["id"] for row in case["candidates"]]

        def decide(a, b, status="validated"):
            return ranking(
                case,
                {
                    base: dict(status="validated", samples_us=a),
                    other: dict(status=status, samples_us=b),
                    third: dict(status="unsupported", samples_us=[]),
                },
            )

        self.assertEqual(decide([2] * 7, [1] * 7)["candidates"], [other])
        self.assertEqual(decide([1] * 7, [1.01] * 7)["status"], "tied")
        self.assertEqual(
            decide([1, 1, 1, 1, 1, 1, 2], [1.5] * 7)["status"], "inconclusive"
        )
        self.assertEqual(
            decide([2] * 7, [1] * 7, "fallback")["status"], "no comparison"
        )

    def test_report_uses_original_catalog(self):
        case = self.case("fft-power", "shared")
        observed = {
            c["id"]: dict(status="unmeasured", samples_us=[])
            for c in case["candidates"]
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_lines(root / "catalogs" / "old.jsonl", [case])
            write_lines(
                root / "runs" / "run1.jsonl",
                [
                    dict(
                        case_id=case["id"],
                        catalog="old",
                        results=observed,
                        ranking=ranking(case, observed),
                    )
                ],
            )
            write_lines(root / "cases.jsonl", [self.case("map-lsci", "base")])
            args = Namespace(
                command="report",
                out=root,
                run="run1",
                family=None,
                seed=None,
                case=None,
            )
            with redirect_stdout(StringIO()):
                run(args)
            (row,) = read_lines(root / "xy.jsonl")
            self.assertEqual(row["x"], case["x"])
            for candidate in row["candidates"]:
                self.assertNotIn("eligibility", candidate)
                self.assertIn("semantics", row["y"]["results"][candidate["id"]])


if __name__ == "__main__":
    unittest.main()
