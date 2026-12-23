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
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

from corpus import HERE, canonical, generate
from conditions import MODES, TIERS, ring_count, sized_cases, time_programs
from types import SimpleNamespace
from study import ranking, read_lines, run, write_lines


def partitions(names):
    if not names:
        yield []
        return
    head, *rest = names
    for groups in partitions(rest):
        yield [[head], *groups]
        for i, g in enumerate(groups):
            yield [*groups[:i], [head, *g], *groups[i + 1 :]]


# This oracle partitions the entire node set, then tries every unit order.
# It never grows a candidate or calls the planner's connectivity/export checks.
def reference_schedules(x, *, horizontal=False):
    edges = [(e["from"], e["to"]) for e in x["graph"]["edges"]]
    adjacent = edges.copy()
    if horizontal:
        adjacent.extend(
            (a["to"], b["to"])
            for a in x["graph"]["edges"]
            for b in x["graph"]["edges"]
            if a["to"] != b["to"] and (a["from"], a["out"]) == (b["from"], b["out"])
        )
    wanted = set()
    for groups in partitions(list(x["graph"]["nodes"])):
        key = []
        for group in groups:
            members = set(group)
            reachable = {group[0]}
            for _ in group:
                reachable |= {
                    n
                    for a, b in adjacent
                    for n in (a, b)
                    if n in members and (a in reachable or b in reachable)
                }
            if reachable != members:
                break
            outputs = {a for a, b in edges if a in members and b not in members}
            outputs |= members.intersection(x["outputs"])
            key.append((tuple(sorted(group)), tuple(sorted(outputs))))
        else:
            for order in permutations(groups):
                ready = set(x["inputs"])
                for g in order:
                    if any(
                        a not in ready and a not in g
                        for a, b in edges
                        if b in g
                    ):
                        break
                    ready.update(g)
                else:
                    wanted.add(tuple(sorted(key)))
                    break
    return wanted


class GraphInventoryTest(unittest.TestCase):
    def test_mixed_families(self):
        from itertools import chain
        from families import FAMILIES, mixed_cases
        from generated_graphs import GENERATORS, generated_cases
        from inventory import manifest, small_cases, stages

        mixed = list(chain(mixed_cases(), generated_cases()))
        catalog = manifest(chain(small_cases(), mixed))
        for name, (split, *_) in (FAMILIES | GENERATORS).items():
            self.assertEqual(catalog["families"][name],
                             dict(split=split, count=64, structures=32))
        for case in mixed:
            ops = stages(case)
            self.assertTrue(all(o["kind"].startswith("numpy.") for o in ops))
            seen = set(case["x"]["inputs"])
            for operation in ops:
                self.assertTrue(seen.issuperset(operation["inputs"]))
                seen.add(operation["name"])
            self.assertTrue(seen.issuperset(case["x"]["outputs"]))
            if case["lineage"] in GENERATORS:
                used = {e["from"] for e in case["x"]["graph"]["edges"]}
                terminals = set(case["x"]["graph"]["nodes"]) - used
                self.assertEqual(len(terminals), GENERATORS[case["lineage"]][1])
                self.assertEqual(terminals, set(case["x"]["outputs"]))
                self.assertTrue(10 <= len(ops) <= 18)
        self.assertEqual(manifest(mixed), manifest(chain(mixed_cases(), generated_cases())))
        with self.assertRaisesRegex(ValueError, "Duplicate scenario"):
            manifest((mixed[0], mixed[0]))
        with self.assertRaisesRegex(ValueError, "Split overlap"):
            manifest((mixed[0], dict(mixed[1], lineage="renamed", split="held-out")))

    def test_public_numpy_pair_matrix(self):
        from inventory import map_case
        from operation_pairs import pair_matrix

        repeated = map_case(((("Square", 0), ("Add", 1, 1)), (2,)))
        matrix = pair_matrix([repeated])
        self.assertEqual(len(matrix["operations"]), 36)
        self.assertEqual(sum(matrix["counts"].values()), 36**2)
        self.assertEqual(matrix["counts"]["consumer takes no inputs"], 36 * 3)
        self.assertEqual(matrix["counts"]["observed"], 1)
        row, = [r for r in matrix["pairs"] if r["edges"]]
        self.assertEqual((row["producer"], row["consumer"]), ("numpy.square", "numpy.add"))
        self.assertEqual(row["input_ports"], {0: 1, 1: 1})
        self.assertEqual(row["scenarios"], {"development": 1})

    def test_input_roles_are_independent_of_names(self):
        from corpus import Graph
        from inventory import make_case

        def case(names, constant=True, axis=0):
            g = Graph()
            x = g.input(names[0], (7, 9), "F32", "finite_signed")
            y = g.input(names[1], (9,), "F32", "zero")
            z = g.op("z", "Add", x, y)
            result = g.op("out", "Sum", z, axis=[axis], keepdims=True)
            return make_case(g, [result], family="reduction", lineage="example",
                             split="development", seed=1, tolerance=0, constants=[y] if constant else [])

        original = case(("x", "y"))
        self.assertEqual(original["structure"], case(("y", "x"))["structure"])
        for changed in (case(("x", "y"), constant=False), case(("x", "y"), axis=1)):
            self.assertEqual(original["topology"], changed["topology"])
            self.assertNotEqual(original["structure"], changed["structure"])

    def test_graph_identity(self):
        from inventory import _canonical_graph, map_case, stages

        products = (("Abs", 0), ("Square", 0))
        joined = _canonical_graph((*products, ("Add", 1, 2)), (3, 1))
        renamed = _canonical_graph((*reversed(products), ("Add", 2, 1)), (3, 2))
        self.assertEqual(joined, renamed)
        self.assertNotEqual(joined, _canonical_graph((*products, ("Add", 2, 1)), (3, 1)))
        self.assertNotEqual(joined, _canonical_graph((*products, ("Add", 1, 2)), (1, 3)))
        case = map_case(joined)
        for variant in (map_case(joined, length=17), map_case(joined, seed=18)):
            self.assertEqual(variant["structure"], case["structure"])
            self.assertNotEqual(variant["id"], case["id"])
        repeated = map_case(((("Abs", 0), ("Add", 1, 1)), (2, 1)))
        self.assertEqual(stages(repeated)[1], dict(
            name="v2", kind="numpy.add", inputs=["v1", "v1"], settings={}))
        self.assertEqual(repeated["x"]["outputs"], ["v2", "v1"])

    def test_pointwise_partitions(self):
        from cooperative import boundary, discover, schedule_key
        from inventory import MAX_OPERATIONS, complete_graphs, map_case

        # All scalar contributions have identical shapes. Eligibility depends
        # only on connectivity and exports, so check each such combination once.
        counts = (3, 54, 735, 11229)
        self.assertEqual(MAX_OPERATIONS, len(counts))
        topologies = set()
        for size, count in enumerate(counts, 1):
            graphs = complete_graphs(size)
            self.assertEqual(len(graphs), count)
            for steps, outputs in graphs:
                topology = tuple(s[1:] for s in steps), outputs
                if topology in topologies:
                    continue
                topologies.add(topology)
                x = map_case((steps, outputs))["x"]
                nodes = x["graph"]["nodes"]
                facts = {n: dict(shape=x["inputs"]["x"]["shape"]) for n in nodes}
                for horizontal in (False, True):
                    observed = set()
                    for groups in discover(x, facts, horizontal=horizontal):
                        regions = [dict(nodes=g, outputs=boundary(x, g)) for g in groups]
                        key = schedule_key(nodes, regions)
                        self.assertNotIn(key, observed)
                        observed.add(key)
                    self.assertEqual(observed, reference_schedules(x, horizontal=horizontal),
                                     (steps, outputs, horizontal))
        self.assertEqual(len(topologies), 4730)

    def test_siblings_are_not_a_chain(self):
        from cooperative import discover, POLICIES
        from inventory import map_case

        x = map_case(((("Abs", 0), ("Square", 0)), (1, 2)))["x"]
        facts = {n: dict(shape=[16]) for n in x["graph"]["nodes"]}
        self.assertEqual(len(list(discover(x, facts))), 1)
        self.assertEqual(len(list(discover(x, facts, horizontal=True))), 2)
        self.assertEqual(len(list(discover(x, facts, horizontal=True, policy=POLICIES[2]))), 1)


class FusionCorpusTest(unittest.TestCase):
    def setUp(self):
        self.cases = list(generate())

    def case(self, lineage, variation):
        return next(
            c
            for c in self.cases
            if (c["lineage"], c["variation"]) == (lineage, variation)
        )

    def test_pipeline_audit_sources_and_alternatives(self):
        import ast

        audited = [c for c in self.cases if c.get("pipeline_sites")]
        proposals = {"xy-moment-1", "xy-moment-2", "temporal-complex-bands",
                     "welch-window-power"}
        implemented = {"fresnel-diffraction", "angular-spectrum", "xy-moment-0",
                       "registration-center-roi", "registration-conj-product",
                       "registration-phase-multiply", "pca-gram", "lsci-paired-moments"}
        self.assertLessEqual(proposals | implemented, {c["lineage"] for c in audited})
        for case in audited:
            with self.subTest(case=case["lineage"]):
                for site in case["pipeline_sites"]:
                    path, symbol = site.split("::", 1)
                    source = (HERE.parents[1] / path).read_text(encoding="utf-8")
                    if path.endswith(".py"):
                        self.assertIn(symbol, {n.name for n in ast.walk(ast.parse(source))
                                              if isinstance(n, ast.FunctionDef)})
                    else:
                        self.assertIn(symbol + "(", source)
                self.assertEqual(case["candidates"][0]["backend"], "primitive")
                if case["lineage"] in proposals:
                    full = next(c for c in case["candidates"] if c["backend"] == "proposed")
                    self.assertEqual(full["eligibility"], "unknown")
                    self.assertEqual(full["regions"][0]["outputs"], case["x"]["outputs"])
                if case["lineage"] in implemented:
                    self.assertTrue(any(c["eligibility"] == "eligible"
                                        for c in case["candidates"][1:]))

    def test_pipeline_observable_boundaries(self):
        by_name = {c["lineage"]: c for c in self.cases}
        bands = by_name["temporal-complex-bands"]["x"]
        nodes = bands["graph"]["nodes"]
        self.assertEqual(nodes["fft"]["params"]["axis"], 1)
        self.assertEqual(nodes["bands"]["params"]["axis"], 1)
        self.assertEqual([(nodes[n]["params"]["slices"][1]["start"],
                           nodes[n]["params"]["slices"][1]["stop"])
                          for n in ("positive", "negative")], [(2, 6), (26, 30)])
        self.assertNotIn("Abs", {n["type"] for n in nodes.values()})
        self.assertEqual(by_name["lsci-paired-moments"]["x"]["outputs"], ["first", "second"])
        for name in ("registration-center-roi", "registration-conj-product"):
            cells = sized_cases(by_name[name], 1 << 20, TIERS)
            self.assertEqual([c["size"]["tiers"] for c in cells], [["original"]])
            self.assertEqual(cells[0]["id"], by_name[name]["id"])

    def test_reduction_matrix_and_mixed_family_index(self):
        from reduction_samples import PATTERNS
        from report import operation_families

        matrix = [c for c in self.cases if c["lineage"] in {"reduce-" + p for p in PATTERNS}]
        self.assertEqual(len(matrix), 24)
        for pattern in PATTERNS:
            samples = [c for c in matrix if c["lineage"] == "reduce-" + pattern]
            self.assertEqual([c["variation"] for c in samples], ["leading", "trailing", "whole"])
            self.assertTrue(all("Reductions" in operation_families(c["x"]) for c in samples))
            self.assertEqual([s["size"]["tiers"] for s in sized_cases(samples[-1], 1024, TIERS)], [["original"]])
        self.assertEqual(operation_families(self.case("fft-power", "base")["x"]), ["Elementwise", "FFTs"])
        self.assertEqual(operation_families(self.case("pctclip-display", "base")["x"]), ["Elementwise", "Reductions"])
        for variant in ("leading", "trailing", "whole"):
            separate, hybrid = self.case("reduce-min-max-mean", variant)["candidates"][2:4]
            self.assertEqual(hybrid["backend"], "study-minmax-separate-mean")
            extrema, mean = hybrid["regions"]
            self.assertEqual(extrema["nodes"], ["min", "max"])
            self.assertEqual(extrema["outputs"], ["min", "max"])
            self.assertEqual(mean, separate["regions"][-1])

    def test_support_uses_validated_compiler_evidence(self):
        from report import compiler_support

        case = self.case("lsci-paired-moments", "base")
        offer = {"recipe": {"absorbed": ["squared", "second", "first"]}, "rejection": "", "selected": True}
        candidate = {"backend": "host-tile", "host_offer": offer}
        result = {"observed_backend": "cuda-paired-reduction", "status": "validated"}
        check = {"absorbed": {"first": ["clock", "squared", "second", "first"]},
                 "host_paths": {"first": "cuda-paired-reduction"}, "witness": None}
        def support(checks):
            return compiler_support(case, candidate, result, checks)[0]
        self.assertEqual(support({"cooperative": check}), "Selected")
        self.assertEqual(support({"cooperative": {**check, "witness": {"output": "first"}}}), "Unverified")
        self.assertEqual(support({"cooperative": {**check, "host_paths": {"first": "tile-primitive-fallback"}}}), "Unverified")
        self.assertEqual(support({}), "Unverified")
        offer["selected"] = False
        self.assertEqual(support({"cooperative": {**check, "absorbed": {}}}), "Available, unselected")
        study = self.case("reduce-range", "whole")
        candidate = study["candidates"][1]
        completed = {"witness": None, "host_paths": {}, "absorbed": {}}
        checks = {"false": completed, "true": completed, "cooperative": dict(completed, study_reduction_probe=True)}
        self.assertEqual(compiler_support(study, candidate, {}, checks)[0], "No matching fusion")
        self.assertEqual(compiler_support(study, candidate, {}, {"error": "probe failed"})[0], "Unverified")

    def test_matching_region_does_not_inherit_selected_implementation(self):
        from report import compiler_support

        case = self.case("xy-moment-0", "base")
        manual = next(c for c in case["candidates"] if c["backend"] == "task-MeanAbs")
        group = manual["regions"][0]
        nodes = group["nodes"]
        native = {"id": "native", "backend": "host-Mean", "host_offer": {
            "rejection": "", "selected": True,
            "recipe": {"absorbed": nodes, "exports": [nodes.index(n) for n in group["outputs"]]}}}
        observed = {"status": "validated", "observed_backend": "cuda-transform-mean"}
        row = {**case, "candidates": [manual, native], "y": {"results": {"native": observed}}}
        checks = {"false": {"witness": None}, "true": {"witness": None}, "cooperative": {
            "witness": None, "study_reduction_probe": True, "absorbed": {"mean": nodes},
            "host_paths": {"mean": "cuda-transform-mean"}}}
        self.assertEqual(compiler_support(row, native, observed, checks)[0], "Selected")
        self.assertEqual(compiler_support(row, manual, {**observed, "observed_backend": "task-MeanAbs"},
                                          checks)[0], "Same region, different implementation")

    def test_pctclip_report_uses_decomposed_rounds(self):
        from report import dashboard_data

        case = self.case("pctclip-display", "base")
        results = {c["id"]: {"status": "validated", "samples_us": [time] * 7}
                   for c, time in zip(case["candidates"], (50, 100, 25, 125), strict=True)}
        row = {**case, "y": {"run_id": "test", "results": results, "ranking": ranking(case, results)}}
        size = dashboard_data([row])["test"]["cases"][case["id"]]["sizes"][case["id"]]
        observed = size["conditions"][0]["observations"]
        self.assertEqual([o["speed"] for o in observed], [2, 1, 4, .8])
        self.assertEqual([o["paired_wins"] for o in observed], [7, 0, 7, 0])
        self.assertEqual(size["reference_id"], case["candidates"][1]["id"])
        results[size["reference_id"]]["status"] = "validation-failed"
        size = dashboard_data([row])["test"]["cases"][case["id"]]["sizes"][case["id"]]
        self.assertTrue(all(o["speed"] is None for o in size["conditions"][0]["observations"]))

    def test_python_decompositions_compile(self):
        from python_decomposition import python_decomposition, stencil_decomposition

        for case in generate(17, 0):
            with self.subTest(case=case["lineage"], variant=case["variation"]):
                compile(python_decomposition(case["x"]), case["id"], "exec")
        for workload in ("clipped", "shipping", "rms", "rms-observed"):
            compile(stencil_decomposition(workload), workload, "exec")

    def test_discovery_against_independent_partitions(self):
        from cooperative import enrich, POLICIES

        def query(kind, args, settings):
            return dict(
                output=settings.get("target", "F32"),
                device_source="test scalar",
                entry="eval",
            )

        from corpus import Graph, candidate

        g = Graph()
        src = g.input("x", [16], "F32", "signed")
        a = g.op("a", "Abs", src)
        b = g.op("b", "Square", a)
        c = g.op("c", "Square", a)
        d = g.op("d", "Add", b, c)
        e = g.op("e", "Abs", d)
        f = g.op("f", "Add", b, e)
        outputs = [c, f]
        six_nodes = dict(
            family="map",
            lineage="six-node",
            variation="reconvergence",
            id="test",
            x=dict(
                graph=dict(nodes=g.nodes, edges=g.edges),
                inputs=g.inputs,
                outputs=outputs,
            ),
            candidates=[
                dict(
                    candidate(g, outputs, "primitive", [[n] for n in g.nodes]),
                    id="baseline",
                )
            ],
        )
        for c in [*self.cases, six_nodes]:
            if c["family"] != "map":
                continue
            with self.subTest(case=(c["lineage"], c["variation"])):
                enrich(c, query)
                x = c["x"]
                schedules = set()
                for v in c["candidates"]:
                    if POLICIES[-1] not in v.get("policies", []):
                        continue
                    groups = [
                        (tuple(sorted(r["nodes"])), tuple(sorted(r["outputs"])))
                        for r in v["regions"]
                    ]
                    covered = {n for g, _ in groups for n in g}
                    groups += [
                        ((n,), (n,)) for n in x["graph"]["nodes"] if n not in covered
                    ]
                    key = tuple(sorted(groups))
                    self.assertNotIn(key, schedules)
                    schedules.add(key)
                self.assertEqual(schedules, reference_schedules(x))
                all_nodes = tuple(sorted(x["graph"]["nodes"]))
                expected = {
                    ("map-lsci", "shared"): ("m0", "m1"),
                    ("map-lsci", "branch"): ("branch", "m1"),
                    ("map-two-taps", "base"): ("end", "first", "second"),
                    ("map-diamond", "base"): ("joined",),
                }.get((c["lineage"], c["variation"]))
                if expected:
                    self.assertIn(((all_nodes, expected),), schedules)
                if c["lineage"] == "map-diamond":
                    self.assertFalse(
                        any(
                            g == ("joined", "left", "root")
                            for key in schedules
                            for g, _ in key
                        )
                    )
                    full = next(
                        v for v in c["candidates"] if len(v["regions"][0]["nodes"]) == 4
                    )
                    self.assertEqual(full["policies"], [POLICIES[-1]])
                    for a in c["ablations"]:
                        needs_fact = (a["fact"], a["value"]) != ("uses", "joined")
                        self.assertEqual(full["id"] in a["missing"], needs_fact)
                    self.assertTrue(
                        any(a["conservative_exports"] for a in c["ablations"])
                    )
                    self.assertEqual(c["split"], "held-out")

    def test_individual_policies_match_combined_study(self):
        from copy import deepcopy
        from cooperative import enrich, POLICIES
        from study import policy_rankings

        base = self.case("map-diamond", "base")

        def scalar(*args):
            return dict(output="F32", device_source="test scalar", entry="eval")

        all_policies = deepcopy(base)
        enrich(all_policies, scalar)
        for policy in POLICIES:
            case = deepcopy(base)
            enrich(case, scalar, policy)
            ids = {c["id"] for c in case["candidates"]}
            self.assertEqual(
                ids,
                {
                    c["id"]
                    for c in all_policies["candidates"]
                    if policy in c["policies"]
                },
            )
            results = {
                cid: dict(status="validated", samples_us=[1.0] * 7) for cid in ids
            }
            rank = policy_rankings(case, results, [policy])[policy]
            self.assertEqual(set(rank["candidates"]), ids)
        self.assertEqual(len(all_policies["candidates"]), 10)

    def test_opaque_task_and_unsupported_indexing(self):
        from cooperative import enrich

        c = self.case("map-lsci", "branch")

        def only_sqrt(kind, args, params):
            if kind == "Sqrt":
                return dict(output="F32", device_source="test scalar", entry="eval")
            return dict(descriptor=args[0])

        enrich(c, only_sqrt)
        self.assertIn("unknown", c["pointwise"]["m0"])
        self.assertFalse(any(v.get("policies") for v in c["candidates"][1:]))
        self.assertIn("entry", c["pointwise"]["m1"])
        c = self.case("map-lsci", "base")
        c["x"]["inputs"]["x"]["offset"] = 1
        enrich(
            c,
            lambda *args: dict(output="F32", device_source="test scalar", entry="eval"),
        )
        self.assertIn("indexing", c["pointwise"]["m0"]["unknown"])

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
                if case["family"] == "reduction":
                    for n in cell["x"]["graph"]["nodes"].values():
                        self.assertNotIn(
                            axis,
                            [a % len(q["shape"]) for a in n["params"].get("axis", [])],
                        )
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
        from report import dashboard_data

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
        size = dashboard_data(rows)["test"]["cases"][case["parent_id"]]["sizes"][
            case["id"]
        ]
        same, evicted = [d["observations"][1] for d in size["conditions"]]
        self.assertEqual((same["us"], same["speed"], same["kept"]), (20, 0.5, False))
        self.assertEqual(
            (evicted["us"], evicted["speed"], evicted["kept"]), (25, 2, True)
        )

    def test_dashboard_provenance_and_fusion_kinds(self):
        from report import dashboard_data, fusion_kinds

        case = next(
            c
            for c in generate(17, 1)
            if c["lineage"] == "map-lsci" and c["variation"] == "generated-0"
        )
        observed = {
            c["id"]: dict(status="unmeasured", samples_us=[])
            for c in case["candidates"]
        }
        row = dict(
            case, y=dict(run_id="r", results=observed, ranking=ranking(case, observed))
        )
        view = dashboard_data([row])["r"]["cases"][case["id"]]
        self.assertEqual(view["origin"]["source"], "HoloDoppler")
        self.assertEqual(view["construction"], "Seeded fuzz variation")
        self.assertEqual(
            view["sizes"][case["id"]]["conditions"][0]["mode"], "historical"
        )
        bands = self.case("fft-bands", "base")
        self.assertEqual(
            [fusion_kinds(bands, c) for c in bands["candidates"]],
            [
                ["Decomposed reference"],
                ["Pointwise chain"],
                ["FFT output fusion", "Band packing"],
            ],
        )
        fresnel = self.case("fft-fresnel", "dx")
        self.assertEqual(
            fusion_kinds(fresnel, fresnel["candidates"][-1]),
            ["FFT input fusion", "FFT output fusion"],
        )

    def test_dashboard_rejection_witnesses(self):
        from collections import Counter
        from report import lost_values

        counts = Counter()
        for case in self.cases:
            for c in case["candidates"]:
                witnesses = lost_values(case["x"], c)
                if witnesses:
                    self.assertEqual(c["eligibility"], "invalid")
                elif c["eligibility"] == "invalid":
                    self.assertEqual(
                        (case["lineage"], case["variation"]),
                        ("reduce-minmax", "different-axis"),
                    )
                counts.update({w[0] for w in witnesses})
        self.assertEqual(
            counts,
            {"Drops required output": 11, "Drops value used by another operation": 4},
        )

    def test_paired_contracts(self):
        from contracts import assess, observation

        for variant in ("shared", "branch"):
            case = self.case("map-abs-power", variant)
            _, one, both = case["candidates"]
            self.assertNotEqual(one["id"], both["id"])
            for candidate, expected in ((one, "ineligible"), (both, "eligible")):
                # Deliberately corrupt the label. Only the comparison may change.
                r = observation(
                    case["x"],
                    dict(candidate, expected_contract="unknown", eligibility="unknown"),
                )
                self.assertEqual(r["verdict"], expected)
            self.assertIn(
                "graph output" if variant == "shared" else "branch",
                observation(case["x"], one)["regions"][0]["evidence"],
            )
            self.assertEqual(both["regions"][0]["outputs"], ["m0", "m1"])
            self.assertEqual(
                assess(case["x"], "unmodeled", both["regions"], {})["verdict"],
                "unknown",
            )
            self.assertEqual(
                assess(case["x"], "unmodeled", one["regions"], {})["verdict"],
                "ineligible",
            )
        self.assertEqual(self.case("reduce-square-mean", "base")["split"], "held-out")
        for lineage, variation, expected in [
            ("reduce-minmax", "base", "eligible"),
            ("reduce-minmax", "axis-alias", "eligible"),
            ("reduce-minmax", "different-axis", "ineligible"),
            ("reduce-square-mean", "base", "eligible"),
            ("reduce-square-mean", "shared", "ineligible"),
        ]:
            case = self.case(lineage, variation)
            r = observation(case["x"], case["candidates"][-1])
            self.assertEqual(
                (r["verdict"], r["expected"], r["comparison"]),
                (expected, expected, "agreement"),
            )

    def test_contract_uses_ports_and_descriptors(self):
        from copy import deepcopy
        from contracts import assess

        case = self.case("reduce-minmax", "base")
        c = case["candidates"][-1]
        x = deepcopy(case["x"])

        def verdict():
            return assess(x, c["backend"], c["regions"], {})["verdict"]

        c["regions"][0]["nodes"].reverse()
        self.assertEqual(verdict(), "eligible")
        for old, new in (("x", "frame"), ("low", "a"), ("high", "b")):
            collection = x["inputs"] if old in x["inputs"] else x["graph"]["nodes"]
            collection[new] = collection.pop(old)
            for edge in [*x["graph"]["edges"], *c["regions"][0]["inputs"]]:
                for key in ("from", "to"):
                    if edge[key] == old:
                        edge[key] = new
            for ports in (
                x["outputs"],
                c["regions"][0]["outputs"],
                c["regions"][0]["nodes"],
            ):
                ports[:] = [new if p == old else p for p in ports]
        self.assertEqual(verdict(), "eligible")
        x["inputs"]["frame"]["strides"][-1] *= 2
        self.assertEqual(verdict(), "ineligible")
        x["inputs"]["frame"]["strides"][-1] //= 2
        c["regions"][0]["inputs"].pop()
        self.assertEqual(verdict(), "ineligible")

    def test_contract_rejects_unschedulable_region(self):
        from contracts import assess

        x = self.case("map-power-chain", "base")["x"]
        nodes = ["m0", "m2"]
        region = dict(
            nodes=nodes,
            outputs=nodes,
            inputs=[
                e
                for e in x["graph"]["edges"]
                if e["to"] in nodes and e["from"] not in nodes
            ],
        )
        result = assess(x, "cuda-map", [region], {})
        self.assertEqual(result["verdict"], "ineligible")
        self.assertIn("dependency cycle", result["evidence"])

    def test_axis_counterexample_has_equal_output_shapes(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy required for the numerical witness")
        from workload import paired_counterexample, reference

        case = self.case("reduce-minmax", "different-axis")
        values = np.array([[[1], [7]], [[3], [2]]], dtype=np.float32)
        oracle = reference(case["x"], {"x": values})
        self.assertEqual(oracle["low"].shape, oracle["high"].shape)
        self.assertEqual(oracle["high"].ravel().tolist(), [7, 3])
        self.assertEqual(values.max(axis=0).ravel().tolist(), [3, 7])
        witness = paired_counterexample(case["x"], case["candidates"][-1], oracle)
        self.assertEqual((witness["output"], witness["index"]), ("high", 0))

    def test_offline_report_embeds_source_as_data(self):
        import json
        from report import render

        case = self.case("map-abs-power", "base")
        observed = {
            c["id"]: dict(status="unmeasured", samples_us=[])
            for c in case["candidates"]
        }
        source = "pipeline</script><script>unexpected()</script>"
        page = render(
            [
                {
                    **case,
                    "source": source,
                    "y": dict(
                        run_id="r", results=observed, ranking=ranking(case, observed)
                    ),
                }
            ]
        )
        payload = page.split('<script type="application/json" id="data">', 1)[1].split(
            "</script>", 1
        )[0]
        self.assertNotIn("<", payload)
        self.assertEqual(
            json.loads(payload)["r"]["cases"][case["id"]]["reference"], source
        )
        self.assertNotIn("/* DASHBOARD_JS */", page)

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

    def test_study_layouts_show_fusion_boundaries(self):
        from report import candidate_layout

        for case in self.cases:
            for candidate in case["candidates"]:
                with self.subTest(case=case["lineage"], backend=candidate["backend"]):
                    layout = candidate_layout(case, candidate)
                    self.assertRegex(layout, r"\[[^\]]+\]")

        welch = self.case("doppler-welch-average", "hann")
        self.assertEqual([candidate_layout(welch, c) for c in welch["candidates"]], [
            "[Pack windows] [FFT] [Power] [Average]",
            "[Pack windows] [FFT] [Power → Average]",
        ])
        for variant in ("base", "gaussian"):
            case = self.case("doppler-directional-flatfield", variant)
            for candidate in case["candidates"]:
                self.assertEqual("[Gaussian Y] [Gaussian X]" in candidate_layout(case, candidate),
                                 variant == "gaussian")
        masked = self.case("doppler-masked-mean", "base")
        self.assertEqual([candidate_layout(masked, c) for c in masked["candidates"]], [
            "[Mask] [NaN-aware mean] [Divide]",
            "[Mask → NaN-aware mean] [Divide]",
            "[Block masked sum + valid count → mean] [Divide]",
            "[Block masked sum + valid count → mean → divide]",
        ])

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
