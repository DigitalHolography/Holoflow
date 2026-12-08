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

"""Generate, evaluate, and report the Holoflow fusion corpus."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from uuid import uuid4

from corpus import Graph, HERE, VERSION, candidate, canonical, decomposed_id, generate, identifier
from contracts import observation
from cooperative import POLICIES, enrich

ROOT = HERE.parents[1]
DEFAULT = ROOT / "build/fusion"


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as handle:
        tmp = Path(handle.name)
        try:
            for row in rows:
                handle.write(canonical(row) + "\n")
        except BaseException:
            handle.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def read_lines(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def selected(case, args):
    return (
        (not getattr(args, "doppler", False) or "doppler" in case["x"])
        and (not getattr(args, "policy", None) or "doppler" not in case["x"])
        and (not getattr(args, "hosts_only", False) or has_host_fixture(case))
        and (not getattr(args, "pipeline_audit", False) or bool(case.get("pipeline_sites")))
        and (not getattr(args, "lineage", None) or case["lineage"] == args.lineage)
        and (args.family is None or case["family"] == args.family)
        and (args.case is None or args.case in (case["id"], case.get("parent_id")))
        and (args.seed is None or case["x"]["input_seed"] == args.seed)
    )


def load_gpu(binary_dir):
    binary_dir = binary_dir.resolve()
    sys.path.insert(0, str(binary_dir))
    sys.path.insert(0, str(binary_dir.parents[2] / "python" / binary_dir.name))
    if os.name == "nt":
        toolkit = Path(os.environ["CUDA_PATH"])
        for path in (toolkit / "bin/x64", toolkit / "bin", binary_dir):
            if path.is_dir():
                DLL_HANDLES.append(os.add_dll_directory(str(path.resolve())))
    import _fusion_gpu

    return _fusion_gpu


DLL_HANDLES = []


def provenance(gpu):
    import numpy as np
    from holoflow import _native

    def command(*args):
        try:
            return subprocess.check_output(
                args, cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    target = dict(gpu.target())
    target["numpy"] = np.__version__
    target["driver"] = command(
        "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"
    )
    sources = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in sorted(HERE.iterdir())
        if p.suffix in (".cc", ".cu", ".hh", ".py", ".json") and p.is_file()
    }
    return dict(
        target=target,
        commit=command("git", "rev-parse", "HEAD"),
        harness_digest=sha256(canonical(sources).encode()).hexdigest(),
        binary_digest=sha256(Path(gpu.__file__).read_bytes()).hexdigest(),
        factory_binary_digest=sha256(Path(_native.__file__).read_bytes()).hexdigest(),
        dirty=bool(
            command(
                "git",
                "status",
                "--porcelain",
                "--",
                "bench/fusion",
                "bench/CMakeLists.txt",
            )
        ),
        timestamp=datetime.now(timezone.utc).isoformat(),
        version=VERSION,
    )


def native_pointwise(kind, inputs, params):
    from holoflow import _native

    try:
        contract = _native._pointwise_contract(
            kind, canonical(inputs), canonical(params)
        )
    except (RuntimeError, ValueError):
        # A standalone primitive may decline inference for an unsupported layout.
        return None
    if contract and "descriptor" in contract:
        contract["descriptor"] = json.loads(contract["descriptor"])
    return contract


def policy_rankings(case, results, policies):
    decisions = {}
    for policy in policies:
        pool = {
            c["id"]: results[c["id"]]
            for c in case["candidates"]
            if policy in c.get("policies", [])
        }
        decision = ranking(case, pool)
        if len(pool) == 1:
            cid, row = next(iter(pool.items()))
            if row["status"] == "validated" and row["samples_us"]:
                decision = dict(status="primitive only", candidates=[cid])
        decisions[policy] = decision
    return decisions


def has_host_fixture(case):
    return bool(case.get("host_study") or case.get("pipeline_sites"))


def add_host_offers(gpu, case):
    from workload import topological

    x = case["x"]
    graph = Graph()
    graph.edges = x["graph"]["edges"]
    order = list(topological(x))
    offers = json.loads(gpu.host_offers(json.dumps(x), order))
    for offer in offers:
        recipe = offer["recipe"]
        group = recipe["absorbed"]
        exports = [group[i] for i in recipe["exports"]]
        backend = "host-" + recipe["host"]
        groups = [
            group if n == group[0] else [n]
            for n in order if n == group[0] or n not in group
        ]
        row = candidate(
            graph,
            x["outputs"],
            backend,
            groups,
            exports=[exports if g == group else g for g in groups],
            eligibility="invalid" if offer["rejection"] else "eligible",
            reason=offer["rejection"]
            or "Native host accepted the observable boundary.",
        )
        row["id"] = identifier(
            "candidate", [case["id"], backend, row["regions"], recipe]
        )
        if case["lineage"] == "fresnel-diffraction":
            # The specialized constant-lens rewrite runs before host discovery.
            row["compiler_selected"] = False
        row["host_offer"] = offer
        row["fusion_kinds"] = [
            {
                "FFT": "FFT output fusion",
                "FFT2": "FFT output fusion",
                "Sum": "Reduction input fusion",
                "Mean": "Reduction input fusion",
                "cuda-map": "Pointwise chain",
                "tile": "Reduction and stencil fusion",
            }[recipe["host"]]
        ]
        if recipe["host"] == "tile":
            phases = [stage["phase"] for stage in recipe["stages"]]
            row["fusion_kinds"] = []
            if phases.count("temporal") == 2:
                row["fusion_kinds"].append("Combined reductions")
            if "vertical" in phases:
                row["fusion_kinds"].append("Stencil fusion")
            if "global" in phases:
                row["fusion_kinds"].append("Block partial reduction")
        if recipe["host"] in ("Sum", "Mean"):
            row["fusion_kinds"] = []
            if recipe["anchor"] > 0:
                row["fusion_kinds"].append("Reduction input fusion")
            if recipe["anchor"] + 1 < len(group):
                row["fusion_kinds"].append("Reduction output fusion")
        if recipe["host"] == "FFT2":
            row["fusion_kinds"] = []
            if recipe["anchor"] > 0:
                row["fusion_kinds"].append("FFT input fusion")
            if recipe["anchor"] + 1 < len(group):
                row["fusion_kinds"].append("FFT output fusion")
        case["candidates"].append(row)
        if case["lineage"] == "lsci-paired-moments" and recipe["host"] == "tile" and not offer["rejection"]:
            split = candidate(graph, x["outputs"], "study-separate-moments",
                              [["first"], ["squared", "second"]], recipe=recipe)
            split["id"] = identifier("candidate", [case["id"], split["backend"], split["regions"], recipe])
            case["candidates"].append(split)
    if case["lineage"] == "fresnel-diffraction":
        next(c for c in case["candidates"] if c["backend"] == "fresnel-compiled")["compiler_selected"] = True
    elif offers and not any(o["selected"] for o in offers):
        case["candidates"][0]["compiler_selected"] = True


def evaluate_case(gpu, case, modes, l2, sweep):
    from conditions import ring_count, time_programs
    from workload import (
        decode,
        download,
        inputs_for,
        mismatch,
        paired_counterexample,
        prepare,
        reference,
    )
    x = case["x"]

    def upload(name, array):
        kind = x["inputs"][name]["dtype"]
        return gpu.upload(
            list(array.shape), "CF32" if kind == "F64" else kind, array.tobytes()
        )

    physical, logical = inputs_for(x)
    inputs = {k: upload(k, a) for k, a in physical.items()}
    del physical
    oracle = reference(x, logical)
    expected = {key: oracle[key] for key in x["outputs"]}
    dynamic, slots, slot_bytes = ring_count(x, oracle, l2)
    input_rings, alt_expected = [], {}
    ring_error = None
    if "rotating" in modes:
        try:
            alt_physical, alt_logical = inputs_for(
                {**x, "input_seed": x["input_seed"] + 1}
            )
            # A different frame sees the same lens and constant operands.
            alt_logical.update({k: logical[k] for k in inputs if k not in dynamic})
            alt_oracle = reference(x, alt_logical)
            alt_expected = {k: alt_oracle[k] for k in expected}
            input_rings = [
                gpu.Ring(inputs[k], slots, upload(k, alt_physical[k])) for k in dynamic
            ]
            del alt_physical, alt_oracle
        except (MemoryError, RuntimeError, ValueError) as err:
            ring_error = str(err)
    programs = {}
    results = {m: {} for m in modes}
    primitive, alt_primitive = {}, {}

    def check(values, exp, baseline, source):
        signed = case["family"] == "map"
        failure = mismatch(values, exp, x["accuracy"], signed)
        if not failure and baseline:
            failure = mismatch(values, baseline, x["accuracy"], signed)
        if failure and "index" in failure and signed:
            index = failure["index"]
            failure["inputs"] = {
                k: str(a.flat[index % a.size]) for k, a in source.items()
            }
        return failure

    for candidate in case["candidates"]:
        cid = candidate["id"]
        backend = candidate["backend"]
        row = dict(
            status="unmeasured",
            availability="unprobed",
            validation="unmeasured",
            observed_backend=None,
            samples_us=[],
        )
        try:
            if candidate["eligibility"] == "invalid":
                row.update(status="invalid", reason=candidate["reason"])
                if candidate.get("expected_contract") == "ineligible":
                    row["counterexample"] = paired_counterexample(x, candidate, oracle)
                    if not row["counterexample"]:
                        raise ValueError(
                            "Paired negative fixture did not produce its expected counterexample"
                        )
            elif backend == "proposed":
                row.update(status="not implemented", availability="not implemented", reason=candidate["reason"])
            elif backend == "cufftdx" and (
                x["inputs"]["x"]["shape"][-2:] != [320, 512]
                or gpu.target()["sm"] not in (86, 120)
            ):
                row.update(
                    status="unsupported",
                    availability="unsupported",
                    reason="Requires 320x512 planes and SM86 or SM120",
                )
            else:
                program, outputs = prepare(gpu, case, candidate, inputs, oracle)
                actual = {k: download(b, x.get("output_dtypes", {}).get(k)) for k, b in outputs.items()}
                failure = check(actual, expected, primitive, logical)
                row.update(
                    observed_backend=program.observed_host
                    or ("separate-kernel-fallback" if program.fallback else backend),
                    availability="fallback" if program.fallback else "available",
                )
                if program.fallback:
                    row["fallback_reason"] = program.fallback.strip()
                if failure:
                    row.update(
                        status="validation-failed", validation="failed", witness=failure
                    )
                else:
                    if backend == "primitive":
                        primitive = actual
                    row.update(
                        status="fallback" if program.fallback else "validated",
                        validation="passed",
                    )
                    programs[cid] = program
        except (MemoryError, RuntimeError, ValueError) as err:
            row.update(status="execution-error", reason=str(err))
        for mode in modes:
            results[mode][cid] = {**row, "samples_us": []}
            if mode == "evicted" and sweep is None and cid in programs:
                results[mode][cid].update(
                    status="unsupported", reason="L2 sweep allocation failed"
                )
        if cid in programs and "rotating" in modes:
            rotating = results["rotating"][cid]
            if ring_error:
                rotating.update(
                    status="execution-error", reason=ring_error, validation="unmeasured"
                )
                continue
            try:
                out_rings = {k: gpu.Ring(b, slots) for k, b in outputs.items()}
                program.prepare_ring([*input_rings, *out_rings.values()])
                for slot in (1, 0):
                    values = {
                        k: decode(outputs[k], bank.download(slot), x.get("output_dtypes", {}).get(k))
                        for k, bank in out_rings.items()
                    }
                    failure = check(
                        values,
                        alt_expected if slot else expected,
                        alt_primitive if slot else primitive,
                        alt_logical if slot else logical,
                    )
                    if failure:
                        rotating.update(
                            status="validation-failed",
                            validation="failed",
                            witness={**failure, "slot": slot},
                        )
                        break
                    if slot and backend == "primitive":
                        alt_primitive = values
            except (MemoryError, RuntimeError, ValueError) as err:
                rotating.update(
                    status="execution-error", validation="unmeasured", reason=str(err)
                )
    compiler = {}
    if "doppler" not in x and (case["family"] in ("fft", "matmul", "reduction") or has_host_fixture(case)) and "original" in case[
        "size"
    ]["tiers"]:
        from compiler_check import check_compiler

        try:
            compiler = check_compiler(case, {k: oracle[k] for k in inputs}, expected)
        except (RuntimeError, ValueError) as err:
            compiler = {"error": str(err)}
    time_programs(programs, results, modes, sweep)
    ring = dict(
        slots=slots,
        bytes_per_slot=slot_bytes,
        working_set_bytes=slots * slot_bytes,
        dynamic_inputs=dynamic,
        outputs=x["outputs"],
    )
    return results, compiler, ring


def ranking(case, results):
    times = {
        key: r["samples_us"]
        for key, r in results.items()
        if r["status"] == "validated" and r["samples_us"]
    }
    baseline = decomposed_id(case)
    if baseline not in times or len(times) < 2:
        return dict(status="no comparison", candidates=[])
    median = {key: statistics.median(v) for key, v in times.items()}
    best = min(median, key=median.get)
    tied = [key for key, v in median.items() if v <= median[best] * 1.02]
    crossing = [
        key
        for key in times
        if key not in tied
        and any(a < b for a, b in zip(times[key], times[best], strict=True))
    ]
    status = "inconclusive" if crossing else "tied" if len(tied) > 1 else "winner"
    return dict(
        status=status,
        candidates=[] if crossing else tied,
        median_us=median,
        speedup={key: median[baseline] / v for key, v in median.items()},
    )


def run(args):
    corpus = args.out / "cases.jsonl"
    if args.command == "generate":
        rows = [
            c
            for c in generate(args.seed if args.seed is not None else 17, args.extra)
            if selected(c, args)
        ]
        if not rows:
            raise ValueError("No matching cases")
        if len({c["id"] for c in rows}) != len(rows):
            raise ValueError("Duplicate case content in corpus")
        write_lines(corpus, rows)
        print(f"{len(rows)} cases in {corpus}")
        return
    if args.command == "evaluate":
        from conditions import MODES, TIERS, calibrate, sized_cases

        cases = [c for c in read_lines(corpus) if selected(c, args)]
        if not cases:
            raise ValueError("No matching cases")
        gpu = load_gpu(args.binary_dir)
        meta = provenance(gpu)
        l2 = meta["target"]["l2_bytes"]
        if l2 <= 0:
            raise ValueError(
                "Cache-relative evaluation requires a reported GPU L2 size"
            )
        modes = tuple(dict.fromkeys(args.mode or MODES))
        cases = [cell for c in cases for cell in sized_cases(c, l2, args.size or TIERS)]
        if not cases:
            raise ValueError("No matching sizes. Cases without an independent dimension support the original size only.")
        policy = dict(
            zip(("primitive", "linear", "exports", "graph"), POLICIES, strict=True)
        ).get(args.policy)
        meta["policies"] = [policy] if policy else list(POLICIES)
        for case in cases:
            if "doppler" in case["x"]:
                # These upstream function boundaries are benchmark CUDA schedules.
                case["pointwise"] = {}
                continue
            enrich(case, native_pointwise, policy)
            if not policy and (has_host_fixture(case) or case["family"] == "reduction"):
                add_host_offers(gpu, case)
        sweep, meta["cache_control"] = calibrate(gpu, l2, modes)
        meta["timing"] = (
            "in-graph GPU globaltimer markers, seven rounds of >=20 ms including conditioning"
        )
        run_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid4().hex[:8]
        )
        path = args.out / "runs" / (run_id + ".jsonl")
        catalog = sha256(canonical(cases).encode()).hexdigest()
        catalog_path = args.out / "catalogs" / (catalog + ".jsonl")
        if not catalog_path.exists():
            write_lines(catalog_path, cases)
        errors = []

        def evaluate():
            for case in cases:
                try:
                    conditions, compiler, ring = evaluate_case(
                        gpu, case, modes, l2, sweep
                    )
                except (RuntimeError, ValueError, MemoryError) as err:
                    compiler, ring = {}, {}
                    conditions = {
                        m: {
                            c["id"]: dict(
                                status="execution-error", reason=str(err), samples_us=[]
                            )
                            for c in case["candidates"]
                        }
                        for m in modes
                    }
                if "error" in compiler or any(
                    row.get("witness") or row.get("missing_selected_hosts")
                    for row in compiler.values()
                    if isinstance(row, dict)
                ):
                    errors.append((case["id"], compiler))
                predictions = {
                    c["id"]: observation(case["x"], c, case["pointwise"])
                    for c in case["candidates"]
                }
                for mode, results in conditions.items():
                    base = results.get(decomposed_id(case), {}).get("samples_us", [])
                    for cid, result in results.items():
                        result["contract"] = predictions[cid]
                        if base and result["samples_us"]:
                            result["paired_wins_vs_decomposed"] = sum(
                                a < b
                                for a, b in zip(result["samples_us"], base, strict=True)
                            )
                        if result["status"] in ("execution-error", "validation-failed"):
                            errors.append((case["id"], mode, cid, result))
                    label = ranking(case, results)
                    print(
                        case["lineage"],
                        case["variation"],
                        case["size"]["tiers"],
                        mode,
                        label["status"],
                        flush=True,
                    )
                    yield dict(
                        case_id=case["id"],
                        parent_id=case["parent_id"],
                        run_id=run_id,
                        catalog=catalog,
                        metadata=meta,
                        mode=mode,
                        ring=ring if mode == "rotating" else None,
                        results=results,
                        compiler=compiler,
                        ranking=label,
                        policies={} if "doppler" in case["x"] else policy_rankings(case, results, meta["policies"]),
                    )

        write_lines(path, evaluate())
        print(path)
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            raise SystemExit(1)
        return
    paths = sorted((args.out / "runs").glob("*.jsonl"))
    if args.run:
        paths = [path for path in paths if path.stem == args.run]
    if not paths:
        raise ValueError("No matching evaluation run")

    def joined():
        catalogs = {}
        matched = False
        for path in paths:
            window_path = args.out / (path.stem + "-ci-window.json")
            window = json.loads(window_path.read_text(encoding="utf-8-sig")) if window_path.exists() else None
            for y in read_lines(path):
                if window and y.get("run_id") == path.stem:
                    y["metadata"]["ci_window"] = window
                catalog = y["catalog"]
                if catalog not in catalogs:
                    catalogs[catalog] = {
                        (c.get("parent_id"), c["id"]): c
                        for c in read_lines(
                            args.out / "catalogs" / (catalog + ".jsonl")
                        )
                    }
                case = catalogs[catalog][y.get("parent_id"), y["case_id"]]
                if not selected(case, args):
                    continue
                matched = True
                if set(y["results"]) != {c["id"] for c in case["candidates"]}:
                    raise ValueError(
                        f"Candidate catalog changed for {case['id']}. Regenerate the matching corpus."
                    )
                # Archived PctClip runs recorded ratios against the production node.
                # Derive the report from the saved rounds using today's reference.
                if case["lineage"] == "pctclip-display":
                    y["ranking"] = ranking(case, y["results"])
                rank = y["ranking"]
                labels = [
                    f"{c['backend']} ({rank['median_us'][c['id']]:.2f} us, "
                    f"{rank['speedup'][c['id']]:.2f}x, {c['id']})"
                    for c in case["candidates"]
                    if c["id"] in rank["candidates"]
                ]
                condition = " / ".join(
                    [*case.get("size", {}).get("tiers", []), y.get("mode", "")]
                )
                print(
                    f"{case['lineage']:18} {case['variation']:14} {condition:20} "
                    f"{rank['status']:15} {', '.join(labels)}"
                )
                # The training input contains only the graph and candidate descriptions.
                # Keep the curator's legality judgment beside its independent observations.
                row = {key: value for key, value in case.items() if key != "candidates"}
                row["candidates"] = []
                for candidate in case["candidates"]:
                    row["candidates"].append(
                        {
                            k: v
                            for k, v in candidate.items()
                            if k not in ("eligibility", "reason", "expected_contract")
                        }
                    )
                    y["results"][candidate["id"]]["semantics"] = {
                        "eligibility": candidate["eligibility"],
                        "reason": candidate["reason"],
                    }
                yield {**row, "y": y}
        if not matched:
            raise ValueError("No matching cases in the selected runs")

    write_lines(args.out / "xy.jsonl", joined())
    from report import render

    view = args.out / "report.html"
    tile_log = ROOT / "build/fusion-tile-results.jsonl"
    tiles = list(read_lines(tile_log)) if tile_log.exists() else []
    catalog_ids = [c["id"] for c in read_lines(corpus) if selected(c, args)] if corpus.exists() and not args.run else []
    view.write_text(render(read_lines(args.out / "xy.jsonl"), tiles, catalog_ids), encoding="utf-8")
    print(view.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("generate", "evaluate", "report"):
        p = sub.add_parser(command)
        p.add_argument("--out", type=Path, default=DEFAULT)
        p.add_argument("--family", choices=("map", "fft", "reduction", "matmul"))
        p.add_argument("--doppler", action="store_true", help="Select upstream HoloDoppler reduction fixtures")
        p.add_argument("--pipeline-audit", action="store_true", help="Select source-audited pipeline fixtures")
        p.add_argument("--lineage", help="Case lineage, for example fresnel-diffraction")
        p.add_argument("--case", help="Stable case ID")
        p.add_argument(
            "--hosts-only",
            action="store_true",
            help="Select host fixtures and source-audited pipeline cases for cooperative discovery",
        )
        p.add_argument("--seed", type=int)
        if command == "generate":
            p.add_argument(
                "--extra",
                type=int,
                default=0,
                help="Seeded combined mutations per lineage",
            )
        if command == "evaluate":
            from conditions import MODES, TIERS

            p.add_argument(
                "--policy",
                choices=("primitive", "linear", "exports", "graph"),
                help="Measure only schedules admitted by this pointwise policy",
            )

            p.add_argument(
                "--size", action="append", choices=TIERS, help="Size tier (repeatable)"
            )
            p.add_argument(
                "--mode", action="append", choices=MODES, help="Cache mode (repeatable)"
            )
            p.add_argument(
                "--binary-dir",
                type=Path,
                default=ROOT / "build/msvc-multi/bench/fusion/Release",
            )
        if command == "report":
            p.add_argument("--run", help="Run ID (default: all matching runs)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
