# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Paired rotating replays of primitive, explicitly scheduled CUDA and final joint compilation."""

import argparse
from contextlib import closing
from copy import copy
from hashlib import sha256
from itertools import batched
import json
import math
from pathlib import Path
import re
import sys
from time import monotonic

import playground as pg
from archive import DEFAULT, ROOT, digest
from conditions import time_programs
from corpus import canonical, identifier
from explicit_schedules import Unsupported, make_plan
from inventory import manifest, stages
from precision import references, validate, valid_metrics
from run import bench_lock, ci_active, utc, worker_log
from study import load_gpu
from workload import decode, download


HERE = Path(__file__).resolve().parent
PATHS = ("primitive", "handwritten", "both")
REPLAYS = ("initial", "updated", "slot-1", "slot-0")
SELECTION = "joint-vs-handwritten"
SHAPES_CHECKED = ("odd", "even")


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--pilot", action="store_true", help="Development variants 0 and 31 per family")
    parser.add_argument("--frozen-binary", help="SHA-256 of the frozen _fusion_gpu, required for held-out")
    extra, rest = parser.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        parser.print_help()
    if any(v.partition("=")[0] in ("--mode", "--selection", "--compare-to") for v in rest):
        parser.error("The comparator fixes rotating mode and the joint selection policy")
    if not any(v.partition("=")[0] == "--size" for v in rest):
        rest.extend(["--size", "tile"])
    args = pg.arguments([*rest, "--mode", "rotating", "--selection", "joint"])
    if args.suite not in ("mixed", "generated") or len(args.size) != 1:
        parser.error("Select --suite mixed or generated and one timed size")
    if extra.pilot and args.split != "development":
        parser.error("The pilot is development-only")
    if args.split == "held-out" and not extra.frozen_binary:
        parser.error("Provide the frozen binary SHA-256 before generating held-out graphs")
    if extra.frozen_binary and not re.fullmatch("[0-9a-fA-F]{64}", extra.frozen_binary):
        parser.error("Invalid --frozen-binary SHA-256")
    args.pilot = extra.pilot
    args.frozen_binary = extra.frozen_binary and extra.frozen_binary.lower()
    snapshot = args.binary_dir / "manifest.json"
    if not args.baseline_manifest and snapshot.is_file():
        args.baseline_manifest = snapshot
    return args


def bundles(args):
    # Keep one journal row per timed playground ID. Untimed checks retain their
    # distinct case IDs, full references, both input replays and compiler evidence.
    expanded = copy(args)
    expanded.size = [*SHAPES_CHECKED, *args.size]
    for i, group in enumerate(batched(pg.cases(expanded), 3, strict=True)):
        if args.pilot and i % 32 not in (0, 31):
            continue
        if len({c["structure"] for c in group}) != 1 or any(c["x"]["input_seed"] != 17 for c in group):
            raise ValueError("Mismatched graph structures or fixture seeds")
        yield group


def comparison_hashes():
    sources = ("compare_schedules.py", "explicit_schedules.py")
    return {(HERE / name).relative_to(ROOT).as_posix(): digest(HERE / name) for name in sources}


def identity(gpu, args):
    binary = Path(gpu.__file__).resolve()
    if args.frozen_binary and digest(binary) != args.frozen_binary:
        raise ValueError("Loaded _fusion_gpu differs from the frozen binary")
    spec = pg.identity(gpu, args)
    pg.require_matching_protocol(spec, spec)
    if spec["build_options"]["configuration"] != "Release":
        raise ValueError("Use the Release build")
    if args.frozen_binary and spec["binary"] != args.frozen_binary:
        raise ValueError("Binary changed while inspecting provenance")
    spec["comparison_sources"] = comparison_hashes()
    spec["binary_manifest"] = digest(args.baseline_manifest) if args.baseline_manifest else None
    spec["frozen_binary"] = args.frozen_binary
    spec["passes"] = {k: pg.PASSES.get(k) for k in PATHS}
    spec["selection"] = SELECTION
    spec["protocol"] = dict(schema=1, pilot=args.pilot, sizes=[*SHAPES_CHECKED, *args.size],
                            seeds=[17, 18], order=list(PATHS), rounds=7, min_work_ms=20,
                            validation="numpy+primitive+fp64; maps round FP64 to F32 at each port",
                            metric="resident rotating CUDA graph replay in microseconds")
    if args.pilot:
        spec["inventory"] = manifest(group[-1] for group in bundles(args))
    spec["preflight_inventory"] = manifest(c for group in bundles(args) for c in group[:-1])
    return spec


def stripped(case):
    return {k: v for k, v in case.items() if k != "candidates"}


def verify(record, case, timed):
    """Apply the same data and compiler checks before storing or accepting a resumed record."""
    if (canonical(record["case"]) != canonical(stripped(case)) or record["selection"] != SELECTION
            or record["mode"] != ("rotating" if timed else None)
            or (record["slots"] < 2 if timed else record["slots"] != 1)
            or not (0 <= record["reference_s"] <= record["seconds"] < math.inf)
            or record["slot_bytes"] <= 0 or set(record["results"]) != set(PATHS)):
        raise ValueError("Case identity or replay configuration mismatch")
    expected_replays = list(REPLAYS if timed else REPLAYS[:2])
    plan = make_plan(case).evidence()
    for key, row in record["results"].items():
        if (row["status"] != "validated" or row["validated"] != expected_replays
                or set(row["fp64_errors"]) != set(expected_replays)
                or type(row["kernels"]) is not int or row["kernels"] < 1
                or not all(math.isfinite(row[k]) and row[k] >= 0 for k in ("compile_ms", "capture_launch_ms"))):
            raise ValueError(f"{key} lacks complete validation")
        for metrics in row["fp64_errors"].values():
            if not valid_metrics(metrics, case["x"]["outputs"]):
                raise ValueError(f"{key} invalid FP64 diagnostics")
        if key == "handwritten":
            if (canonical(row["implementation"]) != canonical(plan)
                    or row["schedule_id"] != identifier("candidate", [case["id"], plan])
                    or row.get("fallback") or (case["family"] != "fft" and row["kernels"] != len(plan["steps"]))):
                raise ValueError("Explicit schedule source, fallback or kernel count mismatch")
        else:
            pg.verify_passes(row["compiler"], stages(case), case["x"], *pg.PASSES[key], joint=key == "both")
        samples, counts = row["samples_us"], row.get("repetitions", [])
        if (len(samples) != (7 if timed else 0) or len(counts) != len(samples)
                or any(not math.isfinite(v) or v <= 0 for v in samples)
                or any(type(n) is not int or n <= 0 for n in counts)
                or any(v * n < 19999.999 for v, n in zip(samples, counts, strict=True))):
            raise ValueError(f"{key} missing or invalid timing samples")


class ValidationFailed(RuntimeError):
    pass


def run_case(gpu, case, l2, timed):
    start = monotonic()
    x, graph = case["x"], stages(case)
    results, programs, primitive = {}, {}, {}
    record = dict(case=stripped(case), started=utc(), mode="rotating" if timed else None,
                  selection=SELECTION, results=results, passed=False)
    try:
        plan = make_plan(case)
        data, expected, dynamic, slots, size = pg.frames(x, l2)
        high = [references(case, fixture) for fixture in data]
        record.update(slots=slots if timed else 1, slot_bytes=size, dynamic=dynamic,
                      reference_s=monotonic()-start)

        def upload(name, idx):
            a = data[idx][name]
            return gpu.upload(a.shape, x["inputs"][name]["dtype"], a.tobytes())

        inputs = {k: upload(k, 0) for k in data[0]}
        rings = [gpu.Ring(inputs[k], slots, upload(k, 1)) for k in dynamic] if timed else []

        def check(actual, idx, replay):
            failure, errors = validate(case, actual, expected[idx], high[idx], primitive.get(idx))
            if failure:
                row.update(status="validation-failed", witness=dict(failure, replay=replay, seed=17+idx))
                raise ValidationFailed(f"{key} failed {replay}")
            if key == "primitive" and idx not in primitive:
                primitive[idx] = actual
            row["fp64_errors"][replay] = errors
            row["validated"].append(replay)

        for key in PATHS:
            row = results[key] = dict(status="unmeasured", validated=[], fp64_errors={}, samples_us=[])
            program = gpu.Program()
            begin = monotonic()
            if key == "handwritten":
                outputs = plan.build(gpu, program, inputs, expected[0])
                row["compile_ms"] = 1000*(monotonic()-begin)
                row["implementation"] = plan.evidence()
                row["schedule_id"] = identifier("candidate", [case["id"], plan.evidence()])
                row["fallback"] = program.fallback
                if program.fallback:
                    raise Unsupported(program.fallback)
            else:
                exports = [(name, 0) for name in x["outputs"]]
                buffers, encoded = program.compiled_outputs(
                    inputs, canonical(graph), exports, *pg.PASSES[key], set(x.get("constants", [])),
                    joint=key == "both")
                row["compile_ms"] = 1000*(monotonic()-begin)
                row["compiler"] = json.loads(encoded)
                pg.verify_passes(row["compiler"], graph, x, *pg.PASSES[key], joint=key == "both")
                outputs = dict(zip(x["outputs"], buffers, strict=True))
            begin = monotonic()
            program.prepare()
            row["capture_launch_ms"] = 1000*(monotonic()-begin)
            check({k: download(b) for k, b in outputs.items()}, 0, "initial")
            for k in dynamic:
                inputs[k].overwrite(data[1][k].tobytes())
            program.sample(1)
            check({k: download(b) for k, b in outputs.items()}, 1, "updated")
            row["kernels"] = program.kernel_count()
            for k in dynamic:
                inputs[k].overwrite(data[0][k].tobytes())
            if timed:
                banks = {k: gpu.Ring(b, slots) for k, b in outputs.items()}
                program.prepare_ring([*rings, *banks.values()])
                for idx in (1, 0):
                    check({k: decode(outputs[k], bank.download(idx)) for k, bank in banks.items()},
                          idx, f"slot-{idx}")
                programs[key] = program
            row["status"] = "validated"
        if timed:
            if tuple(programs) != PATHS or any(r["status"] != "validated" for r in results.values()):
                raise ValueError("Cannot time a partial validation")
            time_programs(programs, {"rotating": results}, ["rotating"], None)
        record["seconds"] = monotonic() - start
        verify(record, case, timed)
        record.update(status="validated", passed=True)
    except Unsupported as exc:
        record.update(status="unsupported", reason=str(exc))
    except ValidationFailed as exc:
        record.update(status="validation-failed", reason=str(exc))
    except (MemoryError, KeyError, RuntimeError, TypeError, ValueError, OverflowError) as exc:
        record.update(status="execution-error", reason=f"{type(exc).__name__} {exc}")
    record["seconds"] = monotonic()-start
    return record


def evaluate(gpu, group, l2):
    begin = monotonic()
    checks = []
    for preflight in group[:-1]:
        check = run_case(gpu, preflight, l2, False)
        checks.append(check)
        if not check["passed"]:
            timed = dict(case=stripped(group[-1]), passed=False, results={}, status="blocked",
                         reason=f"{preflight['id']} {check['status']}: {check['reason']}")
            break
    else:
        timed = run_case(gpu, group[-1], l2, True)
    return dict(timed, checks=checks, total_seconds=monotonic()-begin)


def fingerprint(record):
    core = {k: v for k, v in record.items() if k not in ("seq", "record_sha256")}
    return sha256(canonical(core).encode()).hexdigest()


def resume(db, stream):
    done = 0
    for done, record in enumerate(pg.rows(db), 1):
        group = next(stream, None)
        if (group is None or record["seq"] != done or record["record_sha256"] != fingerprint(record)
                or not record["passed"] or record["status"] != "validated"):
            raise RuntimeError(f"Invalid or failed checkpoint at {done}. Inspect before rerunning")
        if record["ci_window"]["overlap"] is not False:
            raise ValueError(f"Local CI overlap at {done}")
        for check, case in zip(record["checks"], group[:-1], strict=True):
            if not check["passed"] or check["status"] != "validated":
                raise ValueError(f"Failed preflight at {done}")
            verify(check, case, False)
        verify(record, group[-1], True)
    return done


def execute(db, spec, gpu, args, start, before):
    stream = bundles(args)
    total = spec["inventory"]["count"]
    done = initial = resume(db, stream)
    progress = monotonic()
    print(canonical(dict(completed=done, total=total, output=str(args.out), binary=spec["binary"],
                         setup_s=progress-start, pilot=args.pilot)), flush=True)
    while done < total and monotonic()-start < args.seconds:
        group = next(stream)
        if ci_active() or worker_log(args.runner_root) != before:
            raise RuntimeError("Local CI activity. Resume after it finishes")
        began = utc()
        row = evaluate(gpu, group, spec["target"]["l2_bytes"])
        if ci_active() or worker_log(args.runner_root) != before:
            raise RuntimeError("Discarded case overlapping local CI. Resume after it finishes")
        row["ci_window"] = dict(started_utc=began, ended_utc=utc(), worker_log=before, overlap=False)
        row["record_sha256"] = fingerprint(row)
        done += 1
        with db:
            pg.store(db, done, row)
        if not row["passed"]:
            failed = next((r for r in row["checks"] if not r["passed"]), row)
            print(canonical(dict(case=failed["case"]["id"], reason=failed["reason"],
                                 detail={k: v.get("witness", v.get("reason", v["status"]))
                                         for k, v in failed["results"].items()})), flush=True)
            return 1
        now = monotonic()
        if now-progress >= 10:
            print(canonical(dict(completed=done, total=total, seconds=now-start, case=row["case"]["id"],
                                 remaining_s=(total-done)*(now-start)/(done-initial))), flush=True)
            progress = now
        if args.limit and done-initial >= args.limit:
            break
    print(canonical(dict(completed=done, total=total, seconds=monotonic()-start)), flush=True)
    return 0 if done == total else 2


def main(argv):
    start = monotonic()
    args = arguments(argv)
    with bench_lock(DEFAULT / "v2/benchmark.lock"):
        before = worker_log(args.runner_root)
        if ci_active():
            raise RuntimeError("Local CI is active")
        gpu = load_gpu(args.binary_dir)
        spec = identity(gpu, args)
        with closing(pg.journal(args.out, spec)) as db:
            return execute(db, spec, gpu, args, start, before)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
