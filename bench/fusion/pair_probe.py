# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Bounded development-only validation of direct public NumPy factory pairs."""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from time import monotonic

import numpy as np

from archive import DEFAULT, ROOT, digest
from conditions import time_programs
from corpus import canonical
from pair_cases import EIGH, MAP, frame, inventory, kind
from playground import journal, native_identity, rows, script_hashes, store, verify_passes
from precision import error_metrics, valid_metrics
from run import bench_lock, ci_active, command, utc, worker_log
from study import load_gpu
from workload import NP, download

HERE = Path(__file__).resolve().parent
POLICIES = {"primitive": (False, False), "algebra": (True, False),
            "fusion": (False, True), "joint": (True, True)}
REPLAYS = ("eager-0", "eager-1", "capture-0", "replay-1", "replay-0")
EPS = 2e-5


def describe(data):
    return {k: dict(shape=list(v.shape), dtype=kind(v), strides=list(v.strides),
                    sha256=sha256(v.tobytes()).hexdigest()) for k, v in data.items()}


def compare(values, refs, case, primitive=False):
    if list(values) != list(refs) or not refs:
        raise AssertionError("Wrong exports")
    metrics = {}
    for key, ref in refs.items():
        got = values[key]
        if not ref.size or got.shape != ref.shape or got.dtype != NP[kind(ref)]:
            raise AssertionError(f"{key} expected {ref.shape} {kind(ref)}, got {got.shape} {got.dtype}")
        if not np.isfinite(ref).all() or not np.isfinite(got).all():
            raise AssertionError(f"Nonfinite {key}")
        exact = ref.dtype.kind == "u" or (key == "c" and case["consumer"] == "floor")
        # Preserve the mixed-map exact primitive gate. Compare continuous values
        # to unrounded double intermediates with the existing mixed-study bound.
        exact |= primitive and case["producer"] in MAP and case["consumer"] in MAP
        if primitive and exact and ref.dtype.kind == "f" and np.any((ref == 0) & (np.signbit(got) != np.signbit(ref))):
            raise AssertionError(f"{key} signed zero differs from primitive")
        dtype = np.complex128 if np.iscomplexobj(ref) else np.float64
        r = ref.astype(dtype, copy=False)
        err = np.abs(got.astype(dtype) - r)
        peak = float(np.abs(r).max())
        bound = np.zeros_like(err) if exact else EPS * (peak + np.abs(r))
        if np.any(err > bound):
            i = int(np.argmax(err - bound))
            raise AssertionError(f"{key}[{i}] got {got.flat[i]} expected {r.flat[i]} "
                                 f"error {err.flat[i]} allowed {bound.flat[i]}")
        metrics[key] = dict(error_metrics(got, r), exact=bool(exact))
    return metrics


def validate(row, case, primitive, label, index, values, refs):
    if EIGH in (case["producer"], case["consumer"]):
        refs = frame(case, index, values)[2]
    evidence = dict(oracle=compare(values, refs, case), outputs=describe(values))
    if label in primitive:
        evidence["primitive"] = compare(values, primitive[label], case, True)
    else:
        primitive[label] = values
    row["checks"][label] = evidence


def resident(gpu, case, record, args):
    frames = [frame(case, i) for i in range(2)]
    graph, data, refs = frames[0]
    if graph != frames[1][0] or not any(not np.array_equal(v, frames[1][1][k]) for k, v in data.items()):
        raise ValueError("Expected fixed operations with changed input")
    exports = list(refs)
    record.update(graph=graph, bindings=[describe(f[1]) for f in frames], exports=exports)
    buffers = {k: gpu.upload(v.shape, kind(v), v.tobytes()) for k, v in data.items()}
    primitive, programs = {}, {}
    for key in args.modes:
        algebra, fusion = POLICIES[key]
        row = record["results"][key] = dict(status="compiling", checks={}, samples_us=[])
        p = gpu.Program()
        start = monotonic()
        outputs, encoded = p.compiled_outputs(buffers, canonical(graph), [(k, 0) for k in exports],
                                              algebra, fusion, set(), joint=key == "joint")
        row["compile_ms"] = 1000 * (monotonic() - start)
        row["compiler"] = evidence = json.loads(encoded)
        verify_passes(evidence, graph, dict(outputs=exports), algebra, fusion, key == "joint")
        banks = dict(zip(exports, outputs, strict=True))
        row["pair_fused"] = any(s["kind"] == "CooperativeFusion" and
                                {"p", "c"}.issubset(s["settings"].get("absorbed", []))
                                for s in evidence["stages"])
        for label in REPLAYS:
            row["status"] = label
            i = int(label[-1])
            for k, v in frames[i][1].items():
                buffers[k].overwrite(v.tobytes())
            for bank in banks.values():
                bank.overwrite(b"\xff" * (math.prod(bank.shape) * np.dtype(NP[bank.dtype]).itemsize))
            if label.startswith("eager"):
                p.eager_us(None)
            elif label.startswith("capture"):
                start = monotonic()
                p.prepare()
                row["capture_launch_ms"] = 1000 * (monotonic() - start)
            else:
                p.sample(1)
            validate(row, case, primitive, label, i, {k: download(v) for k, v in banks.items()}, frames[i][2])
        row["kernels"] = p.kernel_count()  # memcpy-only graphs can have zero kernels
        row["status"] = "validated"
        if args.time:
            programs[key] = p
    if args.time:
        time_programs(programs, {"same": record["results"]}, ["same"], None)


def complete(record, case, args):
    if record["case"] != case:
        raise ValueError("Unexpected case or ID")
    if case["classification"] != "probe":
        return (record["status"] == case["classification"] and not record["results"]
                and record["passed"] is False)
    if (record["status"] != "validated" or record["passed"] is not True
            or set(record["results"]) != set(args.modes) or not record["exports"]):
        return False
    graph, data, refs = frame(case, 0)
    if record["exports"] != list(refs) or canonical(record["graph"]) != canonical(graph):
        return False
    resident_case = case["route"] == "resident"
    if resident_case:
        if record["bindings"] != [describe(data), describe(frame(case, 1)[1])]:
            return False
    elif not record["fixed_inputs"] or not any(
            e["from"] == "p" and e["to"] == "c" for e in record["trace"]["edges"]):
        return False
    labels = REPLAYS if resident_case else ("packet-0", "packet-1")
    for key, row in record["results"].items():
        if (row["status"] != "validated" or set(row["checks"]) != set(labels)
                or not 0 <= row["compile_ms"] < math.inf):
            return False
        for check in row["checks"].values():
            for name, output in check["outputs"].items():
                if (name not in refs or output["dtype"] != kind(refs[name])
                        or output["shape"] != list(refs[name].shape)
                        or not re.fullmatch("[a-f0-9]{64}", output["sha256"])):
                    return False
            for source in (["oracle", "outputs"] + (["primitive"] if key != "primitive" else [])):
                if set(check[source]) != set(record["exports"]):
                    return False
                if source != "outputs" and (not valid_metrics(check[source], record["exports"])
                        or any(v["exact"] and v["max_abs"] != 0 for v in check[source].values())):
                    return False
        if resident_case:
            verify_passes(row["compiler"], record["graph"], dict(outputs=record["exports"]),
                          *POLICIES[key], joint=key == "joint")
            if type(row["kernels"]) != int or row["kernels"] < 0 or not 0 <= row["capture_launch_ms"] < math.inf:
                return False
            groups = [s["settings"].get("absorbed", []) for s in row["compiler"]["stages"]
                      if s["kind"] == "CooperativeFusion"]
        else:
            groups = list(row["groups"].values())
        if (row["pair_fused"] != any({"p", "c"}.issubset(g) for g in groups)
                or not POLICIES[key][1] and groups):
            return False
        count = 7 if args.time else 0
        if (len(row["samples_us"]) != count or len(row.get("repetitions", [])) != count
                or not all(0 < t and math.isfinite(t) for t in row["samples_us"])
                or not all(type(n) == int and n > 0 for n in row.get("repetitions", []))
                or any(t * n < 20_000 - 1e-6 for t, n in zip(
                    row["samples_us"], row.get("repetitions", []), strict=True))):
            return False
    return True


def pair_hashes(finite, rejection):
    scripts = ["pair_cases.py", "pair_probe.py", "operation_pairs.py"]
    if finite:
        scripts.append("pair_sources.py")
    if rejection:
        scripts.append("pair_rejections.py")
    return script_hashes() | {str((HERE / n).relative_to(ROOT)): digest(HERE / n) for n in scripts}


def identity(gpu, args, cases):
    binary = Path(gpu.__file__).resolve()
    if (binary.parent != args.binary_dir.resolve() or gpu.playground_abi != 1
            or gpu.joint_selection_abi != 2):
        raise RuntimeError("Wrong _fusion_gpu binary or ABI")
    native = native_identity(binary, args.baseline_manifest, args.baseline_commands_sha256)
    if args.baseline_manifest:
        native["baseline_manifest_sha256"] = digest(args.baseline_manifest)
    if not native["commit"] or native["build_options"]["configuration"] != "Release":
        raise RuntimeError("Record the revision and use the Release build")
    rejection = args.modes == ["checked_infer"]
    finite = rejection or any(c["route"] == "finite" for c in cases)
    if finite:
        from pair_sources import source_identity
        native.update(source_identity(args.binary_dir))
    return dict(**native, scripts=pair_hashes(finite, rejection), target=dict(gpu.target()),
                device_mask=os.environ.get("CUDA_VISIBLE_DEVICES"), python=sys.version, numpy=np.__version__,
                driver=command("nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"),
                passes=args.modes, suite="public-pairs", split="development", rtol=EPS, peak_atol=EPS,
                mode="same" if args.time else None, inventory=dict(count=len(cases), cases=cases))


def execute(db, gpu, cases, args, start):
    counts = Counter()
    for index, row in enumerate(rows(db)):
        if row["seq"] != index + 1 or index >= len(cases) or not complete(row, cases[index], args):
            raise ValueError(f"Failed or incomplete checkpoint at {index+1}. Inspect before rerunning")
        counts[row["status"]] += 1
    initial = counts.total()
    before = worker_log(args.runner_root)
    if ci_active():
        raise RuntimeError("Local CI is active")
    checked = progress = monotonic()
    for i, case in enumerate(cases[initial:], initial + 1):
        begin = monotonic()
        if begin - start >= args.seconds:
            break
        status = case["classification"]
        row = dict(case=case, results={}, status=status, passed=False, started=utc())
        if status == "probe":
            try:
                if case["route"] == "resident":
                    resident(gpu, case, row, args)
                else:
                    from pair_sources import finite
                    finite(case, row, args, POLICIES, validate)
                row.update(status="validated", passed=True)
                if not complete(row, case, args):
                    raise ValueError("Incomplete result")
            except Exception as error:
                row.update(status="failed" if isinstance(error, AssertionError) else "unknown",
                           passed=False, error=repr(error))
        row["seconds"] = monotonic() - begin
        store(db, i, row)
        counts[row["status"]] += 1
        stop = ("error" in row or i == len(cases) or i - initial >= args.limit
                or monotonic() - start >= args.seconds)
        if stop or args.time or monotonic() - checked >= 1:
            if ci_active() or worker_log(args.runner_root) != before:
                db.rollback()
                raise RuntimeError("CI overlap, uncommitted results discarded")
            db.commit()
            checked = monotonic()
        if stop or monotonic() - progress >= 10:
            progress = monotonic()
            print(canonical(dict(done=i, total=len(cases), counts=counts, seconds=progress-start,
                                 pair=case["pair"], case_id=case["id"], error=row.get("error"))), flush=True)
        if "error" in row:
            return 1
        if stop:
            break
    if db.in_transaction:
        if ci_active() or worker_log(args.runner_root) != before:
            db.rollback()
            raise RuntimeError("CI overlap, uncommitted results discarded")
        db.commit()
    print(canonical(dict(initial=initial, done=counts.total(), counts=counts, total=len(cases),
                         seconds=monotonic()-start, out=str(args.out))), flush=True)
    return 0 if counts.total() == len(cases) else 2


def main():
    start = monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--binary-dir", type=Path, default=ROOT / "build/msvc-multi/bench/fusion/Release")
    p.add_argument("--baseline-manifest", type=Path, help="Pinned playground manifest for a resident binary")
    p.add_argument("--baseline-commands-sha256", help="Authenticate archived compile commands for old manifests")
    p.add_argument("--runner-root", type=Path, default=Path.home() / "actions-runner")
    p.add_argument("--seconds", type=float, default=85)
    p.add_argument("--limit", type=int, default=1296)
    p.add_argument("--scope", choices=("resident", "sources", "all"), default="resident")
    p.add_argument("--modes", choices=POLICIES, nargs="+", default=list(POLICIES))
    p.add_argument("--pair", action="append", help="Exact name pair, e.g. abs:square")
    p.add_argument("--size", choices=("small", "tile"), default="small")
    p.add_argument("--time", action="store_true", help="Time selected tile pairs after all modes pass")
    args = p.parse_args()
    if args.baseline_commands_sha256 and not args.baseline_manifest:
        p.error("--baseline-commands-sha256 needs --baseline-manifest")
    if args.baseline_manifest and args.scope != "resident":
        p.error("Archived resident binaries do not authenticate the _native finite runner")
    if not 0 < args.seconds < math.inf or args.limit < 1:
        p.error("Use a positive, finite execution budget")
    if args.modes[0] != "primitive" or len(set(args.modes)) != len(args.modes) or len(args.modes) < 2:
        p.error("Select primitive first and at least one other distinct policy")
    if args.time and (not args.pair or args.size != "tile" or args.scope != "resident"):
        p.error("Timing requires --pair, --scope resident and --size tile")
    cases = list(inventory(args.scope, args.pair, args.size))
    if not cases or len({c["id"] for c in cases}) != len(cases) or (args.pair and len(cases) != len(args.pair)):
        p.error("Unknown, out-of-scope or duplicate pair")
    with bench_lock(DEFAULT / "v2/benchmark.lock"):
        if ci_active():
            raise RuntimeError("Local CI is active")
        gpu = load_gpu(args.binary_dir)
        with closing(journal(args.out, identity(gpu, args, cases))) as db:
            return execute(db, gpu, cases, args, start)


if __name__ == "__main__":
    sys.exit(main())
