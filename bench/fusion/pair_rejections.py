# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Check proposed exclusions with production Builder.add -> checked_infer, without launches."""
import argparse
from contextlib import closing
from pathlib import Path
import sys
from time import monotonic

from pair_probe import (DEFAULT, ROOT, bench_lock, canonical, ci_active, frame, identity,
                        inventory, journal, kind, load_gpu, rows, store, worker_log)
from pair_cases import SOURCE

REASONS = {
    "constant accepts no inputs", "numpy.arange requires float32 device output",
    "unsupported operand dtype", "expected float32 operands", "expected a mask or float32 condition",
    "expected floating values", "clip expects float32", "min/max expects float32",
    "masked min/max requires a mask and initial", "sum requires float32",
    "row argmax expects a compact float32 matrix and axis 1",
    "expected float32, complex64 or uint32 array and uint32 indices",
    "take_along_axis expects matrices with matching row counts and axis 1",
    "numpy.pad expects float32 or complex64", "matmul expects matrices", "incompatible matrices",
    "eigh requires float32 or complex64", "expected square matrix", "fft expects float32 or complex64",
    "fft2 rank", "rfft2 expects float32", "irfft2 expects complex64",
    "real 2-D FFT requires trailing axes",
}


def probes(case):
    from holoflow import _native
    builder = _native.Builder()

    def add(name, args, settings):
        return builder.add("numpy." + name, args, canonical(settings), None)

    def prefix(a, b):
        graph, data, _ = frame(dict(producer=a, consumer=b, size="small"), 0)
        bindings = {}
        for key, x in data.items():
            # The dry builder only infers shapes. Use a cast for complex auxiliaries.
            dtype = "F32" if kind(x) == "CF32" else kind(x)
            node, _ = add("array", [], dict(shape=list(x.shape), dtype=dtype, values=[0] * x.size))
            if kind(x) == "CF32":
                node, _ = add("astype", [(node, 0)], dict(target="CF32"))
            bindings[key] = (node, 0)
        p, c = graph[:2]
        v, descriptors = add(a, [bindings[k] for k in p["inputs"]], p["settings"])
        bindings["p"] = (v, 0)
        return (v, descriptors), [bindings[k] for k in c["inputs"]], c["settings"]

    a, b = case["producer"], case["consumer"]
    sources = [prefix(a, "copy")[0]]
    if a == "scalar":
        sources.append(add(a, [], dict(dtype="CF32", value=1)))
    if a == "array":
        for dtype in ("U8", "U32"):
            sources.append(add(a, [], dict(dtype=dtype, shape=[2, 2], values=[1, 0, 0, 1])))
    if b in SOURCE:
        control, settings = [], frame(dict(producer=b, consumer="copy", size="small"), 0)[0][0]["settings"]
    else:
        _, control, settings = prefix("greater" if b in ("min", "max") else "copy", b)
    add(b, control, settings)  # Ensure valid settings and auxiliary inputs first.
    for v, outputs in sources:
        for port, desc in enumerate(outputs):
            for slot in range(max(1, len(control))):
                args = control.copy() or [None]
                args[slot] = (v, port)
                try:
                    add(b, args, settings)
                except ValueError as exc:
                    reason = str(exc).rsplit(": ", 1)[-1]
                    if not str(exc).startswith(f"numpy.{b} inference failed for inputs ") or reason not in REASONS:
                        raise
                    yield dict(producer_port=port, consumer_port=slot, dtype=desc.dtype.name,
                               shape=list(desc.shape), strides=list(desc.strides), reason=reason,
                               control_arity=len(control), settings=settings)
                else:
                    raise AssertionError(f"Unexpected accepted edge {a}[{port}] -> {b}[{slot}]")


def confirmed(probes):
    if not probes:
        return False
    observed = {}
    for p in probes:
        if p["reason"] not in REASONS or not p["dtype"] or len(p["shape"]) != len(p["strides"]):
            return False
        key = (p["producer_port"], p["dtype"], tuple(p["shape"]), p["control_arity"])
        observed.setdefault(key, set()).add(p["consumer_port"])
    return all(slots == set(range(max(1, key[-1]))) for key, slots in observed.items())


def main():
    start = monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=55)
    p.add_argument("--binary-dir", type=Path, default=ROOT / "build/msvc-multi/bench/fusion/Release")
    p.add_argument("--runner-root", type=Path, default=Path.home() / "actions-runner")
    p.set_defaults(modes=["checked_infer"], time=False, baseline_manifest=None, baseline_commands_sha256=None)
    args = p.parse_args()
    if not 0 < args.seconds < float("inf"):
        p.error("Use a positive, finite execution budget")
    cases = [c for c in inventory("all", None, "small") if c["classification"] != "probe"]
    with bench_lock(DEFAULT / "v2/benchmark.lock"):
        before = worker_log(args.runner_root)
        if ci_active():
            raise RuntimeError("Local CI is active")
        spec = identity(load_gpu(args.binary_dir), args, cases)
        with closing(journal(args.out, spec)) as db:
            done = count = 0
            for done, row in enumerate(rows(db), 1):
                if (row["case"] != cases[done-1] or done != row["seq"] or not row["passed"]
                        or row["status"] != "rejected" or not confirmed(row["probes"])):
                    raise ValueError(f"Invalid rejection checkpoint at {done}")
                count += len(row["probes"])
            while done < len(cases) and monotonic() - start < args.seconds:
                case = cases[done]
                begin = monotonic()
                try:
                    evidence = list(probes(case))
                    if not confirmed(evidence):
                        raise ValueError("Missing rejection evidence")
                    row = dict(case=case, status="rejected", passed=True, probes=evidence)
                except Exception as error:
                    row = dict(case=case, status="unknown", passed=False, probes=[], error=repr(error))
                row["seconds"] = monotonic() - begin
                done += 1
                count += len(row["probes"])
                store(db, done, row)
                if not row["passed"]:
                    print(canonical(row))
                    break
            if ci_active() or worker_log(args.runner_root) != before:
                db.rollback()
                raise RuntimeError("CI overlap, uncommitted evidence discarded")
            db.commit()
            print(canonical(dict(done=done, total=len(cases), probes=count, seconds=monotonic()-start)))
            if done and not row["passed"]:
                return 1
            return 0 if done == len(cases) else 2


if __name__ == "__main__":
    sys.exit(main())
