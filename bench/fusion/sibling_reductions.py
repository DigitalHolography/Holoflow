# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Compare shared pixel maps and their competing image-wide reductions."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys

import numpy as np

from archive import DEFAULT, ROOT, digest, seal
from corpus import Graph, canonical
from inventory import make_case, manifest
from playground import (ABI, evaluate, native_identity, requested_passes, require_matching_protocol,
                        script_hashes)
from run import bench_lock, ci_active, command, worker_log
from study import load_gpu


def cases():
    for shape in ([320, 512], [800, 1024]):
        for reduce in (False, True):
            g = Graph()
            x = g.input("x", shape, "F32", "finite_signed")
            outputs = [g.op("magnitude", "Abs", x), g.op("energy", "Square", x)]
            if reduce:
                outputs = [g.op("sum_" + name, "Sum", name, axis=[0, 1], keepdims=True)
                           for name in outputs]
            yield make_case(g, outputs, family="siblings" if reduce else "map",
                            lineage="sums" if reduce else "pixels",
                            split="development", seed=17, tolerance=2e-5 if reduce else 0)


def run(args):
    gpu = load_gpu(args.binary_dir)
    binary = Path(gpu.__file__).resolve()
    if (binary.parent != args.binary_dir.resolve() or getattr(gpu, "playground_abi", None) != ABI
            or getattr(gpu, "joint_selection_abi", None) != 2):
        raise ValueError("Unexpected resident binary or ABI")
    scripts = script_hashes()
    script = Path(__file__).resolve()
    scripts[str(script.relative_to(ROOT))] = digest(script)
    spec = dict(**native_identity(binary, args.baseline_manifest), target=dict(gpu.target()),
                scripts=scripts, suite="siblings", split="development", validation_schema=2,
                joint_selection_abi=gpu.joint_selection_abi,
                driver=command("nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"),
                device_mask=os.environ.get("CUDA_VISIBLE_DEVICES"), python=sys.version, numpy=np.__version__,
                passes=requested_passes("joint"), selection="joint", mode=args.mode, inventory=manifest(cases()))
    if args.compare_to:
        prior = json.loads(args.compare_to.read_text(encoding="utf-8"))
        if prior.get("joint_selection_abi") != spec["joint_selection_abi"]:
            raise ValueError("Comparison protocol differs on joint-selection ABI")
        require_matching_protocol(spec, prior)
    seal(args.out / "manifest.json", canonical(spec))
    runner = Path.home() / "actions-runner"
    before = worker_log(runner)
    for case in cases():
        if ci_active():
            raise RuntimeError("Local CI is active")
        row = evaluate(gpu, case, spec["target"]["l2_bytes"], args.mode, selection="joint")
        if ci_active() or worker_log(runner) != before:
            raise RuntimeError("CI overlapped sibling comparison")
        seal(args.out / (case["id"] + ".json"), canonical(row))
        if not row["passed"]:
            raise RuntimeError(f"Failed validation for {case['id']}")
        print(canonical(dict(outputs=case["lineage"], shape=case["x"]["inputs"]["x"]["shape"],
                             median_us={k: median(v["samples_us"]) for k, v in row["results"].items()},
                             kernels={k: v["kernels"] for k, v in row["results"].items()})), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-dir", type=Path, default=ROOT / "build/msvc-multi/bench/fusion/Release")
    parser.add_argument("--baseline-manifest", type=Path)
    parser.add_argument("--compare-to", type=Path)
    parser.add_argument("--mode", choices=("rotating", "same"), default="rotating")
    parser.add_argument("--out", type=Path, required=True)
    with bench_lock(DEFAULT / "v2/benchmark.lock"):
        run(parser.parse_args())
