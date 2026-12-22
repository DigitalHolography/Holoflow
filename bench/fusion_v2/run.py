# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Check a fusion candidate or run, resume and report a resident experiment."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import itertools
import inspect
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time
import uuid

from archive import DEFAULT, ROOT, backup_v1, digest, seal
import mean_abs
import numpy_pca
import numpy_spectral
import numpy_flatfield
import map_display
from percentile_clip import PercentileClip
from imaging_recipes import Gram, Projection, PhaseCorrection, SpatialFlatfield, Filter2D
import square_abs
import fresnel_const
import fresnel_recomputed
import fresnel_const_phase
import fresnel_recomputed_phase
import fresnel_mean_abs
from fresnel import Float32Field
import volume

FRESNEL = (fresnel_const, fresnel_recomputed, fresnel_const_phase, fresnel_recomputed_phase)
FRESNEL_F32 = tuple(Float32Field(base) for base in (*FRESNEL, fresnel_mean_abs))
PCTCLIP = (PercentileClip(ellipse=False), PercentileClip(ellipse=True))
IMAGING = (Gram(), Projection(), PhaseCorrection(), SpatialFlatfield(), Filter2D())
NUMPY_PCA = (numpy_pca.Fresnel(), numpy_pca.Gram(), numpy_pca.MagnitudeSum(), numpy_pca.Projection(),
             *numpy_pca.MATMUL_CASES, numpy_flatfield)
EXPERIMENTS = {module.ID: module for module in (mean_abs, square_abs, map_display, *PCTCLIP, *IMAGING,
                                                *FRESNEL, fresnel_mean_abs, *FRESNEL_F32, *NUMPY_PCA,
                                                *numpy_spectral.CASES)}


def utc():
    return datetime.now(timezone.utc).isoformat()


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, errors="replace").strip()


def identity(binary, experiment):
    import numpy as np

    sys.path.insert(0, str(volume.V1))
    from study import load_gpu

    gpu = load_gpu(binary)
    if not hasattr(gpu.Program, "compiled_region"):
        raise RuntimeError("Rebuild the Release _fusion_gpu target with v2 support")
    if isinstance(experiment, Float32Field):
        experiment = experiment.base_experiment
    definition = inspect.getfile(experiment if inspect.ismodule(experiment) else type(experiment))
    sources = [Path(__file__), Path(definition), Path(volume.__file__), volume.HERE / "compiled_region.hh",
               *(volume.V1 / name for name in ("conditions.py",
                                                    "gpu.cc", "cache_study.hh", "study.py"))]
    if experiment in NUMPY_PCA or experiment in numpy_spectral.CASES:
        sources.extend(ROOT / "src/numpy" / name for name in (
            "detail.cuh", "arrays.cu", "elementwise.cu",
            "algebra.hh", "algebra.cc", "optimizer.cc", "region.hh", "metadata.hh", "map.cc", "range.cuh",
            "linalg.cu", "eigh.hh", "fft.cu", "reduction.cu", "nodes.cc"))
        sources.extend(ROOT / "src/holonp/src" / name for name in ("cooperative.cc", "fft2.cu"))
    if experiment in numpy_spectral.CASES:
        sources.extend(ROOT / "src/numpy" / name for name in (
            "planner.hh", "planner.cc", "spectral.cu", "hermitian.hh", "hermitian.cc", "hermitian_fft.cu"))
        sources.extend((volume.HERE / "numpy_pca.py",
                        ROOT / "src/holoflow/include/holoflow/runtime/cooperative_fusion.hh"))
    if isinstance(experiment, numpy_pca.Projection):
        sources.append(volume.HERE / "projection_reference.cu")
    if experiment is numpy_flatfield:
        sources.extend((volume.HERE / "flatfield_fft.hh", ROOT / "src/scipy/filters.cu"))
    if experiment is mean_abs:
        sources.append(volume.V1 / "abs_reduction_profile.py")
    if experiment in IMAGING:
        sources.append(ROOT / experiment.SOURCE.split("::")[0])
        if isinstance(experiment, Gram):
            sources.extend(ROOT / path for path in ("src/holonp/src/indexed_ops.cu", "src/holonp/src/matmul.cu",
                                                    "src/holotask/src/syncs/pca/fused_f16.cu"))
    if experiment in (*FRESNEL, fresnel_mean_abs):
        if not hasattr(gpu.Program, "compiled_graph"):
            raise RuntimeError("Rebuild _fusion_gpu for multi-input Fresnel graphs")
        sources.append(volume.HERE / "fresnel.py")
        if experiment in (fresnel_const_phase, fresnel_recomputed_phase):
            sources.append(Path(experiment.base.__file__))
        if experiment is fresnel_mean_abs:
            if not hasattr(gpu.Program, "fresnel_mean"):
                raise RuntimeError("Rebuild _fusion_gpu for the Fresnel FFT–reduction strategies")
            sources.extend(volume.HERE / n for n in ("fresnel_const.py", "mean_abs.py", "fresnel_dx.cu",
                                                      "fresnel_dx.hh", "fresnel_atomic.hh"))
    return dict(commit=command("git", "rev-parse", "HEAD"),
                worktree=command("git", "status", "--short", "--", "bench", "src", "pyproject.toml"),
                sources={str(p.relative_to(ROOT)): digest(p) for p in sources},
                binary_sha256=digest(Path(gpu.__file__)), target=dict(gpu.target()), numpy=np.__version__,
                driver=command("nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"))


@contextmanager
def bench_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as err:
            raise RuntimeError(f"Another benchmark holds {path}") from err
        yield


def worker_log(runner):
    return max((p.name for p in (runner / "_diag").glob("Worker_*.log")), default=None)


def ci_active():
    if os.name == "nt":
        return "runner.worker.exe" in command("tasklist", "/FI", "IMAGENAME eq Runner.Worker.exe", "/NH").lower()
    return subprocess.run(["pgrep", "-x", "Runner.Worker"], stdout=subprocess.DEVNULL).returncode == 0


def stop_worker(proc):
    if proc.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        else:
            proc.kill()
        proc.wait()


def guarded_cell(binary, runner, shape, mode, experiment_id, candidate=None):
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "cell.json"
        while True:
            while ci_active():
                print("Waiting for local CI", flush=True)
                time.sleep(2)
            started, before = utc(), worker_log(runner)
            args = [sys.executable, __file__, "_cell", "--experiment", experiment_id, "--binary-dir", str(binary),
                    "--shape", *map(str, shape), "--mode", mode, "--output", str(output)]
            if candidate is not None:
                args.extend(["--candidate", candidate])
            proc = subprocess.Popen(args)
            try:
                overlap = False
                while proc.poll() is None:
                    if ci_active() or worker_log(runner) != before:
                        overlap = True
                        break
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
                overlap = overlap or ci_active() or worker_log(runner) != before
                if overlap:
                    print("Discarding comparison overlapping CI", flush=True)
                    continue
                if proc.returncode:
                    raise RuntimeError(f"Measurement failed for {shape} / {mode}; resume after correcting the cause")
                return json.loads(output.read_text()), dict(started_utc=started, ended_utc=utc(),
                        worker_log_before=before, worker_log_after=before, overlap=False)
            finally:
                stop_worker(proc)


def resolve_run(runs, run_id):
    if run_id and (Path(run_id).name != run_id or run_id in (".", "..")):
        raise ValueError("Expected a run ID")
    if run_id:
        path = runs / run_id
    else:
        paths = sorted(runs.glob("*/manifest.json"))
        if not paths:
            raise FileNotFoundError(f"No v2 runs in {runs}")
        path = paths[-1].parent
    if not (path / "manifest.json").is_file():
        raise FileNotFoundError(path / "manifest.json")
    return path


def collect_cells(run, spec, binary, runner):
    for freq, (h, w), mode in itertools.product(spec["frequencies"], spec["images"], spec["modes"]):
        name = volume.cell_name(freq, h, w, mode)
        path = run / "cells" / (name + ".jsonl")
        if path.exists():
            continue
        rows, window = guarded_cell(binary, runner, (freq, h, w), mode, spec["id"])
        seal(path, "".join(json.dumps(dict(r, run=run.name, ci_window=window)) + "\n" for r in rows))
        print(f"Saved {name}", flush=True)


def check_candidate(args, experiment):
    shape = args.shape or (getattr(experiment, "FREQUENCIES", volume.FREQUENCIES)[0],
                           *getattr(experiment, "IMAGES", volume.IMAGES)[0])
    mode = args.mode or "same"
    print(f"{experiment.ID}  {tuple(shape)}  seeds {volume.SEEDS}", flush=True)
    with bench_lock(args.archive.resolve() / "v2/benchmark.lock"):
        if not args.compare:
            row, = volume.measure(experiment, args.binary_dir, *shape, mode,
                                  candidate_ids={args.candidate}, validate_only=True)
            print(f"{args.candidate} passed both graph replays. Max absolute errors {row['evidence']['max_abs_errors']}")
            return
        rows, _ = guarded_cell(args.binary_dir.resolve(), args.runner_root, shape, mode, experiment.ID, args.candidate)
    times = {r["candidate"]: median(r["samples_us"]) for r in rows}
    for key, us in times.items():
        print(f"{key:20} {us:9.3f} us  {times['decomposed'] / us:.3f}x vs decomposed  ({mode})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["check", "run", "resume", "report", "_cell"])
    p.add_argument("--archive", type=Path, default=DEFAULT)
    p.add_argument("--run-id")
    p.add_argument("--experiment", choices=EXPERIMENTS, help="Experiment for a new run (default: mean-abs-frequency)")
    p.add_argument("--image", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"),
                   help="Measure only this image size from the declared grid")
    p.add_argument("--binary-dir", type=Path, default=ROOT / "build/msvc-multi/bench/fusion/Release")
    p.add_argument("--runner-root", type=Path, default=Path.home() / "actions-runner")
    p.add_argument("--candidate", help="Candidate ID for check")
    p.add_argument("--shape", type=int, nargs=3, metavar=("Z", "Y", "X"), help="Input shape for check (default 8 24 32)")
    p.add_argument("--compare", action="store_true", help="Time the checked candidate, decomposed and compiler at one shape")
    p.add_argument("--mode", choices=volume.MODES, help="Cache condition for --compare (default same)")
    p.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    experiment = EXPERIMENTS[args.experiment or mean_abs.ID]
    if args.image and (args.command != "run" or tuple(args.image) not in getattr(experiment, "IMAGES", volume.IMAGES)):
        p.error("--image selects a declared image size for a new run")
    if args.experiment and args.command not in ("run", "check", "_cell"):
        p.error("Use --run-id to select an archived run")
    if args.command not in ("check", "_cell") and (args.candidate or args.shape or args.mode or args.compare):
        p.error("--candidate, --shape, --mode and --compare apply to check")
    if args.command == "check" and (not args.experiment or not args.candidate or args.run_id):
        p.error("check requires --experiment and --candidate and takes no --run-id")
    if args.shape and min(args.shape) < 1:
        p.error("Shape dimensions must be positive")
    if args.candidate:
        ids = [c["id"] for c in experiment.CANDIDATES]
        if args.candidate not in ids:
            p.error(f"Choose a candidate for {experiment.ID} from {', '.join(ids)}")
    if args.command == "check":
        if args.mode and not args.compare:
            p.error("--mode requires --compare")
        check_candidate(args, experiment)
        return
    if args.command == "_cell":
        candidate_ids = None
        if args.candidate:
            candidate_ids = {c["id"] for c in experiment.CANDIDATES
                             if c["id"] == args.candidate or c["role"] in ("reference", "compiler")}
        args.output.write_text(json.dumps(volume.measure(experiment, args.binary_dir, *args.shape, args.mode,
                                                        candidate_ids=candidate_ids)))
        return
    archive = args.archive.resolve()
    runs = archive / "v2/runs"
    if args.command == "report":
        from report_v2 import render_archive
        selected = resolve_run(runs, args.run_id) if args.run_id else None
        print(render_archive(runs, selected))
        if selected:
            print(selected / "report.html")
        return
    with bench_lock(archive / "v2/benchmark.lock"):
        if (ROOT / "build/fusion").exists():
            backup_v1(archive)
        while ci_active():
            print("Waiting for local CI before probing the GPU", flush=True)
            time.sleep(2)
        if args.command == "resume":
            run = resolve_run(runs, args.run_id)
            manifest = json.loads((run / "manifest.json").read_text())
            experiment = EXPERIMENTS[manifest["experiment"]["id"]]
        env = json.loads(json.dumps(identity(args.binary_dir, experiment)))
        if args.command == "run":
            if args.run_id:
                p.error("--run-id applies to resume and report")
            run = runs / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8])
            spec = volume.declaration(experiment)
            spec["full_grid_requested"] = args.image is None
            if args.image:
                spec["images"] = [args.image]
            manifest = dict(schema=1, run=run.name, started_utc=utc(), environment=env,
                            experiment=spec, protocol="CUDA graph replay, GPU globaltimer, "
                            "seven interleaved round means, >=20 ms per round including conditioning; "
                            "rotating working set >2×L2, post-sweep reads 4×L2 outside timing")
            seal(run / "manifest.json", json.dumps(manifest, indent=2))
        else:
            identity_keys = ("target", "driver", "sources", "binary_sha256", "numpy")
            if any(manifest["environment"][key] != env[key] for key in identity_keys):
                raise ValueError("Build, measurement sources or environment changed; start a new run")
        print(f"Run {run}", flush=True)
        collect_cells(run, manifest["experiment"], args.binary_dir.resolve(), args.runner_root)
    from report_v2 import render_archive
    print(render_archive(runs, run))


if __name__ == "__main__":
    main()
