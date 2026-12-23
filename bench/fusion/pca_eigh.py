# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Compare the FP32 temporal PCA eigensolvers without changing the user profile."""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
import os
from pathlib import Path
import re
from statistics import median
import time
from unittest.mock import patch

import numpy as np

from archive import DEFAULT, ROOT, digest, seal
from run import bench_lock, ci_active, command
from conditions import time_programs

KINDS = {"padded": "study.Xsyev", "dx": "Eigh", "jacobi": "numpy.linalg.eigh"}
N = 32


def recorded_grams(hf, cfg):
    """Use the same CUDA cast, FP32 matmul and frame selection as the actual graph."""
    def graph():
        frames = hf.sources.holofile(cfg.input.path, batch_size=N, load_kind="cpu_cached",
                                     start_frame=cfg.input.first_frame, end_frame=cfg.input.end_frame,
                                     loop=False).to("device")
        if tuple(frames.shape) != (N, 320, 512) or frames.dtype != hf.numpy.uint8:
            raise ValueError("Expected 32 x 320 x 512 uint8")
        with hf.numpy.target():
            x = frames.astype(hf.numpy.float32).reshape((N, 320 * 512), copy=False)
            return hf.sinks.numpy(x @ x.T, length=128 * N)

    with hf.trace(graph).compile(capture=False, cooperative_fusion=True, fuse_specialized_tasks=False) as run:
        run.start()
        return run.result().reshape(128, N, N)


def cases(grams):
    rng = np.random.default_rng(17)
    q, _ = np.linalg.qr(rng.standard_normal((N, N)))
    yield "zero", np.zeros((N, N), np.float32)
    for name, spectrum in (("rank4", np.r_[np.zeros(28), 1, 2, 3, 4]),
                           ("clustered", np.linspace(1, 1.00001, N)),
                           ("separated", np.arange(1, N + 1))):
        x = ((q * spectrum) @ q.T).astype(np.float32)
        # An erroneous choice of the stored triangle should fail even for symmetric inputs.
        x[np.triu_indices(N, 1)] = 100
        yield name, x
    for i, x in enumerate(grams):
        yield f"packet-{i}", x


def check(matrix, output):
    w, v = (np.frombuffer(raw, np.float32).astype(np.float64) for raw in output)
    v = v.reshape(N, N)
    a = np.tril(matrix).astype(np.float64) + np.tril(matrix, -1).T
    if not (np.isfinite(w).all() and np.isfinite(v).all() and np.all(np.diff(w) >= 0)):
        raise ValueError("Nonfinite or unordered eigensystem")
    residual = float(np.linalg.norm(a @ v - v * w) / max(np.linalg.norm(a), 1e-30))
    orthogonality = float(np.linalg.norm(v.T @ v - np.eye(N)) / np.sqrt(N))
    if max(residual, orthogonality) >= 0.01:
        raise ValueError(f"{residual=}, {orthogonality=}")
    return dict(residual=residual, orthogonality=orthogonality)


def resident(hf, grams):
    programs, results = {}, {}
    for name, kind in KINDS.items():
        row = results[name] = dict(samples_us=[])
        started = time.perf_counter()
        try:
            p = hf._native._EighStudy(kind)
            row.update(setup_ms=1000 * (time.perf_counter() - started), kernels=p.kernels,
                       capture_error=p.capture_error, checks={})
            for case, matrix in cases(grams):
                row["checks"][case] = check(matrix, p.solve(matrix.tobytes()))
            p.solve(grams[0].tobytes())
            row["status"] = "fallback" if p.capture_error else "validated"
            programs[name] = p
        except (RuntimeError, ValueError) as err:
            row.update(status="rejected", reason=str(err))
            print(name, row["status"], row["reason"], flush=True)
    time_programs(programs, {"same": results}, ("same",), None)
    for name, row in results.items():
        if len(row["samples_us"]) == 7:
            row["median_us"] = median(row["samples_us"])
            print(name, row["status"], round(row["median_us"], 2), "us", flush=True)
    return results


def pipeline(hf, cfg, names, folder):
    from nsys_pca_compare import measure, validate
    from pca_order import differences

    native = folder / "native.log"

    def run(name, action):
        def substitute(a, UPLO="L", *, node_id=None):
            if node_id != "pca_eigensolver" or tuple(a.shape) != (N, N) or UPLO != "L":
                raise ValueError("Unexpected eigensolver node")
            # Override only this operation inside the NumPy tracing context.
            mapping = hf.numpy._operation_names
            if name == "jacobi":
                if mapping.get().get("Eigh") != KINDS[name]:
                    raise RuntimeError("Expected the production NumPy trace")
                return original(a, UPLO, node_id=node_id)
            token = mapping.set({**mapping.get(), "Eigh": KINDS[name]})
            try:
                return original(a, UPLO, node_id=node_id)
            finally:
                mapping.reset(token)

        original = hf.numpy.linalg.eigh
        offset = native.stat().st_size
        log = StringIO()
        with patch.object(hf.numpy.linalg, "eigh", side_effect=substitute) as call, redirect_stdout(log):
            result = action(cfg, name)
            if call.call_count != 1:
                raise RuntimeError("Expected exactly one PCA solver")
        with (folder / "pipeline.log").open("a") as f:
            print(name, action.__name__, log.getvalue(), file=f)
        if ("(cufft2-load-store-callbacks)" not in log.getvalue()
                or "(cufft2-atomic-sum)" in log.getvalue()
                or "(fft2-separate-sum)" in log.getvalue()):
            raise RuntimeError("Expected Fresnel FFT magnitude callbacks and ordered sum")
        if name == "dx":
            with native.open("rb") as f:
                f.seek(offset)
                messages = f.read()
            if b"Selected backend: cuSolverDx" not in messages or b"Falling back" in messages:
                raise RuntimeError("cuSolverDx selection could not be verified")
        if action == measure:
            result["compile_ms"] = float(re.search(r"Graph compilation: ([0-9.]+) ms", log.getvalue())[1])
        return result

    reference = run("padded", validate)
    errors = {}
    for name in names:
        actual = reference if name == "padded" else run(name, validate)
        errors[name] = differences(reference, actual)
        if sorted(x.shape[0] for x in actual.values()) != [9, 9, 72]:
            raise RuntimeError("Expected 72 raw and nine averaged and corrected images")
    seal(folder / "validation.json", json.dumps(errors, indent=2))
    rates = {name: [] for name in names}
    with (folder / "measurements.jsonl").open("x") as f:
        for i in range(4):
            for name in (names if i % 2 == 0 else reversed(names)):
                row = run(name, measure)
                print(json.dumps(dict(round=i, **row)), file=f, flush=True)
                rates[name].append(row["packets_s"])
                print(i, name, round(row["packets_s"], 1), "packets/s", flush=True)
    medians = {k: median(v) for k, v in rates.items()}
    for name, rate in medians.items():
        print(f"{name}: {rate:.1f} packets/s, {rate*N:.0f} frames/s, {rate/medians['padded']-1:+.2%}")
    return medians


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT)
    parser.add_argument("--profile", type=Path, default=ROOT / "example/HoloDoppler/configs/recordings/fast_pca.yaml")
    args = parser.parse_args()
    folder = args.archive.resolve() / "v2/pca-eigh" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    os.environ["HOLOFLOW_LOG_FILE"] = str(folder / "native.log")
    from nsys_pca import load
    import holoflow as hf

    cfg = load(args.profile)
    temporal = cfg.pipeline.temporal_analysis
    if (temporal.method != "pca" or temporal.transform_order != "temporal_first"
            or tuple(temporal.components) != (0, 16) or cfg.pipeline.partitioning.window_size != N
            or not cfg.cooperative_fusion or cfg.pipeline.postprocessing.flatfield.method != "fft_periodic"
            or cfg.outputs.products != ["pca_sum", "pca_sum_ff"]):
        parser.error("Use the cooperative temporal-first fast PCA profile with 16 weakest modes")
    cfg.input.end_frame = cfg.input.first_frame + 128 * N
    cfg.input.load_kind = "cpu_cached"
    cfg.outputs.export_hdf5 = cfg.outputs.export_graphs = cfg.outputs.export_perfetto = False
    cfg.steady_state = cfg.nsight.enabled = True
    cfg.nsight.warmup_seconds, cfg.nsight.capture_seconds = 0.5, 1.0
    seal(folder / "profile.json", cfg.model_dump_json(indent=2))
    sources = [Path(__file__), Path(__file__).with_suffix(".cc"), ROOT / "src/numpy/linalg.cu",
               ROOT / "src/numpy/eigh.hh", ROOT / "src/holotask/src/syncs/pca.cc", ROOT / "bench/fusion/conditions.py",
               Path(__file__).with_name("nsys_pca_compare.py"), Path(__file__).with_name("pca_order.py"),
               ROOT / "src/python/bindings.cc", ROOT / "src/python/finite_graph.hh"]
    manifest = dict(gpu=command("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"),
                    git=command("git", "rev-parse", "HEAD"), native_sha256=digest(Path(hf._native.__file__)),
                    recording_size=Path(cfg.input.path).stat().st_size, seed=17, kinds=KINDS,
                    sources={str(p.relative_to(ROOT)): digest(p) for p in sources})
    seal(folder / "manifest.json", json.dumps(manifest, indent=2))
    with bench_lock(args.archive / "v2/benchmark.lock"):
        if ci_active():
            raise RuntimeError("CI is using the GPU")
        grams = recorded_grams(hf, cfg)
        results = resident(hf, grams)
        seal(folder / "resident.json", json.dumps(results, indent=2))
        names = [name for name, row in results.items() if row["status"] == "validated"]
        if "padded" not in names:
            raise RuntimeError("Invalid baseline")
        rates = pipeline(hf, cfg, names, folder)
        if ci_active():
            raise RuntimeError("CI active during measurement")
        winner = max(rates, key=rates.get)
        seal(folder / "summary.json", json.dumps(dict(
            packets_s=rates, recommended=winner if rates[winner] >= 1.05 * rates["padded"] else "padded"
        ), indent=2))


if __name__ == "__main__":
    main()
