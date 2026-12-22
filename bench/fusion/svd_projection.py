# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Correctness-gated SVD projection comparison on the HoloDoppler recording."""

import argparse
from contextlib import nullcontext, redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
import os
from pathlib import Path
import re
from statistics import median
import struct

import numpy as np

from archive import DEFAULT, ROOT, digest, seal
from run import bench_lock, ci_active, command


def reference(cfg):
    """Independently propagate and filter the first complete packet in double precision."""
    n = cfg.pipeline.partitioning.window_size
    with Path(cfg.input.path).open("rb") as stream:
        magic, version, bits, w, h, count, size, endian = struct.unpack_from("<4sHHIIIQB", stream.read(64))
        if (magic, version, bits, w, h, size, endian) != (b"HOLO", 66, 8, 512, 320, count * h * w, 0):
            raise ValueError("Expected 8-bit 512x320 HoloDoppler v66 recording")
        raw = np.fromfile(stream, np.uint8, n*h*w).reshape(n, h, w)
    y, x = np.ogrid[-h//2:h//2, -w//2:w//2]
    chirp = np.exp(1j * np.pi * (x*x + y*y) * (20e-6)**2 / (852e-9 * 0.49))
    fields = np.fft.fft2(raw * chirp).reshape(n, -1)
    fields -= fields.mean(axis=0)
    gram = fields @ fields.conj().T
    values, vectors = np.linalg.eigh(gram)
    energy = np.maximum(values[::-1], 0)
    settings = cfg.pipeline.temporal_analysis.svd
    removed = int(settings.threshold)
    if settings.mode == "energy_fraction":
        cutoff = settings.energy_fraction - n * np.finfo(np.float32).eps
        total = energy.sum()
        removed = min(n, np.searchsorted(np.cumsum(energy / total), cutoff) + 1) if total > 0 else 0
    reject = vectors[:, n-removed:]
    fields -= reject @ (reject.conj().T @ fields)
    bins = cfg.fft_bins()
    power = np.abs(np.fft.fft(fields, axis=0)[list(bins)])**2
    freq = np.array(list(bins.values()))[:, None]
    images = {f"moment{i}": np.fft.fftshift(((freq**i * power).sum(0)).reshape(h, w))[None]
              for i in range(3)}
    gap = energy[removed-1] - energy[removed] if 0 < removed < n else None
    residual = np.linalg.norm(gram @ vectors - vectors * values) / max(np.linalg.norm(gram), 1e-30)
    return images, dict(removed=int(removed), gap=gap, residual=residual)


def compare(expected, actual):
    errors = {}
    for key, x in expected.items():
        y = actual[key][:len(x)]
        if (x.shape != y.shape or y.dtype != np.float32
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError(f"Invalid {key} output")
        delta = np.abs(y - x)
        limit = 2e-4 * np.abs(x) + 1e-5 * np.abs(x).max(axis=(1, 2), keepdims=True)
        errors[key] = dict(outside=int(np.count_nonzero(delta > limit)), max_abs=float(delta.max()),
                           relative_l2=float(np.linalg.norm(delta.astype(np.float64)) /
                                             max(np.linalg.norm(x.astype(np.float64)), 1e-30)))
    return errors


def check_lowering(cfg, folder):
    """Verify the same sensor expression with and without algebra before collecting results."""
    from holodoppler.pipeline import build_pipeline, hf

    graph = hf.trace(build_pipeline, cfg, cfg.input.end_frame)
    if not any(node["type"] == "numpy.take" for node in graph.to_json()["nodes"].values()):
        raise RuntimeError("Expected a sensor FFT with an explicit frequency selection")
    for simplify in (False, True):
        with graph.compile(folder / ("automatic" if simplify else "sensor"), capture=False,
                           cooperative_fusion=True, fuse_specialized_tasks=False,
                           algebraic_simplification=simplify) as execution:
            hf._native.flush_diagnostics()
            dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
            if ("Fourier rows" in dot) != simplify:
                raise RuntimeError(f"Unexpected Fourier projection for algebraic_simplification={simplify}")


def study(folder, recording, n, settings, validate_only):
    from nsys_pca_compare import measure, validate
    from holodoppler.config.models import RunConfig
    from holodoppler.config.profiles import profiles
    from svd_control import explicit_projection

    prefix = f"{n}-{settings['mode']}"
    data = profiles()["fast_fft"].model_dump(mode="json")
    data["input"].update(path=str(recording), end_frame=72*n)
    data["pipeline"]["partitioning"]["window_size"] = n
    data["pipeline"]["temporal_analysis"]["svd"] = dict(**settings, remove_dc=True)
    data["outputs"].update(export_hdf5=False, export_graphs=False, export_perfetto=False)
    data["nsight"].update(enabled=True, warmup_seconds=0.25, capture_seconds=0.5)
    data["steady_state"] = True
    cfg = RunConfig.model_validate(data)
    seal(folder / f"{prefix}-profile.json", cfg.model_dump_json(indent=2))
    check_lowering(cfg, folder / prefix)
    oracle, info = reference(cfg)

    def invoke(action, schedule):
        if ci_active():
            raise RuntimeError("CI is using the GPU")
        cfg.pipeline.temporal_analysis.transform_order = ("spatial_first" if schedule == "spatial" else "temporal_first")
        # Sensor and automatic trace the same full FFT. Only the former disables algebra.
        cfg.algebraic_simplification = schedule != "sensor"
        control = explicit_projection() if schedule == "selected" else nullcontext()
        log = StringIO()
        with control, redirect_stdout(log):
            result = action(cfg, schedule)
        with (folder / f"{prefix}.log").open("a") as stream:
            print(schedule, action.__name__, log.getvalue(), file=stream)
        if action is measure:
            result["compile_ms"] = float(re.search(r"Graph compilation: ([0-9.]+) ms", log.getvalue())[1])
        return result

    checks = {}
    baseline = None
    valid = []
    for name in ("sensor", "selected", "automatic", "spatial"):
        actual = invoke(validate, name)
        expected = {f"moment{i}": 72 for i in range(3)}
        expected.update({f"moment{i}_avg": 9 for i in range(3)}, moment0_ff=9)
        if {k: len(v) for k, v in actual.items()} != expected or any(v.shape[1:] != (320, 512) for v in actual.values()):
            raise ValueError("Expected three raw moments, sliding averages and corrected intensity")
        if baseline is None:
            baseline = actual
        checks[name] = dict(oracle=compare(oracle, actual), sensor=compare(baseline, actual))
        outside = sum(e["outside"] for group in checks[name].values() for e in group.values())
        print(prefix, name, "outside tolerance", outside, flush=True)
        if not outside:
            valid.append(name)
    seal(folder / f"{prefix}-validation.json", json.dumps(dict(reference=info, checks=checks), indent=2))
    if validate_only:
        if len(valid) != len(checks):
            raise RuntimeError(f"{prefix} projection exceeded the numerical tolerance")
        return
    if "sensor" not in valid or "automatic" not in valid:
        print(prefix, "no validated pair", flush=True)
        return
    rates = {name: [] for name in valid}
    with (folder / f"{prefix}-measurements.jsonl").open("x") as stream:
        for i in range(7):
            for name in (valid if i % 2 == 0 else reversed(valid)):
                row = invoke(measure, name)
                if not np.isfinite(row["packets_s"]) or row["packets_s"] <= 0 or ci_active():
                    raise RuntimeError("Invalid sample or CI overlap")
                print(json.dumps(dict(round=i, **row)), file=stream, flush=True)
                rates[name].append(row["packets_s"])
    baseline = max((name for name in valid if name != "automatic"), key=lambda name: median(rates[name]))
    summary = {}
    for name, samples in rates.items():
        wins = sum(a > b for a, b in zip(samples, rates[baseline]))
        ratio = median(samples) / median(rates[baseline])
        summary[name] = dict(packets_s=median(samples), minimum=min(samples), maximum=max(samples),
                             baseline=baseline, relative_to_baseline=ratio, wins=wins,
                             recommend=name == "automatic" and wins >= 6 and ratio >= 1.05)
    seal(folder / f"{prefix}-summary.json", json.dumps(summary, indent=2))
    print(prefix, summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--archive", type=Path, default=DEFAULT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    folder = args.archive.resolve() / "v2/svd-projection" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    os.environ["HOLOFLOW_LOG_FILE"] = str(folder / "native.log")
    from nsys_pca import EXAMPLE
    import holoflow as hf

    sources = [Path(__file__), Path(__file__).with_name("nsys_pca_compare.py"),
               Path(__file__).with_name("svd_control.py"), ROOT / "src/numpy/planner.cc",
               ROOT / "src/numpy/optimizer.cc",
               *(EXAMPLE / "holodoppler").rglob("*.py")]
    manifest = dict(gpu=command("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"),
                    git=command("git", "rev-parse", "HEAD"), dirty=command("git", "status", "--short"),
                    native_sha256=digest(Path(hf._native.__file__)), recording_size=args.recording.stat().st_size,
                    sources={str(p.relative_to(ROOT)): digest(p) for p in sources})
    seal(folder / "manifest.json", json.dumps(manifest, indent=2))
    fixed = dict(mode="number_of_values", threshold=4)
    adaptive = dict(mode="energy_fraction", energy_fraction=0.5)
    with bench_lock(args.archive / "v2/benchmark.lock"):
        for n in (32, 64):
            for settings in (fixed, adaptive):
                study(folder, args.recording.resolve(), n, settings, args.validate_only)


if __name__ == "__main__":
    main()
