# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Compare direct U8 Gram and projection against the shared FP32 conversion."""

import argparse
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
from statistics import median
import struct
from unittest.mock import patch

import numpy as np

from archive import DEFAULT, ROOT, digest, seal
from nsys_pca import EXAMPLE, load
from nsys_pca_compare import measure, recording
from numpy_pca import op
from pca_order import differences
from pca_order_gpu import load_gpu, time_programs
from pca_pcie import collect
from run import bench_lock, ci_active, command, worker_log
from holodoppler import pipeline

T, H, W, K = 32, 320, 512, 16
P = H * W
hf = recording.hf
BACKENDS = {"cuda-u8-gram", "cuda-u8-projection"}


@contextmanager
def variant(name):
    if name == "baseline":
        # Reproduce the original pre-queue cast without disabling other fusion.
        upload = recording.upload_frames

        def shared_cast(frames, cfg, products):
            raw = upload(frames, cfg, products)
            queued = hf.batch_queue(raw, 4*T, T, T, node_id="device_frames")
            return queued.astype(hf.numpy.float32)

        with patch.object(recording, "upload_frames", side_effect=shared_cast) as call:
            yield
            call.assert_called_once()
    else:
        yield


def cases(recorded):
    rng = np.random.default_rng(17)
    yield "zero", np.zeros((T, P), np.uint8)
    yield "saturated", np.full((T, P), 255, np.uint8)
    yield "constant", np.full((T, P), 113, np.uint8)
    yield "random", rng.integers(0, 256, (T, P), dtype=np.uint8)
    yield "correlated", rng.integers(0, 250, (1, P), dtype=np.uint8) + rng.integers(
        0, 6, (T, P), dtype=np.uint8)
    yield "recorded", recorded


def resident(gpu, recorded):
    rng = np.random.default_rng(18)
    v = np.linalg.qr(rng.standard_normal((T, T)))[0].astype(np.float32)
    buffers = dict(raw=gpu.upload((T, P), "U8", recorded.tobytes()),
                   samples=gpu.upload((T, P), "F32", recorded.astype(np.float32).tobytes()),
                   basis=gpu.upload((T, T), "F32", v.tobytes()))
    programs, results, outputs = {}, {}, {}

    def compile_graph(name, inputs, stages, expected=None):
        program = gpu.Program()
        out, raw = program.compiled_graph({k: buffers[k] for k in inputs},
                                          json.dumps(stages), expected is not None, set())
        info = json.loads(raw)
        program.prepare()
        if (program.fallback or out.dtype != "F32" or
                info["stages"][-1].get("backend") != expected or
                (expected and any(s["kind"] == "numpy.astype" for s in info["stages"]))):
            raise RuntimeError(f"Unexpected {name} path: {info}, {program.fallback}")
        algorithm = info["stages"][-1].get("algorithm", "source SGEMM")
        if expected and algorithm != ("wide integer" if expected == "cuda-u8-gram" else "FP32 FMA"):
            raise RuntimeError(f"Unexpected standalone implementation: {info}")
        programs[name], outputs[name] = program, out
        results[name] = dict(samples_us=[], checks={}, evidence=info,
                             scope="standalone product", algorithm=algorithm)

    # Charge the shared conversion only to the baseline Gram.
    cast = op("real", "astype", "raw", target="F32", strategy="Real")
    gram_graph = [cast, op("pixels", "transpose", "real", axes=[1, 0]),
                  op("gram", "matmul", "real", "pixels")]
    compile_graph("gram", ["raw"], gram_graph)
    compile_graph("gram_u8", ["raw"], gram_graph, "cuda-u8-gram")
    for start in (0, 7):
        views = [op("selected", "slice", "basis", slices=[{}, dict(start=start, stop=start+K)]),
                 op("coeff", "transpose", "selected", axes=[1, 0])]
        if not start:
            compile_graph("project", ["basis", "samples"],
                          views + [op("project", "matmul", "coeff", "samples")])
        compile_graph("project_offset" if start else "project_u8", ["basis", "raw"],
                      [*views, cast, op("project", "matmul", "coeff", "real")], "cuda-u8-projection")

    for case, x in cases(recorded):
        raw = x.tobytes()
        buffers["raw"].overwrite(raw)
        buffers["samples"].overwrite(x.astype(np.float32).tobytes())
        wide = x.astype(np.uint64)
        gram = (wide @ wide.T).astype(np.float32)
        projections = v.astype(np.float64).T @ x.astype(np.float64)
        for key, program in programs.items():
            program.sample(2)
            output = outputs[key]
            y = np.frombuffer(output.download(), np.float32).reshape(output.shape)
            start = 7 if key == "project_offset" else 0
            ref = gram if key.startswith("gram") else projections[start:start+K]
            if y.shape != ref.shape or not np.isfinite(y).all():
                raise ValueError(f"{key} {case} invalid result")
            if key == "gram_u8":
                np.testing.assert_array_equal(y, ref)
            else:
                np.testing.assert_allclose(y, ref, rtol=2e-4, atol=1e-5 * np.abs(ref).max())
            results[key]["checks"][case] = float(np.abs(y - ref).max())
        if buffers["raw"].download() != raw:
            raise ValueError(f"Modified U8 input in {case}")
    for row in results.values():
        row["status"] = "validated"
    del programs["project_offset"]
    return programs, results


def validate(cfg):
    images = {}
    for name in ("baseline", "direct"):
        with variant(name):
            images[name] = collect(cfg, {})
        with variant(name):
            packed = collect(cfg, "auto")
        for key, count in (("pca_sum", 72), ("pca_sum_avg", 9), ("pca_sum_ff", 9)):
            x = images[name][key]
            if x.shape != (count, H, W) or packed[key].dtype != np.uint8:
                raise ValueError(f"Invalid {key} output")
            low = x.min(axis=(1, 2), keepdims=True)
            span = x.max(axis=(1, 2), keepdims=True) - low
            gain = np.divide(255., span, out=np.zeros_like(span), where=span > 0)
            expected = np.floor(np.clip((x - low) * gain, 0, 255) + .5)
            np.testing.assert_allclose(packed[key], expected, rtol=0, atol=1)
    return differences(images["baseline"], images["direct"])


def idle():
    if ci_active():
        raise RuntimeError("CI active")


def compare(cfg, folder, recorded):
    gpu = load_gpu(ROOT / "build/msvc-multi/bench/fusion/Release")
    sources = [Path(__file__), ROOT / "src/numpy/u8_product.cu", ROOT / "src/numpy/optimizer.cc",
               ROOT / "src/numpy/linalg.cu", ROOT / "src/numpy/elementwise.cu",
               ROOT / "src/numpy/arrays.cu",
               ROOT / "src/holoflow/include/holoflow/core/tensor_transport.hh",
               ROOT / "src/holoflow/include/holoflow/runtime/throughput.hh",
               ROOT / "src/holoflow/include/holoflow/runtime/latency.hh",
               ROOT / "src/holotask/include/holotask/asyncs/batch_queue.hh",
               ROOT / "src/holotask/include/holotask/syncs/memcpy.hh",
               ROOT / "src/python/array_collector.hh", ROOT / "src/python/bindings.cc",
               ROOT / "bench/fusion/conditions.py", ROOT / "bench/fusion/compiled_region.hh",
               ROOT / "bench/fusion/nsys_pca_compare.py", ROOT / "bench/fusion/pca_pcie.py",
               Path(pipeline.__file__), Path(recording.__file__),
               EXAMPLE / "holodoppler/computations/temporal_analysis/pca.py",
               EXAMPLE / "holodoppler/computations/temporal_analysis/basis.py"]
    manifest = dict(commit=command("git", "rev-parse", "HEAD"), worktree=command("git", "status", "--short"),
                    target=gpu.target(), driver=command("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"),
                    bindings=digest(Path(hf._native.__file__)), gpu_module=digest(Path(gpu.__file__)),
                    sources={str(p.relative_to(ROOT)): digest(p) for p in sources})
    seal(folder / "manifest.json", json.dumps(manifest, indent=2))
    seal(folder / "profile.json", cfg.model_dump_json(indent=2))
    runner = Path.home() / "actions-runner"
    before = worker_log(runner)
    programs, results = resident(gpu, recorded)
    seal(folder / "checks.json", json.dumps(results, indent=2))
    print("Resident checks passed", flush=True)
    with (folder / "validation.log").open("x") as log, redirect_stdout(log):
        errors = validate(cfg)
    seal(folder / "validation.json", json.dumps(errors, indent=2))
    print(errors, flush=True)
    if max(errors[key]["relative_l2"] for key in ("pca_sum_avg", "pca_sum_ff")) > .01:
        raise RuntimeError("Averaged or corrected image error exceeds 1%")
    idle()
    time_programs(programs, {"same": results}, ("same",), None)
    idle()
    if before != worker_log(runner):
        raise RuntimeError("CI worker ran during the resident comparison")
    for key in programs:
        samples = results[key]["samples_us"]
        if len(samples) != 7 or not all(np.isfinite(s) and s > 0 for s in samples):
            raise RuntimeError(results[key])
        print(key, median(samples), "us", flush=True)
    seal(folder / "resident.json", json.dumps(results, indent=2))

    names = ("baseline", "direct")
    rates = {name: [] for name in names}
    with (folder / "measurements.jsonl").open("x") as f, (folder / "run.log").open("x") as log:
        for i in range(4):
            for name in (names if i % 2 == 0 else reversed(names)):
                idle()
                algorithms = {}

                def observe(execution):
                    observed = execution._get()._cooperative_algorithms
                    for node, path in execution.cooperative_paths.items():
                        if path in BACKENDS:
                            algorithms[path] = observed[node]

                with variant(name), redirect_stdout(StringIO()) as output:
                    row = measure(cfg, name, observe=observe)
                row.update(scope="streaming PCA", byte_product_algorithms=algorithms,
                           spatial_reduction="FFT store magnitude + ordered sum")
                idle()
                print(output.getvalue(), file=log, flush=True)
                selected = {path for path in BACKENDS if f"({path})" in output.getvalue()}
                if (selected != (BACKENDS if name == "direct" else set()) or
                        set(algorithms) != selected or
                        (name == "direct" and any(a != "source SGEMM" for a in algorithms.values())) or
                        "(cufft2-load-store-callbacks)" not in output.getvalue() or
                        "(cufft2-atomic-sum)" in output.getvalue() or
                        "(fft2-separate-sum)" in output.getvalue() or
                        ("device_frames" in row["counts"]) != (name == "baseline") or
                        before != worker_log(runner) or
                        not np.isfinite(row["packets_s"]) or row["packets_s"] <= 0 or
                        row["seconds"] < cfg.nsight.capture_seconds or
                        min(row["counts"][key] for key in ("products", "averaged_products")) <= 0):
                    raise RuntimeError(f"Invalid run {row}")
                print(json.dumps(dict(round=i, **row)), file=f, flush=True)
                rates[name].append(row["packets_s"])
                print(i, name, row["packets_s"], "packets/s", flush=True)
    medians = {k: median(v) for k, v in rates.items()}
    gain = medians["direct"] / medians["baseline"] - 1
    wins = sum(d > b for b, d in zip(rates["baseline"], rates["direct"]))
    summary = dict(packets_s=medians, gain=gain, paired_wins=wins, promote=gain >= .05 and wins >= 3)
    seal(folder / "summary.json", json.dumps(summary, indent=2))
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=EXAMPLE / "configs/recordings/fast_pca.yaml")
    args = parser.parse_args()
    cfg = load(args.profile)
    analysis = cfg.pipeline.temporal_analysis
    avg = cfg.pipeline.postprocessing.sliding_average
    if (analysis.method != "pca" or analysis.transform_order != "temporal_first" or
            tuple(analysis.components) != (0, K) or cfg.pipeline.partitioning.window_size != T or
            not cfg.cooperative_fusion or not avg or avg.window_size != 64 or avg.discard_first or
            cfg.outputs.products != ["pca_sum", "pca_sum_ff"] or cfg.outputs.uint8_ranges != "auto"):
        parser.error("Use cooperative fast PCA with 16 modes, 64 averages and automatic U8 output")
    cfg.input.end_frame = cfg.input.first_frame + 128*T
    cfg.input.load_kind = "cpu_cached"
    cfg.outputs.export_hdf5 = cfg.outputs.export_graphs = cfg.outputs.export_perfetto = False
    cfg.steady_state = cfg.nsight.enabled = True
    cfg.nsight.warmup_seconds, cfg.nsight.capture_seconds = .5, 1.
    with Path(cfg.input.path).open("rb") as f:
        magic, _, bits, w, h, count = struct.unpack("<4sHHIII", f.read(20))
        if (magic, bits, w, h) != (b"HOLO", 8, W, H) or count < cfg.input.end_frame:
            parser.error("Expected 128 complete packets of 320 x 512 U8 frames")
        f.seek(64 + cfg.input.first_frame*P)
        recorded = np.fromfile(f, np.uint8, T*P).reshape(T, P)
    folder = DEFAULT / "v2/pca-u8" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    print(folder, flush=True)
    with bench_lock(DEFAULT / "v2/benchmark.lock"):
        idle()
        compare(cfg, folder, recorded)


if __name__ == "__main__":
    main()
