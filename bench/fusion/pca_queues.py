# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Compare fast PCA queue capacities on the complete CPU-cached recording."""
import argparse
from contextlib import contextmanager, redirect_stdout
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from archive import DEFAULT, seal
from nsys_pca import EXAMPLE, capture, load
from nsys_pca_compare import measure, recording, runner
from pca_pcie import collect
from run import bench_lock, ci_active

# SlidingAverage target capacity, then intermediate BatchQueue capacity in packets.
CAPACITIES = {"baseline": (2, 2), "A": (5, 2), "B": (5, 4)}
PACKETS = 754  # Two complete 345-variant cycles after the averaging window fills.


@contextmanager
def queues(name):
    average, packets = CAPACITIES[name]
    hf = recording.hf
    expected = {"pca_covariance_queue", "pca_vectors_queue", "device_products", "output_sliding_average"}
    seen = set()

    def override(op):
        def apply(x, target_capacity, *args, node_id=None, **kwargs):
            if node_id in expected:
                seen.add(node_id)
                target_capacity = average if node_id == "output_sliding_average" else packets * x.shape[0]
            return op(x, target_capacity, *args, node_id=node_id, **kwargs)
        return apply

    # The FP32 reference shares device_products between two readers.
    with (patch.object(hf, "sliding_average", override(hf.sliding_average)),
          patch.object(hf, "batch_queue", override(hf.batch_queue)),
          patch.object(hf, "multi_reader_batch_queue", override(hf.multi_reader_batch_queue))):
        yield
    if seen != expected:
        raise RuntimeError(f"Missing queue overrides: {expected - seen}")


def validate(cfg):
    shape = tuple(recording.hf._native.file_frame_shape(str(cfg.input.path)))
    counts = {"pca_sum": PACKETS, "pca_sum_avg": PACKETS - 63, "pca_sum_ff": PACKETS - 63}
    for ranges, dtype in (({}, np.float32), ("auto", np.uint8)):
        for name in CAPACITIES:
            print("Checking", name, dtype.__name__, flush=True)
            with queues(name):
                samples = collect(cfg, ranges, packets=PACKETS)
            if name == "baseline":
                reference = samples
            if samples.keys() != counts.keys():
                raise ValueError(f"{name} returned unexpected products: {list(samples)}")
            errors = {}
            for key, n in counts.items():
                x, y = reference[key], samples[key]
                if y.shape != (n, *shape) or y.dtype != dtype or np.array_equal(y[0], y[-1]):
                    raise ValueError(f"Invalid or static {key}: {y.shape} {y.dtype}")
                # The FFT store callback can accumulate in different orders.
                peak = 0.
                for start in range(0, n, 16):
                    ref = x[start:start + 16]
                    delta = np.abs(y[start:start + 16].astype(np.float32) - ref)
                    tol = 1 if ranges else 2e-4 * np.abs(ref) + 1e-5 * np.abs(ref).max(axis=(1, 2), keepdims=True)
                    if not np.all(delta <= tol):
                        raise ValueError(f"{name} {key}: mismatch in batch {start}, max {delta.max()}")
                    peak = max(peak, float(delta.max()))
                errors[key] = dict(shape=y.shape, max_abs=peak)
            yield dict(name=name, dtype=dtype.__name__, errors=errors)


def timed(cfg, name):
    latency = {}
    report = runner.RunMetrics.report

    def save(metrics, **kwargs):
        latency.update(metrics.final["latency"])
        report(metrics, **kwargs)

    with queues(name), patch.object(runner.RunMetrics, "report", save):
        row = measure(cfg, name)
    if not (np.isfinite(row["seconds"]) and row["seconds"] >= cfg.nsight.capture_seconds
            and np.isfinite(row["packets_s"]) and row["packets_s"] > 0
            and row["counts"]["products"] > 0 and row["counts"]["averaged_products"] > 0
            and latency["matched_outputs"] > 0 and not latency["unmatched_outputs"]):
        raise RuntimeError(f"Incomplete run: {row}, {latency}")
    return dict(**row, whole_run_latency=latency)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--profile", type=Path, default=EXAMPLE / "configs/recordings/fast_pca.yaml")
    parser.add_argument("--mode", choices=("all", "validate", "time"), default="all")
    parser.add_argument("--child", choices=CAPACITIES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    cfg = load(args.profile)
    if args.child:
        with queues(args.child):
            runner.run(cfg)
        return
    avg = cfg.pipeline.postprocessing.sliding_average
    if (cfg.pipeline.temporal_analysis.method != "pca" or not cfg.cooperative_fusion
            or cfg.pipeline.temporal_analysis.transform_order != "temporal_first"
            or cfg.pipeline.partitioning.window_size != 32 or not avg or avg.window_size != 64
            or avg.discard_first or cfg.outputs.products != ["pca_sum", "pca_sum_ff"]
            or cfg.outputs.uint8_ranges != "auto" or cfg.input.load_kind != "cpu_cached"):
        parser.error("Use the CPU-cached temporal-first fast PCA profile with automatic uint8 ranges")
    folder = args.folder.resolve()
    cfg.nsight.enabled = cfg.nsight.task_attribution = cfg.steady_state = True
    cfg.nsight.warmup_seconds, cfg.nsight.capture_seconds = 5., 1.5
    cfg.outputs.export_graphs = cfg.outputs.export_perfetto = cfg.outputs.export_hdf5 = False
    cfg.outputs.directory = str(folder)

    def check_ci():
        if ci_active():
            raise RuntimeError("CI active")

    with bench_lock(DEFAULT / "v2/benchmark.lock"):
        check_ci()
        folder.mkdir(parents=True, exist_ok=False)
        seal(folder / "profile.json", cfg.model_dump_json(indent=2))
        seal(folder / "validation.json", json.dumps(list(validate(cfg)), indent=2))
        if args.mode in ("all", "time"):
            with (folder / "measurements.jsonl").open("x") as f, (folder / "run.log").open("x") as log:
                for i in range(7):
                    for name in (CAPACITIES if i % 2 == 0 else reversed(CAPACITIES)):
                        check_ci()
                        with redirect_stdout(log):
                            row = timed(cfg, name)
                        check_ci()
                        print(json.dumps(dict(round=i, **row)), file=f, flush=True)
                        print(i, name, row["packets_s"], row["whole_run_latency"]["oldest_ms"]["mean"], flush=True)
        if args.mode == "all":
            cfg.outputs.export_graphs = True
            for name in CAPACITIES:
                check_ci()
                capture(cfg, folder / name, "attribution",
                        child=(str(Path(__file__).resolve()), str(folder), "--child", name, "--profile"))
                check_ci()
                diag, = (folder / name).rglob("section_cuda_graphs.json")
                sections = json.loads(diag.read_text())
                print(name, {s["section_id"]: s["variants"] for s in sections}, flush=True)


if __name__ == "__main__":
    main()
