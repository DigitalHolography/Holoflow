# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Paired SM and cudaMemcpyAsync download tests on the temporal-first PCA graph."""
import argparse
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from archive import DEFAULT, seal
from nsys_pca import EXAMPLE, load
from nsys_pca_compare import hnp, measure
from pca_pcie import collect
from run import bench_lock, ci_active

DOWNLOADS = {"download_products", "download_averages"}


@contextmanager
def variant(cfg, mode, blocks):
    cfg = cfg.model_copy(deep=True)
    cfg.cooperative_fusion = not mode.startswith("unfused_")
    cfg.outputs.uint8_ranges = "auto" if mode.endswith("_u8") else {}
    to = hnp.Tensor.to
    seen = {}

    def transfer(x, device, *, node_id=None):
        if node_id not in DOWNLOADS:
            return to(x, device, node_id=node_id)
        if mode.startswith("sm_"):
            settings = dict(blocks=blocks, pack=mode == "sm_pack")
            out = hnp.operation("study.SmDownload", (x,), settings, node_id)
        else:
            out = to(x, device, node_id=node_id)
        assert device == out.device == "host"
        assert out.dtype == (hnp.float32 if mode.endswith("_f32") else hnp.uint8)
        seen[node_id] = [list(out.shape), str(out.dtype)]
        return out

    with patch.object(hnp.Tensor, "to", transfer):
        yield cfg, seen
    if seen.keys() != DOWNLOADS:
        raise RuntimeError(seen)


def validate(cfg, candidates):
    references = {True: collect(cfg, {})}
    checks = {}
    for mode, blocks in candidates.items():
        if mode == "cuda_f32":
            continue
        with variant(cfg, mode, blocks) as (settings, _):
            actual = collect(settings, settings.outputs.uint8_ranges)
        if mode == "unfused_f32":
            references[False] = actual
            continue
        reference = references[settings.cooperative_fusion]
        rows = checks[mode] = {}
        for name, x in reference.items():
            y = actual[name]
            assert x.shape == y.shape and len(x) and np.isfinite(x).all()
            if mode.endswith("_f32"):
                np.testing.assert_allclose(y, x, rtol=2e-5, atol=1e-5)
                decoded = y
            else:
                lo = x.min(axis=(-1, -2), keepdims=True)
                span = x.max(axis=(-1, -2), keepdims=True) - lo
                scale = np.divide(255., span, out=np.zeros_like(span), where=span > 0)
                expected = np.floor(np.clip((x - lo) * scale, 0, 255) + 0.5)
                # Independent runs can round differently in the atomic FFT callback.
                np.testing.assert_allclose(y, expected, rtol=0, atol=1)
                decoded = lo + y * (span / 255)
            rows[name] = dict(count=len(y), relative_l2=float(np.linalg.norm(decoded-x) / np.linalg.norm(x)))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=EXAMPLE / "configs/recordings/fast_pca.yaml")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--fusion", action="store_true", help="Compare compiler fusion on/off with CUDA downloads")
    args = parser.parse_args()
    cfg = load(args.profile)
    if (cfg.pipeline.temporal_analysis.method != "pca" or cfg.pipeline.partitioning.window_size != 32
            or cfg.pipeline.temporal_analysis.transform_order != "temporal_first"
            or cfg.pipeline.postprocessing.sliding_average is None
            or cfg.pipeline.postprocessing.sliding_average.window_size != 64
            or cfg.pipeline.postprocessing.sliding_average.discard_first
            or cfg.outputs.products != ["pca_sum", "pca_sum_ff"]):
        parser.error("Use temporal-first PCA, 32 frames, 64 averages and both products")
    cfg.cooperative_fusion = True
    cfg.input.end_frame = cfg.input.first_frame + 128 * 32
    cfg.input.load_kind = "cpu_cached"
    cfg.outputs.export_hdf5 = cfg.outputs.export_graphs = cfg.outputs.export_perfetto = False
    cfg.outputs.uint8_ranges = {}
    cfg.steady_state = cfg.nsight.enabled = True
    cfg.nsight.warmup_seconds, cfg.nsight.capture_seconds = 0.5, 1.0
    folder = DEFAULT / "v2/pca-download" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    print(folder, flush=True)
    seal(folder / "profile.json", cfg.model_dump_json(indent=2))
    candidates = {"cuda_f32": None, "sm_f32": None, "cuda_u8": None, "sm_u8": None, "sm_pack": None}
    if args.fusion:
        candidates = dict.fromkeys(("cuda_f32", "cuda_u8", "unfused_f32", "unfused_u8"))
    rates = {mode: [] for mode in candidates}
    with bench_lock(DEFAULT / "v2/benchmark.lock"), (folder / "measurements.jsonl").open("x") as f, (folder / "run.log").open("x") as log:
        def time_one(mode, blocks, index):
            with variant(cfg, mode, blocks) as (settings, copies), redirect_stdout(log):
                if index == -1:
                    settings.nsight.warmup_seconds, settings.nsight.capture_seconds = 0.25, 0.4
                row = measure(settings, mode)
            print(json.dumps(dict(round=index, blocks=blocks, copies=copies, **row)), file=f, flush=True)
            print(index, mode, blocks, round(row["packets_s"], 1), flush=True)
            return row["packets_s"]

        if ci_active():
            raise RuntimeError("CI active")
        for mode in candidates:
            if mode.startswith("sm_"):
                candidates[mode] = max((4, 32, 128), key=lambda b: time_one(mode, b, -1))
        with redirect_stdout(log):
            seal(folder / "validation.json", json.dumps(validate(cfg, candidates), indent=2))
        names = list(candidates)
        for i in range(args.rounds):
            order = names[i//2:] + names[:i//2]
            for mode in (order if i % 2 == 0 else reversed(order)):
                rates[mode].append(time_one(mode, candidates[mode], i))
        if ci_active():
            raise RuntimeError("CI active during measurement")
    result = {k: median(v) for k, v in rates.items()}
    for k, v in result.items():
        print(f"{k}: {v:.1f} packets/s  {v/result['cuda_f32']-1:+.2%}")
    seal(folder / "summary.json", json.dumps(dict(blocks=candidates, packets_s=result), indent=2))


if __name__ == "__main__":
    main()
