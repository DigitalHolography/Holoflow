# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Isolate fast PCA PCIe costs with paired host and device copies."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
import json
from unittest.mock import patch

import numpy as np

from archive import DEFAULT, seal
from nsys_pca import EXAMPLE, load
from nsys_pca_compare import measure, hnp, recording
from holodoppler import pipeline
from holodoppler.outputs.products import ProductStreams
from run import bench_lock, ci_active

RANGES = {"pca_sum": (0., 20000.), "pca_sum_avg": (4000., 14000.), "pca_sum_ff": (0.7, 1.4)}


def collect(cfg, ranges, packets=72):
    """Collect finite samples through test sinks, without writing quantized HDF5."""
    hf = recording.hf
    finite = cfg.model_copy(deep=True)
    finite.steady_state = finite.nsight.enabled = False
    finite.input.end_frame = cfg.input.first_frame + packets * 32
    streams = ProductStreams(finite, end=finite.input.end_frame)
    planes = pipeline.output_planes
    branches = recording.output_branches

    outputs = {}

    def capture(x, batch_size, *, node_id):
        if x.device == "device":
            x = x.to("host", node_id="download_averages")
            x = hf.batch_queue(x, 2, 1, 1)
        outputs[node_id] = hf.sinks.numpy(x)

    def render(group, sources, names, settings, _ranges):
        return planes(group, sources, names, settings, ranges)

    def split(group, streams, config, _ranges):
        return branches(group, streams, config, ranges)

    def graph():
        with (patch.object(hf.sinks, "_array_stream", capture),
              patch.object(pipeline, "output_planes", render),
              patch.object(recording, "output_branches", split)):
            recording.recording_graph(finite, finite.input.end_frame)
        return outputs["products"], outputs["averaged_products"]

    with hf.trace(graph).compile(capture=False, cooperative_fusion=cfg.cooperative_fusion,
                                 fuse_tasks=cfg.cooperative_fusion, fuse_specialized_tasks=False) as execution:
        execution.start()
        raw, avg = execution.result()
    return {name: x[:, i] for x, names in ((raw, streams.original), (avg, streams.averaged))
            for i, name in enumerate(names)}


def compare_images(cfg):
    ref, packed = collect(cfg, {}), collect(cfg, RANGES)
    errors = {}
    for name, (low, high) in RANGES.items():
        x, y = ref[name], packed[name]
        assert x.shape == y.shape and y.dtype == np.uint8 and np.isfinite(x).all()
        expected = np.floor(np.clip((x - low) * (255 / (high - low)), 0, 255) + 0.5)
        # The two runs may accumulate the FFT callback in different orders.
        np.testing.assert_allclose(y, expected, rtol=0, atol=1)
        delta = y.astype(np.float32) * ((high - low) / 255) + low - x
        errors[name] = dict(images=len(x), clipped=int(np.count_nonzero((x < low) | (x > high))),
                            relative_l2=float(np.linalg.norm(delta) / np.linalg.norm(x)),
                            max_abs=float(np.max(np.abs(delta))))
    return errors


def run(cfg, name):
    cfg = cfg.model_copy(deep=True)
    cfg.outputs.uint8_ranges = RANGES if name == "fixed_u8" else {}
    to = hnp.Tensor.to
    source = recording.hf.sources.holofile
    copies = {}

    def read(*args, **kwargs):
        if name in ("gpu_input", "gpu_both"):
            kwargs["load_kind"] = "gpu_cached"
        return source(*args, **kwargs)

    def transfer(x, device, *, node_id=None):
        if node_id in ("download_averages", "download_products"):
            if name in ("gpu_output", "gpu_both"):
                device = "device"
            if name == "quarter":
                # Byte-count control only. Keep the first quarter of the contiguous
                # buffer, without paying for a conversion or generating a usable image.
                with hnp.target():
                    _, planes, h, w = x.shape
                    x = x.reshape((4, planes, h // 4, w), copy=False)[:1]
            if name == "scaled_u8":
                # Each product has its own range. Never pool raw and corrected intensities.
                if x.shape[1] > 1:
                    with hnp.target():
                        planes = [x[0, i] for i in range(x.shape[1])]
                    packed = [p.astype(hnp.uint8, strategy="scaled") for p in planes]
                    with hnp.target():
                        x = hnp.concatenate([p.reshape((1, 1, *p.shape), copy=False) for p in packed], axis=1)
                else:
                    x = x.astype(hnp.uint8, strategy="scaled")
        if node_id in ("download_averages", "download_products", "upload_frames"):
            copies[node_id] = [x.device, device, str(x.dtype), list(x.shape)]
        return to(x, device, node_id=node_id)

    with patch.object(recording.hf.sources, "holofile", read), patch.object(hnp.Tensor, "to", transfer):
        row = measure(cfg, name)
    if set(copies) != {"download_products", "download_averages", "upload_frames"}:
        raise ValueError(copies)
    if name in ("fixed_u8", "scaled_u8") and any(copies[k][2] != str(hnp.uint8)
                                                  for k in ("download_products", "download_averages")):
        raise ValueError(copies)
    return dict(**row, copies=copies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=EXAMPLE / "configs/recordings/fast_pca.yaml")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--paired", action="store_true", help="Only compare FP32 with fixed-range uint8")
    args = parser.parse_args()
    cfg = load(args.profile)
    if (cfg.pipeline.temporal_analysis.method != "pca" or cfg.pipeline.partitioning.window_size != 32
            or cfg.pipeline.temporal_analysis.transform_order != "temporal_first"
            or cfg.pipeline.postprocessing.sliding_average is None
            or cfg.outputs.products != ["pca_sum", "pca_sum_ff"] or not cfg.cooperative_fusion):
        parser.error("Use cooperative 32-frame temporal-first PCA with pca_sum and pca_sum_ff")
    cfg.input.end_frame = cfg.input.first_frame + 128 * 32
    cfg.input.load_kind = "cpu_cached"
    cfg.outputs.uint8_ranges = {}
    cfg.outputs.export_hdf5 = cfg.outputs.export_graphs = cfg.outputs.export_perfetto = False
    cfg.steady_state = cfg.nsight.enabled = True
    cfg.nsight.warmup_seconds, cfg.nsight.capture_seconds = 0.5, 1.0
    folder = DEFAULT / "v2/pca-pcie" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    print(folder, flush=True)
    seal(folder / "profile.json", cfg.model_dump_json(indent=2))
    seal(folder / "ranges.json", json.dumps(RANGES, indent=2))
    names = ("fixed_u8", "baseline")
    if not args.paired:
        names += ("scaled_u8", "quarter", "gpu_output", "gpu_input", "gpu_both")
    rates = {k: [] for k in names}
    with bench_lock(DEFAULT / "v2/benchmark.lock"), (folder / "measurements.jsonl").open("x") as f, (folder / "run.log").open("x") as log:
        if ci_active():
            raise RuntimeError("CI active")
        with redirect_stdout(log):
            seal(folder / "validation.json", json.dumps(compare_images(cfg), indent=2))
        for i in range(args.rounds):
            for name in (names if i % 2 == 0 else reversed(names)):
                with redirect_stdout(log):
                    row = run(cfg, name)
                print(json.dumps(dict(round=i, **row)), file=f, flush=True)
                rates[name].append(row["packets_s"])
                print(i, name, round(row["packets_s"], 1), flush=True)
    result = {k: median(v) for k, v in rates.items()}
    for k, v in result.items():
        print(f"{k}: {v:.1f} packets/s  {v/result['baseline']-1:+.2%}")
    seal(folder / "summary.json", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
