# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Paired FP32 PCA order study using the HoloDoppler recording and native sinks."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from nsys_pca import EXAMPLE, load
from nsys_pca_compare import measure, validate, hnp


def differences(reference, actual):
    assert actual.keys() == reference.keys()
    errors = {}
    for key, x in reference.items():
        y = actual[key]
        assert x.shape == y.shape and x.dtype == y.dtype == np.float32
        assert np.isfinite(x).all() and np.isfinite(y).all()
        delta = np.abs(x - y)
        errors[key] = dict(shape=list(y.shape), minimum=float(y.min()), maximum=float(y.max()),
                           relative_l2=float(np.linalg.norm(delta.ravel()) / max(np.linalg.norm(x.ravel()), 1e-30)),
                           max_abs=float(delta.max()))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--profile", type=Path, default=EXAMPLE / "configs/recordings/fast_pca.yaml")
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    cfg = load(args.profile)
    if cfg.pipeline.temporal_analysis.method != "pca" or cfg.pipeline.propagation.apply_output_phase_offset:
        parser.error("Use a PCA profile without the output phase offset")
    cfg.input.end_frame = cfg.input.first_frame + 128 * cfg.pipeline.partitioning.window_size
    cfg.input.load_kind = "cpu_cached"
    cfg.outputs.export_hdf5 = cfg.outputs.export_graphs = cfg.outputs.export_perfetto = False
    cfg.steady_state = cfg.nsight.enabled = cfg.cooperative_fusion = True
    cfg.nsight.warmup_seconds, cfg.nsight.capture_seconds = 0.5, 1.0
    args.folder.mkdir(parents=True, exist_ok=False)
    (args.folder / "profile.json").write_text(cfg.model_dump_json(indent=2))
    names = ("spatial", "compact", "atomic")
    rates = {name: [] for name in names}
    fft2 = hnp.fft.fft2

    def run(name, action):
        cfg.pipeline.temporal_analysis.transform_order = "spatial_first" if name == "spatial" else "temporal_first"

        def transform(*args, **kwargs):
            kwargs["allow_atomic_sum"] = name == "atomic"
            return fft2(*args, **kwargs)

        with patch.object(hnp.fft, "fft2", transform):
            return action(cfg, name)

    with (args.folder / "measurements.jsonl").open("x") as results, (args.folder / "run.log").open("x") as log:
        def record(row):
            print(json.dumps(row), file=results, flush=True)

        with redirect_stdout(log):
            reference = run("spatial", validate)
            compact = run("compact", validate)
            atomic = run("atomic", validate)
            for name, actual in zip(names, (reference, compact, atomic)):
                record(dict(name=name, vs_spatial=differences(reference, actual)))
            record(dict(name="atomic", vs_compact=differences(compact, atomic)))
            for key, x in compact.items():
                np.testing.assert_allclose(atomic[key], x, rtol=2e-4, atol=1e-5 * np.abs(x).max())
            for i in range(args.rounds):
                for name in (names if i % 2 == 0 else reversed(names)):
                    row = run(name, measure)
                    rates[name].append(row["packets_s"])
                    record(row)
    summary = {k: median(v) for k, v in rates.items()}
    for name, rate in summary.items():
        print(f"{name:10} {rate:8.1f} packets/s  {rate*cfg.pipeline.partitioning.window_size:9.1f} frames/s  "
              f"{rate/summary['spatial']-1:+.2%}")


if __name__ == "__main__":
    main()
