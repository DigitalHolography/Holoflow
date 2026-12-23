# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Short, unprofiled graph substitutions for the fast PCA study only."""

import argparse
from contextlib import contextmanager, ExitStack, redirect_stdout
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h5py
import numpy as np

from nsys_pca import load
from holodoppler import pipeline
from holodoppler.runtime import recording, runner

hnp = recording.hf.numpy


@contextmanager
def variant(name):
    with ExitStack() as edits:
        if "lens" in name:
            exp, fft2 = hnp.exp, hnp.fft.fft2

            def scaled(x, *, node_id=None):
                result = exp(x, node_id=node_id)
                if node_id == "Qin":
                    result = result * (1 / math.sqrt(math.prod(result.shape)))
                return result

            def forward(x, *, norm, **kwargs):
                assert norm == "ortho"
                return fft2(x, norm="backward", **kwargs)

            edits.enter_context(patch.object(hnp, "exp", scaled))
            edits.enter_context(patch.object(hnp.fft, "fft2", forward))
        if "roll" in name:
            def shift(image):
                h, w = image.shape
                planes = image.reshape((1, h, w), copy=False)
                shifted = hnp.roll(planes, (h // 2, w // 2), (-2, -1))
                return shifted.reshape((h, w), copy=False)

            edits.enter_context(patch.object(hnp.fft, "fftshift", shift))
        if "no-copy" in name:
            average = pipeline.sliding_average_outputs

            def direct(group, settings, **kwargs):
                with patch.object(hnp, "copy", lambda planes: planes):
                    return average(group, settings, **kwargs)

            edits.enter_context(patch.object(pipeline, "sliding_average_outputs", direct))
        yield


def validate(cfg, name):
    finite = cfg.model_copy(deep=True)
    finite.steady_state = finite.nsight.enabled = False
    finite.input.end_frame = finite.input.first_frame + 72 * finite.pipeline.partitioning.window_size
    finite.outputs.export_hdf5 = True
    with TemporaryDirectory() as output, variant(name):
        finite.outputs.directory = output
        with h5py.File(runner.run(finite)) as f:
            return {key: f[key][:] for key in f}


def measure(cfg, name, *, observe=None):
    # Keep the runner's timing thread, warm-up, downloads and stop behavior.
    # Take snapshots in place of profiler calls so collection adds no overhead.
    snapshots = []
    capture = runner.nsight_capture

    @contextmanager
    def window(native, execution, config):
        if observe is not None:
            observe(execution)

        def mark():
            snapshots.append(execution.progress())
        with patch.object(native, "_profiler_start", mark), patch.object(native, "_profiler_stop", mark):
            with capture(native, execution, config) as future:
                yield future

    with variant(name), patch.object(runner, "nsight_capture", window):
        runner.run(cfg)
    first, last = snapshots
    seconds = last["timestamp_seconds"] - first["timestamp_seconds"]
    counts = {k: last["successful_emissions"][k] - n for k, n in first["successful_emissions"].items()}
    return dict(name=name, seconds=seconds, counts=counts, packets_s=counts["output_fps"] / seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--variants", nargs="+", choices=("lens", "roll", "no-copy"),
                        default=["lens", "roll", "no-copy"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--label", default="compare")
    args = parser.parse_args()
    cfg = load(args.folder / "standard/profile.yaml")
    cfg.outputs.export_graphs = False
    if cfg.pipeline.propagation.normalization == "backward" and "lens" in args.variants:
        print("Skipping lens scaling because the forward FFT is already unscaled.")
        args.variants.remove("lens")
    assert cfg.pipeline.temporal_analysis.method == "pca" and cfg.outputs.products == ["pca_sum", "pca_sum_ff"]
    with (args.folder / (args.label + ".jsonl")).open("x") as results:
        def record(row):
            print(json.dumps(row), file=results, flush=True)

        with (args.folder / (args.label + ".log")).open("w") as log, redirect_stdout(log):
            record(measure(cfg, "reference"))
            reference = validate(cfg, "base")
            valid = ["base"]
            for name in args.variants:
                try:
                    actual = validate(cfg, name)
                    assert actual.keys() == reference.keys()
                    errors = {}
                    for key, x in reference.items():
                        y = actual[key]
                        assert x.shape == y.shape and x.dtype == y.dtype and np.isfinite(y).all()
                        diff = np.abs(y - x)
                        tolerance = 2e-4 * np.abs(x) + 1e-5 * np.abs(x).max(axis=(1, 2), keepdims=True)
                        errors[key] = dict(relative_l2=float(np.linalg.norm(diff) / np.linalg.norm(x)),
                                           max_abs=float(diff.max()), outside=int((diff > tolerance).sum()))
                    # Preserve diagnostic timings even when validation rules out adoption.
                    record(dict(name=name, errors=errors, equivalent=all(e["outside"] == 0 for e in errors.values())))
                    valid.append(name)
                except (RuntimeError, ValueError, AssertionError) as err:
                    record(dict(name=name, rejected=str(err)))
            cfg.nsight.warmup_seconds, cfg.nsight.capture_seconds = 0.4, 0.9
            for i in range(args.rounds):
                for name in (valid if i % 2 == 0 else reversed(valid)):
                    record(measure(cfg, name))


if __name__ == "__main__":
    main()
