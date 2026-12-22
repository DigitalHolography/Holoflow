# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Sweep Gaussian widths on a reduced PCA plane using v2's resident replay protocol."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
import time

from archive import DEFAULT, ROOT, digest, seal
import numpy_flatfield as ff
from run import bench_lock, ci_active, identity, worker_log
import volume

SIGMAS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 35)
KEYS = ("decomposed", "spatial", "fft-reflect", "spatial-periodic", "fft-periodic", "graph-periodic")


def smooth_size(n):
    """Round up to a cuFFT length with prime factors 2, 3 and 5."""
    while True:
        rest = n
        for factor in (2, 3, 5):
            while rest % factor == 0:
                rest //= factor
        if rest == 1:
            return n
        n += 1


class Crossover:
    ID = "flatfield-crossover"
    INPUT_DTYPE, METADATA = ff.INPUT_DTYPE, dict(matrix_input=True)
    STAGES, GRAPH_INPUTS, CONSTANT_INPUTS = ff.STAGES, ff.GRAPH_INPUTS, ff.CONSTANT_INPUTS
    CANDIDATES = [dict(id=k, role="reference" if k == "decomposed" else "local") for k in KEYS]
    generate_frame = staticmethod(ff.generate_frame)
    python_reference = staticmethod(ff.python_reference)
    validation_reference = staticmethod(ff.validation_reference)

    def __init__(self, sigma):
        self.sigma = sigma
        self.radius = int(4 * sigma + 0.5)
        self.padded = tuple(smooth_size(n + 2 * self.radius) for n in ff.IMAGES[0])

    def prepare_inputs(self, shape):
        return ff.prepare_inputs(shape, self.sigma, self.padded)

    def local_candidate(self, program, image, params, key):
        if key != "graph-periodic":
            return ff.local_candidate(program, image, params, key, self.padded)
        # Match HoloDoppler's public real FFT path with a resident, pre-scaled mask.
        stages = [
            dict(name="spectrum", kind="RFFT2", inputs=["input"], settings=dict(axes=[-2, -1], norm="backward")),
            dict(name="filtered", kind="numpy.multiply", inputs=["spectrum", "mask"], settings={}),
            dict(name="background", kind="IRFFT2", inputs=["filtered"],
                 settings=dict(axes=[-2, -1], norm="forward", s=image.shape)),
            *ff.CORRECTION,
        ]
        out, info = program.compiled_graph(dict(input=image, mask=params["periodic"], zero=params["zero"]),
                                           json.dumps(stages), True, {"mask", "zero"})
        return out, json.loads(info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sigma", type=float, nargs="+", default=SIGMAS)
    parser.add_argument("--mode", choices=volume.MODES, default="rotating")
    parser.add_argument("--binary-dir", type=Path, default=ROOT / "build/msvc-multi/bench/fusion/Release")
    parser.add_argument("--archive", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if not all(0.125 <= s <= 39 for s in args.sigma):
        parser.error("Use sigma in [0.125, 39] for the 320 x 512 tiles")
    runner = Path.home() / "actions-runner"
    folder = args.archive / "v2/crossovers" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with bench_lock(args.archive / "v2/benchmark.lock"):
        env = identity(args.binary_dir, ff)
        env["sources"][str(Path(__file__).relative_to(ROOT))] = digest(Path(__file__))
        seal(folder / "manifest.json", json.dumps(dict(environment=env, seeds=volume.SEEDS,
             sigma_px=args.sigma, mode=args.mode, shape=ff.IMAGES[0], candidates=KEYS), indent=2))
        print(folder, flush=True)
        with (folder / "medians_us.csv").open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["sigma_px", "taps", "fft_height", "fft_width", *KEYS])
            for sigma in sorted(set(args.sigma)):
                exp = Crossover(sigma)
                while True:
                    while ci_active():
                        time.sleep(2)
                    before = worker_log(runner)
                    rows = volume.measure(exp, args.binary_dir, 1, *ff.IMAGES[0], args.mode)
                    if not ci_active() and worker_log(runner) == before:
                        break
                seal(folder / f"sigma-{sigma:g}.json", json.dumps(rows))
                times = {r["candidate"]: round(median(r["samples_us"]), 3) for r in rows}
                writer.writerow([sigma, 2 * exp.radius + 1, *exp.padded, *(times[k] for k in KEYS)])
                file.flush()
                print(sigma, times, flush=True)


if __name__ == "__main__":
    main()
