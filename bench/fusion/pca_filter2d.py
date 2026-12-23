# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Compare two low-rank high-pass schedules with native and packed spatial FFTs.

Run python bench/fusion/pca_filter2d.py --width 512 --batch 4 --radius 3.
Each batch has B independent 32-frame U8 windows and K retained PCA columns.
Two resident slots rotate inputs, GPU bases, focus (1 mm apart) and outputs.
By default the input is seeded. --holo maps only the first 4+B windows.

All paths include Gram, Eigh, projection, unnormalized spatial filtering and
per-window Fresnel magnitude. They exclude transfers, queueing, phase correction,
focus updates and display. Low-rank schedules are research controls only.
They subtract the disk of rejected low frequencies using a real Fourier basis.
The joint schedule projects just the disk coefficients before reconstructing
the rejected signal and subtracting it inside the full temporal projection.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from math import prod
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from archive import DEFAULT, ROOT, digest, seal
from numpy_pca import op
import pca_chirp as pc
import pca_chirp_holovibes as hv
from run import bench_lock, ci_active, worker_log
from study import load_gpu

KERNELS = Path(__file__).with_name("pca_filter2d_kernels.cuh")
SCHEDULES = ("native", "packed-pair", "low-rank", "joint-low-rank")


def upload(gpu, a):
    a = np.asarray(a, dtype=np.float32)
    return gpu.upload(a.shape, "F32", a.tobytes())


def high_pass(h, w, radius):
    fy = np.rint(np.fft.fftfreq(h) * h)
    return fy[:, None] ** 2 + np.arange(w // 2 + 1) ** 2 >= radius**2


def low_rank(gpu, program, source, vectors, radius, start, k):
    b, planes, h, w = source.shape
    joint = vectors is not None
    n = b * planes
    frequencies = np.arange(1, radius)
    freq = np.r_[0, frequencies, frequencies]
    d = len(freq)

    def basis(length):
        phase = 2 * np.pi * frequencies[:, None] * np.arange(length) / length
        rows = np.vstack((np.ones(length), np.sqrt(2) * np.cos(phase), np.sqrt(2) * np.sin(phase)))
        return upload(gpu, rows / np.sqrt(length))

    ax, ay = basis(w), basis(h)
    disk = upload(gpu, freq[:, None] ** 2 + freq ** 2 < radius**2)
    sample = "unsigned char" if joint else "float"
    code = (f"using Sample = {sample};\n"
            f"constexpr int H={h}, W={w}, D={d}, N={n}, B={b}, K={k}, first={start};\n"
            + KERNELS.read_text(encoding="utf-8"))

    def step(stage, inputs, shape, threads=None):
        output = gpu.upload(shape, "F32", bytes(4 * prod(shape)))
        program.map_into(f"#define {stage}\n" + code, inputs, [output], threads or prod(shape))
        return output

    rows = step("ANALYZE_ROWS", [source, ax], (n, h, d), n * h * w // 8)
    bins = step("ANALYZE_COLUMNS", [rows, ay, disk], (n, d, d), n * d * d * 32)
    if joint:
        bins = step("PROJECT_BINS", [bins, vectors], (b * k, d, d))
    low = step("SYNTHESIZE_COLUMNS", [bins, ay], (b * k, h, d))
    if joint:
        return step("PROJECT_AND_SUBTRACT", [source, vectors, low, ax], (b, k, h, w), b * h * w)
    return step("SUBTRACT_LOW", [source, low, ax], (b, k, h, w))


def prepare(gpu, inputs, start, k, radius, schedule):
    first, second = inputs
    x = first["x"]
    b, _, h, w = x.shape
    program = gpu.Program()
    after, constants = [], {}
    if schedule == "native":
        after = [dict(name="filtered", kind="FusedFilter2D", inputs=["planes"],
                      settings=dict(r_inner=radius, s_inner=0, r_outer=1024, s_outer=1, normalize=False))]
    elif schedule == "packed-pair":
        constants["mask"] = upload(gpu, high_pass(h, w, radius))
        after = [op("freq", "fft.rfft2", "planes", axes=[-2, -1], norm="backward"),
                 op("weighted", "multiply", "freq", "mask"),
                 op("filtered", "fft.irfft2", "weighted", s=[h, w], axes=[-2, -1], norm="forward")]
    joint = schedule == "joint-low-rank"
    outputs, evidence = hv.compile_pca(program, x, start, k, not joint, after=after, constants=constants)
    stages = evidence["stages"]
    if schedule == "native" and not any(s["kind"] == "FusedFilter2D" for s in stages):
        raise RuntimeError("Missing native Filter2D")
    if schedule == "packed-pair" and not any(s.get("backend") == "cufft-rfft2-irfft2-load" for s in stages):
        raise RuntimeError("Packed FFT pair did not use the inverse callback")
    basis = outputs[0]
    if basis.dtype != "F32" or tuple(basis.shape) != (b, 32, 32):
        raise RuntimeError("Unexpected eigenvector descriptor")
    if joint:
        filtered = low_rank(gpu, program, x, basis, radius, start, k)
    elif schedule == "low-rank":
        filtered = low_rank(gpu, program, outputs[1], None, radius, start, k)
    else:
        filtered = outputs[1]
    magnitudes = hv.fresnel_magnitudes(program, filtered, first["lens"], evidence)
    if any(field.dtype != "F32" or tuple(field.shape) != (1, k, h, w) for field in magnitudes):
        raise RuntimeError("Unexpected magnitude descriptor")
    program.prepare()
    rings = [gpu.Ring(first[name], 2, second[name]) for name in ("x", "lens")]
    vectors = gpu.Ring(basis, 2)
    fields = [gpu.Ring(buf, 2) for buf in magnitudes]
    program.prepare_ring([*rings, vectors, *fields])
    return program, (vectors, fields), dict(kernels=program.kernel_count(), evidence=evidence,
                                          errors=[], samples_us=[])


def validate(slot, x, lens, outputs, rows, start, k, radius):
    basis = outputs["native"][0].download(slot)
    vectors = np.frombuffer(basis, "f4").reshape(len(x), 32, 32)
    for key, (buf, _) in outputs.items():
        if buf.download(slot) != basis:
            raise ValueError(f"{key} used a different GPU eigenbasis")
    mask = high_pass(*lens.shape, radius)
    audit = []
    for j, window in enumerate(x):
        projection, metrics = hv.projection_reference(window, vectors[j], start, k)
        audit.append(metrics)
        # Bound host memory by one window and four planes of complex FP64 scratch.
        for i in range(0, k, 4):
            tile = projection[i:i + 4]
            filtered = np.fft.irfft2(np.fft.rfft2(tile) * mask, s=lens.shape,
                                     axes=(-2, -1), norm="forward")
            tile[:] = np.abs(np.fft.fft2(filtered * lens))
        for key, (_, fields) in outputs.items():
            observed = np.frombuffer(fields[j].download(slot), "f4").reshape(projection.shape)
            rows[key]["errors"].append(pc.errors(observed, projection))
    return dict(x=hashlib.sha256(x).hexdigest(), basis=hashlib.sha256(basis).hexdigest(), audit=audit)


def measure(gpu, args, radius):
    t0 = monotonic()
    windows, focus, lenses, inputs = hv.resident_inputs(gpu, args)
    programs, outputs, rows = {}, {}, {}
    for schedule in SCHEDULES:
        programs[schedule], outputs[schedule], rows[schedule] = prepare(
            gpu, inputs, args.start, args.retained, radius, schedule)
    checks = [validate(i, x, lenses[i], outputs, rows, args.start, args.retained, radius)
              for i, x in enumerate(windows)]
    t1 = monotonic()
    hv.time_rotating(programs, rows, args.batch)
    return dict(width=args.width, height=pc.HEIGHT[args.width], B=args.batch, K=args.retained,
                start=args.start, radius=radius, axis_rank=2 * radius - 1, focus=focus, inputs=checks,
                results=rows, setup_validation_s=t1 - t0, timing_s=monotonic() - t1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-dir", type=Path, default=ROOT / "build/msvc-multi/bench/fusion/Release")
    parser.add_argument("--width", type=int, choices=pc.HEIGHT, default=512)
    parser.add_argument("--radius", type=int, choices=(3, 10), action="append", help="Repeatable, default both")
    parser.add_argument("--batch", type=int, choices=(1, 4), default=4)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--retained", type=int, default=16)
    parser.add_argument("--focus", type=float, default=.487)
    parser.add_argument("--holo", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 <= args.start < args.start + args.retained <= 32:
        parser.error("Expected a nonempty eigenvector range within [0,32)")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.output or DEFAULT / "v2/pca-filter2d" / f"{stamp}.json"
    with bench_lock(DEFAULT / "v2/benchmark.lock"):
        runner = Path.home() / "actions-runner"
        before = worker_log(runner)
        if ci_active():
            raise RuntimeError("Local CI is active")
        env = pc.environment(args.binary_dir, sys.modules[__name__])
        for source in ("bench/fusion/pca_chirp_holovibes.py", "bench/fusion/pca_filter2d_kernels.cuh",
                       "src/holotask/src/syncs/filter2d.cu", "src/numpy/fft.cu", "src/numpy/spectral.cu"):
            env["sources"][source] = digest(ROOT / source)
        gpu = load_gpu(args.binary_dir)
        runs = []
        for radius in args.radius or (3, 10):
            row = measure(gpu, args, radius)
            if ci_active() or worker_log(runner) != before:
                raise RuntimeError("Local CI overlapped measurement")
            runs.append(row)
            print(f"{row['height']}×{row['width']}, B={args.batch}, K={args.retained} "
                  f"[{args.start},{args.start + args.retained}), radius {radius}", flush=True)
            for name, result in row["results"].items():
                print(f"{name} {result['median_us']:.2f} µs per batch, "
                      f"{result['us_per_window']:.2f} µs per window", flush=True)
        seal(out, json.dumps(dict(environment=env, runs=runs), allow_nan=False, indent=2))
    print(out)


if __name__ == "__main__":
    main()
