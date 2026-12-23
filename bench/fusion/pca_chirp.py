# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Compare projection through the unnormalized complex Fresnel spectrum.

Run `python bench/fusion/pca_chirp.py --width 512 --batch 4` after building
_fusion_gpu for the local GPU. Default inputs are deterministic U8 images
and orthogonal FP32 bases. For recordings pass --holo, --basis0, --basis1
and --focus in metres. Basis files contain four contiguous little-endian
FP32 matrices (32,32) with eigenvectors in columns for windows 0–3 and 4–7.
Batch one uses windows 0 and 4. The test only maps the first 256 U8 frames.
Use --start and --retained to select any contiguous range of eigenvectors
within [0,32). The default is [0,16). B counts 32-frame windows in a batch,
K counts retained modes and G counts modes computed together per row block.

Validate two rotating sets of input, basis, chirp and output buffers against
FP64 before seven interleaved rounds. Timing excludes eigensolving, chirp
generation, compilation, transfers, output reduction and display. The dx-split
control materializes the compiler's FP32 projection before the two cuFFTDx
transforms. The fused rows in dx-four and dx-eight share U8 samples across
four and eight modes respectively. Add --dx-single for one mode per block.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import struct
import sys

import numpy as np

from archive import DEFAULT, ROOT, digest, seal
from conditions import time_programs
from numpy_pca import op
from run import bench_lock, ci_active, identity, worker_log
from study import load_gpu

HEIGHT = {512: 320, 1024: 800}
PITCH = float(np.float32(20e-6))
WAVELENGTH = float(np.float32(852e-9))
WINDOW_TOL = 2e-5


def environment(binary_dir, experiment):
    env = identity(binary_dir, experiment)
    for folder, sources in (
        ("bench/fusion", ("pca_chirp.py", "pca_chirp_dx.hh", "pca_chirp_dx.cu", "numpy_pca.py")),
        ("src/numpy", ("project_fft.cu", "project_fft.hh", "optimizer.cc", "planner.cc", "u8_product.cu")),
    ):
        for name in sources:
            env["sources"][f"{folder}/{name}"] = digest(ROOT / folder / name)
    return env


def operands(args):
    h, w, b = HEIGHT[args.width], args.width, args.batch
    if args.holo:
        with args.holo.open("rb") as f:
            magic, _, bits, width, height, count = struct.unpack("<4sHHIII", f.read(20))
        if (magic, bits, height, width) != (b"HOLO", 8, h, w) or count < 256:
            raise ValueError("Expected a matching U8 recording with at least 256 frames")
        x = np.memmap(args.holo, dtype=np.uint8, offset=64, mode="r", shape=(8, 32, h, w))
        if any(p.stat().st_size != 4 * 32 * 32 * 4 for p in (args.basis0, args.basis1)):
            raise ValueError("Expected four 32x32 FP32 matrices per basis file")
        return [(x[i * 4:i * 4 + b], np.fromfile(path, "<f4").reshape(4, 32, 32)[:b])
                for i, path in enumerate((args.basis0, args.basis1))]
    rng = np.random.default_rng(17)
    return [(rng.integers(0, 256, (b, 32, h, w), dtype=np.uint8),
             np.ascontiguousarray(np.linalg.qr(rng.standard_normal((b, 32, 32)))[0], np.float32))
            for _ in range(2)]


def chirp(length, focus):
    coordinate = (np.arange(length, dtype=np.float64) - length / 2) * PITCH
    return np.exp((1j * math.pi / (WAVELENGTH * focus)) * coordinate**2)


def compiled(program, inputs, shape, retained, start=0):
    b, _, h, w = shape
    full = dict(start=None, stop=None, step=1)
    stages = [
        op("flat", "reshape", "x", shape=[b, 32, h * w], copy=False),
        op("ut", "transpose", "u", axes=[0, 2, 1]),
        dict(name="sel", kind="Slice", inputs=["ut"],
             settings=dict(slices=[full, dict(full, start=start, stop=start + retained), full])),
        op("xf", "astype", "flat", target="F32", strategy="Real"),
        op("proj", "matmul", "sel", "xf", allow_u8_rounding=True),
        op("planes", "reshape", "proj", shape=[b, retained, h, w], copy=False),
    ]
    required = {"cuda-u8-projection"}
    constants = set()
    if "lens" in inputs:
        constants.add("lens")
        required.add("cufft2-load-callback")
        stages.extend([
            op("prod", "multiply", "planes", "lens"),
            op("fft", "fft.fft2", "prod", axes=[-2, -1], inverse=False, norm="backward"),
        ])
    # Keep the split baseline even when the compiler can now join both stages.
    exports = [("fft", 0), ("planes", 0)] if constants else [("planes", 0)]
    outputs, raw = program.compiled_outputs(inputs, json.dumps(stages), exports,
                                            True, True, constants, joint=True)
    evidence = json.loads(raw)
    paths = {v.get("backend") for v in evidence["stages"]}
    if not required <= paths:
        raise RuntimeError(f"Unexpected compiler baseline {paths}")
    return outputs[0], evidence


def errors(actual, reference):
    delta = actual - reference
    norm = np.linalg.norm(reference)
    if not norm or not np.isfinite(norm) or not np.isfinite(delta).all():
        raise ValueError("Nonfinite spectrum or zero reference energy")
    l2 = float(np.linalg.norm(delta) / norm)
    peak = float(np.abs(delta).max() / np.abs(reference).max())
    if max(l2, peak) > WINDOW_TOL:
        raise ValueError(f"FP64 comparison failed, relative L2 {l2}, peak-normalized error {peak}")
    # Individual modes with near-zero energy can be dominated by temporal cancellation.
    by_mode = [float(np.linalg.norm(d) / n) if (n := np.linalg.norm(r)) else None
               for d, r in zip(delta, reference, strict=True)]
    return dict(relative_l2=l2, normalized_peak=peak, mode_relative_l2=by_mode)


def measure(gpu, args):
    windows = operands(args)
    b, _, h, w = shape = windows[0][0].shape
    focus = [float(np.float32(args.focus + i * .001)) for i in range(2)]
    if focus[0] == focus[1] or not all(math.isfinite(z) and z for z in focus):
        raise ValueError("Expected two distinct finite nonzero focus distances")
    if any(np.array_equal(first, second) for first, second in zip(*windows, strict=True)):
        raise ValueError("Validation requires distinct image and basis sets")

    def upload(a):
        dtype = {"uint8": "U8", "float32": "F32", "complex64": "CF32"}[a.dtype.name]
        return gpu.upload(a.shape, dtype, a.tobytes())

    inputs, lenses, hashes = [], [], []
    for (x, u), z in zip(windows, focus, strict=True):
        qx, qy = chirp(w, z), chirp(h, z)
        lens = qy[:, None] * qx
        lenses.append(lens)
        hashes.append(dict(x=hashlib.sha256(x).hexdigest(), basis=hashlib.sha256(u).hexdigest()))
        inputs.append(dict(x=upload(x), u=upload(u), lens=upload(lens.astype("c8")),
                           qx=upload(qx.astype("c8")), qy=upload(qy.astype("c8"))))
    programs, results, outputs, evidence = {}, {}, {}, {}
    start, retained = args.start, args.retained
    out_shape = (b, retained, h, w)
    schedules = [("compiler", None), ("dx-split", 2), ("dx-four", 1), ("dx-eight", 3)]
    if args.dx_single:
        schedules.append(("dx-single", 0))
    for key, strategy in schedules:
        program = gpu.Program()
        names = ("x", "u", "lens") if strategy is None else ("x", "u", "qx", "qy")
        params = {name: inputs[0][name] for name in names}
        if strategy is None:
            out, evidence[key] = compiled(program, params, shape, retained, start)
        elif strategy == 2:
            source = dict(x=params["x"], u=params["u"])
            planes, evidence[key] = compiled(program, source, shape, retained, start)
            out = program.pca_chirp(planes, None, params["qx"], params["qy"], strategy, retained, start)
        else:
            out = program.pca_chirp(*params.values(), strategy, retained, start)
        if tuple(out.shape) != out_shape or out.dtype != "CF32":
            raise RuntimeError(f"Unexpected {key} output descriptor")
        program.prepare()
        kernels = program.kernel_count()
        if strategy in (0, 1, 3) and kernels != 2:
            raise RuntimeError(f"Expected two kernel nodes for {key}, got {kernels}")
        rings = [gpu.Ring(buf, 2, inputs[1][name]) for name, buf in params.items()]
        outputs[key] = gpu.Ring(out, 2)
        program.prepare_ring([*rings, outputs[key]])
        programs[key] = program
        group = {0: 1, 1: 4, 3: 8}.get(strategy)
        results[key] = dict(kernel_count=kernels, modes_per_block=group, errors=[], samples_us=[])

    for i, (x, u) in enumerate(windows):
        observed = {k: np.frombuffer(buf.download(i), "c8").reshape(out_shape)
                    for k, buf in outputs.items()}
        for j in range(b):
            basis = u[j].T[start:start + retained].astype("f8")
            proj = basis @ x[j].reshape(32, -1).astype("f8")
            reference = np.fft.fft2(proj.reshape(retained, h, w) * lenses[i])
            for key, field in observed.items():
                results[key]["errors"].append(errors(field[j], reference))
            del proj, reference
        del observed, field
    for row in results.values():
        row["status"] = "validated"
    time_programs(programs, {"rotating": results}, ["rotating"], None)
    for key, row in results.items():
        times = row["samples_us"]
        if len(times) != 7 or not all(math.isfinite(v) and v > 0 for v in times):
            raise RuntimeError(f"Incomplete timing for {key}, {row.get('reason')}")
        row["median_us"] = median(times)
    return dict(shape=shape, start=start, retained=retained, focus=focus, inputs=hashes,
                compiler=evidence, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-dir", type=Path, default=ROOT / "build/msvc-multi/bench/fusion/Release")
    parser.add_argument("--width", type=int, choices=HEIGHT, default=512)
    parser.add_argument("--batch", type=int, choices=(1, 4), default=4)
    parser.add_argument("--start", type=int, default=0, help="First eigenvector index, zero based")
    parser.add_argument("--retained", type=int, default=16, help="Number of consecutive modes")
    parser.add_argument("--dx-single", action="store_true", help="Also time one mode per block")
    parser.add_argument("--focus", type=float, default=.487)
    for name in ("holo", "basis0", "basis1", "output"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if not 0 <= args.start < args.start + args.retained <= 32:
        parser.error("Expected a nonempty eigenvector range within [0,32)")
    if sum(bool(p) for p in (args.holo, args.basis0, args.basis1)) not in (0, 3):
        parser.error("Provide --holo, --basis0 and --basis1 together")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.output or DEFAULT / "v2/pca-chirp" / f"{stamp}.json"
    with bench_lock(DEFAULT / "v2/benchmark.lock"):
        runner = Path.home() / "actions-runner"
        before = worker_log(runner)
        if ci_active():
            raise RuntimeError("Local CI is active")
        env = environment(args.binary_dir, sys.modules[__name__])
        data = measure(load_gpu(args.binary_dir), args)
        if ci_active() or worker_log(runner) != before:
            raise RuntimeError("Local CI overlapped measurement")
        seal(out, json.dumps(dict(environment=env, **data), allow_nan=False, indent=2))
    print(f"B={args.batch} windows per batch, K={args.retained} retained modes "
          f"[{args.start},{args.start + args.retained}), G=modes per fused row block")
    for key, row in data["results"].items():
        group = f" G={row['modes_per_block']}" if row["modes_per_block"] else ""
        print(f"{key}{group} {row['median_us']:.2f} µs per batch")
    print(out)


if __name__ == "__main__":
    main()
