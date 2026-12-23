# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Compare resident FP32 Holovibes PCA through Fresnel magnitude with cuFFTDx.

Run python bench/fusion/pca_chirp_holovibes.py --width 512 --batch 4 --start 1
--retained 7 after building _fusion_gpu. B counts 32-frame windows per batch,
K counts retained eigenvectors, G counts modes per fused cuFFTDx row block.
Supply --holo for a U8 recording and --focus in metres. Otherwise use seeded
random bytes. The two slots use windows 0 and 4 onwards and foci 1 mm apart.

Both paths include Gram and Eigh. Holovibes projects to FP32 then propagates
each window with cuFFT load and store callbacks. The alternatives combine
projection and row FFT, then compute the column FFT and magnitude. The FP64
reference uses the checked GPU basis to avoid eigenvector ambiguity. Timings
exclude transfers, chirp creation, queues, mean reduction and display.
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
from time import monotonic

import numpy as np

from archive import DEFAULT, ROOT, seal
from conditions import time_programs
from numpy_pca import op
import pca_chirp as pc
from run import bench_lock, ci_active, worker_log
from study import load_gpu


def recordings(args):
    b, w, h = args.batch, args.width, pc.HEIGHT[args.width]
    if not args.holo:
        rng = np.random.default_rng(17)
        return [rng.integers(0, 256, (b, 32, h, w), dtype=np.uint8) for _ in range(2)]
    with args.holo.open("rb") as f:
        magic, _, bits, width, height, count = struct.unpack("<4sHHIII", f.read(20))
    if (magic, bits, width, height) != (b"HOLO", 8, w, h) or count < (4 + b) * 32:
        raise ValueError("Expected a matching U8 recording with enough frames for both slots")
    x = np.memmap(args.holo, dtype=np.uint8, offset=64, mode="r", shape=(4 + b, 32, h, w))
    return [x[:b], x[4:]]


def compile_pca(program, x, start, k, project, *, after=(), constants=None):
    b, _, h, w = x.shape
    steps = [
        op("flat", "reshape", "x", shape=[b, 32, h * w], copy=False),
        op("gx", "astype", "flat", target="F32", strategy="Real"),
        op("gt", "transpose", "gx", axes=[0, 2, 1]),
        op("cov", "matmul", "gx", "gt", allow_u8_rounding=True),
        dict(name="eig", kind="Eigh", inputs=["cov"], settings=dict(uplo="U")),
    ]
    exports = [("eig", 1)]
    required = {("cuda-u8-gram", "wide integer")}
    if project:
        full = dict(start=None, stop=None, step=1)
        steps.extend([
            dict(op("ut", "transpose", "eig", axes=[0, 2, 1]), source_ports=[1]),
            dict(name="sel", kind="Slice", inputs=["ut"],
                 settings=dict(slices=[full, dict(full, start=start, stop=start + k), full])),
            op("xf", "astype", "flat", target="F32", strategy="Real"),
            op("project", "matmul", "sel", "xf", allow_u8_rounding=True),
            op("planes", "reshape", "project", shape=[b, k, h, w], copy=False),
        ])
        exports.append(("planes", 0))
        required.add(("cuda-u8-projection", "FP32 FMA"))
    if after:
        if not project:
            raise ValueError("Additional plane operations require the projection")
        steps.extend(after)
        exports[-1] = (after[-1]["name"], 0)
    constants = constants or {}
    outputs, raw = program.compiled_outputs({"x": x, **constants}, json.dumps(steps), exports,
                                            True, True, set(constants), joint=True)
    evidence = json.loads(raw)
    stages = evidence["stages"]
    paths = {(s.get("backend"), s.get("algorithm")) for s in stages}
    if not required <= paths or not any(s["kind"] == "Eigh" for s in stages):
        raise RuntimeError(f"Unexpected PCA execution paths {paths}")
    return outputs, evidence


def fresnel_magnitudes(program, planes, lens, evidence):
    """Run the same load and store callbacks on each window of a plane batch."""
    recipe = dict(host="FFT2", anchor=1, absorbed=["weighted", "spectrum", "magnitude"], exports=[2],
                  stages=[dict(kind="Multiply", settings={}, side_port=1),
                          dict(kind="FFT2", settings=dict(axes=[-2, -1], inverse=False, norm="backward")),
                          dict(kind="Abs", settings={})])
    magnitudes = []
    evidence["propagation"] = []
    for i in range(planes.shape[0]):
        (out,) = program.host(json.dumps(recipe), [planes, lens], window=i)
        if program.observed_host != "cufft2-load-store-callbacks":
            raise RuntimeError(f"Unexpected FFT host {program.observed_host}")
        evidence["propagation"].append(program.observed_host)
        magnitudes.append(out)
    return magnitudes


def prepare(gpu, inputs, start, k, group):
    a = inputs[0]
    b, _, h, w = a["x"].shape
    p = gpu.Program()
    outputs, evidence = compile_pca(p, a["x"], start, k, group is None)
    basis = outputs[0]
    if basis.dtype != "F32" or tuple(basis.shape) != (b, 32, 32):
        raise RuntimeError("Unexpected eigenvector descriptor")
    if group is None:
        names = ("x", "lens")
        magnitudes = fresnel_magnitudes(p, outputs[1], a["lens"], evidence)
    else:
        names = ("x", "qx", "qy")
        strategy = {1: 0, 4: 1, 8: 3}[group]
        magnitudes = [p.pca_chirp(a["x"], basis, a["qx"], a["qy"], strategy, k, start, True)]
    expected = (1 if group is None else b, k, h, w)
    if any(o.dtype != "F32" or tuple(o.shape) != expected for o in magnitudes):
        raise RuntimeError("Unexpected magnitude descriptor")
    p.prepare()
    row = dict(G=group, kernels=p.kernel_count(), evidence=evidence, errors=[], samples_us=[])
    rings = [gpu.Ring(a[key], 2, inputs[1][key]) for key in names]
    # Rotate every PCA export, including the planes used by the per-window host.
    rings.extend(gpu.Ring(buf, 2) for buf in outputs)
    fields = [gpu.Ring(buf, 2) for buf in magnitudes]
    p.prepare_ring([*rings, *fields])
    return p, (rings[len(names)], fields), row


def projection_reference(window, basis, start, k):
    x = window.reshape(32, -1).astype("f8")
    gram = x @ x.T
    u = basis.astype("f8")
    values = np.diag(u.T @ gram @ u)
    residual = np.linalg.norm(gram @ u - u * values) / np.linalg.norm(gram)
    orth = np.linalg.norm(u.T @ u - np.eye(32))
    if not (residual < 2e-5 and orth < 2e-5):
        raise ValueError(f"Invalid GPU basis, residual {residual}, orthogonality error {orth}")
    projection = u.T[start:start + k] @ x
    return projection.reshape(k, *window.shape[-2:]), dict(residual=float(residual), orthogonality=float(orth))


def reference(window, basis, lens, start, k):
    projection, audit = projection_reference(window, basis, start, k)
    return np.abs(np.fft.fft2(projection * lens)), audit


def validate(slot, x, lens, outputs, rows, start, k):
    basis = outputs["Holovibes"][0].download(slot)
    u = np.frombuffer(basis, "f4").reshape(len(x), 32, 32)
    observed = {}
    for key, (vectors, fields) in outputs.items():
        if vectors.download(slot) != basis:
            raise ValueError(f"{key} used a different GPU eigenbasis")
        payload = b"".join(buf.download(slot) for buf in fields)
        observed[key] = np.frombuffer(payload, "f4").reshape(len(x), k, *lens.shape)
    if not all(np.array_equal(observed["G1"], observed[key]) for key in ("G4", "G8")):
        raise ValueError("Fused row group sizes produced different magnitudes")
    audit = []
    for j, window in enumerate(x):
        field, metrics = reference(window, u[j], lens, start, k)
        audit.append(metrics)
        for key, data in observed.items():
            rows[key]["errors"].append(pc.errors(data[j], field))
        del field
    return dict(x=hashlib.sha256(x).hexdigest(), basis=hashlib.sha256(basis).hexdigest(), audit=audit)


def resident_inputs(gpu, args):
    windows = recordings(args)
    if np.array_equal(*windows):
        raise ValueError("Validation requires distinct image sets")
    b, _, h, w = windows[0].shape
    focus = [float(np.float32(args.focus + i * .001)) for i in range(2)]
    if focus[0] == focus[1] or not all(math.isfinite(z) and z for z in focus):
        raise ValueError("Expected two distinct finite nonzero focus distances")

    def upload(a):
        return gpu.upload(a.shape, "CF32", a.astype("c8").tobytes())

    inputs, lenses = [], []
    for x, z in zip(windows, focus, strict=True):
        qx, qy = pc.chirp(w, z), pc.chirp(h, z)
        lenses.append(qy[:, None] * qx)
        inputs.append(dict(x=gpu.upload(x.shape, "U8", x.tobytes()), lens=upload(lenses[-1]),
                           qx=upload(qx), qy=upload(qy)))
    return windows, focus, lenses, inputs


def time_rotating(programs, rows, batch):
    for key, program in programs.items():
        rows[key]["status"] = "validated"
        program.sample_mode(8, True, None)
    time_programs(programs, {"rotating": rows}, ["rotating"], None)
    for key, row in rows.items():
        samples = row["samples_us"]
        if len(samples) != 7 or not all(math.isfinite(t) and t > 0 for t in samples):
            raise RuntimeError(f"Incomplete timing for {key}, {row.get('reason')}")
        row["median_us"] = median(samples)
        row["us_per_window"] = row["median_us"] / batch


def measure(gpu, args):
    t0 = monotonic()
    windows, focus, lenses, inputs = resident_inputs(gpu, args)
    b, _, h, w = windows[0].shape
    programs, outputs, rows = {}, {}, {}
    for group in (None, 1, 4, 8):
        key = "Holovibes" if group is None else f"G{group}"
        programs[key], outputs[key], rows[key] = prepare(gpu, inputs, args.start, args.retained, group)
    checks = [validate(i, x, lenses[i], outputs, rows, args.start, args.retained)
              for i, x in enumerate(windows)]
    t1 = monotonic()
    time_rotating(programs, rows, b)
    return dict(width=w, height=h, B=b, K=args.retained, start=args.start, focus=focus,
                inputs=checks, results=rows, setup_validation_s=t1 - t0, timing_s=monotonic() - t1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-dir", type=Path, default=ROOT / "build/msvc-multi/bench/fusion/Release")
    parser.add_argument("--width", type=int, choices=pc.HEIGHT, default=512)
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
    out = args.output or DEFAULT / "v2/pca-chirp-holovibes" / f"{stamp}.json"
    with bench_lock(DEFAULT / "v2/benchmark.lock"):
        runner = Path.home() / "actions-runner"
        before = worker_log(runner)
        if ci_active():
            raise RuntimeError("Local CI is active")
        env = pc.environment(args.binary_dir, sys.modules[__name__])
        data = measure(load_gpu(args.binary_dir), args)
        if ci_active() or worker_log(runner) != before:
            raise RuntimeError("Local CI overlapped measurement")
        seal(out, json.dumps(dict(environment=env, **data), allow_nan=False, indent=2))
    print(f"B={args.batch} windows per batch, K={args.retained} retained modes "
          f"[{args.start},{args.start + args.retained}), G=modes per fused row block")
    for key, row in data["results"].items():
        print(f"{key} {row['median_us']:.2f} µs per batch, {row['us_per_window']:.2f} µs per window")
    print(out)


if __name__ == "__main__":
    main()
