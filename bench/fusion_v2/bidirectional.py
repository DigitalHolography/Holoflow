# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Fixed 32 x 320 x 512 temporal-first HoloDoppler comparison on resident CUDA graphs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import median
import struct
import sys
import time

import numpy as np

from archive import DEFAULT, ROOT, digest, seal
from numpy_pca import op
from run import bench_lock, ci_active, identity, worker_log
import volume

sys.path.insert(0, str(volume.V1))
from conditions import time_programs
from study import load_gpu


T, H, W = 32, 320, 512
BINS = np.r_[7:14, 19:26]
FREQ = np.fft.fftfreq(T, d=1 / 37000)[BINS]
MAPS = {3: ["M0+", "M1-", "M2+"], 4: ["M0+", "M0-", "M1+", "M1-"]}
METHODS = {f"B{i}": i for i in range(6)}
for schedule in range(12):
    layout = "paired" if schedule & 1 else "separate"
    rows = "parallel" if schedule & 2 else "serial"
    group = (0, 1, 4)[schedule // 4]
    label = "D3" if group else "D2" if schedule & 1 else "D1"
    METHODS[f"{label}-{layout}-{rows}-g{group}"] = 6 + schedule

Y, X = np.ogrid[-H // 2:H // 2, -W // 2:W // 2]
LENS = np.exp(1j * np.pi * ((X * 20e-6)**2 + (Y * 20e-6)**2) / (852e-9 * 0.49))


def weights(maps):
    if maps == 3:
        return (np.ones_like(FREQ), FREQ, FREQ**2)
    return (np.ones_like(FREQ), np.sign(FREQ), abs(FREQ), FREQ)


def packets(path, check):
    count = 3 if check else 72
    with path.open("rb") as f:
        magic, version, bits, w, h, frames, size, endian = struct.unpack_from("<4sHHIIIQB", f.read(64))
        if (magic, version, bits, w, h, size, endian) != (b"HOLO", 66, 8, W, H, frames * H * W, 0):
            raise ValueError("Expected 8-bit 512x320 HoloDoppler v66 recording")
        if frames < T * count:
            raise ValueError("Recording too short")
        raw = np.fromfile(f, np.uint8, count * T * H * W).reshape(count, T, H, W)
    if np.array_equal(raw[0], raw[2]):
        raise ValueError("Ring slots must have distinct inputs")
    return raw


def fixtures(raw):
    # Reuse the independent reference for duplicated camera packets, replay each packet on GPU.
    known = {}
    t = np.arange(T)[:, None, None]
    phase = 2*np.pi*(X/32 + Y/40)
    cases = {f"packet-{i}": a for i, a in enumerate(raw)}
    cases["random"] = np.random.default_rng(814).integers(0, 256, (T,H,W), dtype=np.uint8)
    for k in (7, -13):
        # Traveling waves distinguish the two signs after propagation. Out-of-band
        # tones on both edges and DC/Nyquist guard against a shifted selection.
        signal = 128 + 65*np.cos(2*np.pi*k*t/T + phase)
        for j in (6, 14, 16):
            signal += 15*np.cos(2*np.pi*j*t/T + phase/2)
        cases[f"tone-{k}"] = np.rint(signal).astype(np.uint8)
    cases["zero"] = np.zeros_like(raw[0])
    for name, a in cases.items():
        key = hashlib.sha256(a).digest()
        if key not in known:
            fields = np.fft.fft2(a * LENS)
            power = np.abs(np.fft.fft(fields, axis=0)[BINS])**2
            reference = {m: np.stack([(w[:, None, None]*power).sum(axis=0) for w in weights(m)])
                         for m in MAPS}
            spectrum = np.ascontiguousarray(np.fft.fft(a.astype(np.float64), axis=0), np.complex64)
            known[key] = spectrum, reference
        yield name, a, *known[key]


def upload(gpu, a):
    kind = {np.dtype(t): d for t, d in [(np.uint8,"U8"), (np.complex64,"CF32"), (np.float32,"F32")]}
    return gpu.upload(a.shape, kind[a.dtype], a.tobytes())


def compiler(gpu, program, source, lens, raw, maps, hermitian=False):
    # Keep the actual example compiler path as a separate observation. Packing
    # maps into one visible buffer uses an extra concatenate in this harness.
    inputs = dict(input=source, lens=lens)
    stages = []
    if raw:
        overrides = {} if hermitian else dict(allow_hermitian=False)
        if hermitian == "paired":
            overrides["pair_products"] = True
        stages += [op("converted", "astype", "input", target="F32", strategy="Real"),
                   op("temporal", "fft.fft", "converted", axis=0, inverse=False, norm="backward", **overrides)]
    src = "temporal" if raw else "input"
    stages += [op("positive", "slice", src, slices=[dict(start=7, stop=14), {}, {}]),
               op("negative", "slice", src, slices=[dict(start=19, stop=26), {}, {}]),
               op("selected", "concatenate", "positive", "negative", axis=0),
               op("weighted", "multiply", "selected", "lens"),
               op("field", "fft.fft2", "weighted", axes=[-2,-1], inverse=False, norm="backward"),
               op("mod", "abs", "field"), op("power", "square", "mod")]
    for j, w in enumerate(weights(maps)):
        x = "power"
        if j:
            inputs[f"w{j}"] = upload(gpu, w.astype(np.float32)[:, None, None])
            x = f"weighted{j}"
            stages.append(op(x, "multiply", "power", f"w{j}"))
        stages += [op(f"sum{j}", "sum", x, axis=[0], keepdims=False),
                   op(f"map{j}", "reshape", f"sum{j}", shape=[1,H,W], copy=False)]
    stages.append(op("packed", "concatenate", *(f"map{j}" for j in range(maps)), axis=0))
    out, evidence = program.compiled_graph(inputs, json.dumps(stages), True, set(inputs)-{"input"})
    info = json.loads(evidence)
    paths = [s.get("backend") for s in info["stages"]]
    required = {"cufft2-load-store-callbacks"}
    if raw:
        required.add("cufft-sensor-load")
    if hermitian:
        required = {"cufft-hermitian-paired" if hermitian == "paired" else "cufft-hermitian-load"}
    if maps == 3:
        required.add("cuda-weighted-sums")
    if not required.issubset(paths):
        raise RuntimeError(f"Unexpected compiler lowering {paths}")
    return out, info


def validate(data, expected, name):
    actual = np.frombuffer(data, np.complex64 if np.iscomplexobj(expected) else np.float32)
    actual = actual.reshape(expected.shape)
    error = np.abs(actual - expected)
    peak = np.max(np.abs(expected), axis=(-2,-1), keepdims=True)
    tolerance = 2e-4 * np.abs(expected) + 1e-5 * peak
    valid = error <= tolerance
    if np.iscomplexobj(expected):
        # Record all bins. Only bins consumed by the propagation are required.
        used = BINS[BINS < len(expected)]
        valid[~np.isin(np.arange(len(expected)), used)] = True
    valid &= np.isfinite(actual) & np.isfinite(expected)
    if not np.all(valid):
        index = np.unravel_index(np.argmax(np.where(valid, -np.inf, error - tolerance)), expected.shape)
        raise ValueError(f"{name} at {tuple(map(int,index))}: {actual[index]} vs {expected[index]}, "
                         f"tolerance {tolerance[index]}")
    return np.max(error / np.maximum(tolerance, 1e-30), axis=(-2,-1))


def cancellation(source, lens, program, output, maps, full):
    # A real impulse in bin 7 gives p=n=2^30. A quarter-period shift of
    # an imaginary impulse gives p-n=1 at x=1 for bin 13 (and -1 at x=3).
    spectrum = np.zeros((32 if full else 17,H,W), np.complex64)
    spectrum[7,0,0] = 32768
    spectrum[13,0,0] = 0.5
    spectrum[13,0,W//4] = 0.5j
    if full:
        spectrum[[25,19]] = spectrum[[7,13]].conj()
    source.overwrite(spectrum.ravel())
    lens.overwrite(np.ones(H*W, np.complex64))
    try:
        program.sample(1)
        result = np.frombuffer(output.download(), np.float32).reshape(maps,H,W)
        pattern = np.tile([0.,1.,0.,-1.], (H,W//4))
        np.testing.assert_array_equal(result[1 if maps == 3 else 3], 15031.25 * pattern)
        if maps == 4:
            np.testing.assert_array_equal(result[1], pattern)
    finally:
        lens.overwrite(LENS.astype(np.complex64).ravel())


def measure(gpu, cases, scope, maps, front, check, excluded, *, candidates=None):
    temporal = scope == "temporal"
    raw = scope != "spatial"
    lens = upload(gpu, LENS.astype(np.complex64))
    programs, evidence, failed = {}, {}, {}
    if candidates is None:
        candidates = ("cast", "r2c", "c2c") if temporal else (*METHODS, "compiler")
    for label in candidates:
        if label in excluded:
            failed[label] = "Excluded after prerequisite validation failure"
            continue
        start = time.perf_counter()
        program = gpu.Program()
        full = label in ("compiler", "B0", "c2c")
        depth = 32 if full else 17

        def inputs(case):
            return case[1] if raw else case[2][:depth]

        def expected(case):
            return case[2][:depth] if temporal else case[3][maps]

        a, b = inputs(cases[0]), inputs(cases[2])
        source = upload(gpu, a)
        try:
            if label in ("compiler", "auto", "paired"):
                if label != "compiler" and scope != "packet":
                    raise ValueError("Hermitian schedules require raw packets")
                out, info = compiler(gpu, program, source, lens, raw, maps,
                                     "paired" if label == "paired" else label == "auto")
            else:
                mode = label if temporal else ("c2c" if full else front) if raw else ""
                method = (0 if full else 1) if temporal else METHODS[label]
                out, meta = program.bidirectional(source, lens, mode, method, maps)
                info = json.loads(meta)
            if out.dtype != ("CF32" if temporal else "F32") or tuple(out.shape) != expected(cases[0]).shape:
                raise ValueError(f"{label} unexpected output {out.dtype} {out.shape}")
            program.prepare()
            info["compile_ms"] = 1000*(time.perf_counter() - start)
            info["kernel_count"] = program.kernel_count()
            evidence[label] = info
            if scope == "spatial":
                cancellation(source, lens, program, out, maps, full)
                info["cancellation"] = "passed"
            errors = []
            previous, last = None, None
            for case in cases:
                source.overwrite(inputs(case).ravel())
                program.sample(1)
                data = out.download()
                # For consecutive duplicates, reuse the check only after exact
                # byte comparison of the new GPU result against the previous one.
                ref = expected(case)
                if ref is previous and data == last:
                    errors.append(errors[-1])
                else:
                    errors.append(validate(data, ref, case[0]))
                previous, last = ref, data
            info["max_tolerance_fraction"] = np.max(errors, axis=0).tolist()
            if temporal:
                info["unused_bin_mismatches"] = {
                    case[0]: np.flatnonzero(err > 1).tolist()
                    for case, err in zip(cases, errors, strict=True) if np.any(err > 1)}
            info["validated_cases"] = len(errors)
            source.overwrite(a.ravel())
            slots = max(2, 1 + 2*gpu.target()["l2_bytes"] // (a.nbytes + len(data)))
            bank = gpu.Ring(source, slots, upload(gpu, b))
            result = gpu.Ring(out, slots)
            program.prepare_ring([bank, result])
            for phase in ("prepared", "replayed"):
                if phase == "replayed":
                    program.sample_mode(slots, True, None)
                for i in range(slots):
                    tag = f"{phase}-slot-{i}"
                    ratio = validate(result.download(i), expected(cases[2*(i%2)]), tag)
                    if temporal and np.any(ratio > 1):
                        info["unused_bin_mismatches"][tag] = np.flatnonzero(ratio > 1).tolist()
            info["ring_slots"] = slots
            programs[label] = program
        except (RuntimeError, ValueError, AssertionError) as error:
            failed[label] = str(error)[:1500]
            print(label, "failed", failed[label], flush=True)
    results = {m: {k: dict(status="validated", samples_us=[]) for k in programs}
               for m in ("rotating","same")}
    warmup_seconds = 0.0
    if not check:
        if ci_active():
            raise RuntimeError("CI active before timing")
        # Settle clocks after the host-heavy validation pass. Finish each
        # cycle so every validated graph receives the same number of launches.
        started = time.perf_counter()
        while programs and warmup_seconds < 2.0:
            for mode in results:
                for program in programs.values():
                    program.sample_mode(64, mode == "rotating", None)
            warmup_seconds = time.perf_counter() - started
        time_programs(programs, results, results.keys(), None)
        for mode, rows in results.items():
            for key, row in rows.items():
                samples = row["samples_us"]
                if len(samples) != 7 or not all(np.isfinite(s) and s > 0 for s in samples):
                    raise RuntimeError(f"Invalid timing for {key} {row}")
                row["median_us"] = median(samples)
                if "B0" in rows:
                    base = rows["B0"]["samples_us"]
                    row["baseline"] = "B0"
                    row["wins"] = sum(x < y for x, y in zip(samples, base, strict=True))
                    row["speedup"] = median(base) / median(samples)
                    row["saved"] = 1 - median(samples) / median(base)
                row["packets_s"] = 1e6 / median(samples)
                row["frames_s"] = T * row["packets_s"]
                if key in ("auto", "paired"):
                    row["comparisons"] = {}
                    for other, control in rows.items():
                        if key == other:
                            continue
                        base = control["samples_us"]
                        wins = sum(x < y for x, y in zip(samples, base, strict=True))
                        ratio = median(samples) / median(base)
                        row["comparisons"][other] = dict(speedup=1/ratio, saved=1-ratio, wins=wins,
                                                         meaningful=wins >= 6 and ratio <= 0.95)
            print(scope, maps, mode, {k: round(v["median_us"],2) for k,v in rows.items()}, flush=True)
    return dict(results=results, evidence=evidence, failed=failed, warmup_seconds=warmup_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--binary-dir", type=Path, default=ROOT / "build/msvc-multi/bench/fusion/Release")
    parser.add_argument("--archive", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true", help="Three packets plus fixtures, no timings")
    parser.add_argument("--compare-hermitian", action="store_true",
                        help="Also compare compiler load and paired products on three-map packets")
    args = parser.parse_args()
    folder = args.archive / "v2/bidirectional" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with bench_lock(args.archive / "v2/benchmark.lock"):
        start = time.perf_counter()
        runner = Path.home() / "actions-runner"
        before = worker_log(runner)
        if ci_active():
            raise RuntimeError("GPU busy with CI")
        env = identity(args.binary_dir, sys.modules[__name__])
        for path in [*Path(__file__).parent.glob("bidirectional*.cu"),
                     *Path(__file__).parent.glob("bidirectional*.hh"), volume.V1 / "CMakeLists.txt",
                     ROOT / "src/numpy/spectral.cu", ROOT / "src/numpy/optimizer.cc",
                     ROOT / "src/numpy/region.hh", ROOT / "src/numpy/algebra.cc",
                     ROOT / "src/numpy/hermitian.hh", ROOT / "src/numpy/hermitian.cc",
                     ROOT / "src/numpy/hermitian_fft.cu", ROOT / "src/holonp/src/fft2.cu",
                     volume.HERE / "numpy_pca.py"]:
            env["sources"][str(path.relative_to(ROOT))] = digest(path)
        gpu = load_gpu(args.binary_dir)
        raw = packets(args.recording, args.check)
        cases = list(fixtures(raw))
        manifest = dict(environment=env, input=args.recording.name, sha256=hashlib.sha256(raw).hexdigest(),
                        cases=[c[0] for c in cases], maps=MAPS, bins=BINS.tolist(), command=sys.argv,
                        check=args.check, shape=raw.shape)
        seal(folder / "manifest.json", json.dumps(manifest, indent=2))
        print(folder, flush=True)
        front, failed = "r2c", {}
        for scope,maps in [("temporal",0), ("spatial",3), ("spatial",4), ("packet",3), ("packet",4)]:
            label = f"{scope}-{maps}"
            print("Validating", label, flush=True)
            excluded = []
            if scope == "packet":
                excluded = failed.get(f"spatial-{maps}", []).copy()
                if "c2c" in failed.get("temporal-0", []):
                    excluded.append("B0")
            candidates = None
            if args.compare_hermitian and scope == "packet" and maps == 3:
                candidates = (*METHODS, "compiler", "auto", "paired")
            data = measure(gpu, cases, scope, maps, front, args.check, excluded, candidates=candidates)
            if ci_active() or worker_log(runner) != before:
                raise RuntimeError("CI overlap, incomplete study")
            seal(folder / f"{label}.json", json.dumps(data, indent=2))
            if data["failed"]:
                failed[label] = list(data["failed"])
            if scope == "temporal":
                rows = data["results"]["rotating"]
                if not rows.keys() & {"r2c", "cast"}:
                    raise RuntimeError("No validated R2C front end")
                front = min((k for k in ("r2c","cast") if k in rows),
                            key=lambda k: rows[k].get("median_us", 0))
        summary = dict(front=front, failed=failed, elapsed_seconds=time.perf_counter()-start)
        seal(folder / "summary.json", json.dumps(summary, indent=2))
        print(summary)
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
