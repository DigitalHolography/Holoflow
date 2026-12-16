# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Resident 512³ OCT comparison of the compiler, R2C and paired angular propagation."""
import argparse
from dataclasses import dataclass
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
from bidirectional import upload
from numpy_pca import op
from run import bench_lock, ci_active, identity, worker_log
import volume

sys.path.insert(0, str(volume.V1))
from conditions import time_programs
from study import load_gpu

N, K = 512, 257
SHAPE = (N, N, N)
SLICES = (slice(66, 83), slice(155, 172), slice(208, 225))
PITCH, WAVELENGTH, DISTANCE = 12e-6, 852e-9, 2e-3


def packets(path):
    with path.open("rb") as f:
        header = struct.unpack_from("<4sHHIIIQB", f.read(64))
        if header != (b"HOLO", 5, 8, N, N, 26*N, 26*N**3, 0):
            raise ValueError(f"Expected 26 complete uint8 OCT packets, got {header}")
    return np.memmap(path, np.uint8, "r", offset=64, shape=(26, *SHAPE))


def transfer():
    bins = np.fft.fftfreq(N, 1/N)
    r2 = bins[:, None]**2 + bins**2
    phase = (2*np.pi*DISTANCE/WAVELENGTH) * np.sqrt(1 - r2*(WAVELENGTH/(N*PITCH))**2)
    return np.exp(1j*phase) * ((r2 >= 40**2) & (r2 < 362**2))


def cut_graph(src):
    stages = []
    for axis, (name, interval) in enumerate(zip(("xy", "xz", "zy"), SLICES, strict=True)):
        slices = [{}, {}, {}]
        slices[axis] = dict(start=interval.start, stop=interval.stop)
        stages.append(op(name+"_slab", "slice", src, slices=slices))
        if axis:
            stages.append(op(name+"_copy", "copy", name+"_slab"))
        stages.append(dict(name=name, kind="Mean", inputs=[stages[-1]["name"]],
                           settings=dict(axis=[axis], keepdims=False)))
    stages += [op("transposed", "transpose", "zy", axes=[1, 0]),
               op("yz", "copy", "transposed"),
               op("packed", "concatenate", "xy", "xz", "yz", axis=0)]
    return stages


def compiler(program, source, lens, scope, hermitian=False):
    stages, inputs, required = [], dict(input=source), set()
    if scope != "spatial":
        overrides = {} if hermitian else dict(allow_hermitian=False)
        stages += [op("real", "astype", "input", target="F32", strategy="Real"),
                   op("temporal", "fft.fft", "real", axis=0, inverse=False, norm="backward", **overrides)]
        required.add("cufft-sensor-load")
    if scope != "temporal":
        inputs["transfer"] = lens
        src = "input" if scope == "spatial" else "temporal"
        stages += [op("spatial", "fft.fft2", src, axes=[-2, -1], inverse=False, norm="backward"),
                   op("weighted", "multiply", "spatial", "transfer"),
                   op("field", "fft.fft2", "weighted", axes=[-2, -1], inverse=True, norm="backward"),
                   op("magnitude", "abs", "field")]
        required.add("cufft2-load-store-callbacks")
    if scope == "complete":
        stages += cut_graph("magnitude")
    if hermitian and scope in ("complete", "volume"):
        required = {"cufft-hermitian-inverse"}
    out, evidence = program.compiled_graph(inputs, json.dumps(stages), True, set(inputs)-{"input"})
    info = json.loads(evidence)
    paths = {s.get("backend") for s in info["stages"]}
    if not required <= paths:
        raise RuntimeError(f"Missing compiler lowerings {required - paths}, observed {paths}")
    return out, info


@dataclass
class Case:
    name: str
    raw: np.ndarray
    spectrum: np.ndarray
    magnitude: np.ndarray

    def cuts(self):
        z, y, x = SLICES
        m = self.magnitude
        return np.stack((m[z].mean(0), m[:, y].mean(1), m[:, :, x].mean(2).T))


def reference(name, raw, lens, active=None):
    print("NumPy reference", name, flush=True)
    # Full double-precision transforms in native order. Bound temporary storage
    # by transforming rows, then groups of planes. The oracle never pairs bins.
    spectrum = np.zeros(SHAPE, np.complex64)
    magnitude = np.zeros(SHAPE, np.float64)
    if active is None:
        full = np.empty(SHAPE, np.complex128)
        for y in range(0, N, 16):
            a = raw[:, y:y+16].astype(np.float64)
            full[:, y:y+16] = np.fft.fft(a, axis=0)
        spectrum[:] = full
        for k in range(0, N, 8):
            f = np.fft.fft2(full[k:k+8])
            magnitude[k:k+8] = np.abs(np.fft.ifft2(f * lens))
    else:
        # Exactly periodic integer fixtures have exact zeros off these bins.
        period, bins = active
        f = np.fft.fft(raw[:period].astype(np.float64), axis=0) * (N//period)
        for j in bins:
            k = j * (N//period)
            spectrum[k] = f[j]
            magnitude[k] = np.abs(np.fft.ifft2(np.fft.fft2(f[j]) * lens))
    return Case(name, raw, spectrum, magnitude)


def fixtures(raw, lens):
    second = next(i for i in range(1, len(raw)) if not np.array_equal(raw[0], raw[i]))
    for i in (0, second):
        yield reference(f"window-{i}", raw[i], lens)
    rng = np.random.default_rng(814)
    yield reference("random", rng.integers(0, 256, SHAPE, np.uint8), lens)
    y, x = np.indices((N, N))
    # Spatially varying envelope makes the two propagation signs distinguishable.
    wave = (35 + 17*np.cos(2*np.pi*y/5)) * np.exp(2j*np.pi*(x/6 + y/7))
    a, b = np.rint(wave.real), np.rint(wave.imag)
    for name, frames, bins in [
            ("dc", [128+a], [0]), ("nyquist", [128+a, 128-a], [0, 1]),
            ("positive", [128+a, 128-b, 128-a, 128+b], [0, 1, 3]),
            ("negative", [128+a, 128+b, 128-a, 128-b], [0, 1, 3]),
            ("zero", [np.zeros((N, N))], [])]:
        packet = np.tile(np.asarray(frames, np.uint8), (N//len(frames), 1, 1))
        yield reference(name, packet, lens, (len(frames), bins))


def validate(actual, expected, tag):
    # Enforce the tolerance per plane. A bright DC bin cannot hide a shifted
    # negative bin. Empty spectral planes must be exactly zero.
    if actual.shape != expected.shape or not actual.size:
        raise ValueError(f"{tag} shape {actual.shape}, expected {expected.shape}")
    worst = 0.
    for k, (a, e) in enumerate(zip(actual, expected, strict=True)):
        if not e.any() and not a.any():
            continue
        error = np.abs(a - e)
        tolerance = 2e-4 * np.abs(e) + 1e-5 * np.max(np.abs(e))
        if not np.all(np.isfinite(error) & (error <= tolerance)):
            p = np.unravel_index(np.argmax(error - tolerance), error.shape)
            raise ValueError(f"{tag} plane {k} at {p}: {a[p]} vs {e[p]}, tolerance {tolerance[p]}")
        worst = max(worst, float(np.max(error / np.maximum(tolerance, 1e-30))))
    return worst


def prepare(gpu, label, scope, lens, cases, raw, baseline):
    print("Validating", scope, label, flush=True)
    start = time.perf_counter()
    depth = N if label in ("A", "auto") else K

    def source_for(case):
        return case.spectrum[:depth] if scope == "spatial" else case.raw

    def expected(case):
        if scope == "temporal":
            return case.spectrum[:depth]
        if scope == "complete":
            return case.cuts()
        return case.magnitude

    source = upload(gpu, source_for(cases[0]))
    program = gpu.Program()
    if label in ("A", "auto"):
        out, info = compiler(program, source, lens, scope, hermitian=label == "auto")
    else:
        cuts = json.dumps(cut_graph("input")) if scope == "complete" else ""
        native_scope = "complete" if scope == "volume" else scope
        out, details = program.oct_r2c(source, lens, native_scope, label == "C", cuts)
        info = json.loads(details)
    shape = expected(cases[0]).shape
    descriptor = (3*N, N) if scope == "complete" else shape
    if tuple(out.shape) != descriptor or out.dtype != ("CF32" if scope == "temporal" else "F32"):
        raise ValueError(f"{label} unexpected output {out.dtype} {out.shape}")
    program.prepare()
    info.update(compile_prepare_ms=1000*(time.perf_counter()-start), kernels=program.kernel_count(),
                input_bytes=source_for(cases[0]).nbytes, output_bytes=int(np.prod(shape)) *
                (8 if scope == "temporal" else 4))

    def replay(packet):
        source.overwrite(packet.ravel())
        program.sample(1)
        dtype = np.complex64 if scope == "temporal" else np.float32
        return np.frombuffer(out.download(), dtype).reshape(shape)

    errors, slots = {}, []
    for i, case in enumerate(cases):
        actual = replay(source_for(case))
        errors[case.name] = validate(actual, expected(case), f"{scope}/{label}/{case.name}")
        if i < 2:
            slots.append(actual)
    if scope == "complete":
        for i, packet in enumerate(raw):
            actual = replay(packet)
            if label == "A":
                if not np.isfinite(actual).all():
                    raise ValueError(f"Nonfinite baseline in window {i}")
                baseline.append(actual)
            else:
                errors[f"baseline-{i}"] = validate(actual, baseline[i], f"{label}/window-{i}")
        info["recorded_windows"] = len(raw)
    info["max_tolerance_fraction"] = errors
    if scope != "volume":
        if np.array_equal(*slots):
            raise ValueError("Indistinguishable reference slots")
        source.overwrite(source_for(cases[0]).ravel())
        bank = gpu.Ring(source, 2, upload(gpu, source_for(cases[1])))
        result = gpu.Ring(out, 2)
        program.prepare_ring([bank, result])
        for phase in ("prepared", "replayed"):
            if phase == "replayed":
                program.sample_mode(2, True, None)
            for i, ref in enumerate(slots):
                if not np.array_equal(np.frombuffer(result.download(i), ref.dtype), ref.ravel()):
                    raise ValueError(f"{label} stale or changed {phase} slot {i}")
        info["ring_slots_verified"] = len(slots)
    info["elapsed_seconds"] = time.perf_counter()-start
    return program, info


def measure(scope, programs):
    results = {m: {k: dict(status="validated", samples_us=[]) for k in programs}
               for m in ("rotating", "same")}
    start = time.perf_counter()
    while time.perf_counter() - start < 2:
        for mode in results:
            for program in programs.values():
                program.sample_mode(8, mode == "rotating", None)
    warmup = time.perf_counter() - start
    time_programs(programs, results, results.keys(), None)
    for mode, rows in results.items():
        for label, row in rows.items():
            samples = row["samples_us"]
            if len(samples) != 7 or not all(np.isfinite(s) and s > 0 for s in samples):
                raise RuntimeError(f"Invalid timing for {label} {row}")
            us = median(samples)
            row.update(median_us=us, volumes_s=1e6/us, frames_s=N*1e6/us, comparisons={})
            for ref in ("A", "B", "C", "auto"):
                if ref == label:
                    break
                if ref not in rows:
                    continue
                base = rows[ref]["samples_us"]
                wins = sum(x < y for x, y in zip(samples, base, strict=True))
                row["comparisons"][ref] = dict(speedup=median(base)/us, saved=1-us/median(base),
                                               wins=wins, meaningful=wins >= 6 and us <= .95*median(base))
        print(scope, mode, {k: round(v["median_us"], 2) for k, v in rows.items()}, flush=True)
    return dict(results=results, warmup_seconds=warmup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--binary-dir", type=Path, default=ROOT/"build/msvc-multi/bench/fusion/Release")
    parser.add_argument("--archive", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true", help="Run correctness gates without timing")
    parser.add_argument("--compare-hermitian", action="store_true",
                        help="Also validate and time the compiler's compact spectrum path")
    args = parser.parse_args()
    folder = args.archive/"v2/oct-r2c"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with bench_lock(args.archive/"v2/benchmark.lock"):
        start = time.perf_counter()
        runner = Path.home()/"actions-runner"
        before = worker_log(runner)

        def guard():
            if ci_active() or worker_log(runner) != before:
                raise RuntimeError("CI overlap, incomplete study")

        guard()
        env = identity(args.binary_dir, sys.modules[__name__])
        for name in ("bench/fusion_v2/oct_plans.hh", "bench/fusion_v2/oct.cu",
                     "bench/fusion_v2/bidirectional_plans.hh", "bench/fusion_v2/bidirectional.py",
                     "bench/fusion_v2/numpy_pca.py", "bench/fusion/CMakeLists.txt",
                     "src/numpy/optimizer.cc", "src/numpy/spectral.cu", "src/holonp/src/fft2.cu",
                     "src/numpy/region.hh", "src/numpy/hermitian.hh", "src/numpy/hermitian.cc",
                     "src/numpy/hermitian_fft.cu", "src/numpy/algebra.cc"):
            env["sources"][name] = digest(ROOT/name)
        raw = packets(args.recording)
        h = transfer()
        rev = (-np.arange(N)) % N
        if not np.array_equal(h, h[np.ix_(rev, rev)]):
            raise ValueError("Paired propagation requires an even transfer")
        print(folder, flush=True)
        manifest = dict(environment=env, input=args.recording.name, shape=raw.shape,
                        payload_sha256=hashlib.sha256(raw).hexdigest(), command=sys.argv,
                        pitch_m=PITCH, wavelength_m=WAVELENGTH, distance_m=DISTANCE,
                        fps=50000, radii=[40, 362], cuts_zyx=[[s.start, s.stop] for s in SLICES])
        seal(folder/"manifest.json", json.dumps(manifest, indent=2))
        cases = list(fixtures(raw, h))
        guard()
        gpu = load_gpu(args.binary_dir)
        lens = upload(gpu, h.astype(np.complex64))
        for scope in ("temporal", "spatial", "volume", "complete"):
            evidence, programs, baseline = {}, {}, []
            labels = list("AB" if scope == "temporal" else "ABC")
            if args.compare_hermitian and scope in ("volume", "complete"):
                labels.append("auto")
            for label in labels:
                guard()
                programs[label], evidence[label] = prepare(gpu, label, scope, lens, cases, raw, baseline)
            guard()
            data = dict(evidence=evidence)
            if scope != "volume" and not args.check:
                data.update(measure(scope, programs))
                guard()
            seal(folder/f"{scope}.json", json.dumps(data, indent=2))
            del programs
        seal(folder/"summary.json", json.dumps(dict(elapsed_seconds=time.perf_counter()-start)))
        print("Finished", folder, flush=True)


if __name__ == "__main__":
    main()
