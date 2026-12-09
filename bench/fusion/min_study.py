# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Resident GPU scheduling study for a single Min operation."""
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations
import json
from math import ceil, prod
from pathlib import Path
import random
import subprocess

import numpy as np

from conditions import calibrate
from study import load_gpu

TYPES = {"U8": "u1", "U16": "u2", "F32": "f4", "CF32": "c8"}
CAMERA = (32, 320, 512)


@dataclass(frozen=True)
class Fixture:
    experiment: str
    shape: tuple
    axes: tuple
    layout: str = "packed"

    def storage(self, item):
        strides = [prod(self.shape[i + 1:]) for i in range(len(self.shape))]
        offset = int(self.layout == "offset")
        if self.layout == "step2":
            strides = [2 * s for s in strides]
        if self.layout == "padded":
            strides = [(self.shape[2] + 17) * self.shape[1], self.shape[2] + 17, 1]
        if self.layout == "swapped":
            strides = [strides[0], 1, self.shape[1]]
        size = offset + 1 + sum((n - 1) * s for n, s in zip(self.shape, strides))
        return [s * item for s in strides], offset * item, size

    @property
    def length(self):
        return prod(self.shape[i] for i in self.axes)

    def schedules(self, item):
        strides, _, _ = self.storage(item)
        red = [(strides[i], self.shape[i]) for i in self.axes if self.shape[i] > 1]
        remaining = [(s, n) for i, (s, n) in enumerate(zip(strides, self.shape))
                     if i not in self.axes and n > 1]

        def compact(dims, step):
            for stride, extent in reversed(dims):
                if stride != step:
                    return False
                step *= extent
            return True

        outputs = prod(self.shape) // self.length
        names = ["factory", "iterator"]
        if outputs == 1 and compact(sorted(red, reverse=True), item):
            names.append("device")
        if outputs > 1 and compact(red, item):
            names.append("segmented" if compact(remaining, self.length * item) else "offsets")
        if outputs > 1:
            names.append("adjacent")
        if self.length > 4096:
            names.append("split")
        return names


def fixtures(item, l2):
    rows = [Fixture("global", (n,), (0,)) for n in
            (1, 31, 257, 4096, 39664, 1 << 20, l2 // item, 4 * l2 // item)]
    for shape in ((16, 37, 67), CAMERA):
        for count in (1, 2, 3):
            rows.extend(Fixture("axes", shape, axes) for axes in combinations(range(3), count))
    for outputs in (2, 8, 32, 256, 4096, 32768):
        length = (1 << 20) // outputs
        rows.extend([Fixture("segments", (outputs, length), (1,)),
                     Fixture("segments", (length, outputs), (0,))])
    for layout in ("padded", "step2", "swapped", "offset"):
        rows.extend(Fixture("strides", CAMERA, axes, layout) for axes in ((0,), (2,), (0, 2), (0, 1, 2)))
    assert len(set(rows)) == 50
    return rows


def input_data(f, dtype, seed):
    """Disjoint value ranges make a stale second replay fail even for U8 global minima."""
    dt = np.dtype(TYPES[dtype])
    strides, offset, size = f.storage(dt.itemsize)
    data = np.full(size, -np.inf if dt.kind in "fc" else 0, dtype=dt)
    view = np.ndarray(f.shape, dt, data, offset, strides)
    rng = np.random.default_rng(seed)
    for start in range(0, view.size, 1 << 20):
        end = min(start + (1 << 20), view.size)
        vals = rng.integers(20 + seed * 100, 100 + seed * 100, end-start, dtype=np.uint8)
        if dt.kind in "fc":
            vals = vals.astype("f4") - 50
        if dt.kind == "c":
            vals = vals + 1j * rng.integers(-100, 100, end-start, dtype=np.int16)
        view.flat[start:end] = vals
    kept = [d for d in range(len(f.shape)) if d not in f.axes]
    outputs = prod(f.shape[d] for d in kept)
    coords = [None] * len(f.shape)
    for dims, indices in ((kept, np.arange(outputs)), (f.axes, rng.integers(f.length, size=outputs))):
        if dims:
            for d, component in zip(dims, np.unravel_index(indices, tuple(f.shape[d] for d in dims))):
                coords[d] = component
    # Distinct winners per slice expose both a wrong axis and accidental reads of padding.
    winners = 1 + np.arange(outputs) % 17 + 100 * seed
    view[tuple(coords)] = winners - 50 if dt.kind in "fc" else winners
    return data, np.min(view, axis=f.axes)


def check(buffer, expected, raw=None):
    if np.dtype(TYPES[buffer.dtype]) != expected.dtype:
        raise ValueError(f"Expected {expected.dtype}, received {buffer.dtype}")
    got = np.frombuffer(buffer.download() if raw is None else raw, expected.dtype).reshape(buffer.shape)
    np.testing.assert_array_equal(got, expected, strict=True)


def timed(programs, modes, sweep, seed):
    rng = random.Random(seed)
    jobs = [(name, mode) for name in programs for mode in modes]
    samples = {mode: {name: [] for name in programs} for mode in modes}
    repetitions = {mode: {} for mode in modes}
    for name, mode in jobs:
        work, pre = programs[name].sample_mode(2, mode == "rotating", sweep if mode == "evicted" else None)
        repetitions[mode][name] = max(1, min(1024, ceil(2 / max(work + pre, 0.001))))
    for _ in range(7):
        rng.shuffle(jobs)
        for name, mode in jobs:
            n = repetitions[mode][name]
            work, _ = programs[name].sample_mode(n, mode == "rotating", sweep if mode == "evicted" else None)
            samples[mode][name].append(work * 1000 / n)
    return samples, repetitions


def measure(gpu, f, dtype, sweep, l2, seed):
    dt = np.dtype(TYPES[dtype])
    strides, offset, size = f.storage(dt.itemsize)
    data, expected = input_data(f, dtype, 0)
    backing = gpu.upload([size], dtype, data.tobytes())
    del data
    programs, outputs, scratch = {}, {}, {}
    for name in f.schedules(dt.itemsize):
        p = gpu.Program()
        out, scratch[name] = p.min_schedule(backing, f.shape, strides, offset, f.axes, False, name)
        p.prepare()
        check(out, expected)
        outputs[name], programs[name] = out, p
    data, second = input_data(f, dtype, 1)
    backing.overwrite(data)
    del data
    for name, p in programs.items():
        p.sample_mode(1, False, None)
        check(outputs[name], second)
    modes = ["same", "evicted"]
    slots = 0
    if f.experiment == "axes" and f.shape == CAMERA:
        modes.append("rotating")
        data, _ = input_data(f, dtype, 0)
        alternate = gpu.upload([size], dtype, data.tobytes())
        slots = max(2, 1 + (2 * l2) // (data.nbytes + expected.nbytes))
        inputs = gpu.Ring(backing, slots, alternate)
        for name, p in programs.items():
            out = outputs[name]
            ring = gpu.Ring(out, slots)
            p.prepare_ring([inputs, ring])
            check(out, expected, ring.download(1))
            check(out, second, ring.download(0))
    samples, repeats = timed(programs, modes, sweep, seed)
    return dict(**asdict(f), dtype=dtype, strides=strides, offset=offset, elements=prod(f.shape),
                length=f.length, outputs=expected.size, bytes=prod(f.shape)*dt.itemsize + expected.nbytes,
                backing_bytes=size*dt.itemsize, scratch=scratch, samples=samples, repetitions=repeats,
                ring_slots=slots, factory_kernel="private factory dispatch")


def correctness(gpu, dtypes=TYPES):
    evidence = []
    for dtype in dtypes:
        dt = np.dtype(TYPES[dtype])
        # Include first/last winners, ties and a split boundary within each row.
        x = np.full((2, 1, 4101), 8, dtype=dt)
        x[0, 0, 0] = 2
        x[1, 0, -1] = 1
        x[0, 0, -3] = 2
        if dt.kind == "c":
            x[0, 0, 0] += 3j
            x[0, 0, -3] -= 2j
        buf = gpu.upload([x.size], dtype, x.tobytes())
        for axes in ((2,), (0, 1, 2)):
            for name in Fixture("test", x.shape, axes).schedules(dt.itemsize):
                p = gpu.Program()
                out, _ = p.min_schedule(buf, x.shape, x.strides, 0, [a-3 for a in axes], True, name)
                p.prepare()
                check(out, np.min(x, axis=axes, keepdims=True))
        if dt.kind not in "fc":
            continue
        pairs = [[np.inf, np.inf], [-np.inf, 1], [np.nan, 2], [2, np.nan],
                 [np.nan, np.nan], [0., -0.], [-0., 0.]]
        if dt.kind == "c":
            pairs += [[complex(-0., 2), complex(0., -3)], [complex(1, np.nan), complex(1, -3)]]
        def bits(a):
            return np.ascontiguousarray(a).view("u4").reshape(-1).tolist()
        for pair in pairs:
            for f in (Fixture("global", (4102,), (0,)), Fixture("segments", (2, 4102), (1,)),
                      Fixture("gaps", (2, 1, 4102), (2,), "padded")):
                strides, offset, size = f.storage(dt.itemsize)
                data = np.zeros(size, dtype=dt)
                v = np.ndarray(f.shape, dt, data, offset, strides)
                v.flat[:] = np.resize(np.array(pair, dtype=dt), v.size)
                buf = gpu.upload([size], dtype, data.tobytes())
                results = {"numpy": bits(np.min(v, axis=f.axes))}
                for name in f.schedules(dt.itemsize):
                    p = gpu.Program()
                    out, _ = p.min_schedule(buf, f.shape, strides, offset, f.axes, False, name)
                    p.prepare()
                    results[name] = bits(np.frombuffer(out.download(), dt))
                evidence.append(dict(dtype=dtype, geometry=f.experiment, pair=[str(x) for x in pair], bits=results))
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--check", choices=TYPES, metavar="DTYPE", help="Run the correctness fixtures for one dtype")
    parser.add_argument("--binary-dir", type=Path, default=Path("build/msvc-multi/bench/fusion/Release"))
    args = parser.parse_args()
    gpu = load_gpu(args.binary_dir)
    if args.check:
        correctness(gpu, [args.check])
        print(f"{args.check} Min correctness checks passed using {gpu.__file__}")
        return
    target = gpu.target()
    l2 = target["l2_bytes"]
    with args.out.open("x", encoding="utf-8") as file:
        def save(row):
            print(json.dumps(row), file=file, flush=True)
        edges = correctness(gpu)
        sweep, calibration = calibrate(gpu, l2, ["same", "evicted"])
        if sweep is None:
            raise RuntimeError("Cold measurements require the L2 sweep")
        save(dict(target=target, controls=calibration, edge_cases=edges,
                  numpy=np.__version__, module_sha256=sha256(Path(gpu.__file__).read_bytes()).hexdigest(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  modified_checkout=bool(subprocess.check_output(["git", "status", "--porcelain"]))))
        for confirmation in (False, True):
            for dtype, code in TYPES.items():
                for i, f in enumerate(fixtures(np.dtype(code).itemsize, l2)):
                    if confirmation and not (f.shape == CAMERA and f.experiment in ("axes", "strides")):
                        continue
                    row = measure(gpu, f, dtype, sweep, l2, 1709 + i + 193 * confirmation)
                    save(dict(**row, confirmation=confirmation))
                print(dtype, "confirmation" if confirmation else "matrix", "complete", flush=True)


if __name__ == "__main__":
    main()
