# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Check shared conversions and sparse FFTs with ordinary Python graph expressions."""

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np


def recording(folder, packets):
    source = folder / "frames.holo"
    count, n, h, w = packets.shape
    with source.open("wb") as stream:
        stream.write(struct.pack("<IHHIIIQB35s", 0x4F4C4F48, 66, 8, w, h, count*n,
                                 packets.nbytes, 0, bytes(35)))
        packets.tofile(stream)
    return str(source)


def check_spectra(hf, folder):
    hnp = hf.numpy
    packets = np.random.default_rng(17).integers(0, 256, (6, 32, 5, 7), dtype=np.uint8)
    bins = [25, 0, 7, 16, 3]
    identity = np.eye(32, dtype=np.float32)
    delay = np.roll(identity, 1, axis=0)
    smooth = (identity + delay) / 2
    # Rectangular maps with unrelated rows and columns. Neither is the transpose
    # of the other. The order of multiplication matters.
    pack, spread = smooth[::2], delay[:, 1::2]
    weak_mix = 0.5 * identity + (0.5 - 2**-24) * np.roll(identity, 16, axis=0)
    weak_residual = 0.5 * identity
    weak_residual[20, 20] += 2**-24
    weak_pair = 0.5 * identity
    weak_pair[20, 20] -= 2**-24
    weak_pair[12, 12] -= 2**-24
    tiny = np.zeros_like(identity)
    tiny[20, 20] = 2**-23
    cases = [
        ("delay", [delay], False, True),
        ("residual", [pack, spread], True, True),
        ("cascade", [pack, spread, smooth], False, True),
        ("gain", [2 * delay], False, False),
        ("broadcast", [identity[:1]], True, False),
        ("cancellation", [(1 - 2**-23) * identity], True, False),
        ("weak_mix", [weak_mix], False, False),
        ("weak_residual", [weak_residual], True, False),
        ("weak_pair", [weak_pair], True, False),
        ("tiny", [tiny], True, False),
    ]
    for name, factors, residual, eligible in cases:
        raw = packets
        norm = "ortho"
        if name in ("cancellation", "weak_mix", "weak_residual", "weak_pair", "tiny"):
            # With power-of-two samples, the tiny time-domain residual is exact.
            norm = "backward"
            raw = np.full_like(packets, 128)
            for i, packet in enumerate(raw):
                step = 64 >> i
                packet[4], packet[20] = 128 + step, 128 - step
                if name in ("weak_residual", "weak_pair", "tiny"):
                    packet[20] = 128 + step
                    packet[12] = packet[28] = 128 - step
        source = recording(folder, raw)

        def graph():
            frames = hf.sources.holofile(source, batch_size=32, loop=False).to("device")
            samples = hf.batch_queue(frames, 64, 32, 32).astype(hnp.float32)
            x = (samples - hnp.mean(samples, axis=0, keepdims=True)).reshape((32, -1))
            y = x
            for factor in factors:
                y = hnp.asarray(factor) @ y
            filtered = x - y if residual else y
            spectrum = hnp.fft.fft(filtered.reshape((32, 5, 7)), axis=0, norm=norm)
            selected = hnp.take(spectrum, hnp.asarray(bins, dtype=hnp.uint32), axis=0)
            return hf.sinks.numpy(hf.batch_queue(selected, 2*len(bins), len(bins), len(bins)))

        x = raw.reshape(6, 32, -1).astype(np.float64)
        x -= x.mean(axis=1, keepdims=True)
        y = x
        for factor in factors:
            y = factor @ y
        expected = np.fft.fft(x - y if residual else y, axis=1, norm=norm)[:, bins]
        trace = hf.trace(graph)
        for algebra in (False, True):
            with trace.compile(folder, capture=False, cooperative_fusion=False,
                               algebraic_simplification=algebra, fuse_specialized_tasks=False) as execution:
                hf._native.flush_diagnostics()
                dot = execution.artifacts.compiled_dot.read_text(encoding="utf-8")
                composed = "Fourier rows" in dot
                if composed != (algebra and eligible):
                    raise RuntimeError(f"Unexpected lowering for {name} with algebra={algebra}")
                execution.start()
                result = execution.result()
            if result.shape != (6*len(bins), 5, 7) or result.dtype != np.complex64:
                raise ValueError(f"Unexpected output for {name}")
            actual = result.reshape(expected.shape)
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6 * abs(expected).max())
            yield dict(case=name, algebra=algebra, composed=composed,
                       max_abs=float(abs(actual - expected).max()))


def check_queue(hf, folder):
    hnp = hf.numpy
    # Small integers keep the Gram entries below 2**24 in either implementation.
    raw = np.random.default_rng(18).integers(0, 8, (6, 32, 320, 512), dtype=np.uint8)
    source = recording(folder, raw)
    samples = raw.reshape(6, 32, -1).astype(np.float32)
    gram = samples @ samples.transpose(0, 2, 1)

    def collect(value):
        n = value.shape[0]
        return hf.sinks.numpy(hf.batch_queue(value, 2*n, n, n))

    for modes in (15, 16):
        def graph():
            frames = hf.sources.holofile(source, batch_size=32, loop=False).to("device")
            shared = frames.astype(hnp.float32, node_id="samples")
            left, right = hf.multi_reader_batch_queue(shared, 128, 32, 32, 2)
            x = left.reshape((32, -1), copy=False)
            y = right.reshape((32, -1), copy=False)
            basis = hnp.asarray(np.eye(32, dtype=np.float32))
            return collect(x @ x.T), collect(basis[:, :modes].T @ y)

        trace = hf.trace(graph)
        for fusion in (False, True):
            with trace.compile(folder, capture=False, cooperative_fusion=fusion,
                               algebraic_simplification=False, fuse_specialized_tasks=False) as execution:
                paths = sorted(p for p in execution.cooperative_paths.values() if p.startswith("cuda-u8-"))
                report = execution.artifacts.directory / "section_cuda_graphs.json"
                execution.start()
                actual, projected = execution.result()
            hf._native.flush_diagnostics()
            # Graph drawings include absorbed stages. Count executable tasks.
            tasks = [task["name"] for s in json.loads(report.read_text()) for task in s["tasks"]]
            casts = sum(name.startswith("samples") for name in tasks)
            direct = fusion and modes == 16
            if casts != int(not direct) or paths != (["cuda-u8-gram", "cuda-u8-projection"] if direct else []):
                raise RuntimeError(f"Unexpected {modes}-mode products with fusion={fusion}: {paths}, {casts} casts")
            np.testing.assert_array_equal(actual, gram.reshape(-1, 32))
            np.testing.assert_array_equal(projected, samples[:, :modes].reshape(-1, 320*512))
            yield dict(modes=modes, fusion=fusion, casts=casts, paths=paths)


if __name__ == "__main__":
    from nsys_pca import EXAMPLE  # Locate the example and Release bindings.
    from holodoppler.runtime.recording import hf
    from run import DEFAULT, bench_lock, ci_active

    with bench_lock(DEFAULT / "v2/benchmark.lock"), TemporaryDirectory() as work:
        for check in (check_queue, check_spectra):
            if ci_active():
                raise RuntimeError("CI is using the GPU")
            for row in check(hf, Path(work)):
                print(json.dumps(row), flush=True)
