# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Resident FP32 PCA order crossover, using the v2 graph compiler and replay timer."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

from archive import DEFAULT, ROOT, digest, seal
import numpy_pca
from numpy_pca import op
from run import bench_lock, ci_active, identity, worker_log
import volume

sys.path.insert(0, str(volume.V1))
from conditions import time_programs
from study import load_gpu

T, H, W = 32, 320, 512
P = H * W


def propagate(source, atomic=False):
    return [op("lens_load", "multiply", source, "lens"),
            op("fft", "fft.fft2", "lens_load", axes=[-2, -1], inverse=False,
               norm="backward", allow_atomic_sum=atomic)]


def image(source):
    return [op("magnitude", "abs", source), op("image", "sum", "magnitude", axis=[0], keepdims=False)]


def graph(width, temporal, atomic=False):
    stages = [op("real", "astype", "input", target="F32", strategy="Real")]
    if not temporal:
        stages.extend(propagate("real"))
    stages.append(op("samples", "reshape", stages[-1]["name"], shape=[T, P], copy=False))
    if not temporal:
        stages.append(op("conj", "conj", "samples"))
    stages.extend([op("pixels", "transpose", "samples", axes=[1, 0]),
                   op("gram", "matmul", "samples" if temporal else "conj", "pixels"),
                   op("basis", "linalg.eigh", "gram", uplo="L"),
                   dict(op("selected", "slice", "basis", slices=[{}, dict(start=0, stop=width)]),
                        source_ports=[1])])
    if temporal:
        stages.extend([op("coeff", "transpose", "selected", axes=[1, 0]),
                       op("projection", "matmul", "coeff", "samples"),
                       op("planes", "reshape", "projection", shape=[width, H, W], copy=False)])
        return stages + propagate("planes", atomic) + image("fft")
    return stages + [op("projection", "matmul", "pixels", "selected"),
                     op("magnitude", "abs", "projection"),
                     op("image", "sum", "magnitude", axis=[1], keepdims=False)]


def measure(gpu, arrays, extra, graphs, modes):
    def upload(a):
        return gpu.upload(a.shape, {np.dtype(t): d for t, d in
                          [(np.uint8, "U8"), (np.float32, "F32"), (np.complex64, "CF32")]}[a.dtype],
                          a.tobytes())

    x, other = map(upload, arrays)
    inputs = dict(input=x, **{k: upload(v) for k, v in extra.items()})
    programs, evidence, reference = {}, {}, {}
    l2 = gpu.target()["l2_bytes"]
    sweep = gpu.CacheSweep(4 * l2) if "evicted" in modes else None
    for name, stages in graphs.items():
        program = gpu.Program()
        start = time.perf_counter()
        out, raw = program.compiled_graph(inputs, json.dumps(stages), True, set(extra) & {"lens"})
        info = json.loads(raw)
        info["compile_ms"] = 1000 * (time.perf_counter() - start)
        info["paths"] = [s["backend"] for s in info["stages"] if "backend" in s]
        if name == "atomic" and "cufft2-atomic-sum" not in info["paths"]:
            raise RuntimeError(info["paths"])
        if name == "compact" and "cufft2-load-store-callbacks" not in info["paths"]:
            raise RuntimeError(info["paths"])
        assert out.dtype == "F32"
        program.prepare()
        errors = []
        for i, a in enumerate(arrays):
            x.overwrite(a.tobytes())
            program.sample(1)
            y = np.frombuffer(out.download(), np.float32)
            assert np.isfinite(y).all()
            if name in ("compact", "spatial", "atomic"):
                assert y.size == P
            if name == "atomic":
                np.testing.assert_allclose(y, reference["compact", i], rtol=2e-5, atol=2e-5)
            if name in ("compact", "spatial"):
                reference[name, i] = y
            if ("spatial", i) in reference:
                ref = reference["spatial", i]
                errors.append(float(np.linalg.norm(y-ref)/np.linalg.norm(ref)))
        info["relative_l2_vs_spatial"] = errors
        x.overwrite(arrays[0].tobytes())
        if "rotating" in modes:
            slots = max(2, 1 + 2*l2 // (arrays[0].nbytes + y.nbytes))
            bank, outputs = gpu.Ring(x, slots, other), gpu.Ring(out, slots)
            program.prepare_ring([bank, outputs])
            np.testing.assert_allclose(np.frombuffer(outputs.download(1), np.float32), y, rtol=2e-5, atol=2e-5)
        programs[name], evidence[name] = program, info
    results = {m: {k: dict(status="validated", samples_us=[]) for k in programs} for m in modes}
    time_programs(programs, results, modes, sweep)
    for mode, rows in results.items():
        for key, row in rows.items():
            if len(row["samples_us"]) != 7:
                raise RuntimeError(row)
            row["median_us"] = median(row["samples_us"])
    return dict(results=results, evidence=evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-dir", type=Path, default=ROOT / "build/msvc-multi/bench/fusion/Release")
    parser.add_argument("--archive", type=Path, default=DEFAULT)
    args = parser.parse_args()
    folder = args.archive / "v2/pca-order" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with bench_lock(args.archive / "v2/benchmark.lock"):
        env = identity(args.binary_dir, numpy_pca.Gram())
        env["sources"][str(Path(__file__).relative_to(ROOT))] = digest(Path(__file__))
        seal(folder / "manifest.json", json.dumps(dict(environment=env, seeds=volume.SEEDS, shape=[T,H,W]), indent=2))
        print(folder, flush=True)
        gpu = load_gpu(args.binary_dir)
        runner = Path.home() / "actions-runner"

        def cell(label, arrays, extra, graphs, modes=("same",)):
            while True:
                while ci_active():
                    time.sleep(2)
                before = worker_log(runner)
                data = measure(gpu, arrays, extra, graphs, modes)
                if not ci_active() and before == worker_log(runner):
                    break
            seal(folder / f"{label}.json", json.dumps(data, indent=2))
            for mode, rows in data["results"].items():
                print(label, mode, {k: round(v["median_us"], 2) for k,v in rows.items()}, flush=True)

        rngs = [np.random.default_rng(s) for s in volume.SEEDS]
        raw = [r.integers(0, 256, (T,H,W), dtype=np.uint8) for r in rngs]
        samples = [x.reshape(T,P).astype(np.float32) for x in raw]
        gram = [x @ x.T for x in samples]
        complex_gram = [(x + 1j*np.zeros_like(x)).astype(np.complex64) for x in gram]
        lens = np.exp(1j*np.pi*((np.arange(H)[:,None]-H//2)**2+(np.arange(W)-W//2)**2)
                      * (2e-5)**2 / (852e-9*.486)).astype(np.complex64)
        real = graph(16, True)
        cell("real-gram-with-cast", raw, {}, {"gram":real[:4]})
        for label, inputs in (("real", gram), ("complex", complex_gram)):
            cell(label+"-eigh", inputs, {}, {"eigh":[op("basis", "linalg.eigh", "input", uplo="L")]})
        vectors = np.linalg.eigh(gram[0])[1]
        cell("projection", samples, {"basis":vectors}, {"project":[
            op("selected", "slice", "basis", slices=[{}, dict(start=0,stop=16)]),
            op("coeff", "transpose", "selected", axes=[1,0]), op("project","matmul","coeff","input")]})
        projected = [(vectors[:,:16].T @ x).reshape(16,H,W) for x in samples]
        cell("fresnel-sum", projected, {"lens":lens},
             {k:propagate("input", k=="atomic")+image("fft") for k in ("compact","atomic")}, volume.MODES)
        for width in (4,8,16,24,32):
            cell(f"order-{width}", raw, {"lens":lens}, dict(spatial=graph(width,False),
                 compact=graph(width,True), atomic=graph(width,True,True)), volume.MODES if width==16 else ("same",))


if __name__ == "__main__":
    main()
