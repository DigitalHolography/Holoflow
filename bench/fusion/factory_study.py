# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Interleave two Release factory builds on identical resident inputs."""

import argparse
from collections import Counter
from hashlib import sha256
from html import escape
import json
from math import prod
import multiprocessing as mp
from pathlib import Path
import random
from statistics import median
import traceback

import numpy as np

from min_study import Fixture
from study import load_gpu

DTYPES = dict(U8="u1", U16="u2", U32="u4", F16="f2", CF16="u4", F32="f4", CF32="c8")
OPS = dict(
    Min=("U8", "U16", "F32", "CF32"),
    Max=("U8", "U16", "F32", "CF32"),
    Sum=("F32",),
    Mean=("U8", "U16", "F16", "CF16", "F32", "CF32"),
    Argmin=("F32",),
    Argmax=("U8", "U16", "U32", "F32", "CF32"),
    Var=("F32",),
    Std=("F32",),
    Norm=("F32", "CF32"),
)


def cases(operations):
    for op in operations:
        for dtype in OPS[op]:
            for n in (1, 31, 257, 4096):
                yield op, dtype, Fixture("global", (n,), (0,)), 2
            if dtype == "F32":
                for shape in ((2, 8192), (4096, 16)):
                    yield op, dtype, Fixture("segments", shape, (1,)), 2
            for shape in ((16, 37, 67), (32, 320, 512)):
                for axes in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
                    length = np.prod([shape[i] for i in axes])
                    if op == "Argmin" and length > 65535:
                        continue
                    # The serial control for a 5M-element scalar can exceed the WDDM watchdog.
                    if length > 200000 and op not in ("Min", "Max"):
                        continue
                    yield op, dtype, Fixture("axes", shape, axes), 2
            layouts = (
                ("offset",)
                if op == "Mean"
                else ("step2", "swapped", "padded", "offset")
            )
            for layout in layouts:
                yield op, dtype, Fixture("views", (16, 37, 67), (0, 2), layout), 2
            if op == "Norm":
                for order in (0, 1, 3.5, "inf", "-inf"):
                    yield op, dtype, Fixture("order", (16, 37, 67), (2,)), order


def fixture_data(f, dtype, op, order, seed):
    dt = np.dtype(DTYPES[dtype])
    strides, offset, n = f.storage(dt.itemsize)
    data = np.zeros(n, dtype=dt)
    view = np.ndarray(f.shape, dt, data, offset, strides)
    rng = np.random.default_rng(seed)
    real = rng.integers(1, 16, size=f.shape, dtype=np.uint8)
    if dtype.startswith("U"):
        view[:] = real + 16 * seed
        x = view
    elif dtype.startswith("CF"):
        imag = rng.integers(-8, 9, size=f.shape, dtype=np.int8)
        x = (real.astype("f4") - 8 + 16 * seed + 1j * imag).astype("c8")
        if dtype == "CF32":
            view[:] = x
        else:
            pairs = np.stack((x.real, x.imag), axis=-1).astype("f2")
            view[:] = pairs.view("u4")[..., 0]
    else:
        view[:] = real.astype("f4") - 8 + 16 * seed
        x = view
    axes = f.axes
    kept = [i for i in range(len(f.shape)) if i not in axes]
    if op in ("Argmin", "Argmax"):
        slices = x.transpose([*kept, *axes]).reshape(*(f.shape[i] for i in kept), -1)
        indices = (np.argmin if op == "Argmin" else np.argmax)(slices, axis=-1)
        shape = [1 if i in axes else s for i, s in enumerate(f.shape)]
        expected = indices.reshape(shape).astype("u2" if op == "Argmin" else "u4")
    elif op == "Norm":
        mag = np.abs(x.astype("c16" if np.iscomplexobj(x) else "f8"))
        if order == "inf":
            expected = mag.max(axis=axes, keepdims=True)
        elif order == "-inf":
            expected = mag.min(axis=axes, keepdims=True)
        elif order == 0:
            expected = (mag != 0).sum(axis=axes, keepdims=True)
        else:
            expected = (mag**order).sum(axis=axes, keepdims=True) ** (1 / order)
        expected = expected.astype("f4")
    elif op in ("Min", "Max"):
        expected = getattr(np, op.lower())(x, axis=axes, keepdims=True)
    else:
        kind = "c16" if np.iscomplexobj(x) else "f8"
        expected = getattr(np, op.lower())(
            x, axis=axes, keepdims=True, dtype=kind
        ).astype("c8" if np.iscomplexobj(x) else "f4")
    return data, expected, strides, offset


def worker(pipe, directory):
    try:
        gpu = load_gpu(directory)
        target = gpu.target()
        sweep = gpu.CacheSweep(4 * target["l2_bytes"])
        pipe.send((target, sha256(Path(gpu.__file__).read_bytes()).hexdigest()))
        while True:
            message = pipe.recv()
            if message is None:
                return
            if message[0] == "prepare":
                _, op, dtype, f, order = message
                data, want, strides, offset = fixture_data(f, dtype, op, order, 0)
                source = gpu.upload([data.size], dtype, data.tobytes())
                program = gpu.Program()
                settings = (
                    {"ord": order}
                    if op == "Norm"
                    else {"wide_indices": True}
                    if op == "Argmax"
                    else {}
                )
                out, _ = program.min_schedule(
                    source,
                    f.shape,
                    strides,
                    offset,
                    f.axes,
                    True,
                    "factory",
                    op,
                    json.dumps(settings),
                )
                if op != "Norm":
                    program.prepare()
                for seed in (0, 1):
                    if seed:
                        data, want, _, _ = fixture_data(f, dtype, op, order, seed)
                        source.overwrite(data)
                    if op == "Norm":
                        warm_us = program.eager_us(None)
                    else:
                        elapsed_ms, _ = program.sample_mode(1, False, None)
                        warm_us = elapsed_ms * 1000
                    got = np.frombuffer(
                        out.download(), dtype=DTYPES[out.dtype]
                    ).reshape(out.shape)
                    try:
                        if op in ("Min", "Max", "Argmin", "Argmax"):
                            np.testing.assert_array_equal(got, want, strict=True)
                        else:
                            np.testing.assert_allclose(
                                got, want, rtol=5e-4, atol=2e-5, strict=True
                            )
                    except AssertionError as error:
                        pipe.send({"seed": seed, "mismatch": str(error)})
                        break
                else:
                    pipe.send({"warm_us": warm_us})
            else:
                mode, count = message
                evict = sweep if mode == "evicted" else None
                if op == "Norm":
                    us = median(program.eager_us(evict) for _ in range(count))
                else:
                    work, _ = program.sample_mode(count, False, evict)
                    us = work * 1000 / count
                pipe.send(us)
    except Exception:
        pipe.send(traceback.format_exc())


def receive(pipe):
    result = pipe.recv()
    if isinstance(result, str):
        raise RuntimeError(result)
    return result


def generate(path, control, current, operations):
    ctx = mp.get_context("spawn")
    workers = []
    try:
        for folder in (control, current):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(child, folder))
            process.start()
            child.close()
            workers.append((process, parent))
        pipes = [p for _, p in workers]
        metadata = [receive(p) for p in pipes]
        if metadata[0][1] == metadata[1][1]:
            raise ValueError("Identical baseline and candidate binaries")
        with path.open("x", encoding="utf-8") as file:

            def save(row):
                print(json.dumps(row), file=file, flush=True)

            save(
                dict(
                    builds=metadata,
                    numpy=np.__version__,
                    order_seed=1709,
                    input_seeds=[0, 1],
                    rounds=7,
                    cache_sweep_bytes=4 * metadata[0][0]["l2_bytes"],
                )
            )
            rng = random.Random(1709)
            fixtures = list(cases(operations))
            for op, dtype, f, order in fixtures:
                row = dict(
                    operation=op,
                    experiment=f.experiment,
                    dtype=dtype,
                    shape=f.shape,
                    axes=f.axes,
                    layout=f.layout,
                    order=order,
                    protocol="eager" if op == "Norm" else "graph",
                )
                samples = {m: [[], []] for m in ("same", "evicted")}
                validation = []
                for pipe in pipes:
                    pipe.send(("prepare", op, dtype, f, order))
                    try:
                        validation.append(receive(pipe))
                    except Exception as e:
                        raise RuntimeError((op, dtype, f, order)) from e
                if "mismatch" in validation[1]:
                    raise ValueError(f"Candidate failed {row}: {validation[1]}")
                if "mismatch" in validation[0]:
                    save(dict(**row, control_error=validation[0]))
                    continue
                max_replays = 5 if op == "Norm" else 8
                count = max(
                    1,
                    min(
                        max_replays,
                        int(2000 / max(0.01, *(v["warm_us"] for v in validation))),
                    ),
                )
                for _ in range(7):
                    jobs = [(m, i) for m in samples for i in (0, 1)]
                    rng.shuffle(jobs)
                    for mode, i in jobs:
                        pipes[i].send((mode, count))
                        samples[mode][i].append(receive(pipes[i]))
                save(dict(**row, repetitions=count, samples_us=samples))
    finally:
        for process, pipe in workers:
            if process.is_alive():
                try:
                    pipe.send(None)
                except BrokenPipeError, OSError:
                    pass
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join()
            pipe.close()


def report(path):
    header, *rows = map(json.loads, path.read_text(encoding="utf-8-sig").splitlines())

    def direction(row):
        if "samples_us" not in row:
            return 0

        def faster(a, b):
            return (
                median(a) <= 0.95 * median(b) and sum(x < y for x, y in zip(a, b)) >= 6
            )

        modes = list(row["samples_us"].values())
        if all(faster(b, a) for a, b in modes):
            return 1
        if all(faster(a, b) for a, b in modes):
            return -1
        return 0

    def assessment(row):
        if "control_error" in row:
            return "Previous factory failed the oracle"
        d = direction(row)
        if not d:
            return "Mixed or within threshold"
        group = [
            r
            for r in rows
            if r["operation"] == row["operation"]
            and r.get("experiment") == row.get("experiment")
            and r["dtype"] == row["dtype"]
            and r["axes"] == row["axes"]
            and r["order"] == row["order"]
            and r["layout"] == row["layout"]
        ]
        group.sort(key=lambda r: (prod(r["shape"]), r["shape"]))
        i = group.index(row)
        others = group[max(0, i - 1) : i] + group[i + 1 : i + 2]
        prefix = (
            "Two sizes" if any(direction(r) == d for r in others) else "One geometry"
        )
        return prefix + (" faster" if d > 0 else " slower")

    def cells(row):
        fields = [
            row["operation"],
            row["dtype"],
            str(row["shape"]),
            str(row["axes"]),
            row["layout"],
            str(row["order"]) if row["operation"] == "Norm" else "—",
            assessment(row),
        ]
        for a, b in row.get("samples_us", {}).values():
            fields += [
                f"{median(a):.2f}",
                f"{median(b):.2f}",
                f"{median(a) / median(b):.2f}×",
                f"{sum(x < y for x, y in zip(b, a))}/7",
            ]
        return (
            f'<tr data-op="{escape(row["operation"])}" data-evidence="{escape(fields[6])}">'
            + "".join("<td>" + escape(t) + "</td>" for t in fields)
            + "</tr>"
        )

    headings = [
        "Operation",
        "Dtype",
        "Shape",
        "Axes",
        "Layout",
        "Norm order",
        "Evidence",
    ] + [
        f"{m} {v}"
        for m in ("Reused", "Swept")
        for v in ("previous µs", "current µs", "speedup", "wins")
    ]
    html = "<meta charset=utf-8><title>Reduction factory comparison</title><style>body{font:15px system-ui;margin:2em}table{border-collapse:collapse}th,td{padding:.3em .6em;border-bottom:1px solid #ccc;text-align:right}th{position:sticky;top:0;background:white}</style>"
    html += f"<h1>Reduction factory comparison</h1><p>{len(rows)} matched fixtures on {escape(header['builds'][0][0]['gpu'])}. Seven interleaved rounds per condition. Norm uses eager execution in both builds because the previous factory allocated inside execute. All other operations use CUDA Graph replay.</p>"
    counts = Counter(direction(r) for r in rows if "samples_us" in r)
    html += (
        f"<p><strong>{counts[1]} faster · {counts[-1]} slower · "
        f"{counts[0]} mixed or within threshold</strong></p>"
    )
    failed_controls = sum("control_error" in r for r in rows)
    if failed_controls:
        html += f"<p>{failed_controls} previous-factory results failed the NumPy check. Their timings are excluded.</p>"
    html += "<p>Faster or slower requires at least 5% less median time and six paired wins out of seven in both cache conditions. Two sizes requires the same result at a neighboring size in the same experiment, dtype, axes, layout and order. Ratios divide previous time by current time.</p>"

    def select(label, attribute, values):
        options = "".join(f"<option>{escape(v)}</option>" for v in sorted(set(values)))
        return f'<label>{label} <select id="{attribute}"><option value="">All</option>{options}</select></label> '

    html += f'<p><a href="{escape(path.name)}">Raw samples and CI window</a></p>'
    html += """<details><summary>Python reference computations</summary><pre>
minimum = np.min(x, axis=axes, keepdims=True)
maximum = np.max(x, axis=axes, keepdims=True)
total = np.sum(x, axis=axes, keepdims=True, dtype=np.float64)
mean = np.mean(x, axis=axes, keepdims=True, dtype=np.complex128 if np.iscomplexobj(x) else np.float64)
variance = np.var(x, axis=axes, keepdims=True, dtype=np.float64)
std = np.std(x, axis=axes, keepdims=True, dtype=np.float64)
rows = x.transpose([*kept, *axes]).reshape(-1, reduction_length)
min_index = np.argmin(rows, axis=1)
max_index = np.argmax(rows, axis=1)
magnitude = np.abs(x.astype(np.complex128 if np.iscomplexobj(x) else np.float64))
# For finite positive p
norm = np.sum(magnitude**p, axis=axes, keepdims=True)**(1/p)
# For p = 0, +inf and -inf
count = np.count_nonzero(magnitude, axis=axes, keepdims=True)
largest = np.max(magnitude, axis=axes, keepdims=True)
smallest = np.min(magnitude, axis=axes, keepdims=True)
</pre></details>"""
    html += select("Operation", "op", (r["operation"] for r in rows))
    html += select("Evidence", "evidence", map(assessment, rows)) + "<table><thead><tr>"
    html += (
        "".join("<th>" + h + "</th>" for h in headings)
        + "</tr></thead><tbody>"
        + "".join(map(cells, rows))
        + "</tbody></table>"
    )
    html += """<script>
const filters = [...document.querySelectorAll('select')];
for (const filter of filters) filter.onchange = () => {
    for (const row of document.querySelectorAll('tbody tr'))
        row.hidden = filters.some(f => f.value && f.value !== row.dataset[f.id]);
};
</script>"""
    path.with_suffix(".html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument(
        "--current", type=Path, default=Path("build/msvc-multi/bench/fusion/Release")
    )
    parser.add_argument("--operation", choices=OPS, action="append")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.out)
    elif args.control:
        generate(args.out, args.control, args.current, args.operation or OPS)
    else:
        parser.error("--control is required for measurement")
