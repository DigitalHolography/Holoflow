# Copyright 2026 Digital Holography Foundation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cache-relative cases and resident GPU benchmark conditions."""

from copy import deepcopy
from math import ceil, isfinite, prod
from statistics import median

from corpus import Graph, SIZES, identifier

TIERS = {"original": None, "small": 1 / 16, "near": 1, "large": 4}
MODES = ("same", "rotating", "evicted")


def sized_cases(case, l2, tiers):
    """Scale one independent dimension and retain every transform's geometry."""
    x = case["x"]
    primary = x["inputs"]["x"]
    shape = primary["shape"]
    fft = x["graph"]["nodes"].get("fft")
    axis = 0
    if case["family"] == "reduction":
        reduced = {
            a % len(shape)
            for n in x["graph"]["nodes"].values()
            for a in n["params"].get("axis", [])
        }
        if any(node["type"] == "PctClip" for node in x["graph"]["nodes"].values()):
            reduced.update(range(len(shape)))
        axis = next((i for i in reversed(range(len(shape))) if i not in reduced), None)
    if "doppler" in x:
        # Preserve source geometry (frequency bins, windows, masks and row selection).
        axis = None
    if fft:
        p = fft["params"]
        axes = p["axes"] if fft["type"] == "FFT2" else [p["axis"]]
        transformed = {a % len(shape) for a in axes}
        axis = next((i for i in range(len(shape)) if i not in transformed), None)
    cells = {}
    for tier in tiers:
        target = TIERS[tier]
        # Whole-input reductions and rank-two FFTs have no independent dimension to scale.
        n = shape[axis] if axis is not None else None
        if target is not None:
            if axis is None:
                continue
            unit = prod(shape) // n * SIZES[primary["dtype"]]
            n = max(1, round(l2 * target / unit))
        if case["family"] == "map" and shape[axis] % 2:
            n |= 1
        if n in cells:
            cells[n]["size"]["tiers"].append(tier)
            continue
        sized = deepcopy(case)
        for name, d in x["inputs"].items():
            if axis is None or d["shape"] != shape or name == "lens":
                continue
            new_shape = list(shape)
            new_shape[axis] = n
            g = Graph()
            g.input(
                name,
                new_shape,
                d["dtype"],
                d["values"],
                d["strides"][-1] // SIZES[d["dtype"]],
            )
            sized["x"]["inputs"][name] = g.inputs[name]
        sized["parent_id"] = case["id"]
        sized["id"] = identifier("x", sized["x"])
        for c in sized["candidates"]:
            c["id"] = identifier(
                "candidate", [sized["id"], c["backend"], c["regions"], c["options"]]
            )
        sized["size"] = dict(
            tiers=[tier],
            axis=axis,
            primary_bytes=prod(sized["x"]["inputs"]["x"]["shape"]) * SIZES[primary["dtype"]],
            physical_primary_bytes=sized["x"]["inputs"]["x"]["strides"][0]
            * sized["x"]["inputs"]["x"]["shape"][0],
        )
        cells[n] = sized
    return list(cells.values())


def calibrate(gpu, l2, modes):
    sweep = None
    evidence = {}
    if "evicted" in modes:
        try:
            sweep = gpu.CacheSweep(4 * l2)
        except (MemoryError, RuntimeError) as err:
            evidence["sweep_error"] = str(err)
    if sweep is not None:
        probe = gpu.CacheSweep(l2 // 2)
        warm, cold, overhead = [], [], []
        for i in range(7):
            for evict in [False, True] if i % 2 == 0 else [True, False]:
                work, pre = gpu.probe(probe, sweep if evict else None, 32)
                (cold if evict else warm).append(work * 1000 / 32)
                if evict:
                    overhead.append(pre * 1000 / 32)
        evidence.update(
            probe_bytes=l2 // 2,
            sweep_bytes=4 * l2,
            warm_us=warm,
            post_sweep_us=cold,
            sweep_us=overhead,
            slower_after_sweep=median(cold) > median(warm),
            slower_rounds=sum(c > w for c, w in zip(cold, warm, strict=True)),
        )
    control = gpu.CacheSweep(16)
    evidence["minimal_graph_us"] = {
        mode: gpu.probe(control, sweep if mode == "evicted" else None, 128)[0]
        * 1000
        / 128
        for mode in modes
        if mode != "evicted" or sweep is not None
    }
    return sweep, evidence


def ring_count(x, oracle, l2):
    dynamic = [
        k for k, d in x["inputs"].items()
        if d["values"] in ("signed", "finite_signed", "camera", "roi_mean", "translation_ramp", "clip_samples", "doppler")
    ]
    # Count logical data actually touched. Stride holes and alignment padding
    # would overstate the reuse distance. Constants and scratch are shared.
    size = sum(oracle[k].nbytes for k in dynamic + x["outputs"])
    return dynamic, max(2, 1 + (2 * l2) // size), size


def time_programs(programs, results, modes, sweep):
    counts = {}
    jobs = [
        (cid, mode)
        for mode in modes
        for cid in programs
        if results[mode][cid]["status"] in ("validated", "fallback")
    ]
    for r in range(7):
        # Rotate the starting job independently of direction. Reversing
        # an already rotated pair would always execute A before B.
        direction = -1 if r % 2 else 1
        order = [jobs[(r + direction * i) % len(jobs)] for i in range(len(jobs))]
        for cid, mode in order:
            row = results[mode][cid]
            if row["status"] == "execution-error":
                continue
            n = counts.get((cid, mode), 8)
            try:
                while True:
                    work, pre = programs[cid].sample_mode(
                        n, mode == "rotating", sweep if mode == "evicted" else None
                    )
                    if not isfinite(work + pre) or work <= 0 or pre < 0:
                        raise RuntimeError("Invalid GPU work or sweep duration")
                    if work + pre >= 20:
                        break
                    n = max(n + 1, ceil(n * 22 / max(work + pre, 0.001)))
                counts[cid, mode] = n
                row["samples_us"].append(work * 1000 / n)
                row.setdefault("repetitions", []).append(n)
                if mode == "evicted":
                    row.setdefault("sweep_us", []).append(pre * 1000 / n)
            except RuntimeError as err:
                row.update(status="execution-error", reason=str(err), samples_us=[])
