# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Replay individual absolute-reduction candidates under Nsight or time their graphs."""

import argparse
import ctypes
import json
import os
from math import ceil, prod
from pathlib import Path

import numpy as np

from conditions import ring_count, sized_cases, time_programs
from cooperative import enrich
from corpus import generate
from study import add_host_offers, load_gpu, native_pointwise
from workload import decode, download, inputs_for, mismatch, prepare, reference


CASES = {"max": ("reduce-abs-max", "whole"), "mean": ("xy-moment-0", "base")}
EXPERIMENTS = {"max": ("cub-transform-fmax", "two-pass", "last-block"),
               "mean": ("pixel", "tile-32", "tile-16")}


def mean_kernel(program, source, output, schedule):
    if len(source.shape) == 3:
        freq, height, width = source.shape
        batches = 1
    else:
        batches, freq, height, width = source.shape
    pixels = height * width
    lanes = 256 if schedule == "pixel" else int(schedule.split("-")[1])
    groups = 256 // lanes
    tiles = ceil(pixels / lanes)
    finish = "if (pixel < PIXELS) out[batch * PIXELS + pixel] = sum / FREQ;"
    if groups > 1:
        finish = """
        __shared__ float partial[256];
        partial[threadIdx.x] = sum;
        __syncthreads();
        if (group == 0 && pixel < PIXELS) {
            sum = partial[lane];
            #pragma unroll
            for (int g = 1; g < GROUPS; ++g) sum += partial[g * LANES + lane];
            out[batch * PIXELS + pixel] = sum / FREQ;
        }
        """
    code = f'''extern "C" __global__ void map_kernel(const float2 *x, float *out) {{
        constexpr int LANES={lanes}, GROUPS={groups}, FREQ={freq}, PIXELS={pixels};
        const int lane = threadIdx.x % LANES, group = threadIdx.x / LANES;
        const int batch = blockIdx.x / {tiles}, pixel = blockIdx.x % {tiles} * LANES + lane;
        float sum = 0;
        #pragma unroll
        for (int f = group; f < FREQ; f += GROUPS) {{
            if (pixel < PIXELS) {{
                const float2 v = x[(batch * FREQ + f) * PIXELS + pixel];
                sum += sqrtf(v.x * v.x + v.y * v.y);
            }}
        }}
        {finish}
    }}'''
    program.map_into(code, [source], [output], 256 * batches * tiles)
    return code


BLOCK_MAX = """
#include <math_constants.h>
__device__ float block_max(float v) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int d = 16; d; d /= 2)
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, d));
    __shared__ float partial[8];
    if (lane == 0) partial[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < 8 ? partial[lane] : -CUDART_INF_F;
        for (int d = 4; d; d /= 2)
            v = fmaxf(v, __shfl_down_sync(0xffffffff, v, d));
    }
    return v;
}
"""


def max_kernel(gpu, program, source, output, schedule):
    n = prod(source.shape)
    blocks = ceil(n / 512)
    partial = gpu.upload([blocks], "F32", bytes(4 * blocks))
    body = f"""
        float v = -CUDART_INF_F;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < {n}; i += gridDim.x * blockDim.x)
            v = fmaxf(v, fabsf(x[i]));
        v = block_max(v);
    """
    last = f"""
        v = -CUDART_INF_F;
        for (int i = threadIdx.x; i < {blocks}; i += blockDim.x) v = fmaxf(v, partial[i]);
        v = block_max(v);
        if (threadIdx.x == 0) out[0] = v;
    """
    if schedule == "two-pass":
        code = BLOCK_MAX + 'extern "C" __global__ void map_kernel(const float *x, float *partial) {'
        program.map_into(code + body + "if (threadIdx.x == 0) partial[blockIdx.x] = v;}",
                         [source], [partial], blocks * 256)
        code = BLOCK_MAX + 'extern "C" __global__ void map_kernel(const float *partial, float *out) {float v;'
        program.map_into(code + last + "}", [partial], [output], 256)
    else:
        # Scratch belongs to this stream-ordered graph. The last arrival wraps
        # the ticket to zero, including on replays with different frame bindings.
        counter = gpu.upload([1], "U32", bytes(4))
        code = BLOCK_MAX + '''extern "C" __global__ void map_kernel(
            const float *x, volatile float *partial, unsigned *ticket, float *out) {'''
        publish = """
            __shared__ bool last_block;
            if (threadIdx.x == 0) {
                partial[blockIdx.x] = v;
                __threadfence();
                last_block = atomicInc(ticket, gridDim.x - 1) == gridDim.x - 1;
            }
            __syncthreads();
            if (!last_block) return;
        """
        program.map_into(code + body + publish + last + "}", [source, partial, counter], [output], blocks * 256)


def overwrite(source, payload):
    # Complete the default-stream upload before the nonblocking task stream
    # consumes a new frame at an existing address.
    source.overwrite(payload)
    if source.download() != payload:
        raise RuntimeError("Fixture upload failed")


def exceptional_max(program, source, output, original):
    """Record edge behavior separately from finite-input eligibility and timing."""
    data = np.full(source.shape, np.nan, np.float32)
    observed = {}
    for label, value in (("all_nan", np.nan), ("nan_and_negative", -7), ("nan_and_infinity", -np.inf)):
        data.flat[-1] = value
        overwrite(source, data.tobytes())
        program.sample(1)
        observed[label] = str(download(output).item())
    overwrite(source, original)
    return observed


def check_last_block_replays(program, source, output, original):
    # A stale maximum or a ticket that survives an invocation is easiest to
    # expose by moving the winning sample as its magnitude strictly decreases.
    data = np.zeros(source.shape, np.float32)
    positions = [0, data.size - 1, *np.random.default_rng(17).integers(data.size, size=62)]
    for i, position in enumerate(positions):
        data.fill(0)
        expected = len(positions) - i
        data.flat[position] = -expected
        overwrite(source, data.tobytes())
        program.sample(1)
        if download(output).item() != expected:
            raise RuntimeError(f"Last-block replay {i} lost the maximum at {position}")
    overwrite(source, original)
    return len(positions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, help="Reuse an enriched JSONL catalog instead of generating the fixture")
    parser.add_argument("--binary-dir", type=Path, default=Path("build/msvc-multi/bench/fusion/Release"))
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--capture", metavar="BACKEND", help="Profile just one prepared graph")
    parser.add_argument("--capture-rotating", action="store_true", help="Capture consecutive frame-ring addresses")
    parser.add_argument("--replays", type=int, default=12)
    parser.add_argument("--sweep-first", action="store_true", help="Sweep four L2 capacities before a single profiled replay")
    parser.add_argument("--out", type=Path, help="Write unprofiled timing samples as JSON")
    args = parser.parse_args()
    if not args.capture and not args.out:
        parser.error("timing requires --out")
    if args.sweep_first and (not args.capture or args.replays != 1):
        parser.error("--sweep-first requires --capture and --replays 1")
    if args.capture_rotating and (not args.capture or args.sweep_first):
        parser.error("--capture-rotating requires --capture without --sweep-first")
    gpu = load_gpu(args.binary_dir)
    target = dict(gpu.target())
    l2 = target["l2_bytes"]
    catalog = map(json.loads, args.catalog.read_text().splitlines()) if args.catalog else generate()
    case = next(c for c in catalog if (c["lineage"], c["variation"]) == CASES[args.case])
    if not args.catalog:
        case, = sized_cases(case, l2, ["original"])
        enrich(case, native_pointwise)
        add_host_offers(gpu, case)
    x = case["x"]
    key, = x["outputs"]
    accuracy = {"rtol": 0, "peak_atol": 0} if args.case == "max" else x["accuracy"]
    expected, frames = [], []
    for seed in (x["input_seed"], x["input_seed"] + 1):
        physical, logical = inputs_for({**x, "input_seed": seed})
        expected.append(reference(x, logical))
        frames.append(gpu.upload(list(physical["x"].shape), x["inputs"]["x"]["dtype"], physical["x"].tobytes()))
    source = frames[0]
    original_bytes = source.download() if args.case == "max" and not args.capture else None
    exceptional = {}
    checked_replays = {}
    original = {c["backend"]: c for c in case["candidates"]}
    names = [*original, *EXPERIMENTS[args.case]]
    if args.capture and args.capture not in names:
        parser.error(f"unknown backend, expected one of {names}")
    programs = {}
    _, slots, slot_bytes = ring_count(x, expected[0], l2)
    if not args.capture or args.capture_rotating:
        input_ring = gpu.Ring(source, slots, frames[1])
    for name in [args.capture] if args.capture else names:
        if name in original:
            program, outputs = prepare(gpu, case, original[name], {"x": source}, expected[0])
            output = outputs[key]
        else:
            program = gpu.Program()
            if name == "cub-transform-fmax":
                output = program.cub_abs_max(source, False, use_fmax=True)
            else:
                shape = expected[0][key].shape
                output = gpu.upload(list(shape), "F32", bytes(4 * prod(shape)))
                if args.case == "max":
                    max_kernel(gpu, program, source, output, name)
                else:
                    mean_kernel(program, source, output, name)
            program.prepare()
        if program.fallback:
            raise RuntimeError(program.fallback)

        def verify(value, slot):
            failure = mismatch({key: value}, {key: expected[slot][key]}, accuracy, False)
            if failure:
                raise ValueError(f"{name}, slot {slot}: {failure}")

        verify(download(output), 0)
        if original_bytes is not None:
            exceptional[name] = exceptional_max(program, source, output, original_bytes)
            if name == "last-block":
                checked_replays[name] = check_last_block_replays(program, source, output, original_bytes)
        if not args.capture or args.capture_rotating:
            ring = gpu.Ring(output, slots)
            program.prepare_ring([input_ring, ring])
            for slot in (1, 0):
                verify(decode(output, ring.download(slot)), slot)
        if args.capture:
            dll = f"cudart64_{target['cuda_runtime'] // 1000}.dll"
            runtime = ctypes.WinDLL(str(Path(os.environ["CUDA_PATH"]) / "bin/x64" / dll))
            if args.capture_rotating:
                program.sample_mode(slots, True, None)
            else:
                program.sample(4)
            if args.sweep_first:
                gpu.probe(gpu.CacheSweep(4 * l2), None, 1)
            if runtime.cudaProfilerStart() != 0:
                raise RuntimeError("cudaProfilerStart failed")
            if args.capture_rotating:
                program.sample_mode(args.replays, True, None)
            else:
                program.sample(args.replays)
            if runtime.cudaProfilerStop() != 0:
                raise RuntimeError("cudaProfilerStop failed")
            return
        programs[name] = program
    modes = ("same", "rotating", "evicted")
    sweep = gpu.CacheSweep(4 * l2)
    results = {m: {n: dict(status="validated", samples_us=[]) for n in names} for m in modes}
    time_programs(programs, results, modes, sweep)
    args.out.write_text(json.dumps(dict(target=target, case=case["id"], slots=slots,
                                        slot_bytes=slot_bytes, results=results,
                                        exceptional_max=exceptional, checked_replays=checked_replays), indent=2))
    if any(len(row["samples_us"]) != 7 for rows in results.values() for row in rows.values()):
        raise RuntimeError(f"Incomplete timing, see {args.out}")


if __name__ == "__main__":
    main()
