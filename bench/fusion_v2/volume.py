# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Shared CUDA graph measurement protocol for volume experiments."""

import inspect
import json
import math
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "fusion"
FREQUENCIES = (8, 16, 32, 64)
IMAGES = ((24, 32), (63, 65), (320, 512))
MODES = ("rotating", "same", "evicted")
SEEDS = (17, 18)
RTOL = ATOL = 2e-5


def declaration(experiment):
    return dict(id=experiment.ID, python=inspect.getsource(experiment.python_reference).strip(),
                stages=experiment.STAGES, dtype=getattr(experiment, "INPUT_DTYPE", "complex64"),
                output_dtype=getattr(experiment, "OUTPUT_DTYPE", "float32"),
                layout="C", axes=list(getattr(experiment, "AXES", ("z", "y", "x"))), seeds=SEEDS,
                frequencies=getattr(experiment, "FREQUENCIES", FREQUENCIES),
                images=getattr(experiment, "IMAGES", IMAGES),
                modes=MODES, candidates=experiment.CANDIDATES, rtol=getattr(experiment, "RTOL", RTOL),
                atol=getattr(experiment, "ATOL", ATOL),
                **getattr(experiment, "METADATA", {}))


def cell_name(freq, h, w, mode):
    return f"f{freq}-{h}x{w}-{mode}"


def measure(experiment, binary, freq, h, w, mode, *, candidate_ids=None, validate_only=False):
    import numpy as np

    sys.path.insert(0, str(V1))
    from conditions import time_programs
    from study import load_gpu

    gpu = load_gpu(binary)
    target = dict(gpu.target())
    matrix = getattr(experiment, "METADATA", {}).get("matrix_input", False)
    if matrix and freq != 1:
        raise ValueError("A rank-two experiment requires a single matrix")
    shape = (h, w) if matrix else (freq, h, w)
    aux = experiment.prepare_inputs(shape) if hasattr(experiment, "prepare_inputs") else {}
    types = {np.dtype(np.float32): "F32", np.dtype(np.complex64): "CF32",
             np.dtype(np.uint32): "U32", np.dtype(np.uint8): "U8", np.dtype(np.float16): "F16"}
    resident = {k: gpu.upload(v.shape, types[v.dtype], v.tobytes()) for k, v in aux.items()}
    peak_atol = getattr(experiment, "METADATA", {}).get("peak_atol", 0)
    frames, oracle, inputs = [], [], []
    input_dtype = np.dtype(getattr(experiment, "INPUT_DTYPE", "complex64"))
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        if hasattr(experiment, "generate_frame"):
            x = experiment.generate_frame(rng, shape)
        elif input_dtype == np.float32:
            x = rng.standard_normal(shape, dtype=np.float32)
        elif input_dtype == np.complex64:
            x = rng.standard_normal(shape + (2,), dtype=np.float32).view(np.complex64).reshape(shape)
        elif input_dtype == np.uint8:
            x = rng.integers(0, 256, size=shape, dtype=np.uint8)
        else:
            raise ValueError(f"Unsupported field dtype {input_dtype}")
        frames.append(x)
        oracle.append(experiment.python_reference(x, **aux))
        inputs.append(gpu.upload(shape, types[input_dtype], x.tobytes()))
    out_shape = oracle[0].shape
    out_type = np.dtype(getattr(experiment, "OUTPUT_DTYPE", "float32"))
    if oracle[0].dtype != out_type:
        raise ValueError("Reference output dtype differs from the declared result")
    slot_bytes = frames[0].nbytes + oracle[0].nbytes
    slots = max(2, 1 + 2 * target["l2_bytes"] // slot_bytes) if mode == "rotating" else 1
    bank = gpu.Ring(inputs[0], slots, inputs[1]) if slots > 1 else None
    sweep = gpu.CacheSweep(4 * target["l2_bytes"]) if mode == "evicted" else None
    programs, evidence = {}, {}

    def verify(raw, index):
        actual = np.frombuffer(raw, out_type).reshape(out_shape)
        expected = oracle[index]
        if hasattr(experiment, "validation_reference"):
            expected = experiment.validation_reference(key, frames[index], aux, expected, actual, info, index)
        if np.issubdtype(out_type, np.integer):
            np.testing.assert_array_equal(actual, expected)
            return 0
        atol = getattr(experiment, "ATOL", ATOL)
        if peak_atol:
            atol = max(atol, peak_atol * float(np.abs(expected).max()))
        np.testing.assert_allclose(actual, expected, rtol=getattr(experiment, "RTOL", RTOL), atol=atol)
        return float(np.max(np.abs(actual - expected)))

    def bind_frame(index):
        payload = frames[index].tobytes()
        inputs[0].overwrite(payload)
        if inputs[0].download() != payload:
            raise RuntimeError("Default-stream upload failed before nonblocking graph replay")

    for candidate in experiment.CANDIDATES:
        key = candidate["id"]
        if candidate_ids is not None and key not in candidate_ids:
            continue
        program = gpu.Program()
        if candidate["role"] == "local" and hasattr(experiment, "local_candidate"):
            output, info = experiment.local_candidate(program, inputs[0], resident, key)
        elif candidate["role"] == "local" and hasattr(experiment, "local_program"):
            output, info = experiment.local_program(program, inputs[0], resident)
        elif candidate["role"] == "local":
            output = gpu.upload(out_shape, types[out_type], bytes(oracle[0].nbytes))
            kernel = experiment.local_kernel(program, inputs[0], output, key)
            info = {"backend": key, "cuda_source": kernel}
        else:
            stages = json.dumps(experiment.STAGES)
            if resident:
                params = {name: resident[name] for name in getattr(experiment, "GRAPH_INPUTS", resident)}
                output, details = program.compiled_graph(dict(input=inputs[0], **params), stages,
                                                         key == "cooperative", experiment.CONSTANT_INPUTS)
            else:
                output, details = program.compiled_region(inputs[0], stages, key == "cooperative")
            info = json.loads(details)
            if key == "decomposed" and {(s["name"], s["kind"]) for s in info["stages"]} != {
                (s["name"], s["kind"]) for s in experiment.STAGES
            }:
                raise RuntimeError("Compiler changed decomposed reference")
        if tuple(output.shape) != out_shape or output.dtype != types[out_type]:
            raise RuntimeError(f"Incorrect output descriptor for {key}")
        if hasattr(experiment, "execution_evidence"):
            info.update(experiment.execution_evidence(key, shape, info))
        program.prepare()
        errors = [verify(output.download(), 0)]
        if bank is not None:
            outputs = gpu.Ring(output, slots)
            program.prepare_ring([bank, outputs])
            errors.append(verify(outputs.download(1), 1))
            verify(outputs.download(0), 0)
        else:
            bind_frame(1)
            program.sample(1)
            errors.append(verify(output.download(), 1))
            bind_frame(0)
        programs[key] = program
        evidence[key] = dict(info, input_dtype=inputs[0].dtype, output_shape=tuple(output.shape),
                             output_dtype=output.dtype, max_abs_errors=errors)
    if validate_only:
        return [dict(candidate=key, evidence=info) for key, info in evidence.items()]
    results = {mode: {k: dict(status="validated", samples_us=[]) for k in programs}}
    time_programs(programs, results, [mode], sweep)
    rows = []
    for key, result in results[mode].items():
        samples = result["samples_us"]
        if len(samples) != 7 or not all(math.isfinite(x) and x > 0 for x in samples):
            raise RuntimeError(f"Incomplete timing for {key}: {result}")
        rows.append(dict(experiment=experiment.ID, shape=shape, mode=mode, candidate=key, slots=slots,
                         slot_bytes=slot_bytes, target=target, graph_replay=True,
                         evidence=evidence[key], **result))
    return rows
