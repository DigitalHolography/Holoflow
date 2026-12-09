# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Replay one validated mean-abs candidate under Nsight Compute on Windows."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import sys

import numpy as np

import mean_abs
import volume
from archive import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", choices=[c["id"] for c in mean_abs.CANDIDATES])
    p.add_argument("--shape", type=int, nargs=3, default=(32, 320, 512), metavar=("Z", "Y", "X"))
    p.add_argument("--binary-dir", type=Path, default=ROOT / "build/msvc-multi/bench/fusion/Release")
    args = p.parse_args()
    sys.path.insert(0, str(volume.V1))
    from study import load_gpu

    gpu = load_gpu(args.binary_dir)
    shape = tuple(args.shape)
    rng = np.random.default_rng(volume.SEEDS[0])
    x = rng.standard_normal(shape + (2,), dtype=np.float32).view(np.complex64).reshape(shape)
    source = gpu.upload(shape, "CF32", x.tobytes())
    expected = mean_abs.python_reference(x)
    program = gpu.Program()
    if args.candidate in ("cooperative", "decomposed"):
        output, _ = program.compiled_region(source, json.dumps(mean_abs.STAGES), args.candidate == "cooperative")
    else:
        output = gpu.upload(expected.shape, "F32", bytes(expected.nbytes))
        mean_abs.local_kernel(program, source, output, args.candidate)
    program.prepare()
    np.testing.assert_allclose(np.frombuffer(output.download(), np.float32).reshape(output.shape), expected,
                               atol=volume.ATOL, rtol=volume.RTOL)
    program.sample(4)
    major = gpu.target()["cuda_runtime"] // 1000
    runtime = ctypes.WinDLL(str(Path(os.environ["CUDA_PATH"]) / "bin/x64" / f"cudart64_{major}.dll"))
    if runtime.cudaProfilerStart() != 0:
        raise RuntimeError("cudaProfilerStart failed")
    try:
        program.sample(1)
    finally:
        if runtime.cudaProfilerStop() != 0:
            raise RuntimeError("cudaProfilerStop failed")


if __name__ == "__main__":
    main()
