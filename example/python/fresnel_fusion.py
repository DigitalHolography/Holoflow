# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Compare equivalent Fresnel magnitude pipelines on one batch of a camera recording."""

import argparse
import math
from pathlib import Path

import holoflow as hf


MODES = {
    "decomposed": {"fuse_tasks": False},
    "cooperative": {"cooperative_fusion": True, "algebraic_simplification": False,
                    "fuse_specialized_fft": False},
    "compiled": {"cooperative_fusion": True, "algebraic_simplification": True},
    "manual": {"fuse_tasks": False},
}
OPTICS = {"lambda": 852e-9, "z": 0.492, "dx": 20e-6, "dy": 20e-6}


def fresnel_magnitude(field, optics=OPTICS, *, manual=False):
    """Propagate each Y×X plane independently and return unshifted F32 magnitude."""
    if field.dtype in (hf.uint8, hf.uint16, hf.float16):
        field = field.astype(hf.float32, node_id="widen")
    if manual:
        return hf.fresnel_diffraction(
            field, optics["lambda"], optics["dx"], optics["dy"], optics["z"],
            output_magnitude=True, node_id="magnitude",
        )

    h, w = field.shape[-2:]
    span = max(h, w)
    x = (hf.arange(0, w, 1) + ((span - w) // 2 - span / 2)) * optics["dx"]
    y = (hf.arange(0, h, 1) + ((span - h) // 2 - span / 2)) * optics["dy"]
    x, y = hf.meshgrid(x, y)
    phase = (hf.square(x) + hf.square(y)) * (math.pi / (optics["lambda"] * optics["z"]))
    lens = hf.exp(phase * 1j)
    product = hf.multiply(field, lens, node_id="product")
    return hf.abs(hf.fft.fft2(product, node_id="fft"), node_id="magnitude")


def trace_recording(path, batch, kind, optics=OPTICS, *, manual=False):
    def pipeline():
        field = hf.sources.holofile(path, batch_size=batch, end_frame=batch, loop=False).to("device")
        # Deterministic float fields derived from the camera samples used by the study.
        if kind == "f16":
            field = (field.astype(hf.float32) * 0.1).astype(hf.float16, node_id="quantize_field")
        elif kind == "f32":
            field = field.astype(hf.float32) * 0.5
        elif kind == "cf32":
            field = field.astype(hf.float32) * (0.5 + 0.25j) + (-32j)
        elif kind != "native":
            expected = {"u8": hf.uint8, "u16": hf.uint16}[kind]
            if field.dtype != expected:
                raise ValueError(f"The recording does not contain {kind} samples")
        return hf.sinks.numpy(fresnel_magnitude(field, optics, manual=manual), length=batch)

    return hf.trace(pipeline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--kind", choices=("native", "u8", "u16", "f16", "f32", "cf32"), default="native")
    parser.add_argument("--mode", choices=MODES, default="compiled")
    args = parser.parse_args()
    graph = trace_recording(args.recording, args.batch, args.kind, manual=args.mode == "manual")
    with graph.compile(**MODES[args.mode]) as run:
        run.start()
        magnitude = run.result()
        print(args.mode, magnitude.shape, magnitude.dtype,
              f"peak={magnitude.max():.6g}", run.cooperative_paths)
