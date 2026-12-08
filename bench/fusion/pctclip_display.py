# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Exact finite-F32 ellipse percentile clipping schedules for the GPU study."""

import json
from math import prod

import numpy as np


def display_outputs(gpu, program, image, settings, exports, backend):
    depth, height, width = image.shape
    if settings.get("whole_image"):
        raise ValueError("Display schedules require discrete ellipse percentile ranks")
    roi = settings["roi"]
    y, x = np.ogrid[:height, :width]
    dx = (x.astype("f4") + 0.5) / width - roi["cx"]
    dy = (y.astype("f4") + 0.5) / height - roi["cy"]
    angle = np.float32(roi["angle"]) * np.float32(np.pi / 180)
    u = np.cos(angle) * dx + np.sin(angle) * dy
    v = -np.sin(angle) * dx + np.cos(angle) * dy
    rx, ry = np.float32(roi["rx"]), np.float32(roi["ry"])
    mask = u * u / (rx * rx) + v * v / (ry * ry) <= 1
    indices = np.flatnonzero(mask).astype("uint32")
    if not indices.size:
        raise ValueError("No pixels in the display ellipse")
    per_plane = indices.size
    count = depth * per_plane
    indices_gpu = gpu.upload([per_plane], "U32", indices.tobytes())

    def kernel(signature, elements, body):
        return f"""extern "C" __global__ void map_kernel({signature}) {{
            unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < {elements}u) {{ {body} }}
        }}"""

    ranks = np.array([settings["min_pct"], settings["max_pct"]], dtype="f4") / 100 * (count - 1)
    low, high = map(int, ranks)
    if backend == "pctclip-tail-u8":
        samples = program.pctclip_tails(image, indices_gpu, low, high)
        high -= count - samples.shape[0]
    else:
        gather = kernel(
            "const float *x, const unsigned *indices, float *out",
            count,
            f"out[i] = x[(i/{per_plane})*{height*width} + indices[i%{per_plane}]];",
        )
        samples = program.map(gather, [image, indices_gpu], [count], "F32")
    sorted_samples = program.sort_samples(samples)
    shape = image.shape
    elements = prod(shape)
    # The production scaled conversion uses F32 arithmetic and rounds positive
    # values by adding one half before truncating to an integer.
    quantize = """
        int q = hi == lo ? 0 : (int)((pixel - lo) * (255.0f / (hi - lo)) + 0.5f);
        display[i] = (unsigned char)min(max(q, 0), 255);
    """
    if backend != "pctclip-decomposed":
        # Both discrete ranks select actual source pixels. They are exactly the
        # extrema of the clipped image, including when both ranks tie.
        types = {"clipped": "F32", "display": "U8"}
        ports = {"clipped": "float *clipped", "display": "unsigned char *display"}
        signature = ", ".join(
            ["const float *x", "const float *sorted", *(ports[n] for n in exports)]
        )
        body = f"float lo=sorted[{low}], hi=sorted[{high}], pixel=fminf(fmaxf(x[i],lo),hi);"
        if "clipped" in exports:
            body += "clipped[i]=pixel;"
        bufs = program.map_outputs(
            kernel(signature, elements, body + quantize),
            [image, sorted_samples],
            shape,
            [types[n] for n in exports],
        )
        return dict(zip(exports, bufs, strict=True))

    bounds = program.map(
        kernel("const float *sorted, float *out", 2, f"out[i]=sorted[i == 0 ? {low} : {high}];"),
        [sorted_samples],
        [2],
        "F32",
    )
    clamp_args = "const float *x, const float *bounds, float *out"
    lower = program.map(
        kernel(clamp_args, elements, "out[i]=fmaxf(x[i],bounds[0]);"), [image, bounds], shape, "F32"
    )
    clipped = program.map(
        kernel(clamp_args, elements, "out[i]=fminf(x[i],bounds[1]);"), [lower, bounds], shape, "F32"
    )
    axes = json.dumps(dict(axis=[0, 1, 2], keepdims=True))
    minimum = program.task("Min", axes, [clipped])
    maximum = program.task("Max", axes, [clipped])
    signature = "const float *x, const float *minimum, const float *maximum, unsigned char *display"
    output = program.map(
        kernel(signature, elements, "float pixel=x[i], lo=*minimum, hi=*maximum;" + quantize),
        [clipped, minimum, maximum],
        shape,
        "U8",
    )
    values = {"clipped": clipped, "display": output}
    return {n: values[n] for n in exports}
