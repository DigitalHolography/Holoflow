# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Single-image display clipping with full-image or elliptical percentile samples."""
from math import prod


class PercentileClip:
    INPUT_DTYPE = "float32"
    OUTPUT_DTYPE = "uint8"
    FREQUENCIES = (1,)
    IMAGES = ((128, 192), (320, 512), (720, 1280))
    CANDIDATES = [
        dict(id="decomposed", label="Holonp sort, rank lookups and display primitives", role="reference",
             source="bench/fusion_v2/percentile_clip.py::PercentileClip"),
        dict(id="fused-display", label="Shared sort + fused rank lookup and display map", role="local",
             source="bench/fusion_v2/percentile_clip.py::local_program"),
        dict(id="cooperative", label="Holoflow cooperative compiler", role="compiler",
             source="holoflow::runtime::cooperative::lower"),
    ]

    def __init__(self, ellipse):
        self.ellipse = ellipse
        self.ID = "pctclip-ellipse" if ellipse else "pctclip-full-image"
        self.CONSTANT_INPUTS = {"low_rank", "high_rank", "levels"}
        self.STAGES = []
        samples = "input"
        if ellipse:
            samples = "samples"
            self.CONSTANT_INPUTS.add("roi_indices")
            self.STAGES.append(dict(name=samples, kind="Take", settings={"axis": None},
                                    inputs=["input", "roi_indices"]))
        self.STAGES.extend([
            dict(name="ordered", kind="SortFlattened", settings={}, inputs=[samples]),
            dict(name="lo", kind="Take", settings={}, inputs=["ordered", "low_rank"]),
            dict(name="hi", kind="Take", settings={}, inputs=["ordered", "high_rank"]),
            dict(name="span", kind="Subtract", settings={}, inputs=["hi", "lo"]),
            dict(name="centered", kind="Subtract", settings={}, inputs=["input", "lo"]),
            dict(name="normalized", kind="Divide", settings={"positive_only": True}, inputs=["centered", "span"]),
            dict(name="clipped", kind="Clip", settings={"min": 0, "max": 1}),
            dict(name="scaled", kind="Multiply", settings={}, inputs=["clipped", "levels"]),
            dict(name="display", kind="RoundToU8", settings={}),
        ])
        self.METADATA = dict(description=(
            "The 1st and 99th percentiles use lower ranks from " +
            ("a centered ellipse with radii 0.45 × width and 0.45 × height (pixel-center inclusion)."
             if ellipse else "every pixel in the image.") +
            " Both bounds apply to every pixel. Equal bounds produce a black image."))

    def prepare_inputs(self, shape):
        import numpy as np

        depth, h, w = shape
        if depth != 1:
            raise ValueError("Percentile clipping expects one image with shape (1, height, width)")
        params = dict(levels=np.array([255], np.float32))
        count = h * w
        if self.ellipse:
            y, x = np.ogrid[:h, :w]
            mask = (((x + 0.5) / w - 0.5) / 0.45)**2 + (((y + 0.5) / h - 0.5) / 0.45)**2 <= 1
            indices = np.flatnonzero(mask).astype(np.uint32)
            if not indices.size:
                raise ValueError("No pixel centers inside the ellipse")
            params["roi_indices"] = indices
            count = indices.size
        params["low_rank"] = np.array([(count - 1) // 100], np.uint32)
        params["high_rank"] = np.array([99 * (count - 1) // 100], np.uint32)
        return params

    @staticmethod
    def python_reference(image, low_rank, high_rank, levels, roi_indices=None):
        import numpy as np

        samples = image.ravel() if roi_indices is None else image.ravel()[roi_indices]
        lo, hi = np.percentile(samples, [1, 99], method="lower")
        if hi == lo:
            return np.zeros_like(image, dtype=np.uint8)
        normalized = np.clip((image - lo) / (hi - lo), 0, 1)
        return np.floor(normalized * levels + np.float32(0.5)).astype(np.uint8)

    @staticmethod
    def local_program(program, image, params):
        samples = image
        if "roi_indices" in params:
            samples = program.task("Take", '{"axis": null}', [image, params["roi_indices"]])
        ordered = program.task("SortFlattened", "{}", [samples])
        code = f'''extern "C" __global__ void map_kernel(
            const float *image, const float *sorted, const unsigned *low, const unsigned *high,
            const float *levels, unsigned char *display) {{
            unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {prod(image.shape)}) return;
            float lo = sorted[*low], hi = sorted[*high];
            float value = hi > lo ? (image[i] - lo) / (hi - lo) : 0.f;
            float scaled = fminf(1.f, fmaxf(0.f, value)) * *levels;
            display[i] = (unsigned char)__fadd_rn(scaled, 0.5f);
        }}'''
        output = program.map(code, [image, ordered, params["low_rank"], params["high_rank"], params["levels"]],
                             image.shape, "U8")
        return output, dict(backend="Holonp CUB radix sort + fused CUDA display map",
                            percentile_sample_count=prod(samples.shape), cuda_source=code)
