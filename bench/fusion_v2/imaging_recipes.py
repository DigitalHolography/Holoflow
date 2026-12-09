# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Cooperative-only compilation against five shipped imaging specializations."""
import json


def op(name, kind, *inputs, **settings):
    return dict(name=name, kind=kind, inputs=list(inputs), settings=settings)


class ImagingRecipe:
    INPUT_DTYPE = OUTPUT_DTYPE = "float32"
    CONSTANT_INPUTS = set()
    FREQUENCIES = (4, 32)
    IMAGES = ((64, 96), (320, 512))

    def __init__(self):
        self.CANDIDATES = [
            dict(id="decomposed", role="reference", label="Holonp primitives",
                 source=f"bench/fusion_v2/imaging_recipes.py::{type(self).__name__}"),
            dict(id="specialized", role="local", label=f"Explicit {self.SPECIALIZED[-1]['kind']}",
                 source=self.SOURCE),
            dict(id="cooperative", role="compiler", label="Holoflow cooperative compiler",
                 source="holoflow::runtime::cooperative::lower"),
        ]

    def local_program(self, program, field, params):
        inputs = dict(input=field, **params)
        used = {port for stage in self.SPECIALIZED for port in stage["inputs"]}
        output, raw = program.compiled_graph({k: v for k, v in inputs.items() if k in used},
            json.dumps(self.SPECIALIZED), False, self.CONSTANT_INPUTS & used)
        return output, dict(json.loads(raw), backend=self.SPECIALIZED[-1]["kind"])


class Gram(ImagingRecipe):
    ID = "matmul-gram"
    INPUT_DTYPE = "uint8"
    FREQUENCIES = (1, 2, 4)
    IMAGES = ((32, 320 * 512),)
    AXES = ("batch", "frames", "pixels")
    SOURCE = "src/holotask/src/syncs/pca.cc::FusedMatmulFactory"
    STAGES = [op("converted", "Cast", "input", target="F32"),
              op("transposed", "Transpose", "converted", axes=[0, 2, 1]),
              op("gram", "Matmul", "converted", "transposed")]
    SPECIALIZED = [op("gram", "FusedMatmul", "input", gram=True)]
    METADATA = dict(description="U8 camera frames, 32 per batch, with each 320 × 512 image flattened. "
                                "The full symmetric 32 × 32 Gram matrix is retained in float32.")

    @staticmethod
    def python_reference(x):
        import numpy as np
        frames = x.astype(np.float32)
        return frames @ frames.transpose(0, 2, 1)


class Projection(Gram):
    ID = "matmul-projection"
    OUTPUT_DTYPE = "float16"
    METADATA = dict(description="Select coefficient columns 2–5 (zero-based) and project 32 camera frames "
                                "to four component images, using half-precision operands and output.")
    STAGES = [op("vectors_half", "Cast", "vectors", target="F16"),
              op("transposed", "Transpose", "vectors_half", axes=[0, 2, 1]),
              op("selected", "Slice", "transposed", slices=[{}, {"start": 2, "stop": 6}, {}]),
              op("frames_half", "Cast", "input", target="F16"),
              op("projected", "Matmul", "selected", "frames_half")]
    SPECIALIZED = [op("transposed", "Transpose", "vectors", axes=[0, 2, 1]),
                   STAGES[2], op("projected", "FusedMatmul", "selected", "input", gram=False)]
    RTOL, ATOL = 1e-3, 2e-3

    @staticmethod
    def prepare_inputs(shape):
        import numpy as np
        rng = np.random.default_rng(42)
        return dict(vectors=rng.uniform(-0.25, 0.25, (shape[0], 32, 32)).astype(np.float32))

    @staticmethod
    def python_reference(x, vectors):
        import numpy as np
        selected = vectors.astype(np.float16).transpose(0, 2, 1)[:, 2:6, :]
        frames = x.astype(np.float16)
        return (selected.astype(np.float32) @ frames.astype(np.float32)).astype(np.float16)


class PhaseCorrection(ImagingRecipe):
    ID = "phase-correction"
    INPUT_DTYPE = OUTPUT_DTYPE = "complex64"
    SOURCE = "src/holotask/src/syncs/correct_phase.cu::FusedPhaseCorrectionFactory"
    CONSTANT_INPUTS = {"horizontal", "vertical", "defocus", "minus_i"}
    SLICES = [op(f"c{i}", "Slice", "coefficients", slices=[dict(start=i, stop=i+1)]) for i in range(3)]
    STAGES = [*SLICES,
              op("tip", "Multiply", "horizontal", "c0"), op("tilt", "Multiply", "vertical", "c1"),
              op("linear", "Add", "tip", "tilt"), op("focus", "Multiply", "defocus", "c2"),
              op("phase", "Add", "linear", "focus"), op("angle", "Multiply", "minus_i", "phase"),
              op("rotation", "Exp", "angle"), op("corrected", "Multiply", "input", "rotation")]
    SPECIALIZED = [*SLICES, op("corrected", "FusedPhaseCorrection", "input", "horizontal", "c0",
                               "vertical", "c1", "defocus", "c2", scalar_real=0.0)]

    @staticmethod
    def prepare_inputs(shape):
        import numpy as np
        h, w = shape[-2:]
        x, y = np.meshgrid(np.linspace(-1, 1, w, dtype=np.float32), np.linspace(-1, 1, h, dtype=np.float32))
        return dict(horizontal=x, vertical=y, defocus=2*(x*x+y*y)-1,
                    coefficients=np.array([0.75, -1.25, 0.4], np.float32), minus_i=np.array([-1j], np.complex64))

    @staticmethod
    def python_reference(field, horizontal, vertical, defocus, coefficients, minus_i):
        import numpy as np
        phase = horizontal * coefficients[0] + vertical * coefficients[1] + defocus * coefficients[2]
        return field * np.exp(minus_i * phase)


class SpatialFlatfield(ImagingRecipe):
    ID = "spatial-flatfield"
    SOURCE = "src/holotask/src/syncs/flatfield.cu::FusedSpatialFlatfieldFactory"
    CONSTANT_INPUTS = {"horizontal", "vertical"}
    STAGES = []
    for axis, source, weights, taps in ((-1, "input", "horizontal", 5), (-2, "blur_x", "vertical", 3)):
        suffix = "x" if axis == -1 else "y"
        pads = [[0, 0] for _ in range(3)]
        pads[axis] = [taps//2, taps//2]
        STAGES.extend([op("pad_"+suffix, "Pad", source, pad_width=pads, mode="edge"),
                       op("window_"+suffix, "SlidingWindowView", "pad_"+suffix, axis=axis, window_shape=taps),
                       op("weighted_"+suffix, "Multiply", "window_"+suffix, weights),
                       op("blur_"+suffix, "Sum", "weighted_"+suffix, axis=[-1], keepdims=False)])
    STAGES.append(op("corrected", "Subtract", "input", "blur_y"))
    SPECIALIZED = [op("corrected", "FusedSpatialFlatfield", "input", "horizontal", "vertical")]

    @staticmethod
    def prepare_inputs(shape):
        import numpy as np
        return dict(horizontal=np.array([1, 4, 6, 4, 1], np.float32)/16,
                    vertical=np.array([1, 2, 1], np.float32)/4)

    @staticmethod
    def python_reference(image, horizontal, vertical):
        import numpy as np
        padded = np.pad(image, ((0, 0), (0, 0), (2, 2)), mode="edge")
        blur_x = (np.lib.stride_tricks.sliding_window_view(padded, 5, axis=-1) * horizontal).sum(axis=-1)
        padded = np.pad(blur_x, ((0, 0), (1, 1), (0, 0)), mode="edge")
        background = (np.lib.stride_tricks.sliding_window_view(padded, 3, axis=-2) * vertical).sum(axis=-1)
        return image - background


class Filter2D(ImagingRecipe):
    ID = "filter2d-bandpass"
    SOURCE = "src/holotask/src/syncs/filter2d.cu::Filter2DFactory"
    CONSTANT_INPUTS = {"response"}
    STAGES = [op("spectrum", "RFFT2", "input", axes=[-2, -1], norm="backward"),
              op("weighted", "Multiply", "spectrum", "response"),
              op("filtered", "IRFFT2", "weighted", axes=[-2, -1], norm="backward")]
    SPECIALIZED = [op("filtered", "FusedFilter2D", "input", r_inner=2, s_inner=2, r_outer=18, s_outer=4,
                      normalize=True)]
    METADATA = dict(description="Normalized float32 radial bandpass in spatial-frequency bins. Inner cutoff 2 "
                                "with a 2-bin cosine transition, outer cutoff 18 with a 4-bin transition.")

    @staticmethod
    def prepare_inputs(shape):
        import numpy as np
        h, w = shape[-2:]
        if w % 2:
            raise ValueError("This real FFT study uses even image widths")
        fy = np.arange(h, dtype=np.float32)
        fy[fy > h//2] -= h
        radius = np.hypot(fy[:, None], np.arange(w//2 + 1, dtype=np.float32))
        def lowpass(cutoff, transition):
            return np.where(radius < cutoff, 1., np.where(radius < cutoff + transition,
                            np.cos((radius-cutoff)/transition * np.float32(np.pi/2)), 0.)).astype(np.float32)
        return dict(response=lowpass(18, 4) * (1 - lowpass(2, 2)))

    @staticmethod
    def python_reference(image, response):
        import numpy as np
        spectrum = np.fft.rfft2(image, axes=(-2, -1)).astype(np.complex64)
        return np.fft.irfft2(spectrum * response, s=image.shape[-2:], axes=(-2, -1)).astype(np.float32)
