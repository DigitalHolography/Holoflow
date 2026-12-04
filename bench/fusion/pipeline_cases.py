# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Source-matched fragments. Inputs can be taken at an interior pipeline boundary."""

from corpus import Graph, candidate


def pipeline_case(seed):
    g = Graph()
    recipe = seed["recipe"]
    variants = []

    def task(kind, bindings, settings, *tags):
        row = candidate(g, outputs, "task-" + kind, [list(g.nodes)],
                        bindings=bindings, settings=settings)
        row["fusion_kinds"] = list(tags)
        variants.append(row)

    def proposed(reason, *tags):
        row = candidate(g, outputs, "proposed", [list(g.nodes)], exports=[outputs],
                        eligibility="unknown", reason=reason)
        row["fusion_kinds"] = list(tags)
        variants.append(row)

    def fft2(field, name="fft", inverse=False, norm="backward"):
        return g.op(name, "FFT2", field, axes=[-2, -1], inverse=inverse, norm=norm)

    if recipe in ("center_roi", "conj_product", "phase_multiply"):
        shape = [4, 64, 96] if recipe == "phase_multiply" else [128, 192]
        center = recipe == "center_roi"
        x = g.input("x", shape, "F32" if center else "CF32", "finite_signed")
        settings = dict(axes=[-2, -1], inverse=not center, norm="backward", load=recipe)
        bindings = [x]
        if center:
            roi = g.input("roi", shape, "F32", "ellipse")
            mean = g.input("roi_mean", [1, 1], "F32", "roi_mean")
            centered = g.op("centered", "Subtract", x, mean)
            masked = g.op("masked", "Multiply", centered, roi)
            outputs = [fft2(g.op("complex", "Conversion", masked, target="CF32", strategy="Real"))]
            bindings.extend([roi, mean])
        else:
            if recipe == "conj_product":
                operand = g.input("reference", shape, "CF32", "held_spectrum")
                factor = g.op("conjugated", "Conj", operand)
                project, settings["projection"] = "Abs", "abs"
            else:
                operand = factor = g.input("ramp", shape[-2:], "CF32", "translation_ramp")
                project, settings["projection"] = "Real", "real"
            bindings.append(operand)
            product = g.op("product", "Multiply", x, factor)
            outputs = [g.op("projected", project, fft2(product, inverse=True))]
        tags = ["FFT input fusion"] if center else ["FFT input fusion", "FFT output fusion"]
        task("FFT2", bindings, settings, *tags)
    elif recipe == "angular-spectrum":
        x = g.input("x", [4, 64, 96], "F32", "finite_signed")
        transfer = g.input("transfer", [64, 96], "CF32", "angular_transfer")
        optics = {"lambda": 852e-9, "dx": 20e-6, "dy": 20e-6, "z": 50e-6}
        g.inputs[transfer]["optics"] = optics
        cast = g.op("complex", "Conversion", x, target="CF32", strategy="Real")
        product = g.op("filtered", "Multiply", fft2(cast), transfer)
        # The C++ task leaves both cuFFT transforms unnormalized.
        outputs = [fft2(product, "inverse", inverse=True, norm="forward")]
        task("AngularSpectrum", [x], optics, "FFT input fusion")
    elif recipe in ("m0", "m1", "m2"):
        x = g.input("x", [4, 16, 24, 32], "CF32", "finite_signed")
        value = g.op("magnitude", "Abs", x)
        if recipe != "m0":
            # Weights are constant upstream. The M2 path squares them before use.
            weights = g.input("weights", [1, 16, 1, 1], "F32", "frequency_" + recipe)
            value = g.op("weighted", "Multiply", weights, value)
        settings = dict(axis=[-3], keepdims=True)
        outputs = [g.op("moment", "Mean", value, **settings)]
        if recipe == "m0":
            task("MeanAbs", [x], settings, "Reduction input fusion")
        else:
            proposed("The weighted mean needs a frequency-indexed load and a magnitude transform "
                     "inside the same reduction.", "Reduction input fusion")
    elif recipe == "complex-bands":
        x = g.input("x", [4, 32, 24, 32], "F32", "finite_signed")
        fft = g.op("fft", "FFT", x, axis=1, inverse=False, norm="backward")
        parts = []
        for name, lo, hi in (("positive", 2, 6), ("negative", 26, 30)):
            slices = [dict(start=None, stop=None, step=1) for _ in range(4)]
            slices[1] = dict(start=lo, stop=hi, step=1)
            parts.append(g.op(name, "Slice", fft, slices=slices))
        outputs = [g.op("bands", "Concatenate", *parts, axis=1)]
        proposed("Pack two complex bands directly from the FFT store along axis 1, preserving "
                 "the batch, band order and phase.", "FFT output fusion", "Band packing")
    elif recipe == "welch-taper":
        x = g.input("x", [32, 24, 32], "CF32", "finite_signed")
        taper = g.input("taper", [32, 1, 1], "F32", "hann_periodic")
        windowed = g.op("windowed", "Multiply", x, taper)
        fft = g.op("fft", "FFT", windowed, axis=0, inverse=False, norm="ortho")
        mag = g.op("magnitude", "Abs", fft)
        outputs = [g.op("power", "Square", mag)]
        variants.append(candidate(g, outputs, "cufft-callback", [[windowed], [fft, mag, *outputs]]))
        proposed("Apply the time-indexed taper in the FFT load and compute power in its store.",
                 "FFT input fusion", "FFT output fusion")
    elif recipe == "pca-gram":
        x = g.input("x", [1, 32, 320 * 512], "U8", "camera")
        widened = g.op("widened", "Conversion", x, target="F32", strategy="Real")
        transpose = g.op("transposed", "Transpose", widened, axes=[0, 2, 1])
        outputs = [g.op("gram", "Matmul", widened, transpose, math_mode="default")]
        task("FusedMatmul", [x], {"gram": True}, "Matmul input fusion")
    elif recipe == "lsci-moments":
        x = g.input("x", [32, 24, 32], "F32", "finite_signed")
        settings = dict(axis=[0], keepdims=False)
        first = g.op("first", "Mean", x, **settings)
        square = g.op("squared", "Square", x)
        second = g.op("second", "Mean", square, **settings)
        outputs = [first, second]
        variants.append(candidate(g, outputs, "cuda-transform-mean", [[first], [square, second]]))
        proposed("Accumulate the first and second moments of the same shifted samples in one "
                 "traversal and export both means.", "Combined reductions", "Reduction input fusion")
    else:
        raise ValueError(f"Unknown pipeline fixture {recipe}")

    primitive = candidate(g, outputs, "primitive", [[n] for n in g.nodes])
    return g, outputs, [primitive, *variants]
