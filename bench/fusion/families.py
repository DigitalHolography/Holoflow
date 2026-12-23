# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Finite mixed graphs for the compiler study. Each lineage stays in one split."""

from itertools import product

from corpus import Graph, canonical
from inventory import make_case, manifest

# (temporal depth, height, width). The odd sizes also exercise unaligned tails.
SHAPES = {"odd": (7, 5, 11), "even": (8, 8, 16), "tile": (16, 128, 192),
          "camera": (32, 320, 512), "large": (32, 800, 1024)}


def _unary(square):
    return "Square" if square else "Abs"


def _binary(multiply):
    return "Multiply" if multiply else "Add"


def _diamond(g, shape, flags):
    a, b, c, d, tap = flags
    x = g.input("x", shape, "F32", "finite_signed")
    offset = g.input("offset", shape[-1:], "F32", "finite_signed")
    root = g.op("root", _unary(a), x)
    left = g.op("left", _binary(b), root, offset)
    right = g.op("right", _unary(c), root)
    joined = g.op("joined", _binary(d), left, right)
    return [g.op("result", "Subtract", joined, x), left if tap else root]


def _nested(g, shape, flags):
    a, b, c, d, tap = flags
    x = g.input("x", shape, "F32", "finite_signed")
    # Keep both branches observable when the left branch squares its input.
    y = g.input("y", shape, "F32", "finite_signed")
    left = g.op("left", _unary(a), x)
    right = g.op("right", _binary(b), x, y)
    joined = g.op("joined", "Subtract", left, right)
    side = g.op("side", _binary(c), joined, left)
    center = g.op("center", _unary(d), joined)
    return [g.op("result", "Add", center, side), joined if tap else right]


def _weighted(g, shape, flags):
    a, b, c, d, tap = flags
    x = g.input("x", shape, "CF32", "finite_signed")
    w = g.input("weights", [shape[0], 1, 1], "F32", "finite_signed")
    mag = g.op("magnitude", "Abs", x)
    samples = g.op("samples", _unary(a), mag)
    values = g.op("values", _binary(b), *((samples, w) if c else (w, samples)))
    total = g.op("total", "Sum", values, axis=[0], keepdims=False)
    return [g.op("result", _unary(d), total), samples if tap else total]


def _moments(g, shape, flags):
    a, b, c, d, tap = flags
    x = g.input("x", shape, "F32", "finite_signed")
    w = g.input("weights", [shape[0], 1, 1], "F32", "finite_signed")
    samples = g.op("samples", _unary(a), x)
    weighted = g.op("weighted", "Multiply", *((samples, w) if b else (w, samples)))
    first = g.op("first", "Sum", samples, axis=[0], keepdims=True)
    second = g.op("second", "Sum", weighted, axis=[0], keepdims=True)
    combined = g.op("combined", _binary(c), first, second)
    image = g.op("image", _unary(d), combined)
    return [second, first, image, samples] if tap else [second, first, image]


def _masked(g, shape, flags):
    a, b, c, d, tap = flags
    x = g.input("x", shape, "F32", "finite_signed")
    zero = g.input("zero", [1], "F32", "zero")
    positive = g.op("mask", "Greater", *((x, zero) if a else (zero, x)))
    selected = g.op("selected", "Where", positive, x, zero)
    samples = g.op("samples", _unary(b), selected)
    total = g.op("total", "Sum", samples, axis=[0], keepdims=True)
    shifted = g.op("shifted", _binary(c), total, selected)
    return [g.op("result", _unary(d), shifted), positive if tap else total]


def _project(g, shape, flags):
    a, b, c, d, tap = flags
    depth, height, width = shape
    x = g.input("x", [depth, height * width], "CF32", "finite_signed")
    basis = g.input("basis", [depth, depth // 2], "CF32", "finite_signed")
    pixels = g.op("pixels", "Transpose", x, axes=[1, 0])
    left = g.op("left", "Conj", pixels) if a else pixels
    right = g.op("right", "Conj", basis) if b else basis
    projection = g.op("product", "Matmul", left, right, math_mode="default")
    field = g.op("field", "Conj", projection) if c else projection
    mag = g.op("magnitude", "Abs", field)
    values = g.op("power", "Square", mag) if d else mag
    result = g.op("result", "Sum", values, axis=[1], keepdims=False)
    return [result, field] if tap else [result]


def _pair(g, shape, flags):
    a, b, c, d, tap = flags
    depth, height, width = shape
    x = g.input("x", [depth, height * width], "CF32", "finite_signed")
    basis = g.input("basis", [depth, depth // 2], "CF32", "finite_signed")
    pixels = g.op("pixels", "Transpose", x, axes=[1, 0])
    left = g.op("left", "Conj", pixels) if a else pixels
    right = g.op("right", "Conj", basis)
    first = g.op("first", "Matmul", left, basis, math_mode="default")
    second = g.op("second", "Matmul", left, right, math_mode="default")
    field = g.op("field", "Conj", first) if b else first
    combined = g.op("combined", _binary(c), field, second)
    values = g.op("values", _unary(d), combined)
    return [values, first if tap else second]


def _temporal(g, shape, flags):
    a, b, c, d, tap = flags
    x = g.input("x", shape, "F32", "finite_signed")
    samples = g.op("samples", _unary(a), x)
    spectrum = g.op("spectrum", "FFT", samples, axis=0, inverse=False, norm="ortho")
    source = g.op("source", "Conj", spectrum) if b else spectrum
    spatial = g.op("spatial", "FFT2", source, axes=[-2, -1], inverse=False, norm="ortho")
    field = g.op("field", "Conj", spatial) if c else spatial
    mag = g.op("magnitude", "Abs", field)
    power = g.op("power", "Square", mag) if d else mag
    return [power, spectrum] if tap else [power]


def _shared_spectrum(g, shape, flags):
    a, b, c, d, tap = flags
    x = g.input("x", shape, "F32", "finite_signed")
    lens = g.input("lens", shape[-2:], "CF32", "unit_phase")
    spectrum = g.op("spectrum", "FFT", x, axis=0, inverse=False, norm="ortho")
    # A general complex lens prevents assuming both signs stay conjugate.
    field = g.op("field", "Multiply", *((spectrum, lens) if a else (lens, spectrum)))
    spatial = g.op("spatial", "FFT2", field, axes=[-2, -1], inverse=False, norm="ortho")
    power = g.op("power", _unary(b), spatial)
    side = g.op("side", _unary(c), spectrum)
    combined = g.op("combined", _binary(d), power, side)
    return [combined, spectrum] if tap else [combined, side]


# The split belongs to the entire construction, including all its sizes and seeds.
FAMILIES = {
    "broadcast-diamond": ("development", "map", _diamond),
    "weighted-reduction": ("development", "reduction", _weighted),
    "projection": ("development", "matmul", _project),
    "temporal-spatial": ("development", "fft", _temporal),
    "nested-diamond": ("held-out", "map", _nested),
    "shared-moments": ("held-out", "reduction", _moments),
    "masked-broadcast": ("held-out", "reduction", _masked),
    "paired-projection": ("held-out", "matmul", _pair),
    "shared-spectrum": ("held-out", "fft", _shared_spectrum),
}


def mixed_cases(*, sizes=("odd", "even"), families=tuple(FAMILIES), seed=17):
    for lineage in families:
        split, family, build = FAMILIES[lineage]
        for flags in product((False, True), repeat=5):
            for size in sizes:
                g = Graph()
                outputs = build(g, SHAPES[size], flags)
                constants = [n for n, d in g.inputs.items() if d["values"] in ("zero", "unit_phase")]
                case = make_case(g, outputs, family=family, lineage=lineage, split=split, seed=seed,
                                 tolerance=2e-5 if family != "map" else 0, constants=constants)
                yield dict(case, source="bench/fusion/families.py", size=size)


def sensor_cases(*, sizes=("odd", "even"), seed=17):
    """Development-only ablation. Keep these out of the frozen generalization split."""
    for (depth, dtype, norm, callback, size) in product(
            (15, 16, 31, 32), ("U8", "F32"), ("backward", "ortho"), (True, False), sizes):
        _, h, w = SHAPES[size]
        g = Graph()
        samples = g.input("x", [depth, h, w], dtype, "camera" if dtype == "U8" else "finite_signed")
        if dtype == "U8":
            samples = g.op("samples", "Conversion", samples, target="F32", strategy="Real")
        spectrum = g.op("frequency", "FFT", samples, axis=0, norm=norm, inverse=False,
                        allow_load_callback=callback)
        value = g.op("amplitude", "Abs", spectrum)
        for i, op in enumerate(("Square", "Abs", "Square", "Abs")):
            value = g.op(f"p{i}", op, value)
        case = make_case(g, [spectrum, value], family="fft", lineage="development-sensor",
                         split="development", seed=seed, tolerance=2e-5)
        yield dict(case, source="bench/fusion/families.py", size=size)


def product_fft_cases(*, sizes=("odd", "camera", "large"), seed=17):
    """Development-only matrix products feeding FFT2, with explicit boundaries."""
    # Variant, batch (zero means rank two), first row, row count, transpose, magnitude.
    variants = [
        ("one", 0, 31, 1, True, False),
        ("partial-four", 2, 1, 3, False, True),
        ("partial-eight", 0, 25, 7, True, True),
        ("ortho", 1, 4, 8, False, False),
        ("multi-group", 0, 13, 11, False, True),
        ("four-windows", 4, 15, 17, True, True),
        ("tap", 0, 2, 3, True, True),
        ("copy", 0, 2, 3, True, True),
        ("no-load", 0, 2, 3, True, True),
        ("no-store", 0, 2, 3, True, True),
        ("source-rounding", 0, 2, 3, True, True),
    ]
    for size in sizes:
        _, h, w = SHAPES[size]
        for variant, batch, start, k, transpose, magnitude in variants:
            g = Graph()
            prefix = [batch] if batch else []
            x = g.input("x", [*prefix, 32, h * w], "U8", "camera")
            coeff = g.input("coeff", [*prefix, 32, 32], "F32", "finite_signed")
            weight = g.input("weight", [h, w], "CF32", "finite_signed")
            if transpose:
                coeff = g.op("transposed", "Transpose", coeff, axes=[0, 2, 1] if batch else [1, 0])
            full = dict(start=None, stop=None, step=1)
            slices = [full] * len(prefix) + [dict(full, start=start, stop=start + k), full]
            coeff = g.op("selected", "Slice", coeff, slices=slices)
            samples = g.op("samples", "Conversion", x, target="F32", strategy="Real")
            matrix = g.op("matrix", "Matmul", coeff, samples, math_mode="default",
                          allow_u8_rounding=variant != "source-rounding")
            planes = g.op("planes", "Reshape", matrix, shape=[*prefix, k, h, w], copy=variant == "copy")
            weighted = g.op("weighted", "Multiply", planes, weight)
            result = g.op("fft", "FFT2", weighted, axes=[-2, -1], inverse=False,
                          norm="ortho" if variant == "ortho" else "backward",
                          allow_load_callback=variant != "no-load", allow_store_callback=variant != "no-store")
            if magnitude:
                result = g.op("magnitude", "Abs", result)
            exports = [result, matrix] if variant == "tap" else [result]
            case = make_case(g, exports, family="fft", lineage="development-product-fft",
                             split="development", seed=seed, tolerance=2e-5)
            yield dict(case, source="bench/fusion/families.py", size=size, variation=variant)


if __name__ == "__main__":
    print(canonical(manifest(mixed_cases(sizes=tuple(SHAPES)))))
