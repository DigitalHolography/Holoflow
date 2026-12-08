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

"""Portable fusion corpus. Generation uses only the standard library."""

from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
VERSION = 2
SIZES = {"U8": 1, "U16": 2, "F32": 4, "CF32": 8, "F16": 2, "F64": 8}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identifier(kind, content):
    digest = sha256(canonical([VERSION, content]).encode()).hexdigest()[:20]
    return f"{kind}-{digest}"


class Graph:
    def __init__(self):
        self.nodes = {}
        self.edges = []
        self.inputs = {}

    def input(self, name, shape, dtype, distribution, stride=1):
        pitch = SIZES[dtype] * stride
        strides = []
        for extent in reversed(shape):
            strides.insert(0, pitch)
            pitch *= extent
        self.inputs[name] = dict(
            shape=list(shape),
            dtype=dtype,
            strides=strides,
            mem_loc="Device",
            offset=0,
            values=distribution,
        )
        return name

    def op(self, name, kind, *sources, **params):
        self.nodes[name] = {"type": kind, "params": params}
        for port, source in enumerate(sources):
            self.edges.append({"from": source, "out": 0, "to": name, "in": port})
        return name


def decomposed_id(case):
    backend = "pctclip-decomposed" if case.get("lineage") == "pctclip-display" else "primitive"
    return next((c["id"] for c in case["candidates"] if c["backend"] == backend), None)


def candidate(
    graph,
    outputs,
    backend,
    groups,
    reason=None,
    eligibility="eligible",
    *,
    exports=None,
    **options,
):
    """Crossing edges and named exports define each replacement's ABI."""
    regions = []
    lost = set()
    for i, group in enumerate(groups):
        exported = exports[i] if exports is not None else [group[-1]]
        interior = set(group) - set(exported)
        external = [
            e for e in graph.edges if e["to"] in group and e["from"] not in group
        ]
        lost.update(interior.intersection(outputs))
        lost.update(
            e["from"]
            for e in graph.edges
            if e["from"] in interior and e["to"] not in group
        )
        regions.append(dict(nodes=group, inputs=external, outputs=exported))
    if lost:
        eligibility, reason = (
            "invalid",
            "Replacement discards required value(s): " + ", ".join(sorted(lost)),
        )
    impl = dict(backend=backend, regions=regions, options=options)
    return {
        **impl,
        "eligibility": eligibility,
        "reason": reason or "Typed operations and observable ports are preserved.",
    }


def map_case(seed, variant):
    g = Graph()
    n = variant.get("n", 65536)
    x = g.input("x", [n], "F32", "signed", variant.get("stride", 1))
    steps = []
    for op in variant.get("ops", seed["ops"]):
        args = [x]
        if op in ("Add", "Maximum"):
            shape = [1] if variant.get("broadcast") and op == "Add" else [n]
            args.append(
                g.input("b", shape, "F32", "zero" if op == "Maximum" else "signed")
            )
        x = g.op(f"m{len(steps)}", op, *args)
        steps.append(x)
        if len(steps) == 1 and variant.get("half"):
            for target in ("F16", "F32"):
                x = g.op(
                    f"m{len(steps)}", "Conversion", x, target=target, strategy="Real"
                )
                steps.append(x)
    outputs = [x]
    if variant.get("shared"):
        outputs.append(steps[0])
    if variant.get("branch"):
        outputs.append(g.op("branch", "Square", steps[0]))
    candidates = []
    # Enumerate every partition by taking every subset of internal boundaries.
    for mask in range(1 << (len(steps) - 1)):
        boundaries = (
            [0]
            + [i for i in range(1, len(steps)) if mask & (1 << (i - 1))]
            + [len(steps)]
        )
        groups = [steps[a:b] for a, b in pairwise(boundaries)]
        backend = "primitive" if len(groups) == len(steps) else "cuda-map"
        candidates.append(candidate(g, outputs, backend, groups))
    if (
        seed["name"] == "map-abs-power"
        and len(steps) == 2
        and (variant.get("shared") or variant.get("branch"))
    ):
        candidates[0]["expected_contract"] = "ineligible"
        both = candidate(g, outputs, "cuda-map", [steps], exports=[steps])
        both["expected_contract"] = "eligible"
        candidates.append(both)
    if variant.get("half"):
        candidates.append(
            candidate(
                g,
                outputs,
                "cuda-map",
                [steps],
                "The case permits intermediate FP16 rounding differences within its output tolerance.",
                elide_half=True,
            )
        )
    return g, outputs, candidates


def topology_case(seed):
    g = Graph()
    x = g.input("x", [65536], "F32", "signed")
    if seed["recipe"] == "diamond":
        root = g.op("root", "Abs", x)
        left = g.op("left", "Sqrt", root)
        right = g.op("right", "Square", root)
        outputs = [g.op("joined", "Add", left, right)]
    else:
        first = g.op("first", "Abs", x)
        second = g.op("second", "Square", first)
        outputs = [g.op("end", "Square", second), first, second]
    return g, outputs, [candidate(g, outputs, "primitive", [[n] for n in g.nodes])]


def fft_case(seed, variant):
    recipe = seed["recipe"]
    g = Graph()
    if recipe == "fresnel-reference":
        dtype = variant["dtype"]
        field = g.input("x", [32, 320, 512], dtype, "camera")
        lens = g.input("lens", [320, 512], "CF32", "quadratic_lens")
        g.inputs[lens]["optics"] = {"lambda": 852e-9, "dx": 20e-6, "dy": 20e-6, "z": 0.492}
        convert = dtype in ("U8", "U16", "F16")
        if convert:
            field = g.op("widen", "Conversion", field, target="F32", strategy="Real")
        product = g.op("product", "Multiply", field, lens)
        spectrum = g.op("fft", "FFT2", product, axes=[-2, -1], inverse=False, norm="backward")
        outputs = [g.op("magnitude", "Abs", spectrum)]
        stages = list(g.nodes)
        manual_groups = [["widen"], stages[1:]] if convert else [stages]
        return g, outputs, [
            candidate(g, outputs, "primitive", [[n] for n in stages]),
            candidate(g, outputs, "fresnel-compiled", manual_groups if dtype == "F16" else [stages]),
            candidate(g, outputs, "fresnel-manual", manual_groups),
        ]
    shape = variant.get("shape", [8, 24, 32])
    x = g.input("x", shape, "F32" if recipe == "lens" else "CF32", "signed")
    norm = variant.get("norm", "backward")
    if recipe == "lens":
        lens = g.input("lens", shape[-2:], "CF32", "unit_phase")
        g.op("load", "Multiply", x, lens)
        g.op("fft", "FFT2", "load", inverse=False, axes=[-2, -1], norm=norm)
        end = g.op("magnitude", "Abs", "fft")
    elif recipe == "host-root":
        g.op("fft", "FFT", x, axis=0, inverse=False, norm="ortho")
        g.op("magnitude", "Abs", "fft")
        end = g.op("root", "Sqrt", "magnitude")
        outputs = (
            [end, "magnitude", "fft"] if variant.get("intermediate") else [end, "fft"]
        )
        return g, outputs, [candidate(g, outputs, "primitive", [[n] for n in g.nodes])]
    elif recipe in ("real", "abs"):
        g.op("fft", "FFT2", x, inverse=True, axes=[-2, -1], norm=norm)
        end = g.op("projection", "Real" if recipe == "real" else "Abs", "fft")
    else:
        g.op("fft", "FFT", x, axis=variant.get("axis", 0), inverse=False, norm=norm)
        g.op("magnitude", "Abs", "fft")
        end = g.op("power", "Square", "magnitude")
        if recipe == "bands":
            parts = []
            for begin, stop in ((0, 2), (5, 8)):
                slices = [dict(start=begin, stop=stop, step=1)] + [
                    dict(start=None, stop=None, step=1)
                ] * 2
                parts.append(g.op(f"slice{begin}", "Slice", end, slices=slices))
            end = g.op("packed", "Concatenate", *parts, axis=0)
    outputs = [end, "fft"] if variant.get("shared") else [end]
    steps = list(g.nodes)
    candidates = [candidate(g, outputs, "primitive", [[op] for op in steps])]
    if recipe in ("power", "bands"):
        candidates.append(candidate(g, outputs, "cuda-map", [["magnitude", "power"]]))
    candidates.append(candidate(g, outputs, "cufft-callback", [steps]))
    if recipe == "lens":
        candidates.append(
            candidate(
                g,
                outputs,
                "cufftdx",
                [steps],
                "Approximate FP16 transform subject to the case error budget.",
                "unknown",
            )
        )
    return g, outputs, candidates


def reduction_case(seed, variant):
    g = Graph()
    x = g.input("x", [16, 16, 256], "F32", "finite_signed")
    if seed["recipe"] == "host-sum":
        source = g.op("amplitude", "Abs", x) if variant.get("chain") else x
        square = g.op("squared", "Square", source)
        total = g.op(
            "total", "Sum", square, axis=[variant.get("axis", 0)], keepdims=False
        )
        outputs = [total, square] if variant.get("shared") else [total]
        return g, outputs, [candidate(g, outputs, "primitive", [[n] for n in g.nodes])]
    if seed["recipe"] == "minmax":
        low = g.op("low", "Min", x, axis=[0], keepdims=False)
        high = g.op("high", "Max", x, axis=[variant.get("max_axis", 0)], keepdims=False)
        steps = outputs = [low, high]
        mismatch = variant.get("max_axis") == 1
        fused = candidate(
            g,
            outputs,
            "cuda-minmax",
            [steps],
            exports=[outputs],
            eligibility="invalid" if mismatch else "eligible",
            reason="A single traversal cannot reduce both specified axes."
            if mismatch
            else None,
        )
        fused["fusion_kinds"] = ["Combined reductions"]
        fused["expected_contract"] = "ineligible" if mismatch else "eligible"
    else:
        square = g.op("squared", "Square", x)
        mean = g.op("mean", "Mean", square, axis=[0], keepdims=False)
        steps = [square, mean]
        outputs = [mean, square] if variant.get("shared") else [mean]
        fused = candidate(g, outputs, "cuda-transform-mean", [steps])
        fused["fusion_kinds"] = ["Reduction input fusion"]
        fused["expected_contract"] = (
            "ineligible" if variant.get("shared") else "eligible"
        )
    primitive = candidate(g, outputs, "primitive", [[n] for n in steps])
    return g, outputs, [primitive, fused]


def variations(seed, rng, extra):
    if seed.get("reduction_sample") and not seed.get("pipeline_sites"):
        yield from (("leading", {"axis": [0]}), ("trailing", {"axis": [-1]}),
                    ("whole", {"axis": [0, 1, 2]}))
        return
    if seed.get("reduction_sample"):
        yield "base", {}
        if seed["name"] == "pctclip-display":
            yield "u8-only", {"display_only": True}
            yield "1080p-u8", {"display_only": True, "shape": [1, 1080, 1920]}
        return
    if seed.get("pipeline_fixture"):
        yield "base", {}
        return
    if seed.get("recipe") == "fresnel-reference":
        for dtype in ("U8", "U16", "F16", "F32", "CF32"):
            yield dtype.lower(), {"dtype": dtype}
        return
    yield "base", {}
    if seed.get("recipe") == "host-root":
        yield "intermediate", {"intermediate": True}
        return
    if seed.get("recipe") == "host-sum":
        yield "chain", {"chain": True, "axis": -3}
        yield "shared", {"shared": True, "chain": True}
        return
    if seed.get("recipe") in ("diamond", "two-taps"):
        return
    if seed["family"] == "reduction":
        if seed["recipe"] == "minmax":
            yield "axis-alias", {"max_axis": -3}
            yield "different-axis", {"max_axis": 1}
        else:
            yield "shared", {"shared": True}
    elif seed["family"] == "map":
        yield "shared", {"shared": True}
        yield "branch", {"branch": True}
        yield "stride", {"stride": 2}
        yield "odd", {"n": 4093}
        if seed["name"] == "map-abs-power":
            yield "half", {"half": True}
        if "Add" in seed["ops"]:
            yield "broadcast", {"broadcast": True}
        for i in range(extra):
            ops = list(seed["ops"])
            ops.insert(rng.randrange(len(ops) + 1), rng.choice(["Abs", "Square"]))
            yield (
                f"generated-{i}",
                dict(
                    n=rng.randint(128, 131072),
                    stride=rng.choice([1, 2, 3]),
                    shared=rng.choice([False, True]),
                    ops=ops,
                ),
            )
    else:
        yield "shared", {"shared": True}
        if seed["recipe"] == "lens":
            yield "dx", {"shape": [2, 320, 512]}
        else:
            yield "ortho", {"norm": "ortho"}
        if seed["recipe"] == "power":
            yield "axis", {"axis": 2}
            yield "prime", {"shape": [131, 8, 16]}
        for i in range(extra):
            yield (
                f"generated-{i}",
                dict(
                    shape=[rng.randint(8, 32), rng.randint(8, 64), rng.randint(8, 64)],
                    shared=rng.choice([False, True]),
                ),
            )


def generate(seed_value=17, extra=0):
    if extra < 0:
        raise ValueError("extra must be nonnegative")
    from reduction_samples import sample_case, seeds as reduction_seeds

    seeds = [*json.loads((HERE / "seeds.json").read_text()), *reduction_seeds()]
    for seed in seeds:
        rng = random.Random(f"{seed_value}/{seed['name']}")
        for variation, settings in variations(seed, rng, extra):
            if seed.get("reduction_sample"):
                g, outputs, candidates = sample_case(seed, settings)
            elif seed.get("pipeline_fixture"):
                from pipeline_cases import pipeline_case
                g, outputs, candidates = pipeline_case(seed)
            elif seed.get("recipe") in ("diamond", "two-taps"):
                g, outputs, candidates = topology_case(seed)
            else:
                build = {"map": map_case, "fft": fft_case, "reduction": reduction_case}[seed["family"]]
                g, outputs, candidates = build(seed, settings)
            tolerance = (0, 0) if seed["family"] == "map" else (2e-5, 2e-5)
            if seed.get("recipe") == "minmax":
                tolerance = (0, 0)
            if settings.get("half"):
                # Below the FP16 normal range, rounding error is absolute. For |x| <=
                # 2^-14, squaring changes by about 2 * 2^-14 * 2^-25 at most.
                tolerance = (2e-3, 2**-38)
            elif variation == "dx":
                tolerance = (0.01, 0.01)
            x = dict(
                inputs=g.inputs,
                graph=dict(nodes=g.nodes, edges=g.edges),
                outputs=outputs,
                input_seed=seed_value,
                accuracy=dict(rtol=tolerance[0], peak_atol=tolerance[1]),
            )
            case_id = identifier("x", x)
            for c in candidates:
                c["id"] = identifier(
                    "candidate", [case_id, c["backend"], c["regions"], c["options"]]
                )
            yield dict(
                version=VERSION,
                id=case_id,
                family=seed["family"],
                lineage=seed["name"],
                **({"pipeline_sites": seed["pipeline_sites"], "provenance": seed["provenance"]}
                   if "pipeline_sites" in seed else {}),
                **({"host_study": True} if seed.get("host_study") else {}),
                variation=variation,
                split=seed.get("split", "development"),
                source=seed["source"],
                x=x,
                candidates=sorted(
                    candidates, key=lambda c: c["backend"] != "primitive"
                ),
            )
    from doppler_cases import cases as doppler_cases
    yield from doppler_cases(seed_value)
