# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Portable descriptors for the source-matched HoloDoppler reductions."""

from corpus import Graph, candidate, identifier

UPSTREAM = "https://github.com/DigitalHolography/HoloDoppler/blob/00ad1d14b5459d32300e5f55ef519b6df423e2a3/holodoppler/"
# The stage descriptions name the actual resident schedules, including boundaries
# which both alternatives share (e.g. the FFT or optional Gaussian filter).
PATTERNS = {
    "negentropy": (
        "core/moments.py#L40-L51",
        "entropy",
        "Band magnitude × log → Sum",
        "Accumulate band magnitude × log",
    ),
    "gaussian-width": (
        "core/moments.py#L54-L75",
        "width",
        "Separate weighted terms and sums → guarded width",
        "Accumulate both complex lags and total → guarded width",
    ),
    "cumulative-frequency": (
        "core/moments.py#L21-L37",
        "frequency",
        "Fold bins → prefix volume → first crossing",
        "Accumulate total and validity → scan to first crossing",
    ),
    "band-ratio": (
        "pipelines/main_default.py#L453-L471",
        "first last ratio",
        "Separate masked sums → band means and ratio",
        "Joint band sums → band means and ratio",
    ),
    "joint-moments": (
        "core/moments.py#L10-L14",
        "m0 m1 m2",
        "Separate weighted terms and three sums",
        "Three weighted sums in one traversal",
    ),
    "welch-average": (
        "core/filtering.py#L614-L638",
        "power",
        "Pack windows → FFT → power volume → average",
        "Pack windows → FFT → accumulate power during averaging",
    ),
    "histogram-stretch": (
        "core/doppler_images.py#L122-L134",
        "adjusted",
        "Quantize → histogram → cumulative counts → limits → stretch",
        "Quantize into histogram → select limits by tile counts → stretch",
    ),
    "directional-flatfield": (
        "core/doppler_images.py#L23-L45",
        "positive negative",
        "Separate band sums → background → flattened planes → spatial sums → rescale",
        "Paired band sums → background → paired channel statistics → rescale",
    ),
    "masked-mean": (
        "core/filtering.py#L673-L688",
        "compensated",
        "Materialize masked plane → NaN-aware mean → divide",
        "Masked sum and valid count → divide",
    ),
    "nyquist-score": (
        "core/filtering.py#L383-L399",
        "score rejected",
        "Separate weighted and total mode powers → threshold",
        "Joint weighted and total mode powers → threshold",
    ),
    "pca-rank": (
        "core/filtering.py#L356-L376",
        "rank",
        "Positive energy → total → probabilities → rank",
        "Accumulate energy → compute rank from eigenvalues",
    ),
    "peak-refinement": (
        "core/shack_hartmann.py#L427-L455",
        "dy dx",
        "Batched argmax → neighbor interpolation",
        "Find first peak and interpolate its neighbors",
    ),
    "weighted-rows": (
        "core/shack_hartmann.py#L509-L519",
        "diagonal rhs_y rhs_x",
        "Separate row sum and two weighted row sums",
        "Accumulate diagonal and both right-hand sides together",
    ),
}


def cases(seed):
    for pattern, (site, ports, separate, fused) in PATTERNS.items():
        variants = {
            "welch-average": ["hann", "rectangular"],
            "directional-flatfield": ["base", "gaussian"],
            "pca-rank": ["effective", "participation", "fraction"],
            "cumulative-frequency": ["even", "odd"],
            "nyquist-score": ["even", "odd"],
            "band-ratio": ["base", "empty-band"],
        }.get(pattern, ["base"])
        for variant in variants:
            shape = {
                "welch-average": [37, 32, 48],
                "histogram-stretch": [4, 128, 128],
                "peak-refinement": [256, 17, 19],
                "pca-rank": [32, 1024],
                "weighted-rows": [256, 256],
                "nyquist-score": [32, 1024],
            }.get(pattern, [32, 37, 61]).copy()
            if variant == "odd":
                shape[0] += 1
            g = Graph()
            names = ["x", "sy", "sx"] if pattern == "weighted-rows" else ["x"]
            for name in names:
                kind = "CF32" if pattern in ("negentropy", "welch-average") else "F32"
                if pattern in ("weighted-rows", "pca-rank"):
                    kind = "F64"
                g.input(name, shape, kind, "doppler")
            outputs = ports.split()
            # Upstream Python function boundary, with independent named result ports.
            for port in outputs:
                g.op(port, pattern, *names, output=port, variant=variant)
            kinds = dict.fromkeys(outputs, "F32")
            for name in outputs:
                if name in {
                    "entropy",
                    "width",
                    "frequency",
                    "m0",
                    "m1",
                    "m2",
                    "diagonal",
                    "rhs_y",
                    "rhs_x",
                    "score",
                }:
                    kinds[name] = "F64"
            kinds.update(
                {n: dtype for n, dtype in (("rank", "U32"), ("rejected", "U8")) if n in outputs}
            )
            x = {
                "inputs": g.inputs,
                "graph": {"nodes": g.nodes, "edges": g.edges},
                "outputs": outputs,
                "output_dtypes": kinds,
                "doppler": pattern,
                "variant": variant,
                "input_seed": seed,
                "accuracy": {"rtol": 2e-5, "peak_atol": 1e-7},
            }
            cid = identifier("x", x)
            schedules = []
            layouts = [("primitive", separate), ("doppler-fused", fused)]
            if pattern == "masked-mean":
                layouts.extend(
                    [
                        ("doppler-block-mean", "[Block masked sum + valid count → mean] [Divide]"),
                        (
                            "doppler-block-normalize",
                            "[Block masked sum + valid count → mean → divide]",
                        ),
                    ]
                )
            for backend, layout in layouts:
                c = candidate(g, outputs, backend, [outputs], exports=[outputs], layout=layout)
                c["id"] = identifier("candidate", [cid, backend, c["regions"], c["options"]])
                c["fusion_kinds"] = [
                    "Study decomposition" if backend == "primitive" else "Reduction fusion"
                ]
                schedules.append(c)
            yield {
                "id": cid,
                "family": "reduction",
                "lineage": "doppler-" + pattern,
                "variation": variant,
                "x": x,
                "candidates": schedules,
                "split": "development",
                "source": UPSTREAM + site,
                "provenance": {
                    "source": "HoloDoppler",
                    "relation": "Pipeline fragment",
                    "note": site,
                },
            }
