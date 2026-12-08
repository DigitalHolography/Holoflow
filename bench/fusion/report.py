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

"""Self-contained HTML view of measured fusion candidates."""

from graphlib import TopologicalSorter
from pathlib import Path
import json
from statistics import median

from cooperative import boundary, is_chain
from corpus import decomposed_id
from python_decomposition import python_decomposition, stencil_decomposition
from reduction_samples import EXPRESSIONS, seeds as reduction_seeds


def graph_listing(x):
    nodes = x["graph"]["nodes"]
    inputs = {n: [] for n in nodes}
    for edge in sorted(x["graph"]["edges"], key=lambda e: e["in"]):
        inputs[edge["to"]].append(edge)
    lines = [
        f"{n} = {d['dtype']}{d['shape']}   strides {d['strides']}"
        for n, d in x["inputs"].items()
    ]
    order = TopologicalSorter(
        {n: [e["from"] for e in edges] for n, edges in inputs.items()}
    )
    for n in order.static_order():
        if n in nodes:
            args = [
                e["from"] if e["out"] == 0 else f"{e['from']}[{e['out']}]"
                for e in inputs[n]
            ]
            args.extend(f"{k}={json.dumps(v)}" for k, v in nodes[n]["params"].items())
            lines.append(f"{n} = {nodes[n]['type']}({', '.join(args)})")
    return "\n".join([*lines, "return " + ", ".join(x["outputs"])])


def region_layout(row, candidate):
    x = row["x"]
    nodes = x["graph"]["nodes"]
    groups = [region["nodes"] for region in candidate["regions"]]
    covered = {name for group in groups for name in group}
    elide_half = candidate["options"].get("elide_half")

    def operation(name):
        node = nodes[name]
        if node["type"] == "Conversion":
            target = node["params"]["target"]
            return {"F16": "FP16", "F32": "FP32"}.get(target, target)
        return node["type"]

    kernels = []
    for region in candidate["regions"]:
        group = region["nodes"]
        ops = [
            operation(n)
            for n in group
            if not (elide_half and nodes[n]["type"] == "Conversion")
        ]
        if not is_chain(x, group) or len(region["outputs"]) > 1:
            ops = [
                f"{n}={operation(n)}("
                + ", ".join(
                    e["from"]
                    for e in sorted(x["graph"]["edges"], key=lambda e: e["in"])
                    if e["to"] == n
                )
                + ")"
                for n in group
            ]
            kernel = "[" + ", ".join(ops) + "]"
        else:
            kernel = "[" + " → ".join(ops) + "]"
        if len(region["outputs"]) > 1:
            kernel += " → {" + ", ".join(region["outputs"]) + "}"
        kernels.append(kernel)
    # A branch outside the candidate regions still runs as a standalone map.
    for name in sorted(nodes.keys() - covered):
        sources = [
            e["from"]
            for e in sorted(x["graph"]["edges"], key=lambda e: e["in"])
            if e["to"] == name
        ]
        kernels.append(f"[{name} = {operation(name)}({', '.join(sources)})]")
    layout = " ".join(kernels)
    return layout + (" · FP16 rounding skipped" if elide_half else "")


def doppler_layout(x, backend):
    # The catalog graph names upstream result ports. The stage boundaries
    # below describe the measured schedules in doppler_kernels and doppler_spatial.
    if x["doppler"] == "directional-flatfield":
        background = "[Combine bands]"
        if x["variant"] == "gaussian":
            background += " [Gaussian Y] [Gaussian X]"
        if backend == "primitive":
            return (f"[Sum positive band] [Sum negative band] {background} "
                    "2 × [Flatten channel] 4 × [Spatial tile sum] [Combine partial sums] [Rescale channels]")
        return (f"[Sum positive + negative bands] {background} "
                "[Flatten → joint spatial tile sums] [Combine partial sums] [Flatten → rescale channels]")
    schedules = {
        "negentropy": ("[Band magnitude × log] [Sum]", "[Band magnitude × log → Sum]"),
        "gaussian-width": ("[Total power] 4 × ([Lag component weight] [Sum]) [Guarded width]",
                           "[Total power + both complex lag sums] [Guarded width]"),
        "cumulative-frequency": ("[Fold bins] [Prefix sum] [First crossing]",
                                 "[Fold bins → total and validity → scan to first crossing]"),
        "band-ratio": ("[First band sum] [Last band sum] [Means → ratio]",
                       "[First + last band sums] [Means → ratio]"),
        "joint-moments": ("3 × ([Weight moment] [Sum])", "[Accumulate M0 + M1 + M2]"),
        "welch-average": ("[Pack windows] [FFT] [Power] [Average]",
                          "[Pack windows] [FFT] [Power → Average]"),
        "histogram-stretch": ("[Quantize] [Clear histogram] [Count bins] [Tile counts] "
                              "[Scan tile counts] [Full CDF] [Find limits] [Stretch]",
                              "[Clear histogram] [Quantize → count bins] [Tile counts] "
                              "[Scan tile counts] [Find limits in tiles] [Stretch]"),
        "masked-mean": ("[Mask] [NaN-aware mean] [Divide]", "[Mask → NaN-aware mean] [Divide]"),
        "nyquist-score": ("[Weight power] [Sum weighted power] [Sum power] [Score → threshold]",
                          "[Weighted + total power sums] [Score → threshold]"),
        "pca-rank": ("[Positive energy] [Sum] [Probabilities] [Rank]",
                     "[Positive energy → total → normalized rank]"),
        "peak-refinement": ("[Argmax] [Interpolate neighbors]", "[Argmax → interpolate neighbors]"),
        "weighted-rows": ("3 × ([Gather row term] [Sum]) [Add diagonal epsilon]",
                          "[Diagonal + both weighted row sums] [Add diagonal epsilon]"),
    }
    return schedules[x["doppler"]][backend == "doppler-fused"]


def candidate_layout(row, candidate, include_names=False):
    if "profile_layout" in candidate:
        return candidate["profile_layout"]
    if candidate["backend"] == "cub-min-max-mean":
        return "[Device-wide min + max + sum → finalize mean] → {min, max, mean}"
    if candidate["backend"] in ("cub-transform-reduce", "cub-transform-iterator-max"):
        return "[Abs → device-wide Max]"
    if "doppler" in row["x"]:
        if candidate["backend"] in ("doppler-block-mean", "doppler-block-normalize"):
            return candidate["options"]["layout"]
        return doppler_layout(row["x"], candidate["backend"])
    if row["lineage"] == "pctclip-display":
        if candidate["backend"] == "pctclip-decomposed":
            return "[Gather ellipse] [Sort] [Read ranks] [Lower clamp] [Upper clamp] [Min] [Max] [Scale → round → U8]"
        if candidate["backend"] in ("pctclip-fused-u8", "pctclip-tail-u8"):
            ranks = ("[Gather ellipse] [Sort all samples]" if candidate["backend"] == "pctclip-fused-u8"
                     else "[Gather ellipse → retain block tails] [Sort retained samples]")
            ports = ", ".join(row["x"]["outputs"])
            return f"{ranks} [Read ranks → clamp → scale → round → U8] → {{{ports}}}"
        if candidate["backend"] == "primitive":
            return "[PctClip] [Scaled U8 conversion]"
    if candidate["backend"] in ("study-separate-moments", "study-separate-reductions"):
        return f"{len(candidate['regions'])} specialized kernels · " + region_layout(row, candidate)
    if offer := candidate.get("host_offer"):
        recipe = offer["recipe"]
        nodes = row["x"]["graph"]["nodes"]
        if recipe["host"] == "tile":
            layout = region_layout(row, candidate)
        else:
            layout = " ".join(
                "[" + " → ".join(nodes[n]["type"] for n in r["nodes"]) + "]"
                for r in candidate["regions"]
            )
        ports = ", ".join(
            f"{recipe['absorbed'][i]} → {p}" for p, i in enumerate(recipe["exports"])
        )
        return layout + " · host ports " + ports
    if (row["family"] == "map" or candidate["backend"].startswith("study-")
            or (row.get("pipeline_sites") and row["lineage"] != "fresnel-diffraction")):
        return region_layout(row, candidate)
    if row["family"] == "reduction":
        nodes = row["x"]["graph"]["nodes"]
        units = []
        for region in candidate["regions"]:
            ops = [
                nodes[n]["type"]
                + (
                    f"(axis={','.join(map(str, nodes[n]['params']['axis']))})"
                    if "axis" in nodes[n]["params"]
                    else ""
                )
                for n in region["nodes"]
            ]
            joiner = " + " if candidate["backend"] == "cuda-minmax" else " → "
            units.append(
                "[" + joiner.join(ops) + "] → {" + ", ".join(region["outputs"]) + "}"
            )
        return " · ".join(units)
    nodes = row["x"]["graph"]["nodes"]
    if row.get("lineage") == "fresnel-diffraction":
        return " ".join(
            "[FresnelDiffraction]" if candidate["backend"] == "fresnel-manual" and len(region["nodes"]) > 1
            else "[" + " → ".join(nodes[n]["type"] for n in region["nodes"]) + "]"
            for region in candidate["regions"]
        )
    groups = [
        "[" + " → ".join(
            f"{n} ({nodes[n]['type']})" if include_names else nodes[n]["type"]
            for n in region["nodes"]
        ) + "]"
        for region in candidate["regions"]
    ]
    desc = " ".join(groups)
    if candidate["options"]:
        desc += " · " + ", ".join(
            f"{k}={json.dumps(v)}" for k, v in candidate["options"].items()
        )
    return desc


HERE = Path(__file__).resolve().parent


def fusion_kinds(row, candidate):
    if candidate["backend"] in ("study-separate-moments", "study-separate-reductions"):
        return ["Separate specialized reductions"]
    if candidate["backend"] == "primitive" and row.get("lineage") == "pctclip-display":
        return ["Production PctClip"]
    if candidate.get("fusion_kinds"):
        return candidate["fusion_kinds"]
    if candidate["backend"] == "primitive":
        return ["Decomposed reference"]
    nodes = row["x"]["graph"]["nodes"]
    kinds = []
    for region in candidate["regions"]:
        ops = [nodes[n]["type"] for n in region["nodes"]]
        if len(ops) < 2:
            continue
        if candidate["backend"] == "cuda-map":
            kinds.append(
                "Pointwise chain"
                if is_chain(row["x"], region["nodes"])
                else "Pointwise branches"
            )
        for i, op in enumerate(ops):
            if op in ("FFT", "FFT2"):
                if i:
                    kinds.append("FFT input fusion")
                if i + 1 < len(ops):
                    kinds.append("FFT output fusion")
        if "Slice" in ops and "Concatenate" in ops:
            kinds.append("Band packing")
    return list(dict.fromkeys(kinds)) or ["Other fusion"]


def lost_values(x, candidate):
    """Keep distinct witnesses when an interior value crosses two boundaries."""
    witnesses = []
    for region in candidate["regions"]:
        interior = set(region["nodes"]) - set(region["outputs"])
        for name in sorted(interior.intersection(x["outputs"])):
            witnesses.append(["Drops required output", name])
        for edge in x["graph"]["edges"]:
            if edge["from"] in interior and edge["to"] not in region["nodes"]:
                witnesses.append(
                    [
                        "Drops value used by another operation",
                        f"{edge['from']} → {edge['to']} (input {edge['in']})",
                    ]
                )
    return witnesses


def operation_families(x):
    if "doppler" in x:
        return ["Reductions", "FFTs"] if x["doppler"] == "welch-average" else ["Reductions"]
    ops = {node["type"] for node in x["graph"]["nodes"].values()}
    families = []
    for family, members in (
        ("Elementwise", {"Abs", "Square", "Sqrt", "Multiply", "Add", "Subtract", "Divide",
                         "Maximum", "Minimum", "Conversion", "Real", "Conj", "PctClip"}),
        ("Reductions", {"Min", "Max", "Mean", "Sum", "Percentile", "PctClip"}),
        ("Stencils", {"Correlate1d", "Convolve1d"}), ("FFTs", {"FFT", "FFT2"}),
        ("Matrix products", {"Matmul"}), ("Array operations", {"Slice", "Concatenate", "Transpose"}),
    ):
        if ops & members:
            families.append(family)
    return families or ["Other operations"]


def compiler_support(row, candidate, result, checks):
    backend = candidate["backend"]
    if "profile_layout" in candidate:
        return "Study fusion", "Measured by the absolute-reduction benchmark."
    if "doppler" in row.get("x", {}):
        return ("Decomposed reference" if backend == "primitive" else "Study fusion",
                "Handwritten GPU study schedule for the upstream function.")
    if backend == "pctclip-decomposed":
        return "Decomposed reference", "Explicit benchmark stages from resident F32 to display bytes."
    if backend in ("study-separate-moments", "study-separate-reductions"):
        return "Separate reductions", "Runs the specialized reductions separately."
    if row.get("lineage") == "pctclip-display" and backend == "primitive":
        return "Production PctClip", "Production PctClip followed by scaled U8 conversion."
    if backend == "primitive":
        disabled = checks.get("false", checks.get("decomposed", {}))
        if "witness" in disabled and disabled["witness"] is None:
            return "Decomposed reference", "Compiled and validated with fusion disabled."
        return "Decomposed reference", "Separate operations in the benchmark."
    valid = {mode: entry for mode, entry in checks.items() if isinstance(entry, dict)
             and "witness" in entry and not entry["witness"] and not entry.get("missing_selected_hosts")}
    offer = candidate.get("host_offer", {})
    if offer and not offer["rejection"]:
        recipe = offer["recipe"]
        names = row["x"]["graph"]["nodes"]
        for mode, entry in valid.items():
            for name, absorbed in entry.get("absorbed", {}).items():
                path = entry.get("host_paths", {}).get(name)
                if ([n for n in absorbed if n in names] == recipe["absorbed"] and path
                        and path == result.get("observed_backend") and result.get("status") == "validated"):
                    config = "Cooperative fusion enabled" if mode == "cooperative" else mode
                    return "Selected", f"{config} · {path} · {', '.join(recipe['absorbed'])}"
        if not offer["selected"]:
            return "Available, unselected", "Native discovery accepted this region and selected a different schedule."
        return "Unverified", "Discovery selected the region. Matching execution evidence is unavailable or fell back."
    if result.get("status") == "validated" and result.get("observed_backend") == backend:
        markers = set(valid.get("true", {}).get("compiled_markers", []))
        if backend == "fresnel-compiled" and "FusedFFT2" in valid.get("compiled", {}).get("compiled_markers", []):
            return "Selected", "Specialized FFT compilation · FusedFFT2"
        if backend == "task-FusedMatmul" and "FusedMatmul" in markers:
            return "Selected", "Default fusion · FusedMatmul"
        if backend == "cufft-callback":
            required = {
                "fft-power": {"cuFFT power store callback"},
                "fft-bands": {"cuFFT power store callback", "power_bands"},
                "ifft-real": {"cuFFT inverse projection store callback"},
                "ifft-magnitude": {"cuFFT inverse projection store callback"},
            }.get(row["lineage"])
            if required and required <= markers:
                return "Selected", "Default fusion · " + ", ".join(sorted(required))
    # A recorded negative is meaningful only for a probe which checked this schedule.
    if {"true", "false", "cooperative"} <= valid.keys() and valid["cooperative"].get("study_reduction_probe"):
        groups = [r for r in candidate["regions"] if len(r["nodes"]) > 1]
        matching_offer = None
        for other in row["candidates"]:
            native = other.get("host_offer", {})
            if len(groups) != 1 or not native or native["rejection"]:
                continue
            recipe = native["recipe"]
            if (set(groups[0]["nodes"]) == set(recipe["absorbed"])
                    and set(groups[0]["outputs"]) == {recipe["absorbed"][i] for i in recipe["exports"]}
                    and not backend.startswith("study-separate")):
                native_result = row["y"]["results"][other["id"]]
                status, detail = compiler_support(row, other, native_result, checks)
                if status == "Selected":
                    different = result.get("observed_backend") and result["observed_backend"] != native_result["observed_backend"]
                    label = "Same region, different implementation" if different else "Matching compiler region"
                    return label, f"Timed candidate {backend} · verified compiler path for this region · {detail}"
                matching_offer = ("Matching discovery region", f"Timed candidate {backend} · native offer {status} · {detail}")
        if matching_offer:
            return matching_offer
        return "No matching fusion", "Production and cooperative compilation did not select this benchmark implementation."
    return "Unverified", "No conclusive compiler evidence for this candidate at this shape."


def dashboard_data(rows):
    seeds = {
        (s["name"], s["source"]): s["provenance"]
        for s in [*json.loads((HERE / "seeds.json").read_text(encoding="utf-8")), *reduction_seeds()]
        if "provenance" in s
    }
    runs = {}
    for row in rows:
        y = row["y"]
        run = runs.setdefault(
            y.get("run_id", "Historical run"),
            {"metadata": y.get("metadata", {}), "cases": {}},
        )
        parent = row.get("parent_id", row["id"])
        origin = row.get("provenance") or seeds.get(
            (row["lineage"], row["source"]),
            {"source": "Unclassified", "relation": "Unreviewed source", "note": ""},
        )
        variation = row["variation"]
        construction = (
            "Seeded fuzz variation"
            if variation.startswith("generated-")
            else "Base fixture"
            if variation == "base"
            else "Curated variation"
        )
        case = run["cases"].setdefault(
            parent,
            {
                "id": parent,
                "lineage": row["lineage"],
                "variation": variation,
                "abs_profile": row.get("abs_profile", False),
                "family": row["family"],
                "families": operation_families(row["x"]),
                "operations": sorted({n["type"] for n in row["x"]["graph"]["nodes"].values()}),
                "expression": EXPRESSIONS.get(row["lineage"].removeprefix("reduce-"), ""),
                "split": row.get("split"),
                "reference": row["source"],
                "pipeline_sites": row.get("pipeline_sites", []),
                "origin": origin,
                "construction": construction,
                "sizes": {},
            },
        )
        sizes = case["sizes"]
        if row["id"] not in sizes:
            candidates = []
            for c in row["candidates"]:
                candidates.append(
                    dict(
                        id=c["id"],
                        backend=c["backend"],
                        compiler_selected=c.get(
                            "compiler_selected", c.get("host_offer", {}).get("selected", False)
                        ),
                        cooperative_pick=c.get("host_offer", {}).get("selected", False),
                        layout=candidate_layout(row, c),
                        kinds=fusion_kinds(row, c),
                        witnesses=lost_values(row["x"], c),
                        policies=c.get("policies", []),
                        exports=[
                            {
                                n: boundary(row["x"], r["nodes"]).get(n, [])
                                for n in r["outputs"]
                            }
                            for r in c["regions"]
                        ]
                        if "pointwise" in row
                        else [],
                    )
                )
            sizes[row["id"]] = dict(
                tiers=row.get("size", {}).get("tiers", ["original"]),
                shape=row["x"]["inputs"]["x"]["shape"],
                bytes=row.get("size", {}).get("primary_bytes"),
                graph=graph_listing(row["x"]),
                python=python_decomposition(row["x"]),
                reference_id=decomposed_id(row),
                tasks=row.get("pointwise", {}),
                ablations=row.get("ablations", []),
                candidates=candidates,
                conditions=[],
            )
        size = sizes[row["id"]]
        base = y["results"].get(size["reference_id"], {})
        base_samples = base.get("samples_us", []) if base.get("status") == "validated" else []
        observations = []
        for c, candidate in zip(size["candidates"], row["candidates"], strict=True):
            result = y["results"][c["id"]]
            samples = result["samples_us"]
            us = median(samples) if samples else None
            observations.append(
                dict(
                    result=result,
                    support=compiler_support(row, candidate, result, y.get("compiler", {})),
                    us=us,
                    speed=median(base_samples) / us if base_samples and us and result["status"] == "validated" else None,
                    paired_wins=sum(a < b for a, b in zip(samples, base_samples))
                    if base_samples and len(samples) == len(base_samples) and result["status"] == "validated" else None,
                    kept=c["id"] in y["ranking"]["candidates"],
                )
            )
        size["conditions"].append(
            dict(
                mode=y.get("mode", "historical"),
                ranking=y["ranking"]["status"],
                ring=y.get("ring"),
                compiler=y.get("compiler", {}),
                policies=y.get("policies", {}),
                observations=observations,
            )
        )
    return runs


def render(rows, tiles=(), catalog_ids=()):
    runs = dashboard_data(rows)
    if tiles:
        for run in runs.values():
            if any(c["lineage"] == "pctclip-lsci" for c in run["cases"].values()):
                run["stencil_study"] = [dict(t, python=stencil_decomposition(t["workload"])) for t in tiles if "workload" in t]
                run["stencil_metadata"] = next((t for t in tiles if "replays" in t), {})
                run["shipping"] = next((t for t in run["stencil_study"] if t["workload"] == "shipping"), None)
    data = json.dumps(
        runs, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    template = (HERE / "dashboard.html").read_text(encoding="utf-8")
    return (
        template.replace(
            "/* DASHBOARD_CSS */", (HERE / "dashboard.css").read_text(encoding="utf-8")
        )
        .replace(
            "/* DASHBOARD_JS */", (HERE / "dashboard.js").read_text(encoding="utf-8")
        )
        .replace("/* CATALOG_IDS */ []", json.dumps(list(catalog_ids)).replace("<", "\\u003c"))
        .replace("<!-- DASHBOARD_DATA -->", data.replace("<", "\\u003c"))
    )
