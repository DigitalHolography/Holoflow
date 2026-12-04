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


def candidate_layout(row, candidate, include_names=False):
    if offer := candidate.get("host_offer"):
        recipe = offer["recipe"]
        nodes = row["x"]["graph"]["nodes"]
        units = [
            "[" + " → ".join(nodes[n]["type"] for n in r["nodes"]) + "]"
            for r in candidate["regions"]
        ]
        ports = ", ".join(
            f"{recipe['absorbed'][i]} → {p}" for p, i in enumerate(recipe["exports"])
        )
        return " ".join(units) + " · host ports " + ports
    if row["family"] == "map" or (row.get("pipeline_sites") and row["lineage"] != "fresnel-diffraction"):
        return region_layout(row, candidate)
    if row["family"] == "reduction":
        nodes = row["x"]["graph"]["nodes"]
        units = []
        for region in candidate["regions"]:
            ops = [
                nodes[n]["type"]
                + (
                    f"(axis={nodes[n]['params']['axis'][0]})"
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
        " → ".join(
            f"{n} ({nodes[n]['type']})" if include_names else nodes[n]["type"]
            for n in region["nodes"]
        )
        for region in candidate["regions"]
        if len(region["nodes"]) > 1
    ]
    desc = " · ".join(groups) or "Separate primitive operations"
    if candidate["options"]:
        desc += " · " + ", ".join(
            f"{k}={json.dumps(v)}" for k, v in candidate["options"].items()
        )
    return desc


HERE = Path(__file__).resolve().parent


def fusion_kinds(row, candidate):
    if candidate.get("fusion_kinds"):
        return candidate["fusion_kinds"]
    if candidate["backend"] == "primitive":
        return ["Primitive baseline"]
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


def dashboard_data(rows):
    seeds = {
        (s["name"], s["source"]): s["provenance"]
        for s in json.loads((HERE / "seeds.json").read_text(encoding="utf-8"))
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
                "family": row["family"],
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
                tasks=row.get("pointwise", {}),
                ablations=row.get("ablations", []),
                candidates=candidates,
                conditions=[],
            )
        size = sizes[row["id"]]
        base = next(c["id"] for c in size["candidates"] if c["backend"] == "primitive")
        base_samples = y["results"][base]["samples_us"]
        observations = []
        for c in size["candidates"]:
            result = y["results"][c["id"]]
            samples = result["samples_us"]
            us = median(samples) if samples else None
            observations.append(
                dict(
                    result=result,
                    us=us,
                    speed=median(base_samples) / us if base_samples and us else None,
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


def render(rows):
    data = json.dumps(
        dashboard_data(rows), ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    template = (HERE / "dashboard.html").read_text(encoding="utf-8")
    return (
        template.replace(
            "/* DASHBOARD_CSS */", (HERE / "dashboard.css").read_text(encoding="utf-8")
        )
        .replace(
            "/* DASHBOARD_JS */", (HERE / "dashboard.js").read_text(encoding="utf-8")
        )
        .replace("<!-- DASHBOARD_DATA -->", data.replace("<", "\\u003c"))
    )
