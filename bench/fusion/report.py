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
from html import escape
import json
from statistics import median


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


def map_kernel_layout(row, candidate):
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
    for group in groups:
        ops = [
            operation(n)
            for n in group
            if not (elide_half and nodes[n]["type"] == "Conversion")
        ]
        kernels.append("[" + " → ".join(ops) + "]")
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
    if row["family"] == "map":
        return map_kernel_layout(row, candidate)
    nodes = row["x"]["graph"]["nodes"]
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


def case_section(row):
    y = row["y"]
    rank = y["ranking"]
    results = y["results"]
    baseline = next(c["id"] for c in row["candidates"] if c["backend"] == "primitive")
    base_samples = results[baseline]["samples_us"]
    table, retained = [], []
    for i, c in enumerate(row["candidates"], start=1):
        cid = c["id"]
        result = results[cid]
        samples = result["samples_us"]
        us = median(samples) if samples else None
        timing = "—" if us is None else f"{us:.3f}"
        speed = f"{median(base_samples) / us:.2f}×" if base_samples and us else "—"
        desc = candidate_layout(row, c, include_names=True)
        backend = c["backend"]
        if result.get("observed_backend") and result["observed_backend"] != backend:
            backend += " → " + result["observed_backend"]
        name = f"C{i} · {backend}"
        selected = cid in rank["candidates"]
        if selected:
            retained.append(name)
        details = [cid]
        if samples:
            details.append(
                "Round timings (µs): " + ", ".join(f"{v:.3f}" for v in samples)
            )
        details.extend(
            str(result[k])
            for k in ("reason", "fallback_reason", "witness")
            if k in result
        )
        table.append(
            f'<tr class="{"kept" if selected else ""}"><td><strong>{escape(name)}</strong><br>{escape(desc)}'
            "<details><summary>Evidence</summary><small>"
            + "<br>".join(map(escape, details))
            + f"</small></details></td><td>{escape(result['status'])}</td><td>{timing}</td>"
            f"<td>{speed}</td><td>{'Retained' if selected else '—'}</td></tr>"
        )
    decision = ", ".join(retained) or "No candidate retained"
    context = [
        row["id"],
        f"v{row['version']}",
        y.get("run_id", ""),
        y.get("metadata", {}).get("target", {}).get("gpu", ""),
    ]
    return (
        f"<section><h2>{escape(row['lineage'])} / {escape(row['variation'])}</h2>"
        f"<p><strong>{escape(rank['status'].capitalize())}</strong> · {escape(decision)}</p>"
        f"<small>{escape(' · '.join(filter(None, context)))}</small>"
        f"<pre>{escape(graph_listing(row['x']))}</pre>"
        '<div class="scroll"><table><thead><tr><th>Candidate and fused operations</th>'
        "<th>Evaluation</th><th>Median (µs)</th><th>Speedup</th><th>Selection</th></tr></thead><tbody>"
        + "".join(table)
        + "</tbody></table></div></section>"
    )


def matrix_section(cells):
    from conditions import MODES

    example = cells[0]
    lineage, variation = example["lineage"], example["variation"]
    parts = [
        f'<section id="{escape(example["parent_id"] + "-" + example["y"]["run_id"])}">'
        f"<h2>{escape(lineage)} / {escape(variation)}</h2>",
        f"<details><summary>Primitive graph · {escape(example['parent_id'])}</summary>"
        f"<pre>{escape(graph_listing(example['x']))}</pre></details>",
    ]
    sizes = {}
    for row in cells:
        sizes.setdefault(row["id"], {})[row["y"]["mode"]] = row
    for by_mode in sizes.values():
        row = next(iter(by_mode.values()))
        modes = [m for m in MODES if m in by_mode]
        size = row["size"]
        shape = " × ".join(map(str, row["x"]["inputs"]["x"]["shape"]))
        mib = size["primary_bytes"] / (1 << 20)
        ring = by_mode.get("rotating", {}).get("y", {}).get("ring")
        context = f"{shape} · {mib:.3g} MiB logical input"
        if ring:
            context += f" · {ring['slots']:,} rotating slots ({ring['working_set_bytes'] / 2**20:.1f} MiB)"
        parts += [
            f"<h3>{escape(' / '.join(size['tiers']))}</h3><p>{escape(context)}</p>",
            '<div class="scroll"><table><thead><tr><th>Candidate and fused operations</th>',
        ]
        for mode in modes:
            title = {
                "same": "Same buffers",
                "rotating": "Rotating buffers",
                "evicted": "Same buffers + L2 sweep",
            }[mode]
            rank = by_mode[mode]["y"]["ranking"]
            parts.append(f"<th>{title}<br>{escape(rank['status'].capitalize())}</th>")
        parts.append("</tr></thead><tbody>")
        for i, c in enumerate(row["candidates"], start=1):
            cid = c["id"]
            desc = candidate_layout(row, c)
            parts.append(
                f"<tr><td><strong>C{i} · {escape(c['backend'])}</strong><br>{escape(desc)}</td>"
            )
            for mode in modes:
                y = by_mode[mode]["y"]
                res = y["results"][cid]
                base = y["results"][row["candidates"][0]["id"]]["samples_us"]
                samples = res["samples_us"]
                val = escape(res["status"])
                if samples:
                    val = f"{median(samples):.2f} µs"
                    if base:
                        val += f" · {median(base) / median(samples):.2f}×"
                    if res["status"] != "validated":
                        val += f" · {escape(res['status'])}"
                keep = cid in y["ranking"]["candidates"]
                evidence = [cid]
                if samples:
                    evidence += [
                        "Rounds (µs) " + ", ".join(f"{n:.2f}" for n in samples),
                        "Replays per round " + ", ".join(map(str, res["repetitions"])),
                    ]
                    if base and i != 1:
                        evidence.append(
                            f"Faster than primitive in {res['paired_wins_vs_primitive']}/{len(samples)} rounds"
                        )
                if res.get("sweep_us"):
                    evidence.append(
                        f"Median sweep {median(res['sweep_us']):.1f} µs (excluded)"
                    )
                evidence += [
                    str(res[k])
                    for k in ("reason", "fallback_reason", "witness")
                    if k in res
                ]
                parts.append(
                    f'<td class="{"kept" if keep else ""}">{val}'
                    + ("<br><strong>Retained</strong>" if keep else "")
                    + "<details><summary>Evidence</summary><small>"
                    + "<br>".join(map(escape, evidence))
                    + "</small></details></td>"
                )
            parts.append("</tr>")
        parts.append("</tbody></table></div>")
    return "".join([*parts, "</section>"])


def render(rows):
    sections, matrix, runs = [], {}, {}
    candidates = 0
    for row in rows:
        y = row["y"]
        if "mode" in y:
            runs[y["run_id"]] = y["metadata"]
            matrix.setdefault((y["run_id"], row["parent_id"]), []).append(row)
        else:
            sections.append(case_section(row))
        candidates += len(row["candidates"])
    sections += [matrix_section(cells) for cells in matrix.values()]
    notes = []
    for run, meta in runs.items():
        control, target = meta["cache_control"], meta["target"]
        info = [run, target["gpu"], f"{target['l2_bytes'] / 2**20:g} MiB L2"]
        if "warm_us" in control:
            info.append(
                f"{control['probe_bytes'] / 2**20:g} MiB read probe "
                f"{median(control['warm_us']):.2f} µs warm, "
                f"{median(control['post_sweep_us']):.2f} µs after a "
                f"{control['sweep_bytes'] / 2**20:g} MiB sweep"
            )
            if not control["slower_after_sweep"]:
                info.append("Probe did not confirm eviction")
        if "sweep_error" in control:
            info.append("Sweep unavailable · " + control["sweep_error"])
        if timings := control.get("minimal_graph_us"):
            info.append(
                "Minimal graph at fixed addresses "
                + ", ".join(f"{mode} {value:.2f} µs" for mode, value in timings.items())
            )
        notes.append("<p><small>" + escape(" · ".join(info)) + "</small></p>")
        cases = []
        for (rid, parent), cells in matrix.items():
            if rid == run:
                row = cells[0]
                cases.append(
                    f'<a href="#{escape(parent + "-" + run)}">'
                    f"{escape(row['lineage'])} / {escape(row['variation'])}</a>"
                )
        notes.append(
            "<details><summary>Jump to a graph</summary><nav>"
            + "".join(cases)
            + "</nav></details>"
        )
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Fusion comparisons</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1120px;padding:24px;color:#192c35;background:#f6f8f8;
font:16px/1.5 "Segoe UI",sans-serif}h1,h2,p{margin:0 0 .45em}h2{font-size:1.22rem}
section{padding:22px;margin:20px 0;background:white;border:1px solid #d5dddd;border-radius:8px}
pre,small{font-family:Consolas,monospace}pre{padding:12px;background:#f0f4f4;overflow:auto}
small{color:#41555e;overflow-wrap:anywhere}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse}
td,th{text-align:left;padding:8px;border-bottom:1px solid #dae1e2;vertical-align:top}
td:nth-child(n+3),th:nth-child(n+3){text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
.kept{background:#e2f5e9}summary{cursor:pointer;color:#285e72}th{font-size:.85em}
td details small{display:block;white-space:normal;min-width:9rem}
nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:.3em}
</style><main><h1>Fusion comparisons</h1>""" + (
        f"<p>{len(sections)} case evaluations · {candidates} candidate observations</p>"
        "<p>For map candidates, each bracket is one workload kernel. Arrows join operations "
        "inside that kernel. Adjacent brackets have an intermediate buffer between them on a chain.</p>"
        "<p>Speedup is relative to each graph’s primitive baseline. Lower median time is faster. "
        "Green rows show the benchmark’s retained candidates, including ties. Inconclusive timings "
        "and cases with no comparison leave the selection empty.</p>"
        + "".join(notes + sections)
        + "</main></html>\n"
    )
