# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Build a local, offline PCA task report from Nsight Systems skill evidence."""

import argparse
from collections import defaultdict
import csv
from html import escape
import json
from pathlib import Path
from statistics import median
import subprocess


# Use the low word only as a cross-capture slot discriminator. Require the
# full kernel name and stream to match too. Graph construction NVTX labels
# attach to original nodes, while execution can reference instantiated clones.
TIMINGS = """
SELECT k.streamId AS stream, k.graphNodeId % 4294967296 AS slot, s.value AS kernel,
       COUNT(*) AS calls, SUM(k."end"-k.start) AS total_ns, AVG(k."end"-k.start) AS avg_ns,
       MEDIAN(k."end"-k.start) AS med_ns, MIN(k."end"-k.start) AS min_ns,
       MAX(k."end"-k.start) AS max_ns, STDDEV_POP(k."end"-k.start) AS sd_ns
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id
GROUP BY k.streamId,slot,s.value ORDER BY total_ns DESC LIMIT 120
"""
LABELS = """
WITH labels AS (
  SELECT n.globalTid AS tid, n.start AS begin_ns, n."end" AS finish_ns, COALESCE(n.text,s.value) AS label
  FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
  WHERE COALESCE(n.text,s.value) LIKE 'Record CUDA Graph Task:%'
     OR COALESCE(n.text,s.value) LIKE 'graph: % (%)'
), nodes AS (
  SELECT DISTINCT g.graphNodeId AS gid, l.label AS task
  FROM CUDA_GRAPH_NODE_EVENTS g
  JOIN CUDA_GRAPH_NODE_EVENTS o ON g.originalGraphNodeId=o.graphNodeId
  JOIN labels l ON o.globalTid=l.tid AND o.start BETWEEN l.begin_ns AND l.finish_ns
)
SELECT k.streamId AS stream, k.graphNodeId % 4294967296 AS slot, n.task AS task,
       s.value AS kernel, COUNT(*) AS calls, SUM(k."end"-k.start) AS total_ns
FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN nodes n ON k.graphNodeId=n.gid
JOIN StringIds s ON k.demangledName=s.id
GROUP BY k.streamId,slot,n.task,s.value ORDER BY total_ns DESC LIMIT 120
"""
TRANSFERS = """
SELECT streamId AS stream, copyKind AS kind, bytes AS size_bytes, COUNT(*) AS calls, SUM("end"-start) AS total_ns, MEDIAN("end"-start) AS med_ns FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY streamId,copyKind,bytes ORDER BY total_ns DESC LIMIT 25
"""

TASKS = {
    "node_14": "Fresnel propagation",
    "node_18": "PCA Gram matrix",
    "pca_eigensolver": "PCA eigensolver",
    "node_24": "PCA projection, magnitude and sum",
    "node_26": "FFT shift",
    "node_30": "Copy before averaging",
    "output_sliding_average": "Sliding average",
    "node_56": "Flat-field forward FFT",
    "node_57": "Flat-field mask",
    "node_58": "Flat-field inverse FFT",
    "flatfield_divide": "Flat-field division",
    "node_59": "Pack averaged outputs",
}


TEMPORAL_TASKS = {
    "node_0": "Camera conversion to float32",
    "node_3": "Real PCA Gram matrix",
    "pca_eigensolver": "Real PCA eigensolver",
    "node_7": "Real PCA projection",
    "node_22": "Fresnel propagation",
    "node_23": "Fresnel with compact magnitudes",
    "node_24": "Fresnel magnitude sum",
    "node_25": "FFT shift",
    "node_29": "Copy before averaging",
    "output_sliding_average": "Sliding average",
    "node_55": "Flat-field forward FFT",
    "node_56": "Flat-field mask",
    "node_57": "Flat-field inverse FFT",
    "flatfield_divide": "Flat-field division",
    "node_58": "Pack averaged outputs",
}


def task_layout(nodes):
    """Return checked descriptor types, task labels and a single-launch packet counter."""
    # Archived recordings used the original names. Both captures must agree on the pair.
    if any(node["type"] == "numpy.fft.rfft2" for node in nodes.values()):
        forward, inverse = "numpy.fft.rfft2", "numpy.fft.irfft2"
    else:
        forward, inverse = "RFFT2", "IRFFT2"
    first = nodes["node_0"]["type"]
    if first == "numpy.reshape":
        # Both reader-local casts disappear. The two-launch Gram cannot count packets.
        expected = {"node_0": "numpy.reshape", "node_1": "numpy.astype", "node_3": "numpy.matmul",
                    "node_5": "numpy.astype", "node_8": "numpy.matmul", "node_23": "numpy.fft.fft2",
                    "node_24": "numpy.abs", "node_25": "numpy.sum", "node_26": "numpy.fft.fftshift"}
        labels = {"node_3": "U8 PCA Gram matrix", "node_8": "U8 PCA projection",
                  "node_23": "Fresnel propagation", "node_24": "Fresnel with compact magnitudes",
                  "node_25": "Fresnel magnitude sum", "node_26": "FFT shift",
                  "pca_eigensolver": "Real PCA eigensolver", "output_sliding_average": "Sliding average",
                  "flatfield_divide": "Flat-field division"}
        if "raw_bytes" in nodes:
            expected.update(raw_bytes="BatchQueue", node_48="numpy.astype", node_72="numpy.astype",
                            node_120="numpy.astype")
            labels.update(node_48="Scale raw image", node_72="Scale averaged image",
                          node_120="Flat-field division and scaling")
            copy, fft, pack = 51, 97, 122
        else:
            copy, fft, pack = 30, 56, 61
        for index, kind, label in ((copy, "numpy.copy", "Copy before averaging"),
                                   (fft, forward, "Flat-field forward FFT"),
                                   (fft+1, "numpy.multiply", "Flat-field mask"),
                                   (fft+2, inverse, "Flat-field inverse FFT"),
                                   (pack, "numpy.concatenate", "Pack averaged outputs")):
            expected[f"node_{index}"] = kind
            labels[f"node_{index}"] = label
        return expected, labels, "node_8"
    if first == "numpy.astype":
        expected = {"node_0": "numpy.astype", "node_3": "numpy.matmul", "node_7": "numpy.matmul",
                    "node_22": "numpy.fft.fft2", "node_23": "numpy.abs", "node_24": "numpy.sum",
                    "node_25": "numpy.fft.fftshift", "node_29": "numpy.copy", "node_55": forward,
                    "node_56": "numpy.multiply", "node_57": inverse, "node_58": "numpy.concatenate"}
        return expected, TEMPORAL_TASKS, "node_0"
    expected = {"node_14": "numpy.fft.fft2", "node_18": "numpy.matmul", "node_24": "numpy.sum",
                "node_26": "numpy.fft.fftshift", "node_30": "numpy.copy", "node_56": forward,
                "node_57": "numpy.multiply", "node_58": inverse, "node_59": "numpy.concatenate"}
    return expected, TASKS, "node_24"


def data(path):
    item = json.loads(path.read_text(encoding="utf-8-sig"))
    if not item["ok"] or item["data"].get("truncated_rows"):
        raise ValueError(f"Invalid or incomplete evidence in {path.name}")
    return item["data"]


def collect(folder, python, cli):
    def run(output, *args):
        process = subprocess.run([python, cli, *args], stdout=subprocess.PIPE, check=True)
        output.write_bytes(process.stdout)
        return data(output)

    run(folder / "fact_help.json", "report-fact", "--help")
    for mode in ("standard", "attribution"):
        dest = folder / mode
        report = ["--report", dest / f"{mode}.nsys-rep"]
        run(dest / "kernel_summary.json", "report-fact", *report, "--type", "kernel_summary")
        run(dest / "context.json", "report-context", *report)
        for fact in ("timeline_summary", "memcpy_summary", "cuda_api_summary", "nvtx_presence",
                     "kernel_variance", "nsight_compute_handoff"):
            run(dest / f"{fact}.json", "report-fact", *report, "--type", fact)
        tables = ["StringIds", "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY"]
        if mode == "attribution":
            tables.extend(["CUDA_GRAPH_NODE_EVENTS", "NVTX_EVENTS"])
        run(dest / "describe.json", "report-describe", *report,
            *(arg for table in tables for arg in ("--table", table)))
        summary = TIMINGS.replace("k.streamId AS stream, k.graphNodeId % 4294967296 AS slot, ", "")
        queries = {"slots": LABELS} if mode == "attribution" else {
            "details": TIMINGS, "summary": summary.replace("GROUP BY k.streamId,slot,", "GROUP BY "),
            "transfers": TRANSFERS}
        for name, sql in queries.items():
            run(dest / f"{name}.json", "report-query", *report, "--max-rows", "150",
                "--max-chars", "65000", "--sql", sql)

    recipe = "cuda_gpu_time_util_map"
    run(folder / "lookup.json", "lookup-recipes", "--query", recipe)
    result = run(folder / "util.json", "run-recipe", "--report", folder / "standard/standard.nsys-rep",
                 "--recipe", recipe, "--", "--bins", "60", "--mode", "none")
    label = result["output_label"]
    run(folder / "util_schema.json", "recipe-output-schema", "--output-label", label)
    run(folder / "util_bins.json", "recipe-output-query", "--output-label", label, "--sql",
        "SELECT Duration AS time_ns, Kernel AS percent_busy FROM analysis ORDER BY Duration LIMIT 60")


def recorded_task_name(label):
    if label.startswith("graph: "):
        return label.removeprefix("graph: ").rsplit(" (", 1)[0]
    return label.removeprefix("Record CUDA Graph Task: ")


def attribute(folder):
    standard = folder / "standard"
    by_key = defaultdict(set)
    spec, = standard.glob("*_graphs/*/graph_spec.json")
    expected, labels, counter = task_layout(json.loads(spec.read_text(encoding="utf-8"))["nodes"])
    for mode, file in (("attribution", "slots"), ("standard", "details")):
        spec, = (folder / mode).glob("*_graphs/*/graph_spec.json")
        nodes = json.loads(spec.read_text(encoding="utf-8"))["nodes"]
        if any(nodes.get(name, {}).get("type") != kind for name, kind in expected.items()):
            raise ValueError(f"{mode} graph changed. Review the PCA node mapping before reporting.")
        rows = data(folder / mode / f"{file}.json")["rows"]
        timeline, = data(folder / mode / "timeline_summary.json")["rows"]
        if (sum(r["calls"] for r in rows) != timeline["kernel_count"] or
                sum(r["total_ns"] for r in rows) != timeline["summed_kernel_duration_ns"]):
            raise ValueError(f"Kernel counts or durations disagree in {mode}")
        for row in rows:
            key = row["stream"], row["slot"], row["kernel"]
            if mode == "attribution":
                if row["task"]:
                    by_key[key].add(recorded_task_name(row["task"]))
                continue
            names = by_key[key]
            task = next(iter(names)) if len(names) == 1 else "unmapped"
            if "f32_update_avg_kernel" in row["kernel"]:
                task = "output_sliding_average"
            row["task"] = task
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"]].append(row)
    kernels = {r["kernel"] for r in groups[counter]}
    if len(kernels) != 1:
        raise ValueError(f"Expected a single kernel for packet counter {counter}")
    if counter == "node_8" and any(r["kernel"] in kernels for r in groups.get("unmapped", ())):
        raise ValueError("Incomplete U8 projection attribution")
    packets = sum(r["calls"] for r in groups[counter])
    summary = data(standard / "summary.json")["rows"]
    if sum(r["calls"] for r in summary) != timeline["kernel_count"]:
        raise ValueError("Incomplete kernel summary")
    return timeline, packets, groups, summary, labels, counter


def kernel_table(rows, total):
    heading = ("Kernel", "Calls", "Share", "Total ms", "Mean µs", "Median µs", "Min µs", "Max µs", "SD µs")
    html = "<div class=scroll><table><tr>" + "".join(f"<th>{s}</th>" for s in heading) + "</tr>"
    for r in rows:
        html += (f'<tr><td>{escape(r["kernel"])}</td><td>{r["calls"]:,}</td>'
                 f'<td>{r["total_ns"]/total:.2%}</td><td>{r["total_ns"]/1e6:.2f}</td>')
        for stat in ("avg_ns", "med_ns", "min_ns", "max_ns", "sd_ns"):
            html += f"<td>{r[stat]/1000:.2f}</td>"
        html += "</tr>"
    return html + "</table></div>"


def comparisons(path):
    if not path.exists():
        return ""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    history = defaultdict(list)
    notes = {}
    for r in rows:
        key = r["name"]
        if "packets_s" in r:
            history[key].append(r["packets_s"])
        if "errors" in r:
            failed = any(v["outside"] for v in r["errors"].values())
            notes[key] = ("Failed tolerance" if failed else "Passed") + " · relative L2 " + ", ".join(
                f"{k} {v['relative_l2']:.3g}" for k, v in r["errors"].items())
        if "rejected" in r:
            notes[key] = "Rejected · " + r["rejected"]
    html = "<table><tr><th>Variant</th><th>Runs</th><th>Packets/s</th><th>Median paired change</th><th>Validation</th></tr>"
    for key in dict.fromkeys(r["name"] for r in rows):
        values = history[key]
        speed = f"{median(values):,.1f}" if values else "—"
        change = "—"
        if values and key in notes:
            change = f"{median(a/b-1 for a,b in zip(values,history['base'],strict=True)):+.2%}"
        html += (f"<tr><td>{escape(key)}</td><td>{len(values)}</td><td>{speed}</td><td>{change}</td>"
                 f"<td>{escape(notes.get(key, ''))}</td></tr>")
    return html + "</table>"


def render(folder):
    timeline, packets, groups, summary, labels, counter = attribute(folder)
    total = timeline["summed_kernel_duration_ns"]
    bins = data(folder / "util_bins.json")["rows"]
    if len(bins) != 60:
        raise ValueError("Expected 60 time bins on a single GPU")
    busy = sum(b["percent_busy"] for b in bins) / len(bins)
    span = timeline["kernel_timeline_span_ns"] / 1e9
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Fast PCA · Nsight Systems</title>
<style>
body{{font:16px/1.5 'Segoe UI',sans-serif;color:#142d40;max-width:1220px;margin:32px auto;padding:0 3%}}
h1{{font-size:36px;margin:0}}h2{{margin:30px 0 8px}}small,a{{color:#106b64;font-weight:600}}
p{{max-width:98ch}}aside{{background:#edf6f5;padding:20px;border-left:4px solid #19766b}}
details{{border-bottom:1px solid #d5e0e6;padding:10px 0}}summary{{cursor:pointer}}
summary:hover,tr:hover{{background:#f0f8f6}}.bar{{display:inline-block;background:#13847b;height:11px}}
table{{width:100%;border-collapse:collapse;font:14px/1.4 'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}}
th,td{{padding:8px;text-align:right;border-bottom:1px solid #dde5e8;white-space:nowrap}}
th{{background:#18374d;color:white}}td:first-child,th:first-child,td:last-child{{text-align:left;white-space:normal;overflow-wrap:anywhere}}
.scroll{{overflow-x:auto}}.scroll table{{min-width:1000px}}.scroll td:first-child{{width:38%}}
.row{{display:grid;grid-template-columns: minmax(210px,2fr) 2fr 1fr 1fr 1fr 1fr;align-items:center;gap:12px;
font-variant-numeric:tabular-nums;text-align:right}}.row b{{text-align:left}}
</style>
<small>HOLODOPPLER / FUSION V2 / RTX 3090</small><h1>Fast PCA · GPU time by task</h1>
<p>32 × 320 × 512 input · 16 components · 64-image average · periodic FFT correction · σ = 35 px</p>
<aside><b>{busy:.1f}%</b> of time with CUDA kernels active · <b>{total/1e9:.3f} s</b> of summed kernel time
in <b>{span:.3f} s</b> · <b>{timeline["kernel_count"]:,}</b> launches · <b>{packets:,}</b> packets</aside>
<p>CUDA GPU Time Utilization Heatmap, 60 equal bins. Activity measures time with a kernel running.
Different streams overlap, so the percentages below divide by summed kernel time. Per-packet figures
use the launch count for {labels[counter]} ({counter}). In-flight work at the capture boundaries can shift counts slightly.</p>
<details><summary><b>CUDA GPU Kernel Summary · {len(summary)} names</b></summary>
{kernel_table(summary,total)}</details>
<h2>Task ranking</h2><p>Expand any task to inspect launches by graph slot. A shared kernel can appear in several slots.</p>
<div class=row><b>Task</b><span></span><strong>Share</strong><strong>Total ms</strong><strong>µs/pkt</strong><strong>Calls/pkt</strong></div>"""
    tasks = []
    for key, rows in groups.items():
        duration = sum(r["total_ns"] for r in rows)
        calls = sum(r["calls"] for r in rows)
        tasks.append(dict(task=labels.get(key, "Unmapped"), node=key, calls=calls, total_ms=duration/1e6,
                          share=duration/total, us_packet=duration/packets/1000))
    tasks.sort(key=lambda t: -t["total_ms"])
    for t in tasks:
        rows = groups[t["node"]]
        page += f"""<details><summary class=row><b>▸ {t['task']}</b>
<span class=bar style="width:{100*t['share']/tasks[0]['share']:.2f}%"></span>
<span>{t['share']:.2%}</span><span>{t['total_ms']:,.2f}</span><span>{t['us_packet']:.2f}</span>
<span>{t['calls']/packets:.2f}</span></summary>
<p>{escape(t['node'])} · stream {rows[0]['stream']} · {t['calls']:,} launches</p>{kernel_table(rows,total)}</details>"""
    transfers = data(folder / "standard/transfers.json")["rows"]
    api = data(folder / "standard/cuda_api_summary.json")["top_by_total_duration"]
    page += """<h2>Host CUDA calls</h2><p>Elapsed time summed across calling threads. Polling, synchronization
and graph launches can overlap GPU work. These totals do not indicate lost wall time.</p>
<table><tr><th>API</th><th>Calls</th><th>Total ms</th><th>Mean µs</th><th>Max µs</th></tr>"""
    for r in api:
        page += (f'<tr><td>{escape(r["api_name"])}</td><td>{r["call_count"]:,}</td>'
                 f'<td>{r["total_duration_ns"]/1e6:.2f}</td><td>{r["mean_duration_ns"]/1000:.2f}</td>'
                 f'<td>{r["max_duration_ns"]/1000:.2f}</td></tr>')
    page += """</table><h2>Transfers</h2><p>Separate from the kernel totals. Transfers can overlap computation.</p>
<table><tr><th>Direction</th><th>Stream</th><th>Bytes/copy</th><th>Calls</th><th>Total ms</th><th>Median µs</th></tr>"""
    for t in transfers:
        direction = {1: "Host → GPU", 2: "GPU → Host", 8: "GPU → GPU"}.get(t["kind"], "Other")
        page += (f'<tr><td>{direction}</td><td>{t["stream"]}</td><td>{t["size_bytes"]:,}</td>'
                 f'<td>{t["calls"]:,}</td><td>{t["total_ns"]/1e6:.2f}</td><td>{t["med_ns"]/1000:.2f}</td></tr>')
    page += """</table><h2>Unprofiled comparisons</h2>
<p>Reference uses a 2 s warm-up and 3 s measurement. Short runs alternate order with a 0.4 s warm-up
and 0.9 s measurement. Rates are medians. Base is the unchanged graph. Lens moves normalization
ahead of the FFT. Roll replaces FFT shift. No-copy bypasses the averaging input copy.</p>"""
    page += comparisons(folder / "compare.jsonl")
    if (folder / "repeat.jsonl").exists():
        page += "<h3>Independent repeat</h3>" + comparisons(folder / "repeat.jsonl")
    page += """<h2>Evidence</h2><p>The standard trace supplies durations. The NVTX trace links original graph nodes
to task recording ranges. Each match requires the same stream number, low 32 bits of graph node ID and
kernel name in the two runs. The asynchronous average has a unique kernel name.</p>
<p><a href="standard/standard.nsys-rep">Standard trace</a> ·
<a href="attribution/attribution.nsys-rep">NVTX trace</a> ·
<a href="standard/compilation_success.svg">Compiled graph</a> ·
<a href="tasks.csv">Task CSV</a> · <a href="kernels.csv">Kernel CSV</a> ·
<a href="standard/profile.yaml">Profile</a></p>"""
    warnings = data(folder / "standard/context.json")["diagnostics"]["sample"]
    for warning in warnings:
        if warning["severity"] > 1:
            page += "<p>" + escape(warning["text"]) + "</p>"
    for filename, rows in (("kernels.csv", summary), ("tasks.csv", tasks)):
        with (folder / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    (folder / "index.html").write_text(page + "</html>", encoding="utf-8")
    print(folder / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--collect", nargs=2, metavar=("NSYS_PYTHON", "SKILL_CLI"))
    args = parser.parse_args()
    if args.collect:
        collect(args.folder, *args.collect)
    render(args.folder)
