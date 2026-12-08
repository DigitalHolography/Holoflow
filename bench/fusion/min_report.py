# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Render the standalone Min benchmark report from an accepted raw run."""
import argparse
from html import escape
from io import StringIO
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"factory": "Measured Min", "device": "DeviceReduce", "segmented": "Fixed segments",
         "offsets": "Offset segments", "iterator": "Indexed CUB", "adjacent": "Adjacent outputs",
         "split": "Two-pass tiles"}
COLORS = dict(zip(NAMES, ["#423d39", "#006a66", "#b45117", "#68439b", "#2870a8", "#a3345c", "#518116"]))
MODES = {"same": "Reused", "evicted": "After L2 sweep", "rotating": "Rotating"}


def key(r):
    return r["dtype"], r["experiment"], tuple(r["shape"]), tuple(r["axes"]), r["layout"]


def wins(row, name, mode):
    s = row["samples"][mode]
    return sum(a < b for a, b in zip(s[name], s["factory"], strict=True))


def repeatable(row, name):
    if not row or name == "factory" or name not in row["scratch"]:
        return False
    for mode in ("same", "evicted"):
        s = row["samples"][mode]
        if median(s[name]) > .95 * median(s["factory"]) or wins(row, name, mode) < 6:
            return False
    return True


def witnesses(row, rows, repeats):
    if key(row) in repeats:
        return [repeats[key(row)]]
    group = [r for r in rows if r["experiment"] == row["experiment"] and
             r["axes"] == row["axes"] and r["layout"] == row["layout"]]
    group.sort(key=lambda r: (r["elements"], r["length"]))
    i = group.index(row)
    return group[max(0, i-1):i] + group[i+1:i+2]


def evidence(row, name, others):
    if name == "factory":
        return "Reference"
    if repeatable(row, name):
        return "Confirmed" if any(repeatable(r, name) for r in others) else "One geometry"
    s = row["samples"]
    if any((median(s[m][name]) < median(s[m]["factory"])) for m in ("same", "evicted")) and any(
        (median(s[m][name]) >= median(s[m]["factory"])) for m in ("same", "evicted")
    ):
        return "Cache-dependent"
    return "Below threshold"


def axis_text(row):
    return str(tuple(row["axes"]))


def fixture_id(r):
    return "-".join((r["dtype"], r["experiment"], "x".join(map(str, r["shape"])),
                     "".join(map(str, r["axes"])), r["layout"]))


def table(head, rows):
    return "<table><thead><tr>" + "".join(f"<th>{x}</th>" for x in head) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{x}</td>" for x in line) + "</tr>" for line in rows) + "</tbody></table>"


def svg(fig):
    with StringIO() as buf:
        fig.savefig(buf, format="svg", bbox_inches="tight")
        plt.close(fig)
        return "<svg" + buf.getvalue().split("<svg", 1)[1]


def plot(rows, mode, experiment):
    group = [r for r in rows if r["experiment"] == experiment]
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    if experiment == "strides":
        layouts = ["packed", "padded", "step2", "swapped", "offset"]
        axes = [[0], [2], [0, 2], [0, 1, 2]]
        group += [r for r in rows if r["experiment"] == "axes" and r["shape"] == [32, 320, 512]]
        for i, layout in enumerate(layouts):
            times = []
            for a in axes:
                r = next(r for r in group if r["axes"] == a and r["layout"] == layout)
                times.append(min(median(s) for s in r["samples"][mode].values()))
            ax.bar(np.arange(4) + (i-2)*.16, times, .16, label=layout)
        ax.set_xticks(range(4), [str(tuple(a)) for a in axes])
        ax.set(xlabel="Reduced axes on the camera volume", ylabel="Fastest median (µs)", yscale="log")
    else:
        if experiment == "segments":
            plt.close(fig)
            fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
            panels = zip(axs, ([r for r in group if r["axes"] == a] for a in ([1], [0])))
        else:
            panels = [(ax, group)]
        for ax, rs in panels:
            rs.sort(key=lambda r: r["length"])
            for name in NAMES:
                points = [(r["length"], (r["bytes"] / (1000 * median(r["samples"][mode][name]))
                           if experiment == "global" else median(r["samples"][mode][name])))
                          for r in rs if name in r["scratch"]]
                if points:
                    ax.plot(*zip(*points), marker=".", color=COLORS[name], label=NAMES[name])
            ax.set(xscale="log", yscale="log", xlabel="Elements per reduction",
                   ylabel="Logical GB/s" if experiment == "global" else "Median (µs)")
            if experiment == "segments":
                ax.set_title("Contiguous segments" if rs[0]["axes"] == [1] else "Adjacent outputs contiguous")
            ax.grid(True, alpha=.2)
    handles = {}
    for a in fig.axes:
        h, labels = a.get_legend_handles_labels()
        handles.update(zip(labels, h))
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=4, frameon=False, fontsize=8)
    return svg(fig)


def render(meta, records, filename):
    if meta["ci_window"]["overlap"]:
        raise ValueError("CI overlap in accepted results")
    primary = [r for r in records if not r["confirmation"]]
    repeats = {key(r): r for r in records if r["confirmation"]}
    if len({key(r) for r in primary}) != 200 or len(primary) != 200 or len(repeats) != 92:
        raise ValueError("Incomplete matrix or confirmation pass")
    for r in records:
        for results in r["samples"].values():
            if set(results) != set(r["scratch"]) or any(len(s) != 7 or min(s) <= 0 for s in results.values()):
                raise ValueError("Incomplete timing samples")
    body = []
    for dtype in ("F32", "U8", "U16", "CF32"):
        rows = [r for r in primary if r["dtype"] == dtype]
        parts = [f'<section class="dtype" id="{dtype}"><h2>{dtype} · camera volume</h2>']
        camera = [r for r in rows if r["experiment"] == "axes" and r["shape"] == [32, 320, 512]]
        summary = []
        for r in camera:
            s = r["samples"]["rotating"]
            best = min(s, key=lambda n: median(s[n]))
            others = witnesses(r, rows, repeats)
            summary.append([f'<a href="#{fixture_id(r)}">{axis_text(r)}</a>', f'{r["outputs"]:,} × {r["length"]:,}', f'{median(s["factory"]):,.2f}',
                            NAMES[best], f'{median(s[best]):,.2f}', f'{median(s["factory"])/median(s[best]):.2f}×',
                            evidence(r, best, others)])
        parts += ["<p>Rotating buffers, 32 × 320 × 512 finite elements. Confirmation compares a schedule with the factory "
                  "on reused and swept buffers. Several schedules can qualify on the same shape.</p>",
                  table(["Axes", "Outputs × length", "Measured Min (µs)", "Fastest median", "Time (µs)",
                         "Speed vs measured Min", "Evidence"], summary)]
        parts.append("<h3>Which schedule fits the geometry?</h3>")
        global_rows = sorted((r for r in rows if r["experiment"] == "global"), key=lambda r: r["length"])
        confirmed = [r for r in global_rows if evidence(r, "device", witnesses(r, rows, repeats)) == "Confirmed"]
        if confirmed:
            parts.append("<p>DeviceReduce has a confirmed advantage over the measured global Min factory at "
                         + ", ".join(f'{r["length"]:,}' for r in confirmed) + " elements among the sampled sizes.</p>")
        else:
            parts.append("<p>The global sweep found no confirmed DeviceReduce advantage over the factory.</p>")
        stride_rows = [r for r in rows if r["experiment"] == "strides" and len(r["axes"]) == 3]
        layout_summary = []
        for r in stride_rows:
            s = r["samples"]["evicted"]
            best = min(s, key=lambda n: median(s[n]))
            layout_summary.append([r["layout"], str(r["strides"]), str(r["offset"]),
                                   f'{median(s["factory"]):,.2f}', f'{median(s["iterator"]):,.2f}',
                                   NAMES[best], f'{median(s[best]):,.2f}', evidence(r,best,witnesses(r,rows,repeats))])
        parts += ["<p>Global minimum on the same camera volume after an L2 sweep. A dense permutation still "
                  "allows a raw-pointer global reduction. Padded and stepped views require indexed reads.</p>",
                  table(["Layout", "Byte strides", "Offset B", "Measured Min (µs)", "Indexed CUB (µs)",
                         "Fastest", "Time (µs)", "Evidence"], layout_summary)]
        if dtype in ("F32", "CF32"):
            edge_rows = [e for e in meta["edge_cases"] if e["dtype"] == dtype and e["geometry"] == "global"
                         and e["bits"]["device"] != e["bits"]["factory"]]
            if edge_rows:
                parts.append("<p><b>Floating-point compatibility.</b> DeviceReduce produced different output bits "
                             "from the factory for these global inputs: " +
                             "; ".join(escape(", ".join(e["pair"])) for e in edge_rows) +
                             ". Resolve these cases before applying this schedule to arbitrary floating-point inputs.</p>")
        geometries = []
        for r in sorted((r for r in rows if r["experiment"] == "segments"), key=lambda r:(r["axes"],r["length"])):
            s = r["samples"]["evicted"]
            best = min(s, key=lambda n: median(s[n]))
            geometries.append(["Adjacent outputs" if r["axes"] == [0] else "Packed segments",
                               f'{r["outputs"]:,}', f'{r["length"]:,}', NAMES[best],
                               f'{median(s[best]):,.2f}', f'{median(s["factory"])/median(s[best]):.2f}×',
                               evidence(r,best,witnesses(r,rows,repeats))])
        parts.extend(["<p>After the L2 sweep, with 1,048,576 input elements in every row.</p>",
                      table(["Layout", "Outputs", "Elements/output", "Fastest", "Time (µs)", "Speed vs measured Min",
                             "Evidence"], geometries)])
        for mode in ("evicted", "same"):
            parts.append(f'<details {"open" if mode == "evicted" else ""}><summary>{MODES[mode]} buffers · plots</summary>')
            for name, title in (("global", "Global minimum"), ("segments", "Fixed input of 1,048,576 elements"),
                                ("strides", "Cost of physical layout")):
                parts += [f"<h3>{title}</h3>", plot(rows, mode, name)]
            parts.append("</details>")
        parts.append("<h2>Fixture measurements</h2>")
        for r in rows:
            others = witnesses(r, rows, repeats)
            dims = " × ".join(str(x) for x in r["shape"])
            parts.append(f'<details id="{fixture_id(r)}"><summary>{r["experiment"]} · {dims} · axes {axis_text(r)} · {r["layout"]}</summary>')
            parts.append(f'<pre>np.min(view, axis={axis_text(r)}, keepdims=False)</pre>'
                         f'<p>Byte strides {r["strides"]} · byte offset {r["offset"]} · {r["outputs"]:,} outputs '
                         f'× {r["length"]:,} values · factory kernel {r["factory_kernel"]}</p>')
            data = []
            for mode, s in r["samples"].items():
                for name, t in sorted(s.items(), key=lambda p: median(p[1])):
                    us = median(t)
                    ratio = np.array(s["factory"]) / np.array(t)
                    data.append([MODES[mode], NAMES[name], f"{us:,.3f}", f"{min(t):,.2f}–{max(t):,.2f}",
                                 f'{median(s["factory"])/us:.2f}×', f"{min(ratio):.2f}–{max(ratio):.2f}×",
                                 "—" if name == "factory" else f"{wins(r,name,mode)}/7",
                                 f'{r["bytes"]/(1000*us):,.2f}',
                                 "Unreported" if r["scratch"][name] is None else f'{r["scratch"][name]:,}',
                                 evidence(r,name,others)])
            parts += [table(["Buffers", "Schedule", "Median µs", "Round range µs", "Speed vs measured Min",
                             "Paired ratio range", "Wins", "Logical GB/s", "Scratch B", "Evidence"], data), "</details>"]
        edge = [e for e in meta["edge_cases"] if e["dtype"] == dtype]
        if edge:
            parts.append("<h2>Floating-point compatibility</h2><p>Each cell gives the first output’s exact "
                         "32-bit hexadecimal words (real, imaginary for CF32). Bold entries differ from the factory.</p>")
            lines = []
            for e in edge:
                b = e["bits"]
                def word(n):
                    if n not in b:
                        return "—"
                    text = " ".join(f"{i:08x}" for i in b[n][:(2 if dtype=="CF32" else 1)])
                    return text if b[n] == b["factory"] else f"<b>{text}</b>"
                lines.append([e["geometry"], escape(", ".join(e["pair"])), *[word(n) for n in ("numpy", *NAMES)]])
            parts.append(table(["Geometry", "Repeated pair", "NumPy", *NAMES.values()], lines))
        parts.append("</section>")
        body.append("".join(parts))
    ctl = meta["controls"]
    def bandwidth(field):
        return ctl["probe_bytes"] / median(ctl[field]) / 1000
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Min reduction study</title><style>
body{{font:16px/1.5 system-ui;color:#172d32;max-width:1180px;margin:2rem auto;padding:0 1rem}}
select,summary{{font:inherit;cursor:pointer}} select{{padding:.3rem}} h1,h2,h3{{line-height:1.2}}
details{{padding:.55rem 0;border-bottom:1px solid #d3dddb;overflow:auto}} table{{border-collapse:collapse;font-size:.88rem}}
th,td{{padding:.4rem .6rem;border-bottom:1px solid #ddd;text-align:right}} th:first-child,td:first-child{{text-align:left}}
svg{{width:100%;max-width:940px;height:auto}} .dtype[hidden]{{display:none}} pre{{background:#edf4f3;padding:.7rem}}
</style><h1>Min reduction scheduling study</h1><p>{escape(meta['target']['gpu'])} · 200 fixtures · seven paired rounds per condition ·
<a href="{escape(filename)}">Raw samples and run metadata</a></p><label>Data type <select id="type">
<option>F32</option><option>U8</option><option>U16</option><option>CF32</option></select></label>
{''.join(body)}<h2>Reading the evidence</h2><p>Confirmed means at least 5% less median GPU time than the production factory and
at least six paired wins out of seven in both reused and swept conditions, repeated on an adjacent geometry or in a separately
captured confirmation pass. For the camera volume and its strided views we require the confirmation pass. Fastest is the smallest
observed median and can include practically tied schedules. The complete comparison includes all scratch accesses and launches.</p>
<p>Logical GB/s counts one logical input read and one output write. Cache hits, wasted transactions, index metadata and temporary
traffic affect time. Scratch counts explicit schedule workspace when available. The coalesced {ctl['probe_bytes']//(1<<20)} MiB read probe
measured {bandwidth('warm_us'):,.0f} GB/s reused and {bandwidth('post_sweep_us'):,.0f} GB/s after the sweep.
The minimal-work graph measured {ctl['minimal_graph_us']['same']:.2f} µs reused and {ctl['minimal_graph_us']['evicted']:.2f} µs swept.</p>
<p>CI guard accepted {escape(meta['ci_window']['started_utc'])} through {escape(meta['ci_window']['ended_utc'])}.
CUDA runtime {meta['target']['cuda_runtime']} · NumPy {escape(meta['numpy'])} · checkout {escape(meta['revision'][:12])}.
The raw header includes the measured module’s SHA-256 digest.</p>
<p>F32 CUB and custom candidates use fmin with a positive-infinity identity (adjacent starts at the first value).
CF32 candidates use lexicographic IEEE bit keys, including signed-zero and NaN ordering. The compatibility tables characterize
these choices separately from finite-input performance. Integer comparisons are exact. Conclusions apply to this GPU and checkout.</p>
<script>const select=document.getElementById('type');function show(){{for(const s of document.querySelectorAll('.dtype'))s.hidden=s.id!==select.value}}
function openFixture(){{const el=document.getElementById(location.hash.slice(1));if(el?.tagName==='DETAILS'){{select.value=el.closest('section').id;show();el.open=true;el.scrollIntoView()}}}}
select.addEventListener('change',show);window.addEventListener('hashchange',openFixture);show();openFixture()</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    meta, *rows = map(json.loads, args.raw.read_text(encoding="utf-8-sig").splitlines())
    report = args.raw.with_name("report.html")
    report.write_text(render(meta, rows, args.raw.name), encoding="utf-8")
    print(report.resolve())
