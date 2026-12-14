# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the local SQL index and offline report from sealed records."""

import html
import itertools
import json
import math
import os
from pathlib import Path
import sqlite3
from statistics import median
import tempfile
from contextlib import closing


def build_index(runs, db):
    tags = json.loads(Path(__file__).with_name("experiment_tags.json").read_text(encoding="utf-8"))
    with closing(sqlite3.connect(db)) as con, con:
        con.executescript("""
            CREATE TABLE runs(run TEXT PRIMARY KEY, manifest TEXT NOT NULL);
            CREATE TABLE experiment_tags(experiment TEXT, tag TEXT, PRIMARY KEY(experiment,tag));
            CREATE TABLE measurements(id INTEGER PRIMARY KEY, run TEXT, experiment TEXT,
                frequency INTEGER, height INTEGER, width INTEGER, mode TEXT, candidate TEXT,
                median_us REAL, evidence TEXT, input_shape TEXT, UNIQUE(run,frequency,height,width,mode,candidate));
            CREATE TABLE rounds(measurement INTEGER, round INTEGER, time_us REAL, repetitions INTEGER,
                PRIMARY KEY(measurement,round));
        """)
        for manifest_file in sorted(runs.glob("*/manifest.json")):
            manifest = json.loads(manifest_file.read_text())
            spec, run = manifest["experiment"], manifest["run"]
            if manifest["schema"] != 1 or run != manifest_file.parent.name:
                raise ValueError(f"Unknown schema or inconsistent ID in {manifest_file}")
            con.execute("INSERT INTO runs VALUES (?,?)", (run, json.dumps(manifest)))
            con.executemany("INSERT OR IGNORE INTO experiment_tags VALUES (?,?)",
                            [(spec["id"], tag) for tag in tags.get(spec["id"], [])])
            roles = {c["id"] for c in spec["candidates"]}
            for path in sorted(manifest_file.parent.glob("cells/*.jsonl")):
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                if {r["candidate"] for r in rows} != roles or len(rows) != len(roles):
                    raise ValueError(f"Incomplete comparison: {path}")
                shape, mode = rows[0]["shape"], rows[0]["mode"]
                batch_prefix = [spec["batches"]] if "batches" in spec else []
                if spec.get("matrix_input") and len(shape) == 2:
                    f, h, w = 1, *shape
                elif not spec.get("matrix_input") and len(shape) == len(batch_prefix) + 3 and shape[:-3] == batch_prefix:
                    f, h, w = shape[-3:]
                else:
                    raise ValueError(f"Unexpected input shape {shape} in {path}")
                if (f not in spec["frequencies"] or [h, w] not in spec["images"]
                        or mode not in spec["modes"]):
                    raise ValueError(f"Unknown measurement point in {path}")
                for r in rows:
                    times, counts = r["samples_us"], r["repetitions"]
                    if (r["run"] != run or r["experiment"] != spec["id"] or r["shape"] != shape
                            or r["mode"] != mode or not r["graph_replay"] or r["status"] != "validated"
                            or r["ci_window"]["overlap"] or len(times) != 7 or len(counts) != 7
                            or not all(math.isfinite(t) and t > 0 for t in times) or min(counts) < 1):
                        raise ValueError(f"Invalid observation in {path}")
                    cur = con.execute("INSERT INTO measurements VALUES (NULL,?,?,?,?,?,?,?,?,?,?)",
                                      (run, spec["id"], f, h, w, mode, r["candidate"], median(times),
                                       json.dumps(r["evidence"]), json.dumps(shape)))
                    con.executemany("INSERT INTO rounds VALUES (?,?,?,?)",
                                    [(cur.lastrowid, i, t, n) for i, (t, n) in enumerate(zip(times, counts), 1)])


def render_archive(runs, selected=None):
    from overview import write_overview

    index = runs.parent / "index.sqlite"
    index.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=index.parent, delete=False) as t:
        temp = Path(t.name)
    try:
        build_index(runs, temp)
        os.replace(temp, index)
    finally:
        temp.unlink(missing_ok=True)
    for manifest in sorted(runs.glob("*/manifest.json")):
        detail = manifest.parent / "report.html"
        if selected is None or manifest.parent == selected or not detail.exists():
            render_run(manifest.parent, index)
    return write_overview(index)


def render(run_dir):
    render_archive(run_dir.parent, run_dir)
    return run_dir / "report.html"


def render_run(run_dir, index):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    with closing(sqlite3.connect(index)) as con:
        manifest, = con.execute("SELECT manifest FROM runs WHERE run=?", (run_dir.name,)).fetchone()
        meta = json.loads(manifest)
        spec = meta["experiment"]
        rows = {}
        for i, f, h, w, mode, candidate, us, evidence, shape in con.execute(
                "SELECT id,frequency,height,width,mode,candidate,median_us,evidence,input_shape FROM measurements "
                "WHERE run=? ORDER BY frequency,height,width,candidate", (run_dir.name,)):
            rounds = list(con.execute("SELECT time_us,repetitions FROM rounds WHERE measurement=? ORDER BY round", (i,)))
            rows[f,h,w,mode,candidate] = dict(us=us, shape=json.loads(shape), evidence=json.loads(evidence), rounds=rounds)
    images, candidates = spec["images"], spec["candidates"]
    ref, = (c["id"] for c in candidates if c["role"] == "reference")
    compiler, = (c["id"] for c in candidates if c["role"] == "compiler")
    locals_ = [c["id"] for c in candidates if c["role"] == "local"]
    comparable = [c["id"] for c in candidates if c["role"] == "local" and c.get("equivalent", True)]
    matrix = spec.get("axes", [None])[0] == "batch" and "batches" not in spec
    fig = make_subplots(rows=1, cols=len(images), subplot_titles=[
        f"{h} {spec['axes'][0]} × {w} {spec['axes'][1]}" if spec.get("matrix_input") else
        f"{h} frames × {w} pixels" if matrix else f"{h} × {w} pixels" for h,w in images])
    colors = dict(zip(locals_, itertools.cycle(["#97752b", "#238978", "#496abd", "#c65c2b", "#7362ad"])))
    colors.update({ref: "#5d6772", compiler: "#9d3c75"})
    points, comparison, modes = [], [], []
    batched = "batches" in spec
    axis_title = "Frequency count" if batched else "Batch count" if matrix or spec.get("matrix_input") else "Depth (z)"
    for mode in spec["modes"]:
        for col, (h, w) in enumerate(images, 1):
            for c in candidates:
                fs, ys, ids = [], [], []
                for f in spec["frequencies"]:
                    row = rows.get((f,h,w,mode,c["id"]))
                    if row is None:
                        continue
                    speed = rows[f,h,w,mode,ref]["us"] / row["us"]
                    fs.append(f)
                    ys.append(speed)
                    ids.append(len(points))
                    points.append(dict(**row, frequency=f, image=[h,w], mode=mode, label=c["label"],
                                       source=c["source"], speed=speed, role=c["role"]))
                    if c["id"] == compiler:
                        best = min(comparable, key=lambda k: rows[f,h,w,mode,k]["us"])
                        stages = row["evidence"].get("stages", [])
                        comparison.append(dict(mode=mode, f=f, h=h, w=w, ref=rows[f,h,w,mode,ref]["us"],
                                               auto=row["us"], best=best, local=rows[f,h,w,mode,best]["us"],
                                               backend=" → ".join(s.get("backend") or s["kind"] for s in stages) or "Unknown",
                                               point=ids[-1]))
                modes.append(mode)
                fig.add_trace(go.Scatter(x=fs, y=ys, customdata=ids, name=c["label"], legendgroup=c["id"],
                    showlegend=col == 1, visible=mode == "rotating", mode="lines+markers",
                    line=dict(color=colors[c["id"]], width=4 if c["role"]=="compiler" else 2,
                              dash="dash" if c["role"]=="reference" else "solid"),
                    hovertemplate=axis_title+" %{x} · %{y:.3f}×<extra>%{fullData.name}</extra>"), row=1,col=col)
    fig.update_xaxes(title_text=axis_title, tickvals=spec["frequencies"])
    fig.update_yaxes(matches="y", rangemode="tozero")
    fig.update_yaxes(title_text="Speedup vs decomposed", row=1, col=1)
    fig.update_layout(template="plotly_white", height=415, margin=dict(t=40,b=65,l=65,r=20),
                      legend=dict(orientation="h",y=-.3), font=dict(family="Inter, Arial, sans-serif"))
    chart = fig.to_html(full_html=False, include_plotlyjs=True, div_id="plot", config={"responsive":True})
    data = json.dumps(dict(points=points, comparison=comparison, modes=modes), ensure_ascii=False).replace("<", "\\u003c")
    expected = len(list(itertools.product(images, spec["frequencies"], spec["modes"], candidates)))
    template = (Path(__file__).parent / "report.html").read_text(encoding="utf-8")
    from string import Template
    optics = spec.get("optics")
    lens_note = ""
    if optics:
        lens_note = (f"<p>Field {html.escape(spec['dtype'])} · lens complex64 · "
                     f"output {html.escape(spec['output_dtype'])}. "
                     f"Lens {html.escape(spec['lens_policy'])}. "
                     f"Output phase {'applied' if spec.get('output_phase') else 'omitted'}. "
                     f"Wavelength {optics['wavelength_m'] * 1e9:g} nm · pixel pitch "
                     f"{optics['pixel_pitch_m'] * 1e6:g} µm · distance {optics['distance_m']:g} m.</p>")
    strategy_table = ""
    if spec.get("compare_strategies"):
        labels = {c["id"]: html.escape(c["label"].split(" · ")[0]) for c in candidates}
        header = "".join(f"<th>{html.escape(mode)}</th>" for mode in spec["modes"])
        body = []
        for (h, w), f in itertools.product(images, spec["frequencies"]):
            cells = []
            for mode in spec["modes"]:
                times = {key: rows[f,h,w,mode,key]["us"] for key in [ref, *locals_]
                         if (f,h,w,mode,key) in rows}
                if len(times) != 1 + len(locals_):
                    cells.append("<td>Pending</td>")
                    continue
                winner = min(times, key=times.get)
                cells.append(f"<td>{labels[winner]} · {times[ref]/times[winner]:.2f}×</td>")
            body.append(f"<tr><td>{f} × {h} × {w}</td>{''.join(cells)}</tr>")
        strategy_table = ("<section><h2>Fastest measured strategy</h2>"
                          "<p>Lowest median among S0–S5 for each input and buffer condition. "
                          "Speedups use S0 in the same cell. The chart shows all timings and their seven rounds.</p>"
                          f"<div class='scroll'><table><thead><tr><th>Input (z, y, x)</th>{header}</tr></thead>"
                          f"<tbody>{''.join(body)}</tbody></table></div></section>")
    page = Template(template).substitute(chart=chart, data=data, strategy_table=strategy_table,
        lens_note=lens_note + (f"<p>{html.escape(spec['description'])}</p>" if spec.get("description") else ""),
        profile_link=('<a href="profiles/index.html">Nsight Compute findings</a>'
                      if (run_dir / "profiles/index.html").is_file() else ""),
        run=html.escape(meta["run"]), title=html.escape(spec["id"]), python=html.escape(spec["python"]),
        gpu=html.escape(meta["environment"]["target"]["gpu"]),
        axes="batch, frequency, y, x" if batched else ", ".join(spec.get("axes", ["z", "y", "x"])),
        coverage=f"{len(rows)} / {expected}", protocol=html.escape(meta["protocol"]),
        options="".join(f'<option>{html.escape(m)}</option>' for m in spec["modes"]))
    dest = run_dir / "report.html"
    dest.write_text(page, encoding="utf-8")
    return dest
