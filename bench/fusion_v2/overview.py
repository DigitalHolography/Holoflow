# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Project archive measurements onto the declared grid of each run."""

import itertools
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import volume


def fusion_status(stages, evidence):
    emitted = evidence.get("stages", [])
    if not emitted:
        return "Unknown"
    expected = {stage["name"] for stage in stages}
    partial = unknown = fallback = False
    for stage in emitted:
        if stage["kind"] != "CooperativeFusion":
            continue
        path = stage.get("backend")
        absorbed = set(stage.get("settings", {}).get("absorbed", []))
        if not path or not absorbed:
            unknown = True
        elif "fallback" in path or path in ("fft-separate-map", "fft2-separate-map"):
            fallback = True
        elif len(emitted) == 1 and len(expected) >= 2 and absorbed == expected:
            return "Full"
        elif len(absorbed & expected) >= 2:
            partial = True
    if partial:
        return "Partial"
    if unknown:
        return "Unknown"
    return "Fallback" if fallback else "Unfused"


def archive_cases(con):
    cases = []
    for run, raw in con.execute("SELECT run,manifest FROM runs ORDER BY run DESC"):
        manifest = json.loads(raw)
        spec = manifest["experiment"]
        roles = {c["role"]: c["id"] for c in spec["candidates"]}
        locals_ = [c["id"] for c in spec["candidates"] if c["role"] == "local" and c.get("equivalent", True)]
        tags = [r[0] for r in con.execute("SELECT tag FROM experiment_tags WHERE experiment=? ORDER BY tag",
                                          (spec["id"],))] or ["untagged"]
        timings = {}
        for shape, mode, candidate, us, evidence in con.execute(
                "SELECT input_shape,mode,candidate,median_us,evidence FROM measurements "
                "WHERE run=?", (run,)):
            timings[tuple(json.loads(shape)), mode, candidate] = us, (
                json.loads(evidence) if candidate == roles["compiler"] else None)
        prefix = (spec["batches"],) if "batches" in spec else ()
        grid = list(itertools.product(spec["frequencies"], spec["images"], spec["modes"]))
        requested = spec.get("full_grid_requested", not prefix and set(volume.FREQUENCIES).issubset(spec["frequencies"])
                             and set(map(tuple, spec["images"])) == set(volume.IMAGES))
        full_grid = (requested and not spec.get("matrix_input") and set(spec["modes"]) == set(volume.MODES)
                     and len(timings) == len(grid) * len(spec["candidates"]))
        for f, image, mode in grid:
            shape = tuple(image) if spec.get("matrix_input") else (*prefix, f, *image)
            case = dict(run=run, pattern=spec["id"], tags=tags, full_grid=full_grid,
                        dtype=spec["dtype"],
                        gpu=manifest["environment"]["target"]["gpu"],
                        rank=f"{len(shape)}D", shape=" × ".join(map(str, shape)), mode=mode, status="Pending")
            measured = timings.get((shape, mode, roles["compiler"]))
            if measured:
                auto, evidence = measured
                ref, _ = timings[shape, mode, roles["reference"]]
                status = fusion_status(spec["stages"], evidence)
                eligible = locals_ + ([roles["compiler"]] if status in ("Full", "Partial") else [])
                if eligible:
                    winner = min(eligible, key=lambda cid: timings[shape, mode, cid][0])
                    case.update(best=timings[shape, mode, winner][0], winner=winner)
                case.update(status=status, ref=ref, auto=auto,
                            speed=ref/auto, backend=" → ".join(s.get("backend") or s["kind"]
                                                            for s in evidence.get("stages", [])))
            cases.append(case)
    return cases


def write_overview(index):
    with closing(sqlite3.connect(index)) as con:
        data = json.dumps(archive_cases(con), ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("overview.html").read_text(encoding="utf-8")
    legacy = ('<a href="../v1/before-v2.zip">V1 snapshot (ZIP)</a>'
              if (index.parent.parent / "v1/before-v2.zip").is_file() else "")
    page = template.replace("<!--V1-->", legacy).replace("<!--CASES-->", data)
    dest = index.with_name("index.html")
    with tempfile.NamedTemporaryFile(dir=index.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        path.write_text(page, encoding="utf-8")
        os.replace(path, dest)
    finally:
        path.unlink(missing_ok=True)
    return dest
