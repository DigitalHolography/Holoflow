# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Read-only journal audit. Publish compact JSON with one row per ordered pair."""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from statistics import median
from types import SimpleNamespace

from pair_probe import EPS, POLICIES, canonical, complete, digest, inventory, pair_hashes, rows
from pair_rejections import confirmed
from archive import seal


def require(ok, message):
    if not ok:
        raise ValueError(message)


def policy(row):
    checks = list(row["checks"].values())
    oracle = [v for check in checks for v in check["oracle"].values()]
    control = [v for check in checks for v in check.get("primitive", {}).values()]
    stages = row.get("compiler", {}).get("stages", [])
    groups = [s for s in stages if s["kind"] == "CooperativeFusion"]
    result = dict(pair_fused=row["pair_fused"], kernels=row.get("kernels"),
                  backends=[s.get("backend") for s in groups] or list(row.get("paths", {}).values()),
                  compile_ms=row["compile_ms"], capture_launch_ms=row.get("capture_launch_ms"),
                  checks=len(checks), checked_exports=len(oracle),
                  max_abs=max(v["max_abs"] for v in oracle), max_rmse=max(v["rmse"] for v in oracle),
                  max_rel_l2=max((v["relative_l2"] for v in oracle if v["relative_l2"] is not None),
                                 default=None),
                  checks_by_replay=row["checks"],
                  primitive_max_abs=max((v["max_abs"] for v in control), default=None))
    if "section_cuda_graphs" in row:
        sections = row["section_cuda_graphs"]
        result["section_launches"] = None if not sections else sum(s["launches"] for s in sections)
    if row["samples_us"]:
        t = row["samples_us"]
        result.update(median_us=median(t), min_us=min(t), max_us=max(t), samples_us=t,
                      repetitions=row["repetitions"])
    return result


def read(path, role, runs):
    header = path / "manifest.json"
    spec = json.loads(header.read_text(encoding="utf-8"))
    rejection = role == "rejections"
    timed = role == "timing"
    require(spec["commit"] and spec["suite"] == "public-pairs" and spec["split"] == "development"
            and spec["abi"] == 1 and spec["build_options"]["configuration"] == "Release"
            and spec["rtol"] == spec["peak_atol"] == EPS and spec["mode"] == ("same" if timed else None)
            and spec["passes"] == (["checked_infer"] if rejection else list(POLICIES)),
            f"Protocol mismatch in {path}")
    require(spec["scripts"] == pair_hashes("python_binary" in spec, rejection), "Unexpected pair scripts")
    if rejection or role == "sources":
        require(spec["python_binary"] and spec["python_sources"] and spec["python_modules"],
                "Missing finite runner provenance")
    only = [c["pair"] for c in spec["inventory"]["cases"]]
    scope = "all" if rejection else "resident" if timed else role
    expected = [c for c in inventory(scope, only, "tile" if timed else "small")
                if not rejection or c["classification"] != "probe"]
    require(spec["inventory"] == dict(count=len(expected), cases=expected) and expected, "Invalid inventory")
    key = path.name
    require(key not in runs, "Duplicate run name")
    runs[key] = dict(role=role, commit=spec["commit"], manifest_sha256=digest(header), binary=spec["binary"],
                     python_binary=spec.get("python_binary"), target=spec["target"], driver=spec["driver"],
                     native_sources_sha256=sha256(canonical(spec["native_sources"]).encode()).hexdigest(),
                     scripts=spec["scripts"], python=spec["python"], numpy=spec["numpy"],
                     build_options=spec["build_options"], device_mask=spec["device_mask"],
                     rows=0, case_seconds=0., passes=spec["passes"], mode=spec["mode"])
    args = SimpleNamespace(modes=spec["passes"], time=timed)
    db_uri = (path / "cases.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db_uri, uri=True)) as db:
        require(db.execute("SELECT digest FROM metadata WHERE id=1").fetchone() == (digest(header),),
                "Manifest and journal differ")
        for i, row in enumerate(rows(db), 1):
            c = row["case"]
            require(i == row["seq"] and i <= len(expected) and c == expected[i-1], "Non-prefix case ID")
            runs[key]["rows"] += 1
            runs[key]["case_seconds"] += row["seconds"]
            brief = dict(run=key, seconds=row["seconds"])
            if row["status"] in ("failed", "unknown"):
                require(not row["passed"], "Failed case marked passed")
                brief.update(status=row["status"], error=row.get("error"))
            elif rejection:
                require(row["passed"] and row["status"] == "rejected" and confirmed(row["probes"]), "Missing registry rejection")
                brief.update(status=c["classification"], rejections=row["probes"])
            else:
                require(complete(row, c, args), f"Incomplete evidence for {c['pair']}")
                if c["classification"] != "probe":
                    continue
                p, q = row["graph"][:2]
                require(p["kind"] == "numpy." + c["producer"] and q["kind"] == "numpy." + c["consumer"]
                        and p["name"] in q["inputs"], "Wrong direct edge")
                slot = q["inputs"].index(p["name"])
                check = next(iter(row["results"]["primitive"]["checks"].values()))
                brief.update(status="validated", consumer_port=slot, graph=row["graph"],
                             producer_port=q.get("source_ports", [0] * len(q["inputs"]))[slot],
                             exports={k: [v["dtype"], v["shape"]] for k, v in check["outputs"].items()},
                             policies={k: policy(v) for k, v in row["results"].items()})
            yield c["id"], dict(brief, id=c["id"], pair=c["pair"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("resident", "sources", "rejections", "timing"):
        parser.add_argument("--" + role, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {c["id"]: dict(id=c["id"], pair=c["pair"], status="unknown", proposed=c["classification"],
                           reason=c["reason"]) for c in inventory("all", None, "small")}
    runs = {}
    for role in ("resident", "sources", "rejections"):
        path = getattr(args, role)
        if path:
            for key, row in read(path, role, runs):
                result[key].update(row)
    require(runs, "Supply at least one pair journal")
    timings = [row for _, row in read(args.timing, "timing", runs)] if args.timing else []
    matched = {(r["binary"], r["native_sources_sha256"], canonical(r["target"]), r["driver"],
                canonical(r["build_options"]), r["device_mask"], r["commit"], r["numpy"], r["python"])
               for r in runs.values()}
    require(len(matched) == 1 and len({r["python_binary"] for r in runs.values() if r["python_binary"]}) <= 1,
            "Use matching native builds and hardware")
    records = list(result.values())
    counts = Counter(r["status"] for r in records)
    fused = {k: sum(bool(r.get("policies", {}).get(k, {}).get("pair_fused")) for r in records)
             for k in ("fusion", "joint")}
    summary = dict(counts=counts, fused=fused, registry_probes=sum(len(r.get("rejections", [])) for r in records))
    seal(args.out, canonical(dict(schema=1, runs=runs, rows=records, timings=timings, **summary)))
    print(canonical(dict(out=str(args.out), **summary)))


if __name__ == "__main__":
    main()
