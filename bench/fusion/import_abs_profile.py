# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Import the two completed absolute-reduction profiles as a dashboard run."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from contracts import observation
from corpus import canonical, identifier
from study import policy_rankings, ranking, read_lines, write_lines


SCHEDULES = {
    "cub-transform-fmax": "[Abs → device-wide Max (fmaxf)]",
    "two-pass": "[Abs → 78 partial maxima] [Max of partials]",
    "last-block": "[Abs → 78 partial maxima → last block finalizes Max]",
    "pixel": "[Complex magnitude → Mean · one thread per pixel]",
    "tile-32": "[Complex magnitude → Mean · 32 pixels × 8 frequency groups]",
    "tile-16": "[Complex magnitude → Mean · 16 pixels × 16 frequencies]",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/fusion"))
    parser.add_argument("--profile", type=Path, default=Path("build/abs-profile"))
    parser.add_argument("--catalog", type=Path, required=True, help="Enriched catalog used by the profile")
    args = parser.parse_args()
    window = json.loads((args.profile / "ci-window.json").read_text(encoding="utf-8-sig"))
    if window["active_worker"] or window["worker_log_before"] != window["worker_log_after"]:
        raise ValueError("CI activity during the profiling window")
    stamp = datetime.fromisoformat(window["ended_utc"]).strftime("%Y%m%dT%H%M%SZ")
    original = list(read_lines(args.catalog))
    cases, rows = [], []
    for kind, lineage, variation, template, additions in (
        ("max", "reduce-abs-max", "whole", "cub-transform-reduce", ("cub-transform-fmax", "two-pass", "last-block")),
        ("mean", "xy-moment-0", "base", "task-MeanAbs", ("pixel", "tile-32", "tile-16")),
    ):
        data = json.loads((args.profile / f"{kind}-final.json").read_text())
        case, = (c for c in original if (c["id"], c["lineage"], c["variation"]) == (data["case"], lineage, variation))
        case["abs_profile"] = True
        fused, = (c for c in case["candidates"] if c["backend"] == template)
        for backend in additions:
            regions = fused["regions"]
            case["candidates"].append(dict(
                id=identifier("candidate", [case["id"], backend, regions, {}]),
                backend=backend, regions=regions, options={}, profile_layout=SCHEDULES[backend],
                eligibility="eligible", reason="Validated against the finite input fixture.",
                fusion_kinds=["Reduction input fusion"],
            ))
        cases.append(case)
        policies = list(dict.fromkeys(p for c in case["candidates"] for p in c.get("policies", [])))
        if set(data["results"]) != {"same", "rotating", "evicted"}:
            raise ValueError(f"Incomplete cache conditions for {lineage}")
        for mode, measurements in data["results"].items():
            if set(measurements) != {c["backend"] for c in case["candidates"]}:
                raise ValueError(f"Candidate catalog differs for {lineage} / {mode}")
            results = {}
            for c in case["candidates"]:
                backend = c["backend"]
                result = measurements[backend].copy()
                samples = result["samples_us"]
                if result["status"] != "validated" or len(samples) != 7 or not all(isfinite(t) and t > 0 for t in samples):
                    raise ValueError(f"Incomplete measurements for {lineage} / {mode} / {backend}")
                result.update(availability="available", validation="passed",
                              contract=observation(case["x"], c, case["pointwise"]))
                if backend in data.get("exceptional_max", {}):
                    result["all_nan_output"] = data["exceptional_max"][backend]["all_nan"]
                results[c["id"]] = result
            ring = dict(slots=data["slots"], bytes_per_slot=data["slot_bytes"],
                        working_set_bytes=data["slots"] * data["slot_bytes"],
                        dynamic_inputs=["x"], outputs=case["x"]["outputs"])
            rows.append(dict(case_id=case["id"], parent_id=case["parent_id"], mode=mode,
                             ring=ring if mode == "rotating" else None, results=results,
                             ranking=ranking(case, results), policies=policy_rankings(case, results, policies),
                             compiler={}, metadata=dict(target=data["target"], ci_window=window,
                             timing="Absolute-reduction study · seven unprofiled GPU timing rounds")))
    catalog = sha256(canonical(cases).encode()).hexdigest()
    run = stamp + "-abs-profile-" + sha256(canonical(rows).encode()).hexdigest()[:8]
    write_lines(args.out / "catalogs" / (catalog + ".jsonl"), cases)
    write_lines(args.out / "runs" / (run + ".jsonl"), ({**r, "catalog": catalog, "run_id": run} for r in rows))
    print(run)


if __name__ == "__main__":
    main()
