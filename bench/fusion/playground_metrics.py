# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Measured comparisons for the compiler study. Pure functions, without GPU dependencies."""

from functools import cache
from itertools import zip_longest
import math
from statistics import median

from corpus import identifier

PAIRED_ROUNDS = 7
DEADBAND = .01
ANCHOR_DRIFT = .05
TARGET = 1.05
TAIL = 1.15


def outcome(samples, control):
    """Only call with two arms of the same interleaved trial."""
    if len(samples) != PAIRED_ROUNDS or len(control) != PAIRED_ROUNDS:
        return "missing"
    if not all(math.isfinite(x) and x > 0 for x in (*samples, *control)):
        return "missing"
    ratios = [a / b for a, b in zip(samples, control, strict=True)]
    if max(ratios) < 1 - DEADBAND:
        return "win"
    if min(ratios) > 1 + DEADBAND:
        return "loss"
    if min(ratios) >= 1 - DEADBAND and max(ratios) <= 1 + DEADBAND:
        return "tie"
    return "uncertain"


def groups(case, stages):
    """Classify a physical grouping by reachability in the requested graph.

    A multi-stage region may contain both independent columns and internal
    dependencies. Ignore missing or synthetic names for reachability.
    """
    graph = case["x"]["graph"]
    parents = {n: set() for n in graph["nodes"]}
    for edge in graph["edges"]:
        if edge["from"] in parents:
            parents[edge["to"]].add(edge["from"])

    @cache
    def ancestors(v):
        return parents[v].union(*(ancestors(parent) for parent in parents[v]))

    bundles = []
    vertical, horizontal = False, False
    for stage in stages:
        if stage["kind"] != "CooperativeFusion":
            continue
        members = sorted(set(stage["settings"].get("absorbed", [])))
        bundles.append(members)
        known = [n for n in members if n in parents]
        for j, a in enumerate(known):
            for b in known[j+1:]:
                if a in ancestors(b) or b in ancestors(a):
                    vertical = True
                else:
                    horizontal = True
    layout = ("mixed" if vertical and horizontal else "horizontal" if horizontal else
              "vertical" if vertical else "unmapped" if bundles else "none")
    return identifier("groups", sorted(bundles)), layout


def choice(report):
    """Characterize alternative forms separately from their estimated fused graphs."""
    forms = report["forms"]
    by_label = {r["label"]: r for r in forms}
    frozen, selected = by_label.get("heuristic"), by_label.get(report["selected"])
    fields = dict(selected=report["selected"], trials=report["fusion_trials"], legal=len(forms),
                  forms=len({r["id"] for r in forms}), fused=len({r["fused_id"] for r in forms}),
                  pruned=report.get("pruned", {}), change="unavailable", fusedChange="unavailable")
    if selected:
        fields.update(score=selected["score"], bytes=selected["bytes"], launches=selected["launches"])
    if frozen and selected:
        fields.update(change="changed" if frozen["id"] != selected["id"] else "unchanged",
                      fusedChange="changed" if frozen["fused_id"] != selected["fused_id"] else "unchanged",
                      estimate=frozen["score"]-selected["score"])
    return fields


def measured(case, record):
    """Summarize one validated journal row, retaining actual and predicted metrics separately."""
    results = record["results"]
    selected = results["both"]
    stages = selected["compiler"]["stages"]
    group_id, layout = groups(case, stages)
    paths = sorted({s.get("backend") or s["settings"].get("host") or "unreported host"
                    for s in stages if s["kind"] == "CooperativeFusion" or s.get("backend")})
    medians = {arm: median(row["samples_us"]) for arm, row in results.items() if row["samples_us"]}
    fields = dict(status="validated", group=group_id, layout=layout, kernels=selected["kernels"],
                  regions=sum(s["kind"] == "CooperativeFusion" for s in stages),
                  backends=paths, us=medians.get("both"), seconds=record["seconds"],
                  compile=selected["compile_ms"], capture=selected["capture_launch_ms"],
                  reference=record.get("reference_s"), medians=medians, memory=record["slot_bytes"]*record["slots"])
    report = selected["compiler"].get("joint_selection")
    if report:
        fields.update(choice(report))
        measured_ids = {f["id"] for f in report["forms"] if f["label"] == report["selected"] or
                        (f["label"] == "heuristic" and "heuristic" in results) or
                        (f["label"] == "original" and "fusion" in results)}
        fields["unmeasured"] = fields["forms"] - (len(measured_ids) if medians else 0)
    if "heuristic" in results:
        frozen = results["heuristic"]
        frozen_group, _ = groups(case, frozen["compiler"]["stages"])
        fields.update(groupChange="changed" if group_id != frozen_group else "unchanged",
                      compileDelta=selected["compile_ms"]-frozen["compile_ms"],
                      captureDelta=selected["capture_launch_ms"]-frozen["capture_launch_ms"],
                      outcome=outcome(selected["samples_us"], frozen["samples_us"]))
        if medians:
            saving = medians["heuristic"] - medians["both"]
            fields.update(saving=saving, ratio=medians["both"]/medians["heuristic"])
            if saving > 0:
                fields["compileBreakEven"] = math.ceil(1000 * max(0, fields["compileDelta"]) / saving)
                fields["breakEven"] = math.ceil(1000 * max(0, fields["compileDelta"] +
                                                          fields["captureDelta"]) / saving)
    if medians:
        fields["controls"] = {k: outcome(selected["samples_us"], row["samples_us"])
                              for k, row in results.items() if k != "both"}
    for mode in ("primitive", "both"):
        errors = [metric for values in results[mode].get("fp64_errors", {}).values()
                  for metric in values.values()]
        if errors:
            fields[mode + "Abs"] = max(v["max_abs"] for v in errors)
            fields[mode + "L2"] = max((v["relative_l2"] for v in errors
                                       if v["relative_l2"] is not None), default=None)
    return fields


def ratios(arms, label):
    values = arms["medians"]
    return {f"{label}:{key}": values["both"]/v for key, v in values.items() if key != "both"}


def trial_comparisons(primary, independent, baseline):
    """Keep process medians and the within-process joint arm for each independent schedule."""
    current = primary["medians"] if primary else {}
    old = baseline["medians"] if baseline else {}
    alternative = independent["medians"] if independent else {}
    comparisons = ratios(primary, "primary") if primary else {}
    # Reverse-order runs can complete the old compiler before reaching
    # the corresponding primary row. Preserve its unpriced medians.
    if old and current:
        comparisons.update({f"old:{key}": current["both"]/v for key, v in old.items()})
    raw = comparisons.copy()
    anchor = None
    if alternative:
        comparisons.update(ratios(independent, "independent"))
        if current:
            anchor = alternative["both"]/current["both"]
            raw.update({f"independent:{k}": current["both"]/v for k, v in alternative.items() if k != "both"})
    return dict(primary=current, baseline=old, independent=alternative, anchor=anchor,
                drift=anchor is not None and not 1-ANCHOR_DRIFT <= anchor <= 1+ANCHOR_DRIFT,
                comparisons=comparisons, rawComparisons=raw)


def complete_trial(trial):
    return (set(trial["primary"]) == {"primitive", "algebra", "fusion", "heuristic", "both"}
            and set(trial["baseline"]) == {"primitive", "algebra", "fusion", "both"}
            and set(trial["independent"]) == {"primitive", "handwritten", "both"})


def fastest(fields, independent=None, baseline=None, repeats=(), independent_repeats=(), baseline_repeats=()):
    """Price the initial trial, then look for tails anywhere in the ordered trial history."""
    times = fields["medians"]
    if "both" not in times or ("heuristic" not in times and fields.get("selected") is None):
        return {}
    first = trial_comparisons(fields, independent, baseline)
    trials = [first, *(trial_comparisons(*group) for group in
                       zip_longest(repeats, independent_repeats, baseline_repeats))]
    comparisons, raw = first["comparisons"], first["rawComparisons"]
    worst, raw_worst = max(comparisons.values(), default=0), max(raw.values(), default=0)
    confirmations = {}
    for trial in trials[1:]:
        for key, value in trial["comparisons"].items():
            confirmations.setdefault(key, []).append(value)
    tails = {}
    for key in comparisons.keys() | confirmations.keys():
        history = ([comparisons[key]] if key in comparisons else []) + confirmations.get(key, [])
        hits = sum(value > TAIL for value in history)
        if hits:
            # One late spike has no subsequent check, even when an earlier
            # trial passed. A second spike against the same arm confirms it.
            tails[key] = ("confirmed" if hits >= 2 else
                          "unattempted" if history[-1] > TAIL else "reversed")
    result = dict(fastest=max(comparisons, key=comparisons.get) if worst > 1 else "both",
                  rawFastest=max(raw, key=raw.get) if raw_worst > 1 else "both",
                  worst=max(1., worst), rawWorst=max(1., raw_worst),
                  within=worst <= TARGET, rawWithin=raw_worst <= TARGET,
                  tail=bool(tails), repeated="confirmed" in tails.values(),
                  unresolved="unattempted" in tails.values(),
                  reversed=bool(tails) and set(tails.values()) == {"reversed"}, tails=tails,
                  comparisons=comparisons, rawComparisons=raw, repeatedRatios=confirmations,
                  drift=any(t["drift"] for t in trials), trialsByProcess=trials,
                  fullRepeats=sum(complete_trial(t) for t in trials[1:]),
                  repeats=sum(t is not None for t in repeats),
                  independentRepeats=sum(t is not None for t in independent_repeats),
                  baselineRepeats=sum(t is not None for t in baseline_repeats))
    if baseline:
        old = first["baseline"]
        result.update(baselineUs=old["both"], baselineRatio=comparisons["old:both"], oldTimes=old,
                      oldDefaultUs=old["primitive"], oldDefaultRatio=comparisons["old:primitive"])
    if independent:
        result.update(anchor=first["anchor"], independentRatio=comparisons["independent:handwritten"],
                      independentUs=first["independent"]["handwritten"])
    return result


def prescribed(row):
    return (row.get("split") == "held-out" and row.get("size") == "tile"
            and row.get("series") == "run" and row.get("policy") == "ablation"
            and row.get("cache") == "rotating" and row.get("validation") == 2)


def all_controls(row):
    return (row["status"] == "validated" and bool(row.get("trialsByProcess"))
            and complete_trial(row["trialsByProcess"][0]))


def cohort(rows):
    """Call only with a full, unfiltered run/family/size partition."""
    reserved = bool(rows) and all(prescribed(r) for r in rows)
    required = 32 if reserved else len(rows)
    observed = [r for r in rows if r.get("worst") is not None]
    timed = [r for r in observed if not r.get("comparisonGap") and (not reserved or all_controls(r))]
    worst = max(observed, key=lambda x: x["worst"], default=None)
    raw_worst = max(observed, key=lambda x: x["rawWorst"], default=None)
    repeated = sum(r["fullRepeats"] > 0 for r in timed)
    drift = sum(r["drift"] for r in observed)
    inside = sum(r["within"] and not r["drift"] for r in timed)
    # Missing controls can disprove a win, but cannot undo a measured loss.
    missed = sum(not r["within"] for r in observed)
    tail = sum(r["tail"] for r in observed)
    confirmed = sum(r["repeated"] for r in observed)
    reversed_count = sum(r["reversed"] for r in observed)
    unresolved = sum(r["unresolved"] for r in observed)
    status = "exploratory"
    if reserved:
        if len(rows) != required or len({r["structure"] for r in rows}) != required:
            status = "subset"
        elif (required - missed) / required < .95 or confirmed:
            status = "miss"
        elif len(timed) != required or repeated != required:
            status = "incomplete"
        elif drift:
            status = "inconclusive"
        elif unresolved:
            status = "unresolved"
        else:
            status = "met"
    return dict(n=len(rows), required=required, measured=len(timed), missing=required-len(timed), drift=drift,
                fullRepeatCases=repeated, missingRepeats=required-repeated,
                within=inside, fraction=inside / required if required else None, missed=missed, tail=tail,
                confirmed=confirmed, reversed=reversed_count, unresolved=unresolved, status=status,
                rawWithin=sum(r["rawWithin"] for r in timed), rawWorst=raw_worst["id"] if raw_worst else None,
                rawMedian=median(r["rawWorst"] for r in timed) if timed else None,
                worst=worst["id"] if worst else None, median=median(r["worst"] for r in timed) if timed else None)


def application_gain(metric):
    old, new = metric["baseline"], metric["candidate"]
    if old is None or old == 0 or new is None:
        return None
    gain = (new - old) / abs(old)
    return -gain if metric["lower"] else gain
