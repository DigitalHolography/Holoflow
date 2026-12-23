# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Audit sealed compiler journals and publish a self-contained offline report."""

import argparse
import base64
from collections import Counter, defaultdict
from contextlib import closing
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
from statistics import median
from types import SimpleNamespace

import compare_schedules as alt
import playground as pg
from archive import ROOT, digest, seal
from corpus import SIZES, canonical
from families import FAMILIES, SHAPES
from generated_graphs import GENERATORS
from inventory import manifest
from pair_cases import inventory as pair_inventory
from pair_probe import POLICIES, REPLAYS, pair_hashes
from playground_metrics import all_controls, application_gain, cohort, fastest, measured, prescribed
from precision import valid_metrics

HERE = Path(__file__).resolve().parent
SHA = re.compile("[0-9a-f]{64}")
DETAIL_ROWS = 64
APP_LABELS = ("id", "run", "application", "device", "source", "family", "shape", "precision",
              "io", "status", "baseline", "candidate")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(value):
    return sha256(canonical(value).encode()).hexdigest()


def read(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    canonical(value)  # Reject NaN and Infinity in external summaries.
    return value


def hash_table(items):
    return isinstance(items, dict) and items and all(SHA.fullmatch(v) for v in items.values())


def baseline_identity(snapshot, binary):
    """Pin the old compiler independently of the Python study it runs."""
    require(SHA.fullmatch(binary) and snapshot["binary"] == binary and snapshot["abi"] == pg.ABI
            and snapshot.get("native_schema") == 2 and hash_table(snapshot["native_sources"])
            and snapshot["commit"] and snapshot["build_options"] and snapshot["target"] and snapshot["driver"],
            "Invalid baseline binary or native snapshot")
    return fingerprint({k: snapshot[k] for k in ("abi", "binary", "native_schema", "native_sources",
                                                   "commit", "build_options", "target", "driver")})


def audit_precision(case, evidence):
    """Check all arms against the same full reference for each physical input."""
    x = case["x"]
    tolerance = x["accuracy"]["rtol"] + x["accuracy"]["peak_atol"]
    reference = {}
    counts = {}
    for arm in evidence["results"].values():
        for replay, outputs in arm["fp64_errors"].items():
            fixture = replay in {"updated", "slot-1"}
            for name, m in outputs.items():
                signature = m["count"], m["finite"], m["peak"]
                require(reference.setdefault((fixture, name), signature) == signature
                        and counts.setdefault(name, m["count"]) == m["count"],
                        "Inconsistent FP64 reference across replays or policies")
                if case["lineage"] == "exhaustive-map":
                    require(m["count"] == math.prod(x["inputs"]["x"]["shape"]), "Truncated exact map")
                else:
                    require(m["finite"] == m["count"], "Incomplete finite FP64 coverage")
                # Exact maps gate rounded ports. Their unrounded FP64 distance is diagnostic.
                if case["family"] != "map":
                    limit = tolerance * m["peak"]
                    require(m["max_abs"] <= limit or math.isclose(m["max_abs"], limit, rel_tol=8*math.ulp(1.)),
                            "FP64 error exceeds declared tolerance")


def audit_manifest(spec, history=False):
    """Treat stale code and changed protocols as evidence for separate runs only."""
    selection = spec["selection"]
    comparator = selection == alt.SELECTION
    require(selection in {"ablation", "joint", "heuristic", alt.SELECTION}, "Unknown compiler policy")
    expected = ({k: pg.PASSES.get(k) for k in alt.PATHS} if comparator else pg.requested_passes(selection))
    require(spec["abi"] == pg.ABI and canonical(spec["passes"]) == canonical(expected)
            and spec["commit"] and SHA.fullmatch(spec["binary"])
            and hash_table(spec["native_sources"]) and hash_table(spec["scripts"])
            and spec["target"]["gpu"] and spec["driver"] and spec["python"] and spec["numpy"]
            and spec["mode"] in (None, *pg.MODES), "Missing run identity or policy")
    if not history:
        pg.require_matching_protocol(spec, spec)
        require(spec["scripts"] == pg.script_hashes() and spec.get("validation_schema") == 2,
                "Non-current scripts or validation protocol. Use --history for isolated archived evidence")
    if comparator:
        p = spec["protocol"]
        require(spec["mode"] == "rotating" and p["schema"] == 1 and p["rounds"] == 7
                and p["seeds"] == [17, 18] and p["min_work_ms"] == 20
                and p["order"] == list(alt.PATHS) and p["sizes"][:2] == list(alt.SHAPES_CHECKED)
                and len(p["sizes"]) == 3 and p["sizes"][-1] in ("tile", "camera", "large")
                and type(p["pilot"]) is bool, "Invalid independent schedule protocol")
        if not history:
            require(spec["comparison_sources"] == alt.comparison_hashes(), "Independent schedule hash mismatch")
        if spec["split"] == "held-out":
            require(not p["pilot"] and spec["binary"] == spec["frozen_binary"], "Missing held-out freeze")


def metadata(name, spec, role, header_hash):
    target = spec["target"]
    # Preserve enough to compare the binary, compiler, host, workload and
    # measurement protocol without publishing absolute paths or device UUIDs.
    protocol = {k: spec.get(k) for k in ("abi", "build_options", "scripts", "driver", "target",
                                          "python", "numpy", "selection", "passes", "mode", "protocol",
                                          "inventory", "suite", "split", "validation_schema")}
    return dict(name=name, role=role, device=target["gpu"], target=target, run=header_hash,
                commit=spec["commit"], binary=spec["binary"], native=fingerprint(spec["native_sources"]),
                nativeSchema=spec.get("native_schema", 1), scripts=fingerprint(spec["scripts"]),
                compiler=spec["build_options"]["configuration"], build=fingerprint(spec["build_options"]),
                driver=spec["driver"].split(",")[-1].strip(), hardware=fingerprint(spec["driver"]),
                inventory=spec["inventory"], split=spec["split"], suite=spec["suite"],
                validation=spec.get("validation_schema", 1), cache=spec["mode"] or "correctness",
                policy=spec["selection"], protocol=fingerprint(protocol))


class Journal:
    def __init__(self, path, name, role, frozen=None, *, baseline=None):
        self.path = path
        self.role = role
        self.history = role == "history"
        header = path / "manifest.json"
        self.spec = read(header)
        audit_manifest(self.spec, self.history)
        self.header_hash = digest(header)
        self.info = metadata(name, self.spec, role, self.header_hash)
        if role in ("baseline", "baseline_repeat"):
            require(baseline and baseline_identity(self.spec, self.spec["binary"]) == baseline,
                    "Old compiler does not match the pinned baseline snapshot")
        if role == "run":
            if frozen:
                require(self.spec["binary"] == frozen[0] and self.info["native"] == frozen[1],
                        "Frozen binary or source snapshot mismatch")
            else:
                self.info["role"] = "screen"
        self.comparator = self.spec["selection"] == alt.SELECTION

    def _scope(self, db):
        spec = self.spec
        scope = spec.get("scope")
        if not scope:
            require(self.history, "Undeclared scope")
            # Early journals predate the scope field. Reconstruct only if
            # the full regenerated inventory agrees with the sealed digest.
            if spec["suite"] == "small":
                depth = {3: 1, 57: 2, 792: 3, 12021: 4}[spec["inventory"]["count"]]
                scope = dict(max_operations=depth, sizes=[], families=[])
            else:
                families, sizes = {}, {}
                for row in pg.rows(db):
                    families[row["case"]["lineage"]] = True
                    sizes[row["case"]["size"]] = True
                if self.comparator:
                    sizes = {spec["protocol"]["sizes"][-1]: True}
                scope = dict(max_operations=4, sizes=list(sizes), families=list(families))
        suite, split = spec["suite"], spec["split"]
        require(suite in ("small", "mixed", "generated", "sensor")
                and split in ("development", "held-out"), "Unknown suite or split")
        require(all(s in SHAPES for s in scope["sizes"]), "Unknown input size")
        if suite in ("mixed", "generated"):
            families = FAMILIES if suite == "mixed" else GENERATORS
            require(all(families[n][0] == split for n in scope["families"]), "Mixed selection splits")
        else:
            require(split == "development" and not scope["families"], "Calibration belongs to development")
        if spec["mode"]:
            require(suite != "small" and set(scope["sizes"]) <= {"tile", "camera", "large"},
                    "Only timed sizes can be scored")
        args = SimpleNamespace(suite=suite, split=split, family=scope["families"], size=scope["sizes"],
                               max_operations=scope["max_operations"])
        if self.comparator:
            args.pilot = spec["protocol"]["pilot"]
            require(args.size == spec["protocol"]["sizes"][-1:], "Timed size mismatch")
            require(manifest(c for g in alt.bundles(args) for c in g[:-1]) == spec["preflight_inventory"],
                    "Preflight inventory digest mismatch")
            groups = lambda: alt.bundles(args)
        else:
            groups = lambda: ((c,) for c in pg.cases(args))
        require(manifest(g[-1] for g in groups()) == spec["inventory"], "Inventory digest mismatch")
        return groups()

    def _check(self, group, row):
        spec, case = self.spec, group[-1]
        require(canonical(row["case"]) == canonical(alt.stripped(case)), "Unexpected case or ordered ports")
        if self.comparator:
            require(row["record_sha256"] == alt.fingerprint(row) and row["ci_window"]["overlap"] is False,
                    "Invalid independent record integrity or CI overlap")
        if not row["passed"]:
            require(row["passed"] is False, "Invalid completion flag")
            return {"status": row.get("status", "failed")}
        require(row["passed"] is True, "Invalid pass flag")
        if self.comparator:
            require(row["status"] == "validated" and row["total_seconds"] >= row["seconds"],
                    "Unvalidated alternative")
            for check, preflight in zip(row["checks"], group[:-1], strict=True):
                require(check["passed"] and check["status"] == "validated", "Incomplete preflight")
                alt.verify(check, preflight, False)
                audit_precision(preflight, check)
            alt.verify(row, case, True)
        else:
            require(pg.complete(row, case, spec["mode"], spec["selection"],
                                require_precision=spec.get("validation_schema") == 2),
                    f"Incomplete validation or timing evidence for {case['id']}")
        if spec.get("validation_schema") == 2:
            audit_precision(case, row)
        return measured(case, row)

    def entries(self):
        db_file = self.path / "cases.sqlite"
        with closing(sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            require(db.execute("SELECT digest FROM metadata WHERE id=1").fetchone() == (self.header_hash,),
                    "The journal does not belong to this manifest")
            stream = pg.rows(db)
            for i, group in enumerate(self._scope(db), 1):
                row = next(stream, None)
                if row is None:
                    yield group[-1], None, {"status": "missing"}
                else:
                    require(row["seq"] == i, "Journal is not an ordered prefix")
                    yield group[-1], row, self._check(group, row)
            require(next(stream, None) is None, "Undeclared journal rows")


def matching(primary, other):
    """Permit distinct code only in an explicit old-compiler comparison."""
    a, b = primary.spec, other.spec
    require(not primary.history and not primary.comparator and a["selection"] in ("joint", "ablation")
            and (a["mode"] or (other.role == "baseline" and b["mode"] is None)),
            "Need a current joint or ablation primary run, with timing for schedule comparisons")
    require(other.header_hash != primary.header_hash or primary.path.resolve() != other.path.resolve(),
            "A repeated trial needs a separate journal")
    require((other.role in ("independent", "independent_repeat")) == other.comparator, "Wrong supplement type")
    if other.role in ("baseline", "baseline_repeat"):
        require(a["binary"] != b["binary"] and b["selection"] == "heuristic",
                "The old compiler must have an independent binary and frozen heuristic")
    else:
        for key in ("binary", "native_sources", "commit"):
            require(a[key] == b[key], f"{other.role} mismatch in {key}")
    if other.role == "repeat":
        require(b["selection"] == a["selection"], "Repetition used a different policy")
    # Inventory scope can differ for a pilot/subset. Each admitted ID must
    # match the full independent descriptor, settings, exports and both inputs.
    controls = {k: a[k] for k in ("selection", "passes", "inventory", "scope")}
    pg.require_matching_protocol(a, dict(b, **controls))


def annotations(info, case):
    inputs = case["x"]["inputs"]
    primary = inputs.get("x", next(iter(inputs.values())))
    dtypes = sorted({v["dtype"] for v in inputs.values()})
    precision = set(dtypes) & {"F32", "CF32"}
    for node in case["x"]["graph"]["nodes"].values():
        if node["type"] in ("FFT", "FFT2"):
            precision.add("CF32")
        if node["type"] == "Conversion":
            precision.add(node["params"]["target"])
    return dict(run=info["name"], device=info["device"], series=info["role"],
                suite=info["suite"], case=case["family"], lineage=case["lineage"],
                id=case["id"], structure=case["structure"], topology=case["topology"],
                split=case["split"], shape=" × ".join(map(str, primary["shape"])),
                dtype=" + ".join(dtypes), precision=" + ".join(sorted(precision)) or "integer inputs",
                storage="dense" if all(v["strides"][-1] == SIZES[v["dtype"]]
                                       for v in inputs.values()) else "strided",
                size=case.get("size", "vector"), cache=info["cache"], operations=len(case["x"]["graph"]["nodes"]),
                exports=len(case["x"]["outputs"]), policy=info["policy"], validation=info["validation"])


def unique_trials(records):
    seen = set()
    for record in records:
        # A journal can be copied to another directory or reindexed. Match
        # measurements themselves, including elapsed and per-arm setup times.
        identity = fingerprint(dict(seconds=record["seconds"], results=record["results"]))
        require(identity not in seen, "Duplicate measured evidence in a repeated trial")
        seen.add(identity)


def joined(primary, supplements):
    lookups = []
    used = {primary.path.resolve()}
    role_counts = Counter(other.role for other in supplements)
    require(role_counts["baseline_repeat"] <= role_counts["repeat"],
            "Each baseline repetition needs a matching repeated primary trial")
    for role in ("baseline", "independent"):
        require(not role_counts[role + "_repeat"] or role_counts[role],
                f"Missing initial {role} measurement")
        versions = {(other.info["binary"], other.info["native"]) for other in supplements
                    if other.role in (role, role + "_repeat")}
        require(len(versions) <= 1, f"Changed {role} binary or sources between repeats")
    for other in supplements:
        matching(primary, other)
        require(other.path.resolve() not in used, "Duplicate supplemental journal")
        used.add(other.path.resolve())
        lookup = {case["id"]: (case, row, fields) for case, row, fields in other.entries()}
        lookups.append((other, lookup))
    for case, row, fields in primary.entries():
        detail = dict(case=alt.stripped(case), primary=row, supplements=[])
        arms = defaultdict(list)
        measurements = defaultdict(list)
        if fields["status"] == "validated" and role_counts["repeat"]:
            measurements["primary"].append(row)
        for other, lookup in lookups:
            entry = lookup.pop(case["id"], None)
            if other.role in ("baseline", "independent"):
                fields[other.role + "Status"] = entry[2]["status"] if entry else "outside scope"
            if not entry:
                arms[other.role].append(None)
                continue
            descriptor, evidence, summary = entry
            require(canonical(descriptor) == canonical(case), "Comparison workload mismatch")
            detail["supplements"].append(dict(type=other.role, run=other.info["run"], record=evidence))
            if fields["status"] == "validated" and summary["status"] == "validated":
                require((evidence["slots"], evidence["slot_bytes"]) == (row["slots"], row["slot_bytes"]),
                        "Comparison memory protocol mismatch")
                arms[other.role].append(summary)
                base = "primary" if other.role == "repeat" else other.role.removesuffix("_repeat")
                measurements[base].append(evidence)
            elif other.role in ("baseline", "independent"):
                arms[other.role].append(None)
                fields["comparisonGap"] = True
            else:
                arms[other.role].append(None)
        if fields["status"] == "validated":
            for trials in measurements.values():
                if len(trials) > 1:
                    unique_trials(trials)
            fields.update(fastest(fields, next(iter(arms["independent"]), None),
                                  next(iter(arms["baseline"]), None), arms["repeat"],
                                  arms["independent_repeat"], arms["baseline_repeat"]))
            fields["supplement"] = " + ".join(k for k in ("baseline", "independent") if any(arms[k]))
        summary = dict(annotations(primary.info, case), **fields)
        if prescribed(summary):
            if not all_controls(summary):
                summary["comparisonGap"] = True
            summary["repeatGap"] = not summary.get("fullRepeats")
        yield summary, detail
    require(not any(lookup for _, lookup in lookups), "A supplement has IDs outside its primary run")


def application_rows(path):
    source = read(path)
    if isinstance(source, dict):
        require(source["schema"] == 1, "Unknown application schema")
        source = source["records"]
    require(isinstance(source, list) and source, "Empty application supplement")
    for record in source:
        require(all(isinstance(record[k], str) and record[k] for k in APP_LABELS),
                "Missing application identity")
        require(record["seconds"] is None or
                (type(record["seconds"]) in (int, float) and record["seconds"] >= 0),
                "Invalid benchmark duration")
        require(isinstance(record["metrics"], list) and "detail" in record, "Missing application details")
        for metric in record["metrics"]:
            require(isinstance(metric["name"], str) and metric["name"] and isinstance(metric["unit"], str)
                    and type(metric["lower"]) is bool and all(
                        metric[k] is None or type(metric[k]) in (int, float) for k in ("baseline", "candidate")),
                    "Invalid application metric")
        labels = {k: record[k] for k in (*APP_LABELS, "seconds")}
        labels["metrics"] = [dict(m, gain=application_gain(m),
                                  eligible=record["status"] == "validated" and application_gain(m) is not None)
                             for m in record["metrics"]]
        yield labels, record["detail"]


def pair_evidence(row, pair, runs, current, *, timed=False):
    """Audit the numerical and timing evidence retained in pair_summary."""
    run = runs[row["run"]]
    require(row["status"] == "validated" and row["id"] == pair["id"] and row["pair"] == pair["pair"]
            and pair["classification"] == "probe" and run["role"] == (
                "timing" if timed else "resident" if pair["route"] == "resident" else "sources"),
            "Incorrect registry witness or run")
    policies = row.get("policies", {})
    require(policies and set(policies) == set(run["passes"]) and set(policies) <= POLICIES.keys(),
            "Missing registry policy")
    exports = row.get("exports")
    labels = REPLAYS if pair["route"] == "resident" else ("packet-0", "packet-1")
    for key, evidence in policies.items():
        require(evidence and evidence["checks"] == len(labels) and evidence["checked_exports"] > 0
                and evidence["max_abs"] >= 0 and evidence["compile_ms"] >= 0
                and type(evidence["pair_fused"]) is bool and isinstance(evidence["backends"], list)
                and (POLICIES[key][1] or not evidence["pair_fused"]),
                "Incomplete registry validation")
        if current or "checks_by_replay" in evidence:
            checks = evidence.get("checks_by_replay", {})
            require(exports and set(checks) == set(labels)
                    and evidence["checked_exports"] == len(labels) * len(exports),
                    "Missing registry replays")
            for check in checks.values():
                require(set(check["outputs"]) == set(exports) and all(
                    [o["dtype"], o["shape"]] == exports[name] and SHA.fullmatch(o["sha256"])
                    for name, o in check["outputs"].items()), "Missing registry export")
                for reference in (("oracle",) if key == "primitive" else ("oracle", "primitive")):
                    errors = check[reference]
                    require(valid_metrics(errors, exports) and all(
                        m["count"] == m["finite"] == math.prod(exports[name][1])
                        and (not m["exact"] or m["max_abs"] == 0)
                        for name, m in errors.items()), "Missing registry reference")
            actual = [v for check in checks.values() for v in check["oracle"].values()]
            require(max(m["max_abs"] for m in actual) == evidence["max_abs"]
                    and max((m["relative_l2"] for m in actual if m["relative_l2"] is not None),
                            default=None) == evidence["max_rel_l2"], "Mismatched registry errors")
        if timed:
            times, reps = evidence.get("samples_us", []), evidence.get("repetitions", [])
            require(len(times) == len(reps) == 7 and all(
                type(t) in (float, int) and t > 0 and math.isfinite(t) and type(n) is int and n > 0
                and n * t >= 20_000 - 1e-6 for t, n in zip(times, reps, strict=True))
                and median(times) == evidence["median_us"], "Missing registry timing rounds")


def public_run(run):
    if not run:
        return None
    return dict(run, driver=run["driver"].split(",")[-1].strip(), hardware=fingerprint(run["driver"]))


def pair_rows(path, frozen=None):
    source = read(path)
    require(source["schema"] == 1 and source["runs"], "Missing pair evidence")
    expected = {c["id"]: c for c in pair_inventory("all", None, "small")}
    current = True
    targets = set()
    for run in source["runs"].values():
        targets.add((run["binary"], run["native_sources_sha256"], canonical(run["target"]), run["driver"]))
        reject = run["role"] == "rejections"
        current &= (run["passes"] == (["checked_infer"] if reject else list(POLICIES))
                    and run.get("scripts") == pair_hashes(bool(run.get("python_binary")), reject))
    require(len(targets) == 1, "Inconsistent pair provenance")
    if current and frozen:
        require(next(iter(targets))[:2] == frozen, "Registry and frozen binary or sources differ")
    require(dict(Counter(r["status"] for r in source["rows"])) == source["counts"],
            "Invalid pair denominator")
    timings = {r["pair"]: r for r in source["timings"]}
    require(len(timings) == len(source["timings"]), "Duplicate registry timing")
    for row in source["rows"]:
        pair = expected.pop(row["id"])
        require(row["pair"] == pair["pair"] and row["proposed"] == pair["classification"],
                "Unexpected registry pair")
        policies = row.get("policies", {})
        if row["status"] == "validated":
            pair_evidence(row, pair, source["runs"], current)
        elif row["status"] in ("unsupported", "invalid"):
            require(row["status"] == pair["classification"] and row["rejections"], "Unprobed rejection")
        else:
            require(row["status"] in ("unknown", "failed"), "Unknown pair status")
        timing = timings.pop(row["pair"], None)
        if timing and timing["status"] == "validated":
            require(row["status"] == "validated", "Missing validated pair for the timing")
            tile, = pair_inventory("resident", [row["pair"]], "tile")
            pair_evidence(timing, tile, source["runs"], current, timed=True)
        elif timing:
            require(timing["status"] in ("failed", "unknown"), "Unknown pair timing status")
        yield dict(id=row["id"], pair=row["pair"], producer=pair["producer"], consumer=pair["consumer"],
                   status=row["status"], reason=row.get("reason"), route=pair["route"],
                   run=row.get("run", "missing"), series=("current" if frozen else "screen") if current else "history",
                   port=row.get("consumer_port"), output=row.get("producer_port"),
                   probes=len(row.get("rejections", [])), timed=bool(timing and timing["status"] == "validated"),
                   fusion=policies.get("fusion", {}).get("pair_fused"),
                   joint=policies.get("joint", {}).get("pair_fused"),
                   backends=policies.get("joint", {}).get("backends", []),
                   worst=policies.get("joint", {}).get("max_rel_l2")), dict(
                       evidence=row, timing=timing, run=public_run(source["runs"].get(row.get("run"))),
                       timingRun=public_run(source["runs"].get(timing["run"])) if timing else None)
    require(not expected and not timings, "Incomplete pair summary")


# Journal rows contain technical labels, kernels and compiler output. They
# never need absolute filesystem paths on the reader's machine.
PRIVATE_PATH = re.compile(r"(?:[a-zA-Z]:[\\/]|/(?:home|Users|mnt|tmp)/)[^\n\"<>]*")


def public(value):
    if isinstance(value, str):
        return PRIVATE_PATH.sub("[local path]", value)
    if isinstance(value, list):
        return [public(item) for item in value]
    if isinstance(value, dict):
        return {public(k): public(v) for k, v in value.items()}
    return value


def payload(value):
    # No journal strings appear as JS tokens or HTML attributes.
    content = canonical(value).encode("utf-8")
    return base64.b64encode(gzip.compress(content, compresslevel=2, mtime=0)).decode("ascii")


class Publisher:
    def __init__(self, path):
        require(not path.exists() or not any(path.iterdir()), "Choose an empty report directory")
        self.path = path
        self.shard = 0
        self.details = []
        self.table = dict(runs=[], compiler=[], registry=[], applications=[])

    def add(self, table, row, detail):
        row["chunk"], row["offset"] = self.shard, len(self.details)
        self.table[table].append(public(row))
        self.details.append(public(detail))
        if len(self.details) == DETAIL_ROWS:
            self.flush()

    def flush(self):
        if self.details:
            seal(self.path / "data" / f"part-{self.shard}.js",
                 f'window.studyPart({self.shard},"{payload(self.details)}");')
            self.shard += 1
            self.details.clear()

    def publish(self):
        self.flush()
        require(any(self.table[k] for k in ("compiler", "registry", "applications")), "No evidence selected")
        subsets = defaultdict(list)
        for row in self.table["compiler"]:
            subsets[(row["run"], row["lineage"], row["size"])].append(row)
        counts = []
        for (run, family, size), cases in subsets.items():
            decisions = Counter(r.get("change", "unavailable") for r in cases)
            outcomes = {value: Counter(r.get("outcome", "missing") for r in cases
                                       if r.get("change", "unavailable") == value)
                        for value in decisions}
            counts.append(dict(run=run, lineage=family, size=size, statuses=Counter(r["status"] for r in cases),
                               choices=sum(r.get("forms", 0) > 1 for r in cases),
                               decisions=decisions, outcomes=outcomes, target=cohort(cases)))
        self.table["cohorts"] = counts
        seal(self.path / "data" / "overview.js", f'window.studyIndex("{payload(self.table)}");')
        summary = dict(schema=1, runs=self.table["runs"], cohorts=counts,
                       cases=len(self.table["compiler"]), registry=len(self.table["registry"]),
                       applications=len(self.table["applications"]), shards=self.shard)
        seal(self.path / "summary.json", canonical(summary))
        for filename in ("playground.js", "playground.css"):
            shutil.copyfile(HERE / filename, self.path / filename)
        shutil.copyfile(HERE / "playground.html", self.path / "index.html")
        return summary


def labelled(value):
    name, sep, folder = value.partition("=")
    require(sep and name and folder and not PRIVATE_PATH.search(name), "Expected name=directory")
    return name, Path(folder)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key, help_text in (
            ("run", "Current validation or ablation journal"),
            ("history", "Isolated older development series. No joins"),
            ("baseline", "Old compiler using this run's harness"),
            ("independent", "Independent schedule journal with matching joint arm"),
            ("independent-repeat", "Repeat the independent schedule with its own joint arm"),
            ("baseline-repeat", "Repeat the old compiler, matched with --repeat in argument order"),
            ("repeat", "Repetition of the primary ablation")):
        p.add_argument("--" + key, action="append", default=[], type=labelled, metavar="NAME=DIR", help=help_text)
    p.add_argument("--pairs", type=Path, help="Summary emitted by pair_summary.py")
    p.add_argument("--frozen-binary", help="Candidate SHA-256, required to certify held-out results")
    p.add_argument("--frozen-manifest", type=Path, help="Pinned native sources if the checkout has changed")
    p.add_argument("--baseline-binary", help="Old compiler SHA-256, required with --baseline")
    p.add_argument("--baseline-manifest", type=Path, help="Old compiler native snapshot, required with --baseline")
    p.add_argument("--applications", type=Path, action="append", default=[], help="Application/kernel comparisons")
    p.add_argument("--out", type=Path, required=True, help="Empty directory for the offline viewer")
    args = p.parse_args(argv)
    baseline = None
    if args.baseline or args.baseline_repeat or args.baseline_binary or args.baseline_manifest:
        require(args.baseline_binary and args.baseline_manifest,
                "Old compiler controls need both --baseline-binary and --baseline-manifest")
        baseline = baseline_identity(read(args.baseline_manifest), args.baseline_binary.lower())
    frozen = None
    require(not args.frozen_manifest or args.frozen_binary, "A snapshot also needs --frozen-binary")
    if args.frozen_binary:
        binary = args.frozen_binary.lower()
        require(SHA.fullmatch(binary), "Invalid --frozen-binary SHA-256")
        if args.frozen_manifest:
            snapshot = read(args.frozen_manifest)
            require(snapshot["abi"] == pg.ABI and snapshot["binary"] == binary
                    and snapshot.get("native_schema") == 2 and hash_table(snapshot["native_sources"]),
                    "Invalid candidate snapshot")
            native = snapshot["native_sources"]
        else:
            native = {str(p.relative_to(ROOT)): digest(p) for p in pg.native_paths()}
        frozen = binary, fingerprint(native)
    primary, others = {}, defaultdict(list)
    for role in ("run", "history"):
        for name, path in getattr(args, role):
            require(name not in primary, "Duplicate run label")
            primary[name] = Journal(path, name, role, frozen)
    for role in ("baseline", "independent", "repeat", "baseline_repeat", "independent_repeat"):
        for name, path in getattr(args, role):
            require(name in primary, "Supplement has no primary run")
            require(role.endswith("repeat") or all(e.role != role for e in others[name]),
                    "Expected one baseline and one independent journal per run")
            others[name].append(Journal(path, name, role, baseline=baseline))
    publisher = Publisher(args.out)
    for name, journal in primary.items():
        print(f"Checking {name} ({journal.spec['inventory']['count']} cases)", flush=True)
        for run in (journal, *others[name]):
            publisher.table["runs"].append(public(run.info))
        for row, detail in joined(journal, others[name]):
            publisher.add("compiler", row, detail)
    if args.pairs:
        for row, detail in pair_rows(args.pairs, frozen):
            publisher.add("registry", row, detail)
    seen = set()
    for path in args.applications:
        for row, detail in application_rows(path):
            key = row["run"], row["id"]
            require(key not in seen, "Duplicate application comparison ID")
            seen.add(key)
            publisher.add("applications", row, detail)
    summary = publisher.publish()
    print(canonical({key: value for key, value in summary.items() if key not in ("runs", "cohorts")}))


if __name__ == "__main__":
    main()
