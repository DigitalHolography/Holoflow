# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Shadow checks for proposed replacements. No candidate discovery or performance rules."""

from graphlib import CycleError, TopologicalSorter
from math import prod

from corpus import SIZES

# Each catalogue backend selects a lowering with a specific iteration model.
# The port bindings themselves come from the proposal's regions.
CAPABILITIES = {
    "cuda-map": {
        "domain": "pointwise",
        "layout": "flat or scalar broadcast",
        "outputs": "named map values",
    },
    "cuda-minmax": {
        "domain": "shared reduction",
        "layout": "contiguous F32",
        "operations": ["Min", "Max"],
    },
    "cuda-transform-mean": {
        "domain": "transformed reduction",
        "layout": "contiguous F32",
        "transform": "Square",
        "operation": "Mean",
    },
}
MAP_TYPES = {
    "Abs": {("F32",): "F32", ("CF32",): "F32"},
    "Square": {("F32",): "F32"},
    "Sqrt": {("F32",): "F32"},
    "Maximum": {("F32", "F32"): "F32"},
    "Add": {("F32", "F32"): "F32"},
}


def port_bindings(edges):
    return sorted((e["from"], e["out"], e["to"], e["in"]) for e in edges)


def descriptors(x, parents):
    """Infer just the value descriptors covered by the benchmark declarations."""
    desc = {}
    for key, d in x["inputs"].items():
        shape, strides, dtype = tuple(d["shape"]), d["strides"], d["dtype"]
        if dtype not in SIZES or not shape or len(strides) != len(shape):
            continue
        step, pitch = strides[-1], strides[-1]
        flat = (
            d["mem_loc"] == "Device"
            and d["offset"] == 0
            and step > 0
            and step % SIZES[dtype] == 0
        )
        for extent, stride in reversed(list(zip(shape, strides, strict=True))):
            flat &= stride == pitch and extent > 0
            pitch *= extent
        desc[key] = (shape, dtype, flat, flat and step == SIZES[dtype])
    for key in TopologicalSorter(parents).static_order():
        if key not in parents or not all(n in desc for n in parents[key]):
            continue
        n = x["graph"]["nodes"][key]
        args = [desc[a] for a in parents[key]]
        if not args:
            continue
        shape, dtype, _, _ = args[0]
        types = tuple(a[1] for a in args)
        kind, params = n["type"], n["params"]
        if (
            kind == "FFT"
            and dtype == "CF32"
            and set(params) <= {"axis", "inverse", "norm"}
        ):
            desc[key] = (shape, dtype, True, True)
            continue
        out = MAP_TYPES.get(kind, {}).get(types)
        if kind == "Conversion" and len(args) == 1 and params.get("strategy") == "Real":
            target = params.get("target")
            if (dtype, target) in (("F32", "F16"), ("F16", "F32")):
                out = target
        shapes = {a[0] for a in args if prod(a[0]) != 1}
        if out and len(shapes) <= 1 and all(a[2] for a in args):
            desc[key] = (next(iter(shapes), shape), out, True, True)
    return desc


def reduction_requirements(x, cap, region, parents, desc):
    nodes = x["graph"]["nodes"]
    names = region["nodes"]
    shared = cap["domain"] == "shared reduction"
    expected_ops = cap["operations"] if shared else [cap["transform"], cap["operation"]]
    actual_ops = [nodes[n]["type"] for n in names]
    matches = (
        sorted(actual_ops) == sorted(expected_ops)
        if shared
        else actual_ops == expected_ops
    )
    if not matches:
        return "ineligible", "Operations do not match the declared reduction lowering"
    first, last = names
    if len(parents[first]) != 1:
        return "ineligible", "Reduction requires one input"
    (source,) = parents[first]
    required = source if shared else first
    if parents[last] != [required]:
        return "ineligible", f"{last} must read {required}; reads {parents[last]}"
    if not shared and set(region["outputs"]) != {last}:
        return "ineligible", f"Transformed reduction can only export {last}"
    if source not in desc:
        return "unknown", f"Missing input descriptor for {source}"
    shape, dtype, _, compact = desc[source]
    if dtype != "F32" or not compact:
        return "ineligible", f"{source} requires contiguous F32"
    axes = {}
    for name in names if shared else [last]:
        p = nodes[name]["params"]
        raw = p.get("axis", [])
        if (
            len(raw) != 1
            or not -len(shape) <= raw[0] < len(shape)
            or p.get("keepdims", False)
        ):
            return "ineligible", f"{name} requires one axis and keepdims=false"
        axes[name] = raw[0] % len(shape)
    if len(set(axes.values())) != 1:
        return "ineligible", f"Different traversal axes on {source}: {axes}"
    if x["inputs"].get(source, {}).get("values") != "finite_signed":
        return (
            "unknown",
            "Only the finite FP32 domain has a declared reduction contract",
        )
    return (
        "eligible",
        f"Shared traversal of {source}, shape {shape}, normalized axes {axes}",
    )


def assess(x, backend, regions, options, pointwise=None):
    """Check graph obligations against the proposed implementation's declarations."""
    edges, nodes = x["graph"]["edges"], x["graph"]["nodes"]
    parents = {n: [] for n in nodes}
    for e in sorted(edges, key=lambda e: e["in"]):
        parents[e["to"]].append(e["from"])
    desc = descriptors(x, parents)
    if pointwise is None:
        map_nodes = {
            n
            for n in nodes
            if n in desc and nodes[n]["type"] in (*MAP_TYPES, "Conversion")
        }
    else:
        map_nodes = {n for n, fact in pointwise.items() if "entry" in fact}
        for n in map_nodes:
            fact = pointwise[n]
            desc[n] = (tuple(fact["shape"]), fact["output"], True, True)
    capability = CAPABILITIES.get(backend)
    checks = []
    owners = {}
    for i, region in enumerate(regions):
        for node in region["nodes"]:
            if node not in nodes or node in owners:
                return {
                    "verdict": "ineligible",
                    "capability": capability,
                    "regions": [],
                    "evidence": f"Unknown or repeated region member {node}",
                }
            owners[node] = i
    schedule = TopologicalSorter()
    for edge in edges:
        source, target = edge["from"], edge["to"]
        before, after = owners.get(source, source), owners.get(target, target)
        if before != after:
            schedule.add(after, before)
    try:
        schedule.prepare()
    except CycleError as error:
        return {
            "verdict": "ineligible",
            "capability": capability,
            "regions": [],
            "evidence": f"The proposed regions create a dependency cycle: {error.args[1]}",
        }
    for r in regions:
        members, exports = set(r["nodes"]), set(r["outputs"])
        incoming = [e for e in edges if e["to"] in members and e["from"] not in members]
        reads = list(dict.fromkeys(e["from"] for e in r["inputs"]))
        issues = [
            f"Required graph output {n} is missing"
            for n in x["outputs"]
            if n in members - exports
        ]
        issues += [
            f"{e['from']} is required by {e['to']} input {e['in']}"
            for e in edges
            if e["from"] in members - exports and e["to"] not in members
        ]
        if exports - members:
            issues.append(f"Exports outside the region: {sorted(exports - members)}")
        if port_bindings(incoming) != port_bindings(r["inputs"]):
            issues.append(
                f"Declared incoming ports {port_bindings(r['inputs'])} differ from required {port_bindings(incoming)}"
            )
        ready = set(reads)
        for node in r["nodes"]:
            missing = set(parents[node]) - ready
            if missing:
                issues.append(f"{node} reads unavailable values {sorted(missing)}")
            ready.add(node)
        if issues:
            verdict, evidence = "ineligible", " / ".join(issues)
        elif not capability:
            verdict, evidence = "unknown", "Backend has no declared traversal contract"
        elif options:
            verdict, evidence = (
                "unknown",
                "Numerical effects of implementation options are unmodeled",
            )
        elif capability["domain"] == "pointwise":
            if not members.issubset(map_nodes):
                verdict, evidence = (
                    "unknown",
                    "Map operation, descriptor or layout outside the modeled subset",
                )
            elif (
                not exports
                or any(desc[n][0] != desc[r["outputs"][0]][0] for n in exports)
                or any(
                    prod(desc[n][0]) != 1 and desc[n][0] != desc[r["outputs"][0]][0]
                    for n in members | (set(reads) & desc.keys())
                )
            ):
                verdict, evidence = (
                    "ineligible",
                    "Map iterations must cover each exported value and each non-scalar operand",
                )
            else:
                verdict, evidence = (
                    "eligible",
                    f"Common map iteration shape {desc[r['outputs'][0]][0]}",
                )
        else:
            verdict, evidence = reduction_requirements(x, capability, r, parents, desc)
        checks.append(
            {
                "verdict": verdict,
                "reads": reads,
                "exports": r["outputs"],
                "evidence": evidence,
            }
        )
    verdicts = {r["verdict"] for r in checks}
    verdict = (
        "ineligible"
        if "ineligible" in verdicts
        else "unknown"
        if "unknown" in verdicts or not checks
        else "eligible"
    )
    return {"verdict": verdict, "capability": capability, "regions": checks}


def observation(x, candidate, pointwise=None):
    if candidate["backend"] == "primitive":
        return {"verdict": "baseline", "comparison": "baseline"}
    if offer := candidate.get("host_offer"):
        return dict(
            verdict="ineligible" if offer["rejection"] else "eligible",
            basis="native host",
            comparison="unlabeled",
            evidence=candidate["reason"],
        )
    result = assess(
        x, candidate["backend"], candidate["regions"], candidate["options"], pointwise
    )
    expected = candidate.get(
        "expected_contract",
        {"eligible": "eligible", "invalid": "ineligible"}.get(candidate["eligibility"]),
    )
    if candidate.get("discovered"):
        return dict(**result, expected=None, basis="discovery", comparison="unlabeled")
    verdict = result["verdict"]
    if verdict == "unknown" or expected not in ("eligible", "ineligible"):
        comparison = "unknown" if verdict == "unknown" else "unlabeled"
    elif expected == verdict:
        comparison = "agreement"
    else:
        comparison = "false accept" if verdict == "eligible" else "false reject"
    return dict(
        **result,
        expected=expected,
        basis="paired fixture" if "expected_contract" in candidate else "catalog",
        comparison=comparison,
    )
