# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Discover small pointwise schedules from factory contributions and graph boundaries."""

from graphlib import CycleError, TopologicalSorter
from itertools import combinations
from math import prod

from corpus import Graph, SIZES, candidate, identifier

POLICIES = (
    "Primitive only",
    "Linear, single output",
    "Linear, required exports",
    "Full pointwise graph",
)


def ordered_nodes(graph):
    parents = {node: [] for node in sorted(graph["nodes"])}
    for edge in graph["edges"]:
        parents[edge["to"]].append(edge["from"])
    return [n for n in TopologicalSorter(parents).static_order() if n in parents]


def flat_layout(d):
    shape, strides = d["shape"], d["strides"]
    if not shape or len(shape) != len(strides) or d["dtype"] not in SIZES:
        return False
    pitch = strides[-1]
    if (
        d["mem_loc"] != "Device"
        or d["offset"] != 0
        or pitch <= 0
        or pitch % SIZES[d["dtype"]]
    ):
        return False
    for extent, stride in reversed(list(zip(shape, strides, strict=True))):
        if extent <= 0 or stride != pitch:
            return False
        pitch *= extent
    return True


def resolve(x, query):
    """The factory owns scalar semantics. The backend owns iteration and indexing."""
    values = dict(x["inputs"])
    facts = {}
    graph = x["graph"]
    for n in ordered_nodes(graph):
        node = graph["nodes"][n]
        args = [
            e["from"]
            for e in sorted(graph["edges"], key=lambda e: e["in"])
            if e["to"] == n
        ]
        inputs = [values[a] for a in args if a in values]
        scalar = (
            query(node["type"], inputs, node["params"])
            if inputs and len(inputs) == len(args)
            else None
        )
        if scalar and "descriptor" in scalar:
            values[n] = scalar["descriptor"]
        if not scalar or "device_source" not in scalar:
            facts[n] = {
                "unknown": (scalar or {}).get(
                    "unknown",
                    "No typed scalar contribution for these inputs and settings",
                )
            }
            continue
        shapes = {tuple(d["shape"]) for d in inputs if prod(d["shape"]) != 1}
        if len(shapes) > 1 or not all(flat_layout(d) for d in inputs):
            facts[n] = {"unknown": "Input indexing outside the CUDA map backend"}
            continue
        shape = list(next(iter(shapes), tuple(inputs[0]["shape"])))
        output = Graph()
        output.input(n, shape, scalar["output"], "intermediate")
        values[n] = output.inputs[n]
        facts[n] = {
            **scalar,
            "inputs": args,
            "input_types": [d["dtype"] for d in inputs],
            "shape": shape,
        }
    return facts


def boundary(x, members, hidden_uses=None):
    """Keep distinct outside consumers, including a published graph output."""
    consumers = {n: [] for n in members}
    for n in x["outputs"]:
        if n in consumers:
            consumers[n].append("graph output")
    for e in x["graph"]["edges"]:
        if e["from"] in consumers and e["to"] not in consumers:
            consumers[e["from"]].append(f"{e['to']} input {e['in']}")
    if hidden_uses in consumers:
        # Keeping an output is safe even if its outside consumers are unknown.
        consumers[hidden_uses] = ["unknown external uses"]
    return {n: uses for n, uses in consumers.items() if uses}


def schedule_key(nodes, regions):
    """Unlisted singletons and explicit singletons execute the same schedule."""
    covered = {n for r in regions for n in r["nodes"]}
    groups = [(tuple(sorted(r["nodes"])), tuple(sorted(r["outputs"]))) for r in regions]
    groups.extend(((n,), (n,)) for n in nodes if n not in covered)
    return tuple(sorted(groups))


def discover(
    x, facts, *, policy=None, hidden_scalar=None, hidden_layout=None, hidden_uses=None,
    horizontal=False,
):
    """Merge adjacent units and optionally siblings reading a common value."""
    if policy is not None and policy not in POLICIES:
        raise ValueError(f"Unknown pointwise policy {policy}")
    graph = x["graph"]
    order = ordered_nodes(graph)
    positions = {n: i for i, n in enumerate(order)}
    edges = [(e["from"], e["to"]) for e in graph["edges"] if e["from"] in positions]
    siblings = []
    if horizontal:
        consumers = {}
        for e in graph["edges"]:
            consumers.setdefault((e["from"], e["out"]), set()).add(e["to"])
        siblings = [pair for users in consumers.values() for pair in combinations(sorted(users), 2)]
    inputs_using_layout = {
        e["to"] for e in graph["edges"] if e["from"] == hidden_layout
    }

    def indices(group):
        return min(positions[n] for n in group)

    initial = tuple((n,) for n in order)
    pending = [initial]
    seen = {initial}
    while pending:
        groups = pending.pop()
        owners = {n: i for i, group in enumerate(groups) for n in group}
        links = {(owners[a], owners[b]) for a, b in edges if owners[a] != owners[b]}
        topo = TopologicalSorter({i: [] for i in range(len(groups))})
        for a, b in sorted(links):
            topo.add(b, a)
        try:
            unit_order = list(topo.static_order())
        except CycleError:
            continue
        ordered = [groups[i] for i in unit_order]
        if policy is None or policy == POLICIES[-1]:
            yield ordered
        else:
            exports = [boundary(x, group, hidden_uses) for group in ordered]
            if policy in policies_for(x, ordered, exports):
                yield ordered
            if policy == POLICIES[0]:
                return
        # A shared read allows grouping but imposes no execution order.
        links.update((owners[a], owners[b]) for a, b in siblings if owners[a] != owners[b])
        for a, b in sorted(links):
            merged = tuple(sorted((*groups[a], *groups[b]), key=positions.get))
            if hidden_scalar in merged or inputs_using_layout.intersection(merged):
                continue
            if any("unknown" in facts[n] for n in merged):
                continue
            shapes = {tuple(facts[n]["shape"]) for n in merged}
            vector_shapes = {s for s in shapes if prod(s) != 1}
            exports = boundary(x, merged, hidden_uses)
            export_shapes = {tuple(facts[n]["shape"]) for n in exports}
            if len(export_shapes) != 1 or (
                vector_shapes and vector_shapes != export_shapes
            ):
                continue
            rest = [g for i, g in enumerate(groups) if i not in (a, b)]
            state = tuple(sorted([*rest, merged], key=indices))
            if state not in seen:
                pending.append(state)
                seen.add(state)


def is_chain(x, group):
    internal = {
        (e["from"], e["to"])
        for e in x["graph"]["edges"]
        if e["from"] in group and e["to"] in group
    }
    return len(internal) == len(group) - 1 and all(
        sum(a == n for a, _ in internal) <= 1 and sum(b == n for _, b in internal) <= 1
        for n in group
    )


def policies_for(x, groups, exports):
    fused = [g for g in groups if len(g) > 1]
    if not fused:
        return list(POLICIES)
    if any(not is_chain(x, group) for group in fused):
        return [POLICIES[3]]
    return list(POLICIES[2:] if any(len(e) > 1 for e in exports) else POLICIES[1:])


def enrich(case, query, policy=None):
    case["candidates"] = [c for c in case["candidates"] if not c.get("discovered")]
    for c in case["candidates"]:
        c.pop("policies", None)
    x = case["x"]
    graph = x["graph"]
    facts = resolve(x, query)
    case["pointwise"] = facts
    existing = {
        schedule_key(graph["nodes"], c["regions"]): c
        for c in case["candidates"]
        if c["backend"] in ("primitive", "cuda-map") and not c["options"]
    }
    g = Graph()
    g.edges = graph["edges"]
    discovered = {}
    for groups in discover(x, facts, policy=policy):
        groups = [list(group) for group in groups]
        exports = [list(boundary(x, group)) for group in groups]
        regions = [
            dict(nodes=g, outputs=e) for g, e in zip(groups, exports, strict=True)
        ]
        key = schedule_key(graph["nodes"], regions)
        c = existing.get(key)
        if c is None:
            c = candidate(g, x["outputs"], "cuda-map", groups, exports=exports)
            c["id"] = identifier(
                "candidate", [case["id"], c["backend"], c["regions"], c["options"]]
            )
            c["discovered"] = True
            case["candidates"].append(c)
        c["policies"] = [policy] if policy else policies_for(x, groups, exports)
        discovered[key] = c["id"]

    if policy is not None:
        case["candidates"] = [
            c for c in case["candidates"] if policy in c.get("policies", [])
        ]

    # Replay topology discovery with exactly one source of information withheld.
    ablations = []
    for field, names in (("scalar", facts), ("layout", x["inputs"]), ("uses", facts)):
        for name in names:
            remaining = set()
            for groups in discover(
                x, facts, policy=policy, **{"hidden_" + field: name}
            ):
                regions = [
                    dict(
                        nodes=g,
                        outputs=list(boundary(x, g, name if field == "uses" else None)),
                    )
                    for g in groups
                ]
                remaining.add(schedule_key(graph["nodes"], regions))
            ablations.append(
                dict(
                    fact=field,
                    value=name,
                    missing=[
                        cid for key, cid in discovered.items() if key not in remaining
                    ],
                    conservative_exports=sorted(remaining - discovered.keys()),
                )
            )
    case["ablations"] = ablations
