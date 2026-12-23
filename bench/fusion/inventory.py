# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Portable graph inventory, independent of CUDA and the compiler."""

from collections import Counter
from hashlib import sha256
from itertools import permutations, product

from cooperative import ordered_nodes
from corpus import Graph, VERSION, candidate, canonical, identifier
from numpy_pca import op

MAX_OPERATIONS = 4
VECTOR_LENGTH = 16
NUMPY_OPS = {
    "Abs": "abs", "Square": "square", "Add": "add", "Multiply": "multiply",
    "Subtract": "subtract", "Conj": "conj", "Transpose": "transpose", "Sum": "sum",
    "Matmul": "matmul", "FFT": "fft.fft", "FFT2": "fft.fft2", "Greater": "greater",
    "Where": "where", "Copy": "copy", "Conversion": "astype", "Reshape": "reshape", "Slice": "slice",
}


def _canonical_graph(steps, outputs):
    """Number live operations in postorder from ordered exports and ordered ports.

    Nonpositive indices are external inputs. Track visited *indices* so
    two equal expressions remain distinct from two uses of one expression.
    """
    ordered = []
    indices = {}

    def visit(i):
        if i <= 0:
            return i
        if i not in indices:
            kind, *args = steps[i - 1]
            ordered.append((kind, *map(visit, args)))
            indices[i] = len(ordered)
        return indices[i]

    exports = tuple(map(visit, outputs))
    return tuple(ordered), exports


def _forward(count):
    """Fill input ports from earlier operations, then choose observable values."""
    def choices(i):
        for a in range(i):
            yield "Abs", a
            yield "Square", a
            for b in range(i):
                yield "Add", a, b

    nodes = range(1, count + 1)
    # Every leaf must be observed. The final operation is always a leaf.
    exports = [(count,), *(pair for pair in permutations(nodes, 2) if count in pair)]
    for steps in product(*(choices(i) for i in nodes)):
        leaves = set(nodes).difference(a for step in steps for a in step[1:])
        for outputs in exports:
            if leaves.issubset(outputs):
                yield _canonical_graph(steps, outputs)


def _backward(count):
    """Independent enumeration by generating expressions from their outputs.

    Spend a fixed budget of fresh nodes in each subtree. With no budget left
    an operand must reuse the input or any already completed value. The order
    constructs canonical labels directly, with no pruning or renumbering.
    """
    def expression(steps, budget):
        if not budget:
            for source in range(len(steps) + 1):
                yield steps, source
            return
        result = len(steps) + budget
        for left_size in range(budget):
            right_size = budget - 1 - left_size
            for prefix, left in expression(steps, left_size):
                if not right_size:
                    yield (*prefix, ("Abs", left)), result
                    yield (*prefix, ("Square", left)), result
                for suffix, right in expression(prefix, right_size):
                    yield (*suffix, ("Add", left, right)), result

    for first_size in range(1, count + 1):
        for prefix, first in expression((), first_size):
            if first_size == count:
                yield prefix, (first,)
            for steps, second in expression(prefix, count - first_size):
                if second and second != first:
                    yield steps, (first, second)


def complete_graphs(count):
    """Return all live DAGs of this size only after comparing both graph sets."""
    if not 1 <= count <= MAX_OPERATIONS:
        raise ValueError(f"Expected 1 to {MAX_OPERATIONS} operations")
    graphs = set(_forward(count))
    missing = graphs.copy()
    for graph in _backward(count):
        if graph not in missing:
            raise RuntimeError(f"Unexpected or duplicate graph in backward generation: {graph}")
        missing.remove(graph)
    if not graphs or missing:
        raise RuntimeError(f"Backward generation missed a graph: {next(iter(missing), None)}")
    return sorted(graphs)


def _operations(graph):
    edges = sorted(graph["edges"], key=lambda edge: edge["in"])
    for name in ordered_nodes(graph):
        node = graph["nodes"][name]
        args = [e["from"] for e in edges if e["to"] == name]
        yield name, node, args


def make_case(g, outputs, *, family, lineage, split, seed, tolerance, constants=()):
    """Keep ordered ports and sharing in the structure, and concrete inputs in the case."""
    graph = dict(nodes=g.nodes, edges=g.edges)
    if not outputs or len(outputs) != len(set(outputs)) or not set(outputs).issubset(g.nodes):
        raise ValueError("Expected distinct operation exports")
    if not set(constants).issubset(g.inputs):
        raise ValueError("Unknown constant input")
    if any(e["out"] != 0 for e in g.edges):
        raise ValueError("This inventory only models single-output operations")
    inputs = list(g.inputs)
    indices = {name: -i for i, name in enumerate(inputs)}
    steps = []
    for name, node, args in _operations(graph):
        steps.append(((node["type"], node["params"]), *(indices[a] for a in args)))
        indices[name] = len(steps)
    ordered, exports = _canonical_graph(steps, [indices[n] for n in outputs])
    if len(ordered) != len(steps):
        raise ValueError("Dead operation in inventory graph")
    # First-use order removes spelling and declaration order from input identity.
    # Preserve broadcast axes, dtype and compile-time constants across image scales.
    externals, ports = {}, []
    for _, *args in ordered:
        ports.append([a if a > 0 else externals.setdefault(a, -len(externals)) for a in args])
    signatures = []
    for index in externals:
        name = inputs[-index]
        d = g.inputs[name]
        signatures.append([d["dtype"], [n == 1 for n in d["shape"]],
                           d["values"] if name in constants else None])
    structure = identifier("graph", [[s[0] for s in ordered], ports, exports, signatures])
    topology = identifier("topology", [ports, exports])
    x = dict(inputs=g.inputs, graph=dict(nodes=g.nodes, edges=g.edges), outputs=outputs,
             input_seed=seed, accuracy=dict(rtol=tolerance, peak_atol=tolerance))
    if constants:
        x["constants"] = sorted(constants)
    case_id = identifier("x", x)
    primitive = candidate(g, outputs, "primitive", [[n] for n in g.nodes])
    primitive["id"] = identifier("candidate", [case_id, "primitive", primitive["regions"], {}])
    return dict(version=VERSION, id=case_id, structure=structure, topology=topology, family=family,
                lineage=lineage, variation=structure, split=split,
                source="bench/fusion/inventory.py", x=x, candidates=[primitive])


def map_case(graph, *, length=VECTOR_LENGTH, seed=17):
    steps, exports = graph
    g = Graph()
    values = [g.input("x", [length], "F32", "signed")]
    for i, (kind, *args) in enumerate(steps, 1):
        values.append(g.op(f"v{i}", kind, *(values[a] for a in args)))
    return make_case(g, [values[i] for i in exports], family="map", lineage="exhaustive-map",
                     split="development", seed=seed, tolerance=0)


def small_cases(max_operations=MAX_OPERATIONS):
    if not 1 <= max_operations <= MAX_OPERATIONS:
        raise ValueError(f"Expected 1 to {MAX_OPERATIONS} operations")
    for count in range(1, max_operations + 1):
        for graph in complete_graphs(count):
            yield map_case(graph)


def stages(case):
    """Translate the DAG to the compiled_graph interface, preserving repeated operands."""
    return [op(name, NUMPY_OPS[node["type"]], *args, **node["params"])
            for name, node, args in _operations(case["x"]["graph"])]


def manifest(cases):
    """Fingerprint a stream without retaining every graph or input in memory."""
    digest, ids, splits = sha256(), set(), {}
    counts, structures = Counter(), {}
    for case in cases:
        if case["id"] in ids:
            raise ValueError(f"Duplicate scenario: {case['id']}")
        ids.add(case["id"])
        lineage, split = case["lineage"], case["split"]
        for key in (lineage, case["structure"], case["topology"]):
            if splits.setdefault(key, split) != split:
                raise ValueError(f"Split overlap: {key}")
        counts[lineage] += 1
        structures.setdefault(lineage, set()).add(case["structure"])
        digest.update(canonical([case["id"], case["structure"], lineage, split]).encode())
    if not ids:
        raise ValueError("No inventory cases selected")
    return dict(digest=digest.hexdigest(), count=len(ids), families={
        name: dict(split=splits[name], count=n, structures=len(structures[name]))
        for name, n in counts.items()
    })


if __name__ == "__main__":
    for count in range(1, MAX_OPERATIONS + 1):
        graphs = complete_graphs(count)
        print(canonical(dict(operations=count, graphs=len(graphs),
                             single_output=sum(len(exports) == 1 for _, exports in graphs),
                             inventory=identifier("inventory", graphs))))
