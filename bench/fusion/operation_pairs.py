# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Account for every ordered edge type in the public C++ NumPy registry."""

import argparse
from collections import Counter
from itertools import chain, product
from pathlib import Path
import re

from archive import ROOT
from corpus import canonical
from families import mixed_cases
from generated_graphs import generated_cases
from inventory import NUMPY_OPS, small_cases, stages

# Public factories are registered either directly or via numpy::bind<Factory>.
# Exclude optimizer-private physical operations (numpy._*) from the denominator.
REGISTRATION = re.compile(
    r'(?:\bregister_sync\s*\(|\bbind<[^;()]*>\s*\(\s*\w+\s*,)\s*"(numpy\.[a-z][\w.]*)"')
SOURCES = {"numpy.arange", "numpy.array", "numpy.scalar"}


def public_operations(root=ROOT / "src/numpy"):
    names = set()
    for path in root.rglob("*"):
        if path.suffix in (".cc", ".cu", ".hh", ".cuh"):
            text = re.sub(r"//[^\n]*|/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)
            names.update(REGISTRATION.findall(text))
    missing = {"numpy." + kind for kind in NUMPY_OPS.values()} - names
    if missing:
        raise ValueError(f"Unregistered NumPy operations: {sorted(missing)}")
    return sorted(names)


def pair_matrix(cases):
    names = public_operations()
    pairs = {(a, b): dict(producer=a, consumer=b, edges=0, input_ports=Counter(),
                          scenarios=Counter()) for a, b in product(names, repeat=2)}
    used = set()
    for case in cases:
        nodes = {stage["name"]: stage["kind"] for stage in stages(case)}
        used.update(nodes.values())
        seen = set()
        for edge in case["x"]["graph"]["edges"]:
            if edge["from"] not in nodes:
                continue
            key = nodes[edge["from"]], nodes[edge["to"]]
            row = pairs[key]
            row["edges"] += 1
            row["input_ports"][edge["in"]] += 1
            if key not in seen:
                row["scenarios"][case["split"]] += 1
                row.setdefault("example", case["id"])
                seen.add(key)
    if not used:
        raise ValueError("No cases for pair matrix")
    for (a, b), row in pairs.items():
        if row["edges"]:
            row["status"] = "observed"
        elif b in SOURCES:
            row["status"] = "consumer takes no inputs"
        elif a not in used or b not in used:
            row["status"] = "operation outside selected inventory"
        else:
            row["status"] = "no selected edge"
    return dict(operations=names, counts=Counter(r["status"] for r in pairs.values()),
                pairs=list(pairs.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write full matrix of generated edges")
    args = parser.parse_args()
    matrix = pair_matrix(chain(small_cases(), mixed_cases(), generated_cases()))
    if args.out:
        args.out.write_text(canonical(matrix), encoding="utf-8")
    print(canonical(dict(operations=len(matrix["operations"]), counts=matrix["counts"])))
