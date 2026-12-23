# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Reproducible, non-template branching DAGs with no dead operations."""

from random import Random

from corpus import Graph
from families import SHAPES
from inventory import make_case

# These are structural splits. A graph with three or four independent terminal
# operations can never occur in the one- or two-terminal training families.
GENERATORS = {
    "one-terminal": ("development", 1),
    "two-terminal": ("development", 2),
    "three-terminal": ("held-out", 3),
    "four-terminal": ("held-out", 4),
}
STRUCTURES = 32


def _draw(rng, terminals):
    count = rng.randint(10, 18)
    leaves = []
    bounds = {"x": 1.}
    recipe = []
    for i in range(count):
        # A unary or binary operation changes the number of unconsumed values
        # by at most one. Preserve reachability of the target at every step.
        remaining = count - i - 1
        consume = rng.choice([n for n in range(min(2, len(leaves)) + 1)
                              if abs(len(leaves) + 1 - n - terminals) <= remaining])
        args = rng.sample(leaves, consume)
        arity = 2 if consume == 2 else rng.choice((1, 2))
        shared = [v for v in bounds if v not in leaves]
        args += rng.choices(shared, k=arity - consume)
        rng.shuffle(args)
        # Prevent exponential growth from repeated squares. Additions are
        # always finite over this bounded graph and input domain.
        a, b = bounds[args[0]], bounds[args[-1]]
        options = [("Abs", a)] if arity == 1 else [("Add", a + b)]
        if a * b <= 32:
            options.append(("Square" if arity == 1 else "Multiply", a * b))
        kind, bound = rng.choice(options)
        name = f"v{i}"
        leaves = [v for v in leaves if v not in args] + [name]
        recipe.append((name, kind, *args))
        bounds[name] = bound
    rng.shuffle(leaves)
    return recipe, leaves


def generated_cases(*, sizes=("odd", "even"), families=tuple(GENERATORS), seed=17):
    for lineage in families:
        split, terminals = GENERATORS[lineage]
        # Input seed and size must never select or reassign a topology.
        rng = Random(f"holoflow-dag-v1/{lineage}")
        seen = set()
        for _ in range(STRUCTURES):
            recipe, leaves = _draw(rng, terminals)
            for index, size in enumerate(sizes):
                g = Graph()
                g.input("x", SHAPES[size], "F32", "finite_signed")
                for step in recipe:
                    g.op(*step)
                case = make_case(g, leaves, family="map", lineage=lineage, split=split,
                                 seed=seed, tolerance=0)
                if index == 0:
                    if case["topology"] in seen:
                        raise ValueError("Repeated topology in generated family")
                    seen.add(case["topology"])
                yield dict(case, source="bench/fusion/generated_graphs.py", size=size)
