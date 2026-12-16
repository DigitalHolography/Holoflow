# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Project a propagated (z, y, x) volume into the requested orthogonal views."""

from math import prod

from ..runtime.bindings import load_holoflow
from .postprocessing import scale

hnp = load_holoflow().numpy


def pack_views(field, cuts, names, ranges, diagnostics=None):
    if field is not None:
        magnitude = hnp.abs(field)
        z, y, x = magnitude.shape
    planes = []
    for name in names:
        if diagnostics and name in diagnostics:
            image = diagnostics[name]
        elif name == "oct_xy":
            image = hnp.mean(magnitude[cuts.z.interval("z", z), :, :], axis=0)
        elif name == "oct_xz":
            # Side cuts are strided. Materialize just the slab for the contiguous reduction.
            slab = hnp.copy(magnitude[:, cuts.y.interval("y", y), :])
            image = hnp.mean(slab, axis=1)
        elif name == "oct_yz":
            slab = hnp.copy(magnitude[:, :, cuts.x.interval("x", x)])
            image = hnp.copy(hnp.mean(slab, axis=2).T)
        else:
            raise ValueError(f"Unknown OCT view {name!r}")
        if ranges:
            image = scale(image, None if ranges == "auto" else ranges[name]).astype(hnp.uint8)
        # Orthogonal planes can have different shapes. Pack a single row per packet.
        planes.append(image.reshape((prod(image.shape),)))
    row = hnp.concatenate(planes) if len(planes) > 1 else planes[0]
    return row.reshape((1, 1, row.shape[0]))
