# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Linear algebra operations for symbolic tensors."""

from struct import pack, unpack

from ._graph import Tensor, operation


def eigh(a: Tensor, UPLO: str = "L", *, node_id: str | None = None):
    """Return ascending eigenvalues and column eigenvectors of symmetric or Hermitian matrices."""
    return operation("Eigh", (a,), {"uplo": UPLO}, node_id)


def solve(a: Tensor, b: Tensor, *, pivot_tolerance=0.0, zero_on_singular=False,
          node_id: str | None = None) -> Tensor:
    """Solve a square system with a vector right-hand side on the device.

    Inputs must be C-contiguous float32 tensors. Singular systems raise an
    execution error when the graph runs unless zero_on_singular is set.
    """
    settings = {}
    if pivot_tolerance:
        settings["pivot_tolerance"], = unpack("f", pack("f", pivot_tolerance))
    if zero_on_singular:
        settings["zero_on_singular"] = True
    return operation("Solve", (a, b), settings, node_id)
