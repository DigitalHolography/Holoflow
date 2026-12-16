# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Joint 2D TranSync (Huang et al., NeurIPS 2017) in tile pixel units."""

import numpy as np

from ...runtime.bindings import load_holoflow

hnp = load_holoflow().numpy


def residuals(shifts, positions, pairs):
    i, j = (hnp.asarray(indices, dtype=hnp.uint32) for indices in pairs)
    predicted = hnp.take(positions, i) - hnp.take(positions, j)
    return hnp.sqrt(hnp.sum(hnp.square(shifts - predicted), axis=1))


def synchronize(shifts, pairs, n, settings):
    """Solve the complete graph, then optionally truncate inconsistent edges."""
    i, j = pairs
    index = np.zeros((n, n), dtype=np.uint32)
    index[i, j] = index[j, i] = np.arange(len(i), dtype=np.uint32)
    index = hnp.asarray(index, dtype=hnp.uint32)
    signs = np.sign(np.arange(n)[None, :] - np.arange(n)[:, None])
    matrix = hnp.take(shifts, index) * hnp.asarray(signs[:, :, None])
    initial = hnp.sum(matrix, axis=1) / n
    retained = hnp.asarray(np.ones(len(i)))
    if not settings.enabled or not settings.max_iterations:
        return initial, initial, retained

    positions = initial
    errors = residuals(shifts, positions, pairs)
    delta = hnp.max(errors)
    identity = hnp.asarray(np.eye(n))
    off_diagonal = hnp.asarray(1.0 - np.eye(n))
    for _ in range(settings.max_iterations):
        # Reconsider all original edges. Repeated Boolean squaring includes paths
        # of length <= n-1, even in a bipartite graph with no isolated vertices.
        candidate = hnp.greater(delta, errors).astype(hnp.float32)
        reach = hnp.take(candidate, index) * off_diagonal + identity
        for _ in range((n - 2).bit_length()):
            reach = hnp.greater(reach @ reach, 0.0).astype(hnp.float32)
        accept = hnp.greater(hnp.min(reach) * delta, settings.min_threshold)
        retained = hnp.where(accept, candidate, retained)
        weights = hnp.take(retained, index) * off_diagonal
        degree = hnp.sum(weights, axis=1, keepdims=True)
        laplacian = degree * identity - weights + 1.0 / n
        rhs = hnp.sum(matrix * weights.reshape((n, n, 1)), axis=1)
        # One connected graph and one zero-mean gauge for both coordinates.
        axes = [hnp.linalg.solve(laplacian, hnp.copy(rhs[:, axis]), zero_on_singular=True)
                for axis in (0, 1)]
        updated = hnp.copy(hnp.concatenate(axes).reshape((2, n)).T)
        positions = hnp.where(accept, updated, positions)
        errors = residuals(shifts, positions, pairs)
        # Static graph replay freezes the last connected solution after a stop.
        delta = hnp.where(accept, hnp.minimum(delta * settings.c, hnp.max(errors)), 0.0)
    return initial, positions, retained
