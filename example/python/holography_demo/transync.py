# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Translation synchronization of calibrated 2D Shack–Hartmann displacements."""

from dataclasses import dataclass
import json
from time import perf_counter

import numpy as np


def measurements(edges, count):
    """Unpack the upper triangle in the full-pairwise solver's active-pupil order."""
    i, j = np.triu_indices(count, 1)
    if edges.shape != (len(i), 2) or count < 2:
        raise ValueError("Expected one 2D displacement per active subaperture pair")
    matrix = np.zeros((count, count, 2), dtype=np.float64)
    matrix[i, j] = edges
    matrix[j, i] = -matrix[i, j]
    return matrix


def residuals(matrix, slopes, pairs):
    i, j = pairs
    return np.linalg.norm(matrix[i, j] - (slopes[i] - slopes[j]), axis=1)


def weighted_slopes(matrix, weights):
    """Solve both components with a common connected graph and a zero-mean gauge."""
    laplacian = np.diag(weights.sum(axis=1)) - weights.astype(float)
    rhs = np.einsum("ij,ijk->ik", weights, matrix)
    return np.linalg.solve(laplacian + 1.0 / len(weights), rhs)


def _connected(weights):
    reached = np.zeros(len(weights), dtype=bool)
    reached[0] = True
    while not reached.all():
        expanded = reached | weights[reached].any(axis=0)
        if np.array_equal(expanded, reached):
            return False
        reached = expanded
    return True


def slope_rmse(slopes, truth):
    return np.sqrt(np.mean(np.sum((slopes - truth) ** 2, axis=1)))


@dataclass
class Estimate:
    slopes: np.ndarray
    retained: np.ndarray  # Upper triangle, in original candidate-edge order.
    residuals: np.ndarray
    history: np.ndarray  # Retained fraction, all-edge RMS, and optional truth RMSE.
    stop: str


def synchronize(matrix, initial, settings, *, truth=None):
    """Joint 2D adaptation of Huang et al., TranSync (NeurIPS 2017)."""
    pairs = np.triu_indices(len(matrix), 1)
    slopes = np.asarray(initial, dtype=np.float64)
    slopes = slopes - slopes.mean(axis=0)
    errors = residuals(matrix, slopes, pairs)
    delta = errors.max()
    retained = np.ones(errors.shape, dtype=bool)
    weights = np.zeros(matrix.shape[:2], dtype=bool)

    def observation():
        return (retained.mean(), np.sqrt(np.mean(errors**2)),
                np.nan if truth is None else slope_rmse(slopes, truth))

    history = [observation()]
    stop = "iteration limit"
    for _ in range(settings.transync_max_iterations):
        if delta <= settings.transync_min_threshold:
            stop = "threshold"
            break
        candidate = errors < delta
        weights[pairs] = candidate
        weights[pairs[1], pairs[0]] = candidate
        if not _connected(weights):
            stop = "disconnected"
            break
        slopes = weighted_slopes(matrix, weights)
        retained = candidate
        errors = residuals(matrix, slopes, pairs)
        delta = min(settings.transync_c * delta, errors.max())
        history.append(observation())
    return Estimate(slopes, retained, errors, np.asarray(history), stop)


def zernike_projection(grid, tile, settings, space):
    """Evaluate the existing native Zernike fitter for this sampling geometry."""
    from holoflow import _native

    height, width = tile
    params = {"indexes": list(settings.zernike_modes), "lambda": space.wavelength_m,
              "dx": space.pixel_pitch_m, "dy": space.pixel_pitch_m, "ny": 1, "nx": 1,
              "subaperture_height": height, "subaperture_width": width,
              "stride_y": height, "stride_x": width,
              "skip_subapertures_outside_pupil": settings.skip_outside_pupil}
    active, projection = _native._zernike_projection(*grid, json.dumps(params))
    return np.asarray(active), np.asarray(projection)


def print_metrics(label, fraction, errors):
    median, p90 = np.percentile(errors, (50, 90))
    print(f"{label}: used {100 * fraction:.2f}% of candidate edges; "
          f"all-edge residual (slope units) median {median:.4g}, p90 {p90:.4g}, max {np.max(errors):.4g}")


def compare_recording(config, center, full, edges):
    """Reuse measured displacements and fitted geometry from the two CAO runs."""
    from .execution import read_recording

    frames, rows, columns, _ = full.shape
    height, width = read_recording(config.input.path).shape[-2:]
    tile = (height // config.aberration.subapertures, width // config.aberration.subapertures)
    active, projection = zernike_projection((rows, columns), tile, config.aberration, config.space)
    count = len(active)
    pairs = np.triu_indices(count, 1)
    discard = config.correction_window - 1
    coefficients = np.empty((frames, projection.shape[1]))
    histories = []
    elapsed = 0.0
    if center.shape != full.shape or edges.shape != (frames, len(pairs[0]), 2):
        raise ValueError("CAO runs must contain matching updates, grid and active-pair measurements")
    print(f"TranSync: {frames:,} CAO updates, {edges.shape[1]:,} measured pairs per update", flush=True)
    errors = np.empty((3, frames - discard, edges.shape[1]), dtype=np.float32)
    center = center.reshape(frames, -1, 2)[:, active]
    full = full.reshape(frames, -1, 2)[:, active]
    for index in range(frames):
        matrix = measurements(edges[index], count)
        started = perf_counter()
        estimate = synchronize(matrix, full[index], config.aberration)
        elapsed += perf_counter() - started
        coefficients[index] = estimate.slopes.ravel() @ projection
        if index >= discard:
            histories.append(estimate.history[:, :2])
            errors[:, index - discard] = (residuals(matrix, center[index], pairs),
                                           residuals(matrix, full[index], pairs), estimate.residuals)

    # Carry the last accepted solution forward so every plotted mean uses the same updates.
    iterations = max(map(len, histories))
    mean_history = np.zeros((iterations, 2))
    for history in histories:
        mean_history[:len(history)] += history
        mean_history[len(history):] += history[-1]
    mean_history /= len(histories)
    print_metrics("Center reference", 2 / count, errors[0])
    print_metrics("Full-pairwise Laplacian", 1.0, errors[1])
    print_metrics("TranSync", mean_history[-1, 0], errors[2])
    print(f"TranSync solve time: {elapsed:.3f} s for {frames} updates "
          f"({1000 * elapsed / frames:.3f} ms/update, CPU, measured edges as input)")
    return coefficients, mean_history
