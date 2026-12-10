# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Seeded slope-recovery study with a known Zernike wavefront."""

from dataclasses import replace
from time import perf_counter

import numpy as np

from .aberration_ops import _zernike_basis
from .config import SpaceConfig
from .transync import measurements, print_metrics, residuals, slope_rmse, synchronize, zernike_projection


def _timed(function):
    samples = []
    for _ in range(7):
        started = perf_counter()
        value = function()
        samples.append(perf_counter() - started)
    return value, np.median(samples)


def synthetic_study(settings):
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(2017)
    grid, tile = (5, 5), (16, 16)
    settings = replace(settings, zernike_modes=(4, 5, 6), skip_outside_pupil=True)
    space = SpaceConfig()
    active, projection = zernike_projection(grid, tile, settings, space)
    y, x = np.unravel_index(active, grid)
    x, y = (x - 2) / 2.5, (y - 2) / 2.5
    coefficients = np.array([0.6, -0.25, 0.4])  # a4, a5, a6 in radians

    def basis(x, y):
        return np.stack([_zernike_basis(k, x, y, x*x, y*y) for k in settings.zernike_modes], axis=-1)

    # These three modes are quadratic, so centered differences give the exact slopes.
    h = 0.01
    radius = grid[0] * tile[0] * space.pixel_pitch_m / 2
    gradients = np.stack((basis(x+h, y) - basis(x-h, y), basis(x, y+h) - basis(x, y-h)), axis=1)
    truth = (gradients @ coefficients) * space.wavelength_m / (4 * np.pi * h * radius)
    truth -= truth.mean(axis=0)
    axis = np.linspace(-1, 1, 101)
    px, py = np.meshgrid(axis, axis)
    pupil = px**2 + py**2 <= 1
    phase_basis = basis(px[pupil], py[pupil])
    i, j = np.triu_indices(len(active), 1)
    clean = truth[i] - truth[j]
    sigma = 0.025 * np.sqrt(np.mean(clean**2))
    noisy = clean + rng.normal(0, sigma, clean.shape)
    sparse = noisy.copy()
    bad = rng.choice(len(i), size=len(i) // 10, replace=False)
    sparse[bad] += rng.normal(0, 60*sigma, (len(bad), 2))
    distant = np.hypot(x[i] - x[j], y[i] - y[j]) > 1.4
    long_range = noisy.copy()
    long_range[distant] += np.array([15, -10]) * sigma
    offsets = np.zeros_like(truth)
    offsets[0] = [40*sigma, -25*sigma]
    cases = {"Gaussian noise": noisy, "Sparse gross outliers": sparse,
             "Biased long-range pairs": long_range, "Subaperture offset": clean + offsets[i] - offsets[j]}

    figure, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, layout="constrained")
    results = {}
    center_index = np.flatnonzero(active == np.ravel_multi_index((2, 2), grid)).item()
    for column, (name, edges) in enumerate(cases.items()):
        matrix = measurements(edges, len(active))
        star = matrix[:, center_index]
        center, t_center = _timed(lambda: star - star.mean(axis=0))
        full, t_full = _timed(lambda: matrix.mean(axis=1))
        # Charge the full-pairwise initialization to TranSync in the estimator benchmark.
        estimate, t_robust = _timed(lambda: synchronize(matrix, matrix.mean(axis=1), settings))
        # Ground truth is used only for scoring, outside the timed interval.
        scored = synchronize(matrix, full, settings, truth=truth)
        print(f"\n{name} (seed 2017)")
        scores = {}
        for label, slopes, fraction, seconds in (
                ("Center reference", center, 2 / len(active), t_center),
                ("Full-pairwise Laplacian", full, 1.0, t_full),
                ("TranSync", estimate.slopes, estimate.retained.mean(), t_robust)):
            errors = residuals(matrix, slopes, (i, j))
            print_metrics(label, fraction, errors)
            coefs = slopes.ravel() @ projection
            phase_rmse = np.sqrt(np.mean((phase_basis @ (coefs - coefficients))**2))
            error = slope_rmse(slopes, truth)
            print(f"  slope RMSE {error:.4g}, pupil phase RMSE {phase_rmse:.4g} rad, "
                  f"estimator time {seconds * 1e3:.3f} ms")
            scores[label] = (error, phase_rmse)
        results[name] = scores
        top, bottom = axes[:, column]
        top.set_title(name)
        top.axhline(200 / len(active), color="#808080", linestyle="--")
        top.axhline(100, color="black", linestyle=":")
        top.plot(100 * scored.history[:, 0], ".-", color="#0072B2")
        bottom.axhline(scores["Center reference"][0], color="#808080", linestyle="--", label="Center reference")
        bottom.axhline(scores["Full-pairwise Laplacian"][0], color="black", linestyle=":", label="Full-pairwise")
        bottom.plot(scored.history[:, 2], ".-", color="#0072B2", label="TranSync")
        bottom.set_xlabel("Iteration")
    if settings.transync_max_iterations == 0:
        axes[0, 0].set_xticks([0])
    axes[0, 0].set_ylabel("Retained edges (%)")
    axes[1, 0].set_ylabel("Slope RMSE")
    axes[1, 0].legend()
    return figure, results
