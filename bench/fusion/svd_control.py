# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
"""Explicit selected DFT control retained for the historical SVD comparison."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from holodoppler.runtime.bindings import load_holoflow

hnp = load_holoflow().numpy


def select_bins(planes, bins):
    """Gather contiguous runs of planes or their frequencies in native FFT order."""
    indices = list(bins)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    parts = [planes[int(run[0]):int(run[-1]) + 1] for run in runs]
    return hnp.concatenate(parts) if len(parts) > 1 else hnp.copy(parts[0])


def fourier_rows(n, rows, norm, real):
    """Build the selected DFT matrix once from graph constants."""
    time = hnp.arange(0, n)
    frequency = select_bins(time, rows).reshape((len(rows), 1))
    phase = frequency * time
    # Reduce integer products before converting to radians to keep angles near zero.
    phase = phase - hnp.floor(phase / n + 0.5) * n
    dft = hnp.exp(phase * (-2j * np.pi / n), node_id="svd_dft" if not real and norm == "backward" else None)
    if norm == "ortho":
        dft = hnp.multiply(dft, hnp.asarray(n**-0.5), node_id=None if real else "svd_dft")
    if real:
        # Re(-i z) = Im(z). Pack both components into one real matrix product.
        dft = hnp.concatenate((dft, dft * -1j)).astype(hnp.float32, node_id="svd_dft")
    return dft


def selected_projection(x, basis, retain, bins, norm):
    """Compose the requested Fourier rows with the projector before touching pixels."""
    n = x.shape[0]
    real = x.dtype == hnp.float32
    # Real packets only need one row per conjugate pair. Restore both signs
    # before spatial propagation, where the chirp destroys conjugate symmetry.
    rows = sorted({min(k, (-k) % n) for k in bins}) if real else list(bins)
    d = fourier_rows(n, rows, norm, real)
    modes = basis if real else hnp.conj(basis)
    component = (d @ modes) @ basis.T
    result = (component if retain else d + component * -1.0) @ x
    if not real:
        return result
    spectrum = result[:len(rows)] + result[len(rows):] * 1j
    if list(bins) == rows:
        return spectrum
    if list(bins) == rows + [n - k for k in reversed(rows)]:
        return hnp.concatenate((spectrum, hnp.conj(spectrum[::-1])))
    indices = {k: i for i, k in enumerate(rows)}
    direct = [indices[k] for k in bins if k in indices]
    mirrored = [indices[n - k] for k in bins if k not in indices]
    negative = hnp.conj(select_bins(spectrum, mirrored))
    return hnp.concatenate([select_bins(spectrum, direct), negative]) if direct else negative


@contextmanager
def explicit_projection():
    """Run the historical control without a projection/FFT hook in the application."""
    from holodoppler import pipeline

    transform = pipeline.temporal_transform

    def selected(field, config, bins):
        analysis = config.pipeline.temporal_analysis
        if analysis.transform_order != "temporal_first" or analysis.method != "fft":
            raise ValueError("Expected the sensor FFT schedule")
        if analysis.svd is None or not analysis.svd.enabled:
            return transform(field, config, bins)
        x, basis, retain = pipeline.svd._filter_inputs(
            field, config, queue_packets=pipeline.recording.queue_capacity(config))
        if basis is None:
            return pipeline.select_bins(pipeline.temporal_fft(x, norm=analysis.normalization), bins)
        planes = selected_projection(x, basis, retain, bins, analysis.normalization)
        return planes.reshape((len(bins), *field.shape[1:]))

    with patch.object(pipeline, "temporal_transform", selected):
        yield
