# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Global SVD clutter rejection on complete time-by-pixel packets."""

import numpy as np

from holodoppler.runtime.bindings import load_holoflow
from ..spatial_propagation import fresnel
from .basis import projection_inputs
from .fft import select_bins, temporal_fft

hf = load_holoflow()
hnp = hf.numpy


# -------------------------------------------------------------------------------------------------
# Selection in ascending eigenvalue order
# -------------------------------------------------------------------------------------------------


def _above(values, cutoff):
    return hnp.where(hf.greater(values, cutoff), 1.0, 0.0)


def _adaptive_mask(values, settings):
    n = values.shape[0]
    energy = hnp.where(hf.greater(values, 0), values, 0.0)
    total = hnp.sum(energy)
    p = energy / hnp.where(total, total, 1.0)
    # Position zero refers to the strongest mode. Comparing with the unrounded
    # rank gives the same mask as ceil(rank), automatically capped at n.
    position = hnp.arange(0, n) * -1.0 + (n - 1)
    if settings.mode == "energy_fraction":
        # Sum the energy of strictly stronger modes. The first mode is always
        # rejected for a nonzero packet, even for very small energy fractions.
        stronger = hnp.asarray(np.triu(np.ones((n, n), np.float32), k=1))
        previous = (stronger @ p.reshape((n, 1))).reshape((n,))
        cutoff = settings.energy_fraction - n * float(np.finfo(np.float32).eps)
        reject = hnp.where(position, _above(cutoff - previous, 0), 1.0)
    else:
        if settings.mode == "effective_rank":
            entropy = hnp.sum(p * hnp.log(hnp.where(p, p, 1.0))) * -1.0
            rank = hnp.exp(entropy) * settings.effective_rank_multiplier
        else:
            denominator = hnp.sum(hnp.square(p))
            rank = settings.participation_ratio_multiplier / hnp.where(denominator, denominator, 1.0)
        reject = _above(rank - position, 0)
    return hnp.where(total, reject, 0.0)


def _masked_basis(values, vectors, settings, scale):
    """Keep dynamic masks on device and the packet shape constant across replays."""
    n = values.shape[0]
    if settings.mode == "number_of_values":
        count = min(n, int(settings.threshold))
        reject = _above(hnp.arange(0, n), n - count - 1)
    elif settings.mode == "amplitude_threshold":
        reject = _above(values * scale, settings.threshold)
    else:
        reject = _adaptive_mask(values, settings)

    if settings.remove_nyquist_modes:
        # Gram eigenvectors store conjugated reconstruction time modes.
        modes = hnp.conj(vectors) if vectors.dtype == hnp.complex64 else vectors
        power = hnp.square(hnp.abs(temporal_fft(modes, norm="ortho")))
        distance = (0.5 - np.abs(np.fft.fftfreq(n))) * n
        weights = hnp.asarray(np.exp(-0.5 * (distance / settings.nyquist_width_bins)**2)[:, None])
        score = hnp.sum(power * weights, axis=0) / hnp.sum(power, axis=0)
        reject = hnp.where(hf.greater(settings.nyquist_energy_fraction - score, 0), reject, 1.0)
    keep = hnp.where(reject, 0.0, 1.0)
    return vectors * keep.reshape((1, n))


# -------------------------------------------------------------------------------------------------
# Projection
# -------------------------------------------------------------------------------------------------


def _project(x, basis, retain):
    modes = hnp.conj(basis) if basis.dtype == hnp.complex64 else basis
    projected = modes @ (basis.T @ x)
    return projected if retain else x + projected * -1.0


def _fourier_rows(n, rows, norm, real):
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


def _selected_projection(x, basis, retain, bins, norm):
    """Compose the requested Fourier rows with the projector before touching pixels."""
    n = x.shape[0]
    real = x.dtype == hnp.float32
    # Real packets only need one row per conjugate pair. Restore both signs
    # before spatial propagation, where the chirp destroys conjugate symmetry.
    rows = sorted({min(k, (-k) % n) for k in bins}) if real else list(bins)
    d = _fourier_rows(n, rows, norm, real)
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


def center_frames(field, settings):
    """Subtract the temporal mean before Fresnel to avoid complex background cancellation."""
    if settings.mode == "signed_count" or not settings.remove_dc:
        return field
    samples = field.astype(hnp.float32) if field.dtype != hnp.float32 else field
    # Multiplication and broadcast addition share one cooperative map.
    return samples + hnp.mean(samples, axis=0, keepdims=True) * -1.0


def _use_selected(n, bins, centered, real, cooperative):
    # Restrict the measured shortcut to packets where the stacked real/imaginary
    # projection produces at most half as many rows as the original time series.
    return (cooperative and centered and real and n in (32, 64)
            and len({min(k, (-k) % n) for k in bins}) <= n // 4)


def spectrum(field, config, bins, *, queue_packets, selected=None):
    """Filter before the temporal FFT. The sensor path returns only requested bins."""
    analysis = config.pipeline.temporal_analysis
    settings = analysis.svd
    sensor = analysis.transform_order == "temporal_first"
    n, h, w = field.shape
    scale = h * w if sensor and config.pipeline.propagation.normalization == "backward" else 1
    if sensor and field.dtype != hnp.float32:
        field = field.astype(hnp.float32)
    count = None
    if settings.mode == "signed_count":
        count = settings.count
    else:
        if settings.remove_spatial_dc:
            if sensor:
                field = fresnel.remove_spatial_dc(field, config)
            else:
                field = field + hnp.mean(field, axis=(1, 2), keepdims=True) * -1.0
        if settings.mode == "number_of_values" and not settings.remove_nyquist_modes:
            count = min(n, int(settings.threshold))

    if count == n:
        field = field * 0.0
    elif count != 0:
        def select(values, vectors):
            return _masked_basis(values, vectors, settings, scale)

        x, basis = projection_inputs(field, queue_packets=queue_packets, name="svd",
                                     select=select if count is None else None)
        retain = count is None
        if count is not None:
            # Slicing a fixed basis avoids projecting any unneeded modes.
            retain = abs(count) > n // 2
            split = n - count if count > 0 else -count
            basis = basis[:, :split] if (count < 0) != retain else basis[:, split:]
        if sensor and selected is None:
            centered = settings.mode != "signed_count" and settings.remove_dc
            selected = _use_selected(n, bins, centered, x.dtype == hnp.float32, config.cooperative_fusion)
        if sensor and selected:
            planes = _selected_projection(x, basis, retain, bins, analysis.normalization)
            return planes.reshape((len(bins), h, w))
        field = _project(x, basis, retain).reshape((n, h, w))

    full = temporal_fft(field, norm=analysis.normalization)
    return select_bins(full, bins) if sensor else full
