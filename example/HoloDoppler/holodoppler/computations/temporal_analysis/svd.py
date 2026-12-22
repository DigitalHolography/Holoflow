# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Global SVD clutter rejection on complete time-by-pixel packets."""

import numpy as np

from holodoppler.runtime.bindings import load_holoflow
from ..spatial_propagation import fresnel
from .basis import projection_inputs
from .fft import temporal_fft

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
    if retain:
        return projected
    return x - projected if x.dtype == hnp.float32 else x + projected * -1.0


def center_frames(field, settings):
    """Subtract the temporal mean before Fresnel to avoid complex background cancellation."""
    if settings.mode == "signed_count" or not settings.remove_dc:
        return field
    samples = field.astype(hnp.float32) if field.dtype != hnp.float32 else field
    return samples - hnp.mean(samples, axis=0, keepdims=True)


def _filter_inputs(field, config, *, queue_packets):
    """Prepare samples and the temporal basis to retain or reject."""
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
        return field * 0.0, None, False
    if count == 0:
        return field, None, False

    def select(values, vectors):
        return _masked_basis(values, vectors, settings, scale)

    x, basis = projection_inputs(field, queue_packets=queue_packets, name="svd",
                                 select=select if count is None else None)
    if count is None:
        return x, basis, True
    rejected = basis[:, -count:] if count > 0 else basis[:, :-count]
    return x, rejected, False


def filter_frames(field, config, *, queue_packets):
    """Remove clutter while keeping the original packet shape."""
    x, basis, retain = _filter_inputs(field, config, queue_packets=queue_packets)
    if basis is None:
        return x
    return _project(x, basis, retain).reshape(field.shape)
