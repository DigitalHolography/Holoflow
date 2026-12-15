# Copyright 2026 Digital Holography Foundation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Signed spectral moments over selected native FFT bins."""

import numpy as np

from holodoppler.runtime.bindings import load_holoflow

hnp = load_holoflow().numpy


def temporal_fft(field, *, norm="ortho"):
    """Transform each pixel's time series along axis 0, keeping both frequency signs."""
    return hnp.fft.fft(field, axis=0, norm=norm)


def select_bins(planes, bins):
    """Gather contiguous runs of planes or their frequencies in native FFT order."""
    indices = list(bins)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    parts = [planes[int(run[0]):int(run[-1]) + 1] for run in runs]
    return hnp.concatenate(parts) if len(parts) > 1 else hnp.copy(parts[0])


def spectral_moments(spectrum, *, fft_length, sampling_frequency_hz, bins, orders, bins_selected=False):
    """Compute one (y, x) map per moment of the propagated Doppler power spectrum."""
    bins = tuple(dict.fromkeys(bins))
    orders = tuple(orders)
    if any(order not in (0, 1, 2) for order in orders):
        raise ValueError("Spectral moment orders must be 0, 1 or 2")
    power = hnp.square(hnp.abs(spectrum))
    selected = power if bins_selected else select_bins(power, bins)
    # Even when propagation used fewer planes, the weights refer to the full packet.
    if any(orders):
        grid = hnp.fft.fftfreq(fft_length, d=1 / sampling_frequency_hz)
        frequencies_hz = select_bins(grid, bins).reshape((len(bins), 1, 1))

    # ---- Spectral moments -----------------------------------------------------------------------
    # M0 sums power. M1 and M2 weight it by signed frequency and frequency squared.
    images = {}
    for order in orders:
        values = selected
        if order:
            weights = frequencies_hz if order == 1 else hnp.square(frequencies_hz)
            values = selected * weights
        images[f"moment{order}"] = hnp.sum(values, axis=0)
    return images


def moments(field, *, sampling_frequency_hz, bins, orders):
    """Compute spectral moments directly from a time series of reconstructed fields."""
    return spectral_moments(
        temporal_fft(field), fft_length=field.shape[0], sampling_frequency_hz=sampling_frequency_hz,
        bins=bins, orders=orders,
    )
