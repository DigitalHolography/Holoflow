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


def temporal_fft(field):
    """Transform each pixel's complex time series along axis 0."""
    return hnp.fft.fft(field, axis=0, norm="ortho")


def spectral_moments(spectrum, *, sampling_frequency_hz, bins, orders):
    """Compute one (y, x) map per moment of the Doppler power spectrum."""
    n = spectrum.shape[0]
    power = hnp.square(hnp.abs(spectrum))

    # ---- Frequency selection --------------------------------------------------------------------
    # Group the validated bin indices into contiguous slices in native order.
    runs = np.split(bins, np.flatnonzero(np.diff(bins) != 1) + 1)
    parts = [power[int(run[0]):int(run[-1]) + 1, :, :] for run in runs]
    selected = hnp.concatenate(parts) if len(parts) > 1 else hnp.copy(parts[0])
    frequencies_hz = np.fft.fftfreq(n, 1 / sampling_frequency_hz)[bins]

    # ---- Spectral moments -----------------------------------------------------------------------
    # M0 sums power. M1 and M2 weight it by signed frequency and frequency squared.
    images = {}
    for order in orders:
        values = selected
        if order:
            weights = (frequencies_hz ** order).astype(np.float32).reshape(-1, 1, 1)
            values = selected * hnp.asarray(weights)
        images[f"moment{order}"] = hnp.sum(values, axis=0)
    return images


def moments(field, *, sampling_frequency_hz, bins, orders):
    """Compute spectral moments directly from a time series of reconstructed fields."""
    return spectral_moments(
        temporal_fft(field), sampling_frequency_hz=sampling_frequency_hz, bins=bins, orders=orders
    )
