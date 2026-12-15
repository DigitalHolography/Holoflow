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

"""Temporal filtering, spectral selection and independent analysis branches."""
from fractions import Fraction
from typing import Annotated, Literal
from pydantic import Field, StrictBool, StrictFloat, StrictInt, model_validator
from typing_extensions import Self
from .common import Config, PositiveFloat, PositiveInt, NonnegativeInt, NonnegativeFloat


def bin_spacing(n: int, sampling_frequency_hz: float) -> Fraction:
    # Keep decimal band edges inclusive by rounding only the final bin frequency.
    return Fraction(str(sampling_frequency_hz)) / n


def signed_frequency(k: int, n: int, spacing: Fraction) -> float:
    """Frequency of native FFT bin k, with even-length Nyquist on the negative side."""
    return float((k if k < (n + 1) // 2 else k - n) * spacing)


class NativeBins(Config):
    method: Literal['native_bins'] = 'native_bins'
    ranges: list[tuple[NonnegativeInt, PositiveInt]] = Field(min_length=1, description='Union of half-open [start, stop) intervals in unshifted FFT order; overlapping ranges do not double count.')
    @model_validator(mode='after')
    def ordered(self) -> Self:
        if any(a >= b for a,b in self.ranges):
            raise ValueError('each bin interval must have start < stop')
        return self
    def indices(self, n: int) -> list[int]:
        if any(b > n for _,b in self.ranges):
            raise ValueError('frequency bin interval exceeds transform length')
        return sorted({k for a,b in self.ranges for k in range(a,b)})

    def resolve(self, n: int, sampling_frequency_hz: float) -> dict[int, float]:
        spacing = bin_spacing(n, sampling_frequency_hz)
        return {k: signed_frequency(k, n, spacing) for k in self.indices(n)}


class AbsoluteHz(Config):
    method: Literal['absolute_hz']
    ranges: list[tuple[NonnegativeFloat, NonnegativeFloat]] = Field(
        min_length=1, description="Inclusive [low, high] ranges in Hz from zero to Nyquist. "
        "Select both signs of each frequency and count overlapping bins once.")

    def resolve(self, n: int, sampling_frequency_hz: float) -> dict[int, float]:
        if any(low > high or high > sampling_frequency_hz / 2 for low, high in self.ranges):
            raise ValueError("absolute_hz ranges require 0 <= low <= high <= Nyquist")
        spacing = bin_spacing(n, sampling_frequency_hz)
        selected = {}
        for k in range(n):
            frequency = signed_frequency(k, n, spacing)
            if any(low <= abs(frequency) <= high for low, high in self.ranges):
                selected[k] = frequency
        if not selected:
            raise ValueError("absolute_hz ranges select no FFT bins")
        return selected


class SignedCount(Config):
    mode: Literal["signed_count"]
    count: StrictInt = Field(description="Positive removes the strongest modes, negative the weakest. Zero bypasses.")

    @property
    def enabled(self):
        return self.count != 0


class GlobalSVD(Config):
    mode: Literal["number_of_values", "amplitude_threshold", "effective_rank", "participation_ratio", "energy_fraction"]
    threshold: StrictFloat = Field(0, description="Leading count or covariance eigenvalue cutoff. Negative bypasses all filtering.")
    remove_dc: StrictBool = False
    remove_spatial_dc: StrictBool = False
    remove_nyquist_modes: StrictBool = False
    nyquist_width_bins: PositiveFloat = 2.0
    nyquist_energy_fraction: PositiveFloat = Field(0.5, le=1)
    effective_rank_multiplier: NonnegativeFloat = 1.0
    participation_ratio_multiplier: NonnegativeFloat = 1.0
    energy_fraction: PositiveFloat = Field(0.9, le=1)

    @property
    def enabled(self):
        return self.threshold >= 0


SVD = Annotated[GlobalSVD | SignedCount, Field(discriminator="mode")]


class FFT(Config):
    method: Literal['fft'] = 'fft'
    normalization: Literal['ortho', 'backward'] = Field(
        'ortho', description='Temporal FFT. ortho preserves energy. backward leaves the forward transform unscaled.')

class FastFFT(FFT):
    svd: SVD | None = Field(None, description="Optional packet-wide SVD clutter rejection before frequency selection.")
    transform_order: Literal['spatial_first', 'temporal_first'] = Field(
        'spatial_first', description='Temporal-first FFT propagates only the selected complex frequency planes.')
    frequency_selection: NativeBins | AbsoluteHz = Field(
        description="Use absolute_hz for inclusive frequency bands in Hz on both signs, "
        "or native_bins (default) for half-open intervals in native FFT order.")
    moments: tuple[Literal[0],Literal[1],Literal[2]] = (0,1,2)

class PCA(Config):
    method: Literal['pca'] = 'pca'
    transform_order: Literal['spatial_first', 'temporal_first'] = Field(
        'spatial_first', description='Temporal-first PCA projects real frames before propagating the selected components.')
    components: tuple[NonnegativeInt, PositiveInt] = Field((0,16), description='Half-open ascending eigenvalue index interval; starts at weakest mode.')
    eigenvalue_order: Literal['ascending'] = 'ascending'
    @model_validator(mode='after')
    def ordered(self) -> Self:
        if self.components[0] >= self.components[1]:
            raise ValueError('PCA interval must be nonempty and increasing')
        return self

FastAnalysis = Annotated[FastFFT | PCA, Field(discriminator='method')]
