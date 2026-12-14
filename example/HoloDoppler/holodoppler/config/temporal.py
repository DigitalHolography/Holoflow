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
from typing import Annotated, Literal
from pydantic import Field, model_validator
from typing_extensions import Self
from .common import Config, PositiveInt, NonnegativeInt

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

class FFT(Config):
    method: Literal['fft'] = 'fft'
    normalization: Literal['ortho'] = Field('ortho', description='Unitary temporal DFT; spectrum is raw squared magnitude.')

class FastFFT(FFT):
    frequency_selection: NativeBins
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
