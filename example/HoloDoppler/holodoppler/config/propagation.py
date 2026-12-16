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

from typing import Literal
from pydantic import Field, StrictBool, StrictFloat, field_validator, model_validator
from .common import Config, NonnegativeInt, PositiveInt


class Filter2D(Config):
    inner_radius: NonnegativeInt = Field(description="Inclusive radius in spatial FFT bins.")
    outer_radius: PositiveInt = Field(description="Exclusive radius in spatial FFT bins.")

    @model_validator(mode="after")
    def ordered(self):
        if self.inner_radius >= self.outer_radius:
            raise ValueError("filter2d requires inner_radius < outer_radius")
        return self


class AngularSpectrum(Config):
    method: Literal["angular_spectrum"]
    distance_m: StrictFloat = Field(description="Signed propagation distance in metres.")


class Fresnel(Config):
    method: Literal['fresnel'] = 'fresnel'
    distance_m: StrictFloat = Field(description='Signed propagation distance in metres; must be nonzero.')
    normalization: Literal['ortho', 'backward'] = Field(
        'ortho', description='Spatial FFT. backward leaves the forward transform unscaled. ortho preserves energy.')
    apply_output_phase_offset: StrictBool = Field(False, description='Apply the unit-magnitude Fresnel output phase factor.')
    padding_yx: tuple[Literal[0], Literal[0]] = (0,0)

    @field_validator('distance_m')
    @classmethod
    def nonzero(cls, value):
        if value == 0:
            raise ValueError('Fresnel distance must be nonzero')
        return value
