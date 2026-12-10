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

"""Shared acquisition, partitioning and non-scientific settings."""
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictFloat, model_validator
from typing_extensions import Self

PositiveInt = Annotated[StrictInt, Field(gt=0)]
NonnegativeInt = Annotated[StrictInt, Field(ge=0)]
PositiveFloat = Annotated[StrictFloat, Field(gt=0)]
NonnegativeFloat = Annotated[StrictFloat, Field(ge=0)]

class Config(BaseModel):
    model_config = ConfigDict(extra='forbid', validate_default=True, allow_inf_nan=False)

class Input(Config):
    path: str | None = Field(None, description='Recording path; null in reusable profiles. Required for run.')
    format: Literal['auto', 'holo'] = Field('auto', description='Raw recording format.')
    load_kind: Literal['live', 'cpu_cached'] = Field('live', description='Read packets on demand or preload the selected frames into CPU memory.')
    first_frame: NonnegativeInt = Field(0, description='First raw frame, inclusive.')
    end_frame: PositiveInt | None = Field(None, description='Exclusive raw frame index; null means recording end.')

    @model_validator(mode='after')
    def bounds(self) -> Self:
        if self.end_frame is not None and self.end_frame <= self.first_frame:
            raise ValueError('end_frame must exceed first_frame')
        return self

class Acquisition(Config):
    sampling_frequency_hz: PositiveFloat = Field(description='Raw camera sample frequency in Hz, before subsampling.')
    pixel_pitch_m: tuple[PositiveFloat, PositiveFloat] = Field(description='Sensor pitch in metres, ordered [y, x].')
    wavelength_m: PositiveFloat = Field(description='Optical wavelength in metres.')

class FastPartition(Config):
    window_size: PositiveInt = Field(64, description='Contiguous samples per independent packet.')
    sample_stride: Literal[1] = Field(1, description='Dedicated fast path does not decimate.')
    incomplete_window: Literal['discard'] = Field('discard', description='Discard incomplete packets.')
