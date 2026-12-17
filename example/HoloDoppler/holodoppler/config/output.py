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

"""Output selection and figure presentation (independent of scientific graph)."""
from typing import Annotated, Literal
from pydantic import Field, StrictBool, StrictFloat, model_validator
from typing_extensions import Self
from .common import Config, PositiveFloat, PositiveInt

class MinMax(Config):
    method: Literal['minmax'] = 'minmax'
    scope: Literal['per_frame','first_frame','whole_recording'] = 'per_frame'

PercentileValue = Annotated[float, Field(ge=0, le=100)]

class Percentile(Config):
    method: Literal['percentile'] = 'percentile'
    range: tuple[PercentileValue, PercentileValue] = (0.2,99.8)
    scope: Literal['per_frame','first_frame','whole_recording'] = 'per_frame'
    @model_validator(mode='after')
    def ordered(self) -> Self:
        if self.range[0] >= self.range[1]:
            raise ValueError('percentile bounds must increase')
        return self

Normalization = Annotated[MinMax | Percentile, Field(discriminator='method')]

class ScalarFigure(Config):
    type: Literal['scalar_image'] = 'scalar_image'
    source: str = Field(description='Name of an available scientific product.')
    normalization: Normalization = Field(default_factory=Percentile)
    colormap: Literal['gray','viridis','magma'] = 'gray'
    formats: list[Literal['png','mp4','pdf']] = Field(default_factory=lambda:['png'], min_length=1)

OCTProduct = Literal['oct_xy', 'oct_xz', 'oct_yz']
CAOProduct = Literal['cao_coefficients', 'cao_phase', 'cao_shack_hartmann']
OCTDiagnostic = Literal["cao_coefficients_unfiltered", "cao_shifts", "cao_correlation_peaks",
                        "cao_pair_residuals", "cao_pair_retained"]
ProductName = Literal['moment0', 'moment1', 'moment2', 'pca_sum', 'moment0_ff', 'pca_sum_ff',
                      OCTProduct, 'oct_xy_raw', 'cao_coefficients_measured', CAOProduct, OCTDiagnostic]

class Outputs(Config):
    directory: str | None = None
    batch_size: PositiveInt = Field(1, description='Reconstructed time points per batch delivered by each output stream.')
    export_hdf5: StrictBool = Field(True, description='Write the selected product streams to an HDF5 archive. Disabled automatically in steady-state mode.')
    export_graphs: StrictBool = Field(False, description='Export descriptor and compiled graphs as DOT and SVG beside the recording output.')
    export_perfetto: StrictBool = Field(False, description='Save the Holoflow runtime trace beside the recording output.')
    format: Literal['hdf5'] = 'hdf5'
    dtype: Literal['float32'] = 'float32'
    uint8_ranges: Literal["auto"] | dict[str, tuple[StrictFloat, StrictFloat]] = Field(
        default_factory=dict, description="Steady-state downloads only. Use auto for per-image min/max or [low, high] per product. Empty keeps float32.")
    products: list[ProductName] = Field(min_length=1, description='Products to compute and stream. Select a primary intensity with the _ff suffix for flat-field correction.')
