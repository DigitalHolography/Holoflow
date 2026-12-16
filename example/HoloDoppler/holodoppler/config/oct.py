# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Full-spectrum reconstruction and orthogonal magnitude cuts."""

from typing import Literal, get_args
from pydantic import Field, model_validator

from .cao import AdaptiveOptics
from .common import Config, FastPartition, NonnegativeInt
from .output import CAOProduct, OCTDiagnostic, OCTProduct, Percentile, PercentileValue
from .propagation import AngularSpectrum, Filter2D, Fresnel
from .temporal import FFT


class Cut(Config):
    start: NonnegativeInt = Field(description="First index, starting at zero.")
    width: NonnegativeInt = Field(description="Offset to the last included index. Zero selects one sample.")

    def interval(self, axis, length):
        stop = self.start + self.width + 1
        if stop > length:
            raise ValueError(f"{axis} cut exceeds axis length {length}")
        return slice(self.start, stop)


class Cuts(Config):
    x: Cut
    y: Cut
    z: Cut


class FullFFT(FFT):
    method: Literal["fft"]
    transform_order: Literal["temporal_first"] = "temporal_first"


class OCTContrast(Percentile):
    range: tuple[PercentileValue, PercentileValue] = (0.5, 99.5)
    scope: Literal["whole_recording"] = "whole_recording"
    products: list[OCTProduct] = Field(min_length=1, description="Clip only these views among the exported products.")

    @model_validator(mode="after")
    def unique_products(self):
        if len(set(self.products)) != len(self.products):
            raise ValueError("duplicate contrast product")
        return self


class OCTPostprocessing(Config):
    contrast: OCTContrast | None = Field(
        None, description="Clip each selected HDF5 view in magnitude units. Omit or set null to save raw values.")


class OCTPipeline(Config):
    partitioning: FastPartition
    temporal_analysis: FullFFT
    filter2d: Filter2D | None = None
    propagation: AngularSpectrum | Fresnel
    cuts: Cuts
    cao: AdaptiveOptics | None = None
    postprocessing: OCTPostprocessing = Field(default_factory=OCTPostprocessing)

    @model_validator(mode="after")
    def check_depth(self):
        if self.cao and not isinstance(self.propagation, AngularSpectrum):
            raise ValueError("OCT CAO requires angular_spectrum propagation")
        self.cuts.z.interval("z", self.partitioning.window_size)
        return self

    def products(self):
        names = set(get_args(OCTProduct))
        if self.cao:
            names.update(get_args(CAOProduct), get_args(OCTDiagnostic))
        return names

    def view_shapes(self, frame_shape):
        y, x = frame_shape
        z = self.partitioning.window_size
        self.cuts.x.interval("x", x)
        self.cuts.y.interval("y", y)
        return {"oct_xy": (y, x), "oct_xz": (z, x), "oct_yz": (y, z)}
