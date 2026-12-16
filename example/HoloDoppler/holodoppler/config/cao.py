# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

"""Shared computational adaptive optics settings."""

from typing import Annotated, Literal

from pydantic import Field, StrictBool, StrictFloat, model_validator

from .common import Config, NonnegativeFloat, NonnegativeInt, PositiveFloat, PositiveInt


class CorrelationROI(Config):
    pattern: Literal["cosine", "box"] = "cosine"
    radius: PositiveFloat = Field(0.9, description="Radius relative to each tile axis. A box of radius 0.5 covers the full tile.")


class TranSync(Config):
    enabled: StrictBool = False
    c: PositiveFloat = Field(0.9, lt=1, description="Geometric decay of the pair residual threshold.")
    max_iterations: NonnegativeInt = 30
    min_threshold: NonnegativeFloat = Field(1e-8, description="Stop at this residual threshold in tile pixels.")


class AdaptiveOptics(Config):
    subapertures: PositiveInt = Field(5, ge=2, description="Subapertures per axis before edge cropping.")
    slope_mode: Literal["single_reference", "full_pairwise"] = "single_reference"
    zernike_modes: tuple[Annotated[PositiveInt, Field(ge=2, le=10)], ...] = Field(
        (4, 5, 6), min_length=1, json_schema_extra={"uniqueItems": True},
        description="Unique Noll indices in output order. Zero-mean slopes give zero tip and tilt.")
    skip_outside_pupil: StrictBool = True

    correlation_roi: CorrelationROI = Field(default_factory=CorrelationROI)
    transync: TranSync = Field(default_factory=TranSync)
    correction_gain: StrictFloat = Field(1.0, description="Signed phase multiplier. Zero measures without correcting.")

    @model_validator(mode="after")
    def check_modes(self):
        if len(set(self.zernike_modes)) != len(self.zernike_modes):
            raise ValueError("CAO requires unique Zernike modes")
        if self.transync.enabled and self.slope_mode != "full_pairwise":
            raise ValueError("TranSync requires full_pairwise")
        return self

    def sensor_shape(self, shape):
        h, w = shape
        y, x = h // self.subapertures, w // self.subapertures
        if min(y, x) < 2:
            raise ValueError("CAO needs at least two pixels per subaperture axis")
        rows, cols = h // y, w // x
        if self.slope_mode == "single_reference" and (rows % 2 == 0 or cols % 2 == 0):
            raise ValueError("CAO single_reference requires an odd reconstructed grid")
        return rows, cols, y, x
