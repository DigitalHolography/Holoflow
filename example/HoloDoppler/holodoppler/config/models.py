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

import os
import sys
from typing import Annotated, Literal, get_args
from pydantic import Field, StrictBool, model_validator
from typing_extensions import Self
from .common import Config, Input, Acquisition, FastPartition, PositiveFloat, PositiveInt, NonnegativeInt, NonnegativeFloat
from .oct import OCTPipeline
from .propagation import Filter2D, Fresnel
from .temporal import FastAnalysis, FastFFT, PCA, SignedCount, bin_spacing
from .output import CAOProduct, Outputs, ScalarFigure


class AdaptiveOptics(Config):
    subapertures: PositiveInt = Field(5, ge=2, description="Subapertures per axis before edge cropping.")
    slope_mode: Literal["single_reference", "full_pairwise"] = "single_reference"
    zernike_modes: tuple[Annotated[PositiveInt, Field(ge=2, le=10)], ...] = Field(
        (4, 5, 6), min_length=1, json_schema_extra={"uniqueItems": True},
        description="Unique Noll indices in output order. Zero-mean slopes give zero tip and tilt.")
    skip_outside_pupil: StrictBool = True

    @model_validator(mode="after")
    def check_modes(self):
        if len(set(self.zernike_modes)) != len(self.zernike_modes):
            raise ValueError("CAO requires unique Zernike modes")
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

class SlidingAverage(Config):
    window_size: PositiveInt = Field(description="Number of reconstructed images per full sliding mean.")
    discard_first: NonnegativeInt = Field(0, description="Initial reconstructed images excluded from the average.")

    def output_count(self, input_count):
        return max(0, input_count - self.discard_first - self.window_size + 1)

class Flatfield(Config):
    sigma_px: PositiveFloat = Field(35.0, description="Spatial Gaussian standard deviation in pixels for corrected intensity products.")
    method: Literal["spatial_reflect", "fft_periodic"] = Field(
        "spatial_reflect", description="Spatial filtering reflects edges. Periodic FFT wraps across opposite edges.")

class Postprocessing(Config):
    sliding_average: SlidingAverage | None = None
    flatfield: Flatfield = Field(default_factory=Flatfield)

class FastPipeline(Config):
    partitioning: FastPartition = Field(default_factory=FastPartition)
    filter2d: Filter2D | None = None
    propagation: Fresnel
    temporal_analysis: FastAnalysis
    cao: AdaptiveOptics | None = Field(None, description="Optional temporal-first adaptive optics.")
    postprocessing: Postprocessing = Field(default_factory=Postprocessing)
    @model_validator(mode='after')
    def check_packet(self) -> Self:
        n = self.partitioning.window_size
        a = self.temporal_analysis
        if self.cao:
            if a.transform_order != "temporal_first":
                raise ValueError("CAO requires temporal_first")
            if self.propagation.distance_m <= 0:
                raise ValueError("CAO requires a positive propagation distance")
        if isinstance(a, PCA) and a.components[1] > n:
            raise ValueError('PCA interval exceeds packet size')
        if isinstance(a, FastFFT) and isinstance(a.svd, SignedCount) and abs(a.svd.count) >= n:
            raise ValueError('absolute SVD count must be smaller than the packet size')
        return self
    @property
    def correction_window(self):
        avg = self.postprocessing.sliding_average
        return avg.window_size if self.cao and avg else 1

    def products(self) -> set[str]:
        diagnostics = set(get_args(CAOProduct)) if self.cao else set()
        if isinstance(self.temporal_analysis, PCA):
            return {'pca_sum', 'pca_sum_ff'} | diagnostics
        return {'moment0', 'moment1', 'moment2', 'moment0_ff'} | diagnostics

class Provenance(Config):
    reference_commit: Literal['9e63864c7f479426645af30f30ad92511ee40c36'] = '9e63864c7f479426645af30f30ad92511ee40c36'
    status: Literal['reference_subset','illustrative'] = Field(description='Reference subset reproduces reviewed mathematical conventions; illustrative is not a literal legacy preset.')
    description: str

class Nsight(Config):
    enabled: StrictBool = Field(False, description="Launch Nsight Systems from the CLI and save one timed capture in the output directory.")
    cuda_graph_trace: Literal["node", "graph"] = Field(
        "node", description="Trace individual CUDA graph nodes or each graph as a whole.")
    cuda_trace: Literal["auto", "software"] = Field(
        "auto", description="Prefer hardware tracing when available (auto) or force software tracing.")
    task_attribution: StrictBool = Field(True, description="Project NVTX task names onto CUDA graph kernels. Automatically disabled for whole graphs.")
    warmup_seconds: NonnegativeFloat = Field(2.0, description="Seconds to run before starting capture.")
    capture_seconds: PositiveFloat = Field(5.0, description="Seconds to capture before stopping execution automatically.")

    @model_validator(mode="after")
    def resolve_task_attribution(self) -> Self:
        if self.cuda_graph_trace == "graph" and self.task_attribution:
            self.task_attribution = False
            if not os.environ.get("_HOLODOPPLER_NSYS_CHILD"):
                print("Warning: nsight.cuda_graph_trace is graph. Task attribution has been disabled.", file=sys.stderr)
        return self

class RunConfig(Config):
    """Versioned scientific configuration; no CUDA or graph execution code."""
    schema_version: Literal[1] = 1
    provenance: Provenance
    input: Input = Field(default_factory=Input)
    acquisition: Acquisition
    pipeline: FastPipeline | OCTPipeline
    prepare_cuda: StrictBool = Field(False, description="Run CUDA benchmark preparation after compilation and before processing the recording.")
    cooperative_fusion: StrictBool = Field(False, description="Enable cooperative compiler fusion. Specialized fusion passes are always disabled in HoloDoppler.")
    algebraic_simplification: StrictBool | None = Field(None, description="Simplify tensor algebra before fusion. Null follows cooperative_fusion.")
    steady_state: StrictBool = Field(False, description="Loop complete packets until Ctrl+C or the end of Nsight capture. Automatically disables HDF5 output.")
    nsight: Nsight = Field(default_factory=Nsight)
    outputs: Outputs
    figures: dict[str,ScalarFigure] = Field(default_factory=dict)
    @model_validator(mode='after')
    def check_graph(self) -> Self:
        p = self.pipeline
        self.fft_bins()
        if len(set(self.outputs.products)) != len(self.outputs.products):
            raise ValueError('duplicate output product')
        requested = set(self.outputs.products) | {f.source for f in self.figures.values()}
        unavailable = requested - p.products()
        if unavailable:
            raise ValueError(f'products not available from configured graph: {sorted(unavailable)}')
        ranges = self.outputs.uint8_ranges
        if ranges and any(name.startswith("cao_") for name in self.outputs.products):
            raise ValueError("CAO diagnostics require float32 output")
        if ranges and not self.steady_state:
            raise ValueError("uint8_ranges requires steady_state: true")
        if ranges and ranges != "auto":
            products = set(self.outputs.products)
            allowed = products.copy()
            if isinstance(p, FastPipeline) and p.postprocessing.sliding_average:
                allowed.update(name + "_avg" for name in products if not name.endswith("_ff"))
            if not products <= ranges.keys() <= allowed:
                raise ValueError("uint8_ranges must cover every product, with optional _avg overrides")
            if any(low >= high for low, high in ranges.values()):
                raise ValueError("uint8_ranges requires low < high")
        self.resolve_hdf5()
        return self

    def resolve_hdf5(self) -> None:
        if self.steady_state and self.outputs.export_hdf5:
            self.outputs = self.outputs.model_copy(update={"export_hdf5": False})
            # The Nsight launcher already warned before its child reloads the same file.
            if not os.environ.get("_HOLODOPPLER_NSYS_CHILD"):
                print("Warning: steady_state is enabled. HDF5 output has been disabled.", file=sys.stderr)

    @property
    def effective_sampling_frequency_hz(self) -> float:
        return self.acquisition.sampling_frequency_hz / self.pipeline.partitioning.sample_stride

    def fft_bins(self) -> dict[int, float]:
        """Map selected native indices to signed Hz on the original packet grid."""
        analysis = self.pipeline.temporal_analysis
        if not isinstance(analysis, FastFFT):
            return {}
        return analysis.frequency_selection.resolve(
            self.pipeline.partitioning.window_size, self.effective_sampling_frequency_hz
        )

    def derived(self) -> dict:
        p = self.pipeline
        n = p.partitioning.window_size
        fs = self.effective_sampling_frequency_hz
        out = {'effective_sampling_frequency_hz':fs,'packet_size':n}
        spacing = float(bin_spacing(n, fs))
        out.update(output_stride_raw_frames=n, output_frequency_hz=spacing)
        if isinstance(p, FastPipeline) and p.cao:
            out.update(cao_window_packets=p.correction_window,
                       first_corrected_frame=self.input.first_frame + (p.correction_window // 2) * n)
        if isinstance(p, OCTPipeline):
            out.update(fft_length=n, bin_spacing_hz=spacing, depth_bins=n,
                       cuts=p.cuts.model_dump(), products=self.outputs.products)
        selected = self.fft_bins()
        if selected:
            out.update(fft_length=n, bin_spacing_hz=spacing, selected_bins=list(selected),
                       selected_frequencies_hz=list(selected.values()))
            if p.temporal_analysis.svd is not None:
                out["svd"] = p.temporal_analysis.svd.model_dump(mode="json")
        return out
