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

"""Versioned reference examples; scientific settings are explicit, not inherited."""
from .models import RunConfig


def profiles() -> dict[str,RunConfig]:
    # Example instrument parameters from the mathematical review, not recording metadata.
    acquisition = dict(sampling_frequency_hz=37000, pixel_pitch_m=[20e-6, 20e-6], wavelength_m=852e-9)
    fft = RunConfig(
        provenance=dict(status="illustrative", description="32-frame FFT packets with an 8–16 kHz Doppler band."),
        acquisition=acquisition,
        input=dict(load_kind="cpu_cached"),
        pipeline=dict(
            partitioning=dict(window_size=32),
            propagation=dict(method="fresnel", distance_m=0.490, normalization="backward"),
            temporal_analysis=dict(
                method="fft", transform_order="temporal_first", normalization="backward",
                frequency_selection=dict(method="absolute_hz", ranges=[[8000, 16000]]),
            ),
            postprocessing=dict(
                sliding_average=dict(window_size=64),
                flatfield=dict(method="fft_periodic", sigma_px=35),
            ),
        ),
        prepare_cuda=True,
        cooperative_fusion=True,
        nsight=dict(warmup_seconds=5, capture_seconds=1.5),
        outputs=dict(batch_size=8, export_graphs=True, export_perfetto=True,
                     products=["moment0", "moment1", "moment2", "moment0_ff"]),
    )
    pca = RunConfig(
        provenance=dict(status="reference_subset", description="Dedicated fast PCA, 16 weakest modes, magnitude sum; review §7.5."),
        acquisition=acquisition,
        pipeline=dict(
            propagation=dict(method="fresnel", distance_m=0.386, normalization="backward"),
            temporal_analysis=dict(method="pca", transform_order="temporal_first", components=[0, 16]),
        ),
        outputs=dict(products=["pca_sum"]),
    )
    oct_profile = RunConfig(
        provenance=dict(status="illustrative", description="512-frame OCT volumes with Holovibes 14.16.4 cuts."),
        input=dict(path=r"D:\OCT_20201023_155140_8b.holo", load_kind="cpu_cached"),
        acquisition=dict(sampling_frequency_hz=50000, pixel_pitch_m=[12e-6, 12e-6], wavelength_m=852e-9),
        pipeline=dict(
            partitioning=dict(window_size=512),
            temporal_analysis=dict(method="fft", transform_order="temporal_first", normalization="backward"),
            filter2d=dict(inner_radius=40, outer_radius=362),
            propagation=dict(method="angular_spectrum", distance_m=0.002),
            cuts=dict(x=dict(start=208, width=16), y=dict(start=155, width=16), z=dict(start=66, width=16)),
            postprocessing=dict(contrast=dict(method="percentile", range=[0.5, 99.5],
                                              scope="whole_recording", products=["oct_xz", "oct_yz"])),
        ),
        outputs=dict(directory=r"D:\holoflow_holodoppler_out", products=["oct_xy", "oct_xz", "oct_yz"]),
    )
    result = {"fast_fft": fft, "fast_pca": pca, "oct": oct_profile}
    for name, base, products in (
        ("fast_fft_cao", fft, fft.outputs.products),
        ("fast_pca_cao", pca, ["pca_sum", "pca_sum_ff"]),
    ):
        result[name] = RunConfig(
            provenance=dict(status="illustrative", description="32-frame packets with sliding adaptive optics."),
            acquisition=acquisition, input=dict(load_kind="cpu_cached"),
            pipeline=dict(partitioning=fft.pipeline.partitioning, propagation=fft.pipeline.propagation,
                          temporal_analysis=base.pipeline.temporal_analysis, cao={},
                          postprocessing=fft.pipeline.postprocessing),
            cooperative_fusion=True,
            outputs=dict(batch_size=8, products=[*products, "cao_coefficients", "cao_phase",
                                                 "cao_shack_hartmann"]),
        ).model_copy(deep=True)
    oct_cao = oct_profile.model_dump()
    oct_cao["provenance"]["description"] = "Angular-spectrum OCT with one pupil correction per selected depth interval."
    oct_cao["pipeline"].update(
        cao=dict(subapertures=7, slope_mode="full_pairwise", correlation_roi=dict(pattern="box", radius=0.5),
                 transync=dict(enabled=True), correction_gain=-1.0),
        postprocessing=dict(contrast=None),
    )
    oct_cao.update(cooperative_fusion=True, nsight=dict(cuda_trace="software", warmup_seconds=5, capture_seconds=1))
    oct_cao["outputs"].update(export_graphs=True, export_perfetto=True)
    oct_cao["outputs"]["products"].extend([
        "cao_coefficients", "cao_coefficients_unfiltered", "cao_phase", "cao_shack_hartmann",
        "cao_shifts", "cao_correlation_peaks", "cao_pair_residuals", "cao_pair_retained",
    ])
    result["oct_cao"] = RunConfig.model_validate(oct_cao)
    scan = result["oct_cao"].model_dump()
    scan["provenance"]["description"] = "Depth-resolved OCT with independent angular-spectrum pupil estimates."
    del scan["pipeline"]["cuts"]
    scan["pipeline"]["depth_scan"] = dict(start=0, stop=512, window_size=16, report_html=True)
    scan["outputs"]["products"] = [
        "oct_xy_raw", "oct_xy", "cao_coefficients", "cao_coefficients_measured", "cao_coefficients_unfiltered", "cao_phase",
        "cao_shifts", "cao_correlation_peaks", "cao_pair_residuals", "cao_pair_retained",
    ]
    result["oct_cao_depth"] = RunConfig.model_validate(scan)
    scan["pipeline"]["depth_scan"]["window_size"] = 8
    scan["outputs"]["directory"] += r"\OCT_20201023_155140_8b_oct_cao_depth_experiments\w8_d2"
    result["oct_cao_depth_8"] = RunConfig.model_validate(scan)
    return result
