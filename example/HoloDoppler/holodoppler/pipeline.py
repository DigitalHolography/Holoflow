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

"""Scientific graph for one complete hologram packet."""
from .computations.spatial_propagation.fresnel import propagate
from .computations.temporal_analysis.fft import moments
from .computations.temporal_analysis.pca import magnitude_sum, project_frames
from .runtime.bindings import load_holoflow
from .outputs.products import ProductStreams


def build_products(frames, config, names=None, *, queue_packets=2, direct_u8=False):
    acquisition = config.acquisition
    propagation = config.pipeline.propagation
    analysis = config.pipeline.temporal_analysis
    hnp = load_holoflow().numpy
    temporal_first = analysis.method == "pca" and analysis.transform_order == "temporal_first"
    if temporal_first:
        frames = project_frames(frames, analysis.components, queue_packets=queue_packets,
                                direct_u8=direct_u8)
    field = propagate(frames, pixel_pitch_m=acquisition.pixel_pitch_m,
                      allow_atomic_sum=temporal_first and not propagation.apply_output_phase_offset,
                      wavelength_m=acquisition.wavelength_m, distance_m=propagation.distance_m,
                      normalization=propagation.normalization,
                      apply_output_phase_offset=propagation.apply_output_phase_offset)
    if names is None:
        names = ProductStreams(config).sources
    if temporal_first:
        maps = {"pca_sum": hnp.sum(hnp.abs(field), axis=0)}
    elif analysis.method == "pca":
        maps = {"pca_sum": magnitude_sum(field, analysis.components)}
    else:
        maps = moments(field, sampling_frequency_hz=acquisition.sampling_frequency_hz,
                       bins=analysis.frequency_selection.indices(field.shape[0]),
                       orders=[int(name.removeprefix("moment")) for name in names])
    return {name: hnp.fft.fftshift(maps[name]) for name in names}
