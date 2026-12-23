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

"""Magnitude sum over selected temporal principal components."""

from holodoppler.runtime.bindings import load_holoflow

from .basis import projection_inputs

hf = load_holoflow()
hnp = hf.numpy


# -------------------------------------------------------------------------------------------------
# PCA before propagation
# -------------------------------------------------------------------------------------------------


def project_frames(frames, components, *, queue_packets=2):
    """Project real sensor frames onto the selected modes, producing (mode, y, x)."""
    samples, vectors = projection_inputs(frames, queue_packets=queue_packets)
    start, end = components
    # Keep ordinary SGEMM rounding unless this product joins a weighted FFT.
    projected = hf._graph.operation("Matmul", (vectors[:, start:end].T, samples),
                                    {"math_mode": "default", "_allow_product_fft_rounding": True})
    return projected.reshape((end - start, *frames.shape[-2:]), copy=False)


def sum_mode_magnitudes(mode_fields):
    """Sum the magnitudes of the propagated modes at each pixel."""
    return hnp.sum(hnp.abs(mode_fields), axis=0)


# -------------------------------------------------------------------------------------------------
# PCA after propagation
# -------------------------------------------------------------------------------------------------


def project_field(field, components):
    """Project the reconstructed complex field into (pixel, mode) order."""
    samples, vectors = projection_inputs(field)
    start, end = components
    return samples.T @ vectors[:, start:end]


def sum_projected_magnitudes(projected, image_shape):
    """Sum modes at each pixel and restore the two spatial axes."""
    image = hnp.sum(hnp.abs(projected), axis=1)
    return image.reshape(image_shape, copy=False)


def magnitude_sum(field, components):
    """Project the complex field and sum the selected mode magnitudes."""
    return sum_projected_magnitudes(project_field(field, components), field.shape[-2:])
