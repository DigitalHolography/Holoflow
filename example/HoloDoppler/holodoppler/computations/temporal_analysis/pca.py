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

hf = load_holoflow()
hnp = hf.numpy


# -------------------------------------------------------------------------------------------------
# Temporal modes
# -------------------------------------------------------------------------------------------------


def _projection_inputs(field, components, *, queue_packets=2):
    """Find a temporal basis shared by all pixels in the packet."""
    n, height, width = field.shape

    def matrix(packet):
        # Each row holds one frame, each column the time series of one pixel.
        samples = packet.reshape((n, height * width), copy=False)
        # Keep each cast next to its product so the compiler can convert on load.
        return samples.astype(hnp.float32) if samples.dtype == hnp.uint8 else samples

    # Keep a second view of the same packet for projection once the basis is known.
    gram_field, projection_field = hf.multi_reader_batch_queue(
        field, 4 * n, n, n, 2, node_id="pca_input",
    )

    # ---- Temporal Gram matrix -------------------------------------------------------------------
    # Each entry is the inner product of two frames over all pixels.
    samples = matrix(gram_field)
    left = hnp.conj(samples) if field.dtype == hnp.complex64 else samples
    gram = left @ samples.T

    # ---- Eigendecomposition ---------------------------------------------------------------------
    # Queues let the solver overlap with matrix products on adjacent packets.
    gram = hf.batch_queue(gram, queue_packets * n, n, n, node_id="pca_covariance_queue")
    _, vectors = hnp.linalg.eigh(gram, node_id="pca_eigensolver")
    vectors = hf.batch_queue(vectors, queue_packets * n, n, n, node_id="pca_vectors_queue")

    # Eigenvectors are columns, ordered from weakest to strongest. The end index is exclusive.
    samples = matrix(projection_field)
    start, end = components
    return samples, vectors, start, end


# -------------------------------------------------------------------------------------------------
# PCA before propagation
# -------------------------------------------------------------------------------------------------


def project_frames(frames, components, *, queue_packets=2, direct_u8=False):
    """Project real sensor frames onto the selected modes, producing (mode, y, x)."""
    field = frames if direct_u8 else frames.astype(hnp.float32)
    samples, vectors, start, end = _projection_inputs(field, components, queue_packets=queue_packets)
    projected = vectors[:, start:end].T @ samples
    return projected.reshape((end - start, *frames.shape[-2:]), copy=False)


def sum_mode_magnitudes(mode_fields):
    """Sum the magnitudes of the propagated modes at each pixel."""
    return hnp.sum(hnp.abs(mode_fields), axis=0)


# -------------------------------------------------------------------------------------------------
# PCA after propagation
# -------------------------------------------------------------------------------------------------


def project_field(field, components):
    """Project the reconstructed complex field into (pixel, mode) order."""
    samples, vectors, start, end = _projection_inputs(field, components)
    return samples.T @ vectors[:, start:end]


def sum_projected_magnitudes(projected, image_shape):
    """Sum modes at each pixel and restore the two spatial axes."""
    image = hnp.sum(hnp.abs(projected), axis=1)
    return image.reshape(image_shape, copy=False)


def magnitude_sum(field, components):
    """Project the complex field and sum the selected mode magnitudes."""
    return sum_projected_magnitudes(project_field(field, components), field.shape[-2:])
