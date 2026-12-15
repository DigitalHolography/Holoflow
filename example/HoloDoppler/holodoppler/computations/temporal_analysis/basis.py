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

"""Packet-wide temporal covariance and eigenvectors for PCA and SVD."""

from holodoppler.runtime.bindings import load_holoflow

hf = load_holoflow()
hnp = hf.numpy


def projection_inputs(field, *, queue_packets=2, name="pca", select=None):
    """Find a temporal basis shared by all pixels in the packet."""
    n, height, width = field.shape

    def matrix(packet):
        # Each row holds one frame, each column the time series of one pixel.
        samples = packet.reshape((n, height * width), copy=False)
        # Keep each cast next to its product so the compiler can convert on load.
        return samples.astype(hnp.float32) if samples.dtype == hnp.uint8 else samples

    # Keep a second view of the same packet for projection once the basis is known.
    gram_field, projection_field = hf.multi_reader_batch_queue(
        field, 4 * n, n, n, 2, node_id=f"{name}_input",
    )

    # ---- Temporal Gram matrix -------------------------------------------------------------------
    # Each entry is the inner product of two frames over all pixels.
    samples = matrix(gram_field)
    left = hnp.conj(samples) if field.dtype == hnp.complex64 else samples
    gram = left @ samples.T

    # ---- Eigendecomposition ---------------------------------------------------------------------
    # Queues let the solver overlap with matrix products on adjacent packets.
    gram = hf.batch_queue(gram, queue_packets * n, n, n, node_id=f"{name}_covariance_queue")
    values, vectors = hnp.linalg.eigh(gram, node_id=f"{name}_eigensolver")
    if select is not None:
        vectors = select(values, vectors)
    vectors = hf.batch_queue(vectors, queue_packets * n, n, n, node_id=f"{name}_vectors_queue")

    return matrix(projection_field), vectors
