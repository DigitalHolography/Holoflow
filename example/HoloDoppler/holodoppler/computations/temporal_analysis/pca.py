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


def _projection_inputs(field, components, *, queue_packets=2):
    n, height, width = field.shape

    def matrix(packet):
        samples = packet.reshape((n, height * width), copy=False)
        # Keep each cast next to its product so the compiler can convert on load.
        return samples.astype(hnp.float32) if samples.dtype == hnp.uint8 else samples

    # These queues give eigh its own CUDA stream so it can overlap work on adjacent
    # packets. The runtime should infer this placement in the future.
    gram_field, projection_field = hf.multi_reader_batch_queue(
        field, 4 * n, n, n, 2, node_id="pca_input",
    )
    samples = matrix(gram_field)
    left = hnp.conj(samples) if field.dtype == hnp.complex64 else samples
    covariance = left @ samples.T
    covariance = hf.batch_queue(covariance, queue_packets * n, n, n, node_id="pca_covariance_queue")
    _, vectors = hnp.linalg.eigh(covariance, node_id="pca_eigensolver")
    vectors = hf.batch_queue(vectors, queue_packets * n, n, n, node_id="pca_vectors_queue")
    samples = matrix(projection_field)
    start, end = components
    return samples, vectors, start, end


def magnitude_sum(field, components):
    samples, vectors, start, end = _projection_inputs(field, components)
    image = hnp.sum(hnp.abs(samples.T @ vectors[:, start:end]), axis=1)
    return image.reshape(field.shape[-2:], copy=False)


def project_frames(frames, components, *, queue_packets=2, direct_u8=False):
    """Output one contiguous float32 sensor plane per selected eigenvector."""
    field = frames if direct_u8 else frames.astype(hnp.float32)
    samples, vectors, start, end = _projection_inputs(field, components, queue_packets=queue_packets)
    projected = vectors[:, start:end].T @ samples
    return projected.reshape((end - start, *frames.shape[-2:]), copy=False)
