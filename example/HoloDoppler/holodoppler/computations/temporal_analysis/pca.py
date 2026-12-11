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


def magnitude_sum(field, components):
    n, height, width = field.shape
    # These queues give eigh its own CUDA stream so it can overlap work on adjacent
    # packets. The runtime should infer this placement in the future.
    gram_field, projection_field = hf.multi_reader_batch_queue(
        field, 4 * n, n, n, 2, node_id="pca_input",
    )
    samples = gram_field.reshape((n, height * width), copy=False)
    covariance = hnp.conj(samples) @ samples.T
    covariance = hf.batch_queue(covariance, 2 * n, n, n, node_id="pca_covariance_queue")
    _, vectors = hnp.linalg.eigh(covariance, node_id="pca_eigensolver")
    vectors = hf.batch_queue(vectors, 2 * n, n, n, node_id="pca_vectors_queue")
    pixels = projection_field.reshape((n, height * width), copy=False).T
    start, end = components
    image = hnp.sum(hnp.abs(pixels @ vectors[:, start:end]), axis=1)
    return image.reshape((height, width), copy=False)
