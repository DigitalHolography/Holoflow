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

hnp = load_holoflow().numpy


def magnitude_sum(field, components):
    n, height, width = field.shape
    samples = field.reshape((n, height * width), copy=False)
    pixels = samples.T
    _, vectors = hnp.linalg.eigh(hnp.conj(samples) @ pixels)
    start, end = components
    image = hnp.sum(hnp.abs(pixels @ vectors[:, start:end]), axis=1)
    return image.reshape((height, width), copy=False)
