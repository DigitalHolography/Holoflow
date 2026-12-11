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

"""Temporal averaging and spatial flat-field correction of reconstructed planes."""
from ..runtime.bindings import load_holoflow

hf = load_holoflow()


def flatfield(image, settings):
    from holoflow.scipy.ndimage import gaussian_filter

    with hf.numpy.target():
        background = gaussian_filter(image, settings.sigma_px, axes=(-2, -1))
        return hf.numpy.divide_or_zero(image, background, node_id="flatfield_divide")


def sliding_average_outputs(group, settings):
    _, products, height, width = group.shape
    with hf.numpy.target():
        # Stack rows so the image kernel averages every product independently.
        planes = group.reshape((1, products * height, width), copy=False)
        planes = hf.numpy.copy(planes)
        averaged = hf.sliding_average(planes, 2, settings.window_size,
                                      discard_first=settings.discard_first,
                                      node_id="output_sliding_average")
        return averaged.reshape(group.shape, copy=False)
