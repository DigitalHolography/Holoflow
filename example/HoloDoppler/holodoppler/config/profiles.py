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
from copy import deepcopy
from .models import RunConfig

def profiles() -> dict[str,RunConfig]:
    # Example instrument parameters from the mathematical review, not recording metadata.
    base = dict(acquisition=dict(sampling_frequency_hz=37000,pixel_pitch_m=[20e-6,20e-6],wavelength_m=852e-9),
                input=dict(path=None),outputs=dict(products=['moment0','moment1','moment2']))
    fast = dict(propagation=dict(method='fresnel',distance_m=.386),
                temporal_analysis=dict(method='fft',frequency_selection=dict(method='native_bins',ranges=[[4,31],[33,60]])))
    out = {}
    def add(name,pipeline,description,status='reference_subset',products=None):
        data=deepcopy(base); data['pipeline']=deepcopy(pipeline)
        data['provenance']=dict(status=status,description=description)
        if products is not None: data['outputs']['products']=products
        out[name]=RunConfig.model_validate(data)
    add('fast_fft',fast,'Dedicated 64-frame FFT packets with asymmetric native bins; review §7.')
    pca=deepcopy(fast); pca['temporal_analysis']=dict(method='pca',transform_order='temporal_first',components=[0,16])
    pca['propagation']['normalization']='backward'
    add('fast_pca',pca,'Dedicated fast PCA, 16 weakest modes, magnitude sum; review §7.5.',products=['pca_sum'])
    return out
