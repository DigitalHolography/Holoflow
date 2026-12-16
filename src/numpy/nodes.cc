// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "registry.hh"

namespace numpy {
void register_nodes(holoflow::core::Registry &registry, HostPtr fft2, HostPtr sum,
                    HostPtr matmul_reduction) {
  register_arrays(registry);
  opt::spectral::register_compact(registry);
  register_elementwise(registry);
  register_reduction(registry, std::move(sum));
  fft::register_nodes(registry, std::move(fft2));
  linalg::register_nodes(registry, std::move(matmul_reduction));
}
} // namespace numpy
