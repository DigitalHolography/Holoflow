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

#pragma once
#include "numpy/nodes.hh"

namespace numpy {
namespace opt::spectral {
void register_compact(holoflow::core::Registry &);
}
void register_arrays(holoflow::core::Registry &);
void register_elementwise(holoflow::core::Registry &);
void register_reduction(holoflow::core::Registry &, HostPtr);
namespace fft {
void register_nodes(holoflow::core::Registry &, HostPtr);
}
namespace linalg {
void register_nodes(holoflow::core::Registry &, HostPtr);
}
} // namespace numpy
