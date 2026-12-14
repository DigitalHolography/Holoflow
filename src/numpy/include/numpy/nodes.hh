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
#include "holoflow/core/cooperative_fusion.hh"
#include "holoflow/core/registry.hh"
namespace numpy {
// The standalone backend does not depend on a particular fusion implementation.
using HostPtr = std::unique_ptr<holoflow::core::fusion::Host>;
void register_nodes(holoflow::core::Registry &, HostPtr fft2 = {}, HostPtr sum = {},
                    HostPtr matmul_reduction = {});
} // namespace numpy
