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

#include <cmath>
#include <stdexcept>

#include "holoflow/core/tasks.hh"

namespace holotask::syncs::detail {

// A host tensor is read only during preparation or a synchronous producer push.
// It must never become an external device lens pointer in a captured kernel.
inline void bind_distance(holoflow::core::InferResult &result, const holoflow::core::TDesc &z) {
  using namespace holoflow::core;
  if (z.dtype != DType::F32 || z.mem_loc != MemLoc::Host || z.shape != std::vector<size_t>{1})
    throw std::invalid_argument("Propagation distance requires a host F32 tensor of shape [1]");
  result.requires_semi_constant_inputs = {result.input_descs.size()};
  result.input_descs.push_back(z);
  result.owned_inputs.push_back(false);
  result.validate_parameter = [](float value) {
    if (!std::isfinite(value) || value == 0.f)
      throw std::invalid_argument("Propagation distance must be finite and nonzero");
  };
}

inline float distance(holoflow::core::TView &input) {
  return *reinterpret_cast<const float *>(input.data());
}

inline bool has_external_lens(const std::span<holoflow::core::TView> inputs) {
  return inputs.size() == 2 && inputs[1].desc.mem_loc == holoflow::core::MemLoc::Device;
}

} // namespace holotask::syncs::detail
