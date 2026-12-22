// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstring>

#include "holoflow/core/tasks.hh"

namespace holoflow::core {

/// Convert and validate once at declaration or publication, before packet admission.
ParameterValue encode_parameter(const nlohmann::json &settings, const nlohmann::json &value);

inline float parameter_f32(const ParameterValue &value) {
  float result;
  std::memcpy(&result, value.data(), sizeof(result));
  return result;
}

} // namespace holoflow::core
