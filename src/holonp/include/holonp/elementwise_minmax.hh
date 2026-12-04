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
#include "holoflow/core/tasks.hh"
#include <nlohmann/json.hpp>
#include <span>

namespace holonp {

struct ElementwiseMinMaxSettings {
  bool operator==(const ElementwiseMinMaxSettings &) const = default;
};

void to_json(nlohmann::json &, const ElementwiseMinMaxSettings &);

void from_json(const nlohmann::json &, ElementwiseMinMaxSettings &);

class MaximumPointwise : public holoflow::core::ISyncTaskFactory {
public:
  Pointwise pointwise(std::span<const holoflow::core::TDesc> inputs,
                      const nlohmann::json                  &settings) const override {
    using holoflow::core::DType;
    if (!settings.empty() || inputs.size() != 2 || inputs[0].dtype != DType::F32 ||
        inputs[1].dtype != DType::F32)
      return std::nullopt;
    return ScalarFunction{DType::F32, "eval",
                          "__device__ float eval(float a, float b) { return fmaxf(a, b); }"};
  }
};

#define HOLONP_BINARY_FACTORY(Name, Base)                                                          \
  class Name##Factory : public Base {                                                              \
  public:                                                                                          \
    holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc>,                      \
                                      const nlohmann::json &) const override;                      \
    std::unique_ptr<holoflow::core::ISyncTask>                                                     \
    create(std::span<const holoflow::core::TDesc>, const nlohmann::json &,                         \
           const holoflow::core::SyncCreateCtx &) const override;                                  \
    std::unique_ptr<holoflow::core::ISyncTask>                                                     \
    update(std::unique_ptr<holoflow::core::ISyncTask>, std::span<const holoflow::core::TDesc>,     \
           const nlohmann::json &, const holoflow::core::SyncCreateCtx &) const override;          \
  };

using MaximumSettings = ElementwiseMinMaxSettings;
using MinimumSettings = ElementwiseMinMaxSettings;

HOLONP_BINARY_FACTORY(Maximum, MaximumPointwise)
HOLONP_BINARY_FACTORY(Minimum, holoflow::core::ISyncTaskFactory)
} // namespace holonp
