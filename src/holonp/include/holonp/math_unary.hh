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
struct UnaryMathSettings {
  bool operator==(const UnaryMathSettings &) const = default;
};

void to_json(nlohmann::json &, const UnaryMathSettings &);

void from_json(const nlohmann::json &, UnaryMathSettings &);

class SqrtPointwise : public holoflow::core::ISyncTaskFactory {
public:
  Pointwise pointwise(std::span<const holoflow::core::TDesc> inputs,
                      const nlohmann::json                  &settings) const override {
    using holoflow::core::DType;
    if (!settings.empty() || inputs.size() != 1 || inputs[0].dtype != DType::F32)
      return std::nullopt;
    return ScalarFunction{DType::F32, "eval",
                          "__device__ float eval(float a) { return sqrtf(a); }"};
  }
};

class RealPointwise : public holoflow::core::ISyncTaskFactory {
public:
  Pointwise pointwise(std::span<const holoflow::core::TDesc> inputs,
                      const nlohmann::json                  &settings) const override {
    using holoflow::core::DType;
    if (!settings.empty() || inputs.size() != 1 || inputs[0].dtype != DType::CF32)
      return std::nullopt;
    return ScalarFunction{DType::F32, "eval",
                          "__device__ float eval(cuFloatComplex z) { return z.x; }"};
  }
};

#define HOLONP_UNARY_FACTORY(Name, Base)                                                           \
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

using SqrtSettings     = UnaryMathSettings;
using RealSettings     = UnaryMathSettings;
using ImagSettings     = UnaryMathSettings;
using AngleSettings    = UnaryMathSettings;
using LogSettings      = UnaryMathSettings;
using IsfiniteSettings = UnaryMathSettings;

HOLONP_UNARY_FACTORY(Sqrt, SqrtPointwise)
HOLONP_UNARY_FACTORY(Real, RealPointwise)
HOLONP_UNARY_FACTORY(Imag, holoflow::core::ISyncTaskFactory)
HOLONP_UNARY_FACTORY(Angle, holoflow::core::ISyncTaskFactory)
HOLONP_UNARY_FACTORY(Log, holoflow::core::ISyncTaskFactory)
HOLONP_UNARY_FACTORY(Isfinite, holoflow::core::ISyncTaskFactory)

} // namespace holonp
