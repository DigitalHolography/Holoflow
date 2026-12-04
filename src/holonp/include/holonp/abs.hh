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
//
#pragma once

#include <nlohmann/json.hpp>
#include <span>

#include "holoflow/core/tasks.hh"

namespace holonp {

// -------------------------------------------------------------------------------------------------
// Settings
// -------------------------------------------------------------------------------------------------

struct AbsSettings {};

void to_json(nlohmann::json &j, const AbsSettings &s);
void from_json(const nlohmann::json &j, AbsSettings &s);

// -------------------------------------------------------------------------------------------------
// Factory
// -------------------------------------------------------------------------------------------------

class AbsFactory : public holoflow::core::ISyncTaskFactory {
public:
  Pointwise pointwise(std::span<const holoflow::core::TDesc> inputs,
                      const nlohmann::json                  &settings) const override {
    using holoflow::core::DType;
    if (!settings.empty() || inputs.size() != 1)
      return std::nullopt;
    if (inputs[0].dtype == DType::F32)
      return ScalarFunction{DType::F32, "eval",
                            "__device__ float eval(float a) { return fabsf(a); }"};
    if (inputs[0].dtype == DType::CF32)
      return ScalarFunction{DType::F32, "fused_magnitude", fft_fusion().device_source};
    return std::nullopt;
  }

  FftFusion fft_fusion() const noexcept override {
    return {FftFusionRole::Magnitude, "__device__ float fused_magnitude(cuFloatComplex x) { return "
                                      "sqrtf(x.x * x.x + x.y * x.y); }"};
  }

  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc> input_descs,
                                    const nlohmann::json &jsettings) const override;

  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
         const holoflow::core::SyncCreateCtx &ctx) const override;

  std::unique_ptr<holoflow::core::ISyncTask>
  update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
         std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
         const holoflow::core::SyncCreateCtx &ctx) const override;
};

} // namespace holonp
