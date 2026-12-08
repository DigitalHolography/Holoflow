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

#include <nlohmann/json.hpp>
#include <span>

#include "holoflow/core/tasks.hh"

namespace holonp {

// -------------------------------------------------------------------------------------------------
// Settings
// -------------------------------------------------------------------------------------------------

struct MultiplySettings {
  bool operator==(const MultiplySettings &) const = default;
};

void to_json(nlohmann::json &j, const MultiplySettings &s);
void from_json(const nlohmann::json &j, MultiplySettings &s);

// -------------------------------------------------------------------------------------------------
// Factory
// -------------------------------------------------------------------------------------------------

class MultiplyFactory : public holoflow::core::ISyncTaskFactory {
public:
  Pointwise pointwise(std::span<const holoflow::core::TDesc> inputs,
                      const nlohmann::json                  &settings) const override {
    using holoflow::core::DType;
    if (!settings.empty() || inputs.size() != 2)
      return std::nullopt;
    if (inputs[0].dtype == DType::F32 && inputs[1].dtype == DType::F32)
      return ScalarFunction{DType::F32, "eval",
                            "__device__ float eval(float a,float b){ return a*b; }"};
    if (inputs[1].dtype != DType::CF32)
      return std::nullopt;
    if (inputs[0].dtype == DType::CF32)
      return ScalarFunction{DType::CF32, "fused_multiply", fft_fusion().device_source};
    if (inputs[0].dtype == DType::F32)
      return ScalarFunction{DType::CF32, "eval",
                            "__device__ cuFloatComplex eval(float a, cuFloatComplex b) { return "
                            "cuCmulf(make_cuFloatComplex(a, 0), b); }"};
    return std::nullopt;
  }

  FftFusion fft_fusion() const noexcept override {
    return {FftFusionRole::Load, "__device__ cuFloatComplex fused_multiply(cuFloatComplex a, "
                                 "cuFloatComplex b) { return cuCmulf(a, b); }"};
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
