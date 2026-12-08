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
#include <vector>

#include "holonp/cooperative.hh"

namespace holonp {

// -------------------------------------------------------------------------------------------------
// Settings
// -------------------------------------------------------------------------------------------------

struct MeanSettings {
  std::vector<int> axis;
  bool             keepdims = false;

  bool operator==(const MeanSettings &) const = default;
};

void to_json(nlohmann::json &j, const MeanSettings &s);
void from_json(const nlohmann::json &j, MeanSettings &s);

// -------------------------------------------------------------------------------------------------
// Factory
// -------------------------------------------------------------------------------------------------

class MeanFactory : public holoflow::core::ISyncTaskFactory,
                    public fusion::Host,
                    public holoflow::core::fusion::Reduction {
public:
  Position                                  position() const override { return Position::Both; }
  holoflow::core::fusion::AdditiveReduction reduction(const nlohmann::json &json) const override {
    auto s = json.get<MeanSettings>();
    return {s.axis, true, s.keepdims};
  }
  std::string decline(const fusion::ScalarChain &, const holoflow::core::TDesc &,
                      const nlohmann::json &, std::span<const int>) const override;
  std::unique_ptr<holoflow::core::ISyncTask>
  build(const fusion::ScalarChain &, const nlohmann::json &, std::span<const int>,
        const holoflow::core::SyncCreateCtx &) const override;

  FftFusion fft_fusion() const noexcept override { return {FftFusionRole::Mean, ""}; }

  holoflow::core::ExecutionUpdatePolicy execution_update_policy() const noexcept override {
    return holoflow::core::ExecutionUpdatePolicy::ExplicitInvalidation;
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
