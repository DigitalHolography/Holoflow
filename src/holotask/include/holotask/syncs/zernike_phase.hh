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
#include <vector>

#include "holoflow/core/tasks.hh"

namespace holotask::syncs {

// -------------------------------------------------------------------------------------------------
// Settings
// -------------------------------------------------------------------------------------------------

struct ZernikePhaseSettings {
  std::vector<int>       indexes;
  int                    ny;
  int                    nx;
  float                  dx     = 0.f; ///< Required sensor pitch along columns, in metres.
  float                  dy     = 0.f; ///< Required sensor pitch along rows, in metres.
  holoflow::core::MemLoc output = holoflow::core::MemLoc::Host;

  bool operator==(const ZernikePhaseSettings &) const = default;
};

void to_json(nlohmann::json &j, const ZernikePhaseSettings &s);
void from_json(const nlohmann::json &j, ZernikePhaseSettings &s);

// -------------------------------------------------------------------------------------------------
// Factory
// -------------------------------------------------------------------------------------------------

class ZernikePhaseFactory : public holoflow::core::ISyncTaskFactory {
public:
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

} // namespace holotask::syncs
