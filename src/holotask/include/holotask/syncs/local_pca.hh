// Copyright 2025 Digital Holography Foundation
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
#include <memory>
#include <nlohmann/json.hpp>
#include <span>

namespace holotask::syncs {
struct LocalPcaSettings {
  int   width_x                                    = 32;
  int   width_y                                    = 32;
  int   stride_x                                   = 16;
  int   stride_y                                   = 16;
  float rank_factor                                = 1.f;
  bool  operator==(const LocalPcaSettings &) const = default;
};

void to_json(nlohmann::json &j, const LocalPcaSettings &s);
void from_json(const nlohmann::json &j, LocalPcaSettings &s);

class LocalPcaFactory : public holoflow::core::ISyncTaskFactory {
public:
  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc> inputs,
                                    const nlohmann::json                  &settings) const override;
  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &settings,
         const holoflow::core::SyncCreateCtx &ctx) const override;
  std::unique_ptr<holoflow::core::ISyncTask>
  update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
         std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &settings,
         const holoflow::core::SyncCreateCtx &ctx) const override;
};
} // namespace holotask::syncs
