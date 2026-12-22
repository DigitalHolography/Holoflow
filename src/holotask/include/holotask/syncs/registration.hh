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

#include <nlohmann/json.hpp>

#include "holoflow/core/tasks.hh"

namespace holotask::syncs {

// -------------------------------------------------------------------------------------------------
// Settings
// -------------------------------------------------------------------------------------------------

struct RegistrationSettings {
  float radius = 0.9f;
  // Maximum absolute displacement as a fraction of the image dimensions.
  // Keep the search below half the image size to avoid ambiguity in the periodic correlation map;
  // a quarter-image bound still permits substantial motion while leaving a clear peak neighborhood.
  // The bound applies to both axes and is a fraction of the smaller image dimension.
  float max_shift_fraction = 0.25f;
  // Number of frames averaged into the reference before it is frozen, as Holovibes builds its
  // reference from the accumulated (averaged) image. A single frame is too noisy a reference.
  int reference_frames = 8;
  // Minimum normalized cross-correlation (in [0, 1]) for a shift to be trusted. Rejected frames
  // keep the last accepted shift (live) or are marked invalid (export).
  float min_score = 0.2f;

  bool operator==(const RegistrationSettings &) const = default;
};

void to_json(nlohmann::json &j, const RegistrationSettings &s);
void from_json(const nlohmann::json &j, RegistrationSettings &s);

// -------------------------------------------------------------------------------------------------
// Factory
// -------------------------------------------------------------------------------------------------

class RegistrationFactory : public holoflow::core::ISyncTaskFactory {
public:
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

// The recording task emits a registered image and a scalar U8 validity flag.
class ExportRegistrationFactory : public holoflow::core::ISyncTaskFactory {
public:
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
