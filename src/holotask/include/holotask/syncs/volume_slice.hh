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

namespace holotask::syncs {

// -------------------------------------------------------------------------------------------------
// Settings
// -------------------------------------------------------------------------------------------------

/// Extracts one plane of a contiguous device F32 [Z, Y, X] volume, averaging `count` adjacent
/// planes starting at `index`. The output keeps the two remaining axes in order.
struct VolumeSliceSettings {
  int  axis             = 0;     ///< 0: XY plane at Z; 1: XZ plane at Y; 2: YZ plane at X.
  int  index            = 0;     ///< First plane of the band along `axis`.
  int  count            = 1;     ///< Number of planes averaged.
  bool transpose_output = false; ///< Swap the two output axes.

  bool operator==(const VolumeSliceSettings &) const = default;
};

void to_json(nlohmann::json &j, const VolumeSliceSettings &s);
void from_json(const nlohmann::json &j, VolumeSliceSettings &s);

// -------------------------------------------------------------------------------------------------
// Factory
// -------------------------------------------------------------------------------------------------

class VolumeSliceFactory : public holoflow::core::ISyncTaskFactory {
public:
  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc> input_descs,
                                    const nlohmann::json &jsettings) const override;

  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
         const holoflow::core::SyncCreateCtx &ctx) const override;
};

} // namespace holotask::syncs
