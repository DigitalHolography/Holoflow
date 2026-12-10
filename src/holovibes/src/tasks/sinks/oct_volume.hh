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

#include <functional>
#include <mutex>

#include <nlohmann/json.hpp>

#include "curaii/cuda.hh"
#include "holoflow/core/tasks.hh"

namespace holovibes::tasks::sinks {

// -------------------------------------------------------------------------------------------------
// OctVolume
// -------------------------------------------------------------------------------------------------

/// GPU copy of the last reconstructed [depth, height, width] F32 OCT volume, owned outside the
/// graph so that slicing never touches graph-owned memory while playback runs.
struct OctVolume {
  holoflow::core::TDesc            desc;
  curaii::unique_device_ptr<float> data;
  /// Held while `data` is written by the sink or read by a slice.
  std::mutex mutex;
  /// Called on the graph thread, outside `mutex`, after each new volume is complete.
  std::function<void()> on_written;
};

// -------------------------------------------------------------------------------------------------
// OctVolumeFactory
// -------------------------------------------------------------------------------------------------

class OctVolumeFactory : public holoflow::core::ISyncTaskFactory {
public:
  explicit OctVolumeFactory(OctVolume *target);

  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc> input_descs,
                                    const nlohmann::json &jsettings) const override;

  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
         const holoflow::core::SyncCreateCtx &ctx) const override;

private:
  OctVolume *target_;
};

} // namespace holovibes::tasks::sinks
