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

#include <array>
#include <cstddef>
#include <cstdint>

#include "pipeline/settings.hh"

namespace holovibes::ui {

struct PipelineQueueEstimate {
  std::array<std::uint64_t, pipeline::kManualQueueDepthCount> bytes{};
  std::array<bool, pipeline::kManualQueueDepthCount>          active{};
};

class PipelineQueueEstimator {
public:
  [[nodiscard]] static PipelineQueueEstimate estimate(const pipeline::Settings &settings,
                                                      std::uint64_t width, std::uint64_t height,
                                                      std::uint64_t bytes_per_pixel);
};

} // namespace holovibes::ui
