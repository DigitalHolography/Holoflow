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

#include <QString>
#include <limits>
#include <optional>
#include <utility>

namespace holovibes::ui {

inline constexpr int kManualQueueDepthMin   = 1;
inline constexpr int kManualQueueDepthMax   = 4096;
inline constexpr int kQueueMemoryPercentMin = 0;
inline constexpr int kQueueMemoryPercentMax = 100;

inline std::optional<std::pair<int, int>> integer_setting_range(const QString &key) {
  if (key == QStringLiteral("pipeline_queues/max_vram_percent") ||
      key == QStringLiteral("pipeline_queues/max_ram_percent"))
    return std::pair{kQueueMemoryPercentMin, kQueueMemoryPercentMax};
  if (key == QStringLiteral("rendering/batch_size"))
    return std::pair{1, std::numeric_limits<int>::max()};
  return std::nullopt;
}

} // namespace holovibes::ui
