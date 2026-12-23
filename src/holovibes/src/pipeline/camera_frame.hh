// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nlohmann/json.hpp>

namespace holovibes::pipeline {
// Match the assembled image exposed by the camera factory. Height alone
// can describe a single input link, only part of the final frame.
inline int camera_frame_height(const nlohmann::json &camera) {
  return camera.value("FinalHeight", camera.at("Height").get<int>());
}
} // namespace holovibes::pipeline
