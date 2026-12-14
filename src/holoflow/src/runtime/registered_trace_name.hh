// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nvtx3/nvtx3.hpp>
#include <string>

namespace holoflow::runtime::tracing {

// Keep the full Perfetto label while using a compact, reusable name on the GPU timeline.
struct RegisteredTraceName {
  std::string              perfetto;
  nvtx3::registered_string nvtx;
};

} // namespace holoflow::runtime::tracing
