// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "holoflow/core/registry.hh"
#include "holoflow/runtime/graph_exec_types.hh"
#include <cstdint>
#include <functional>
#include <optional>

namespace holoflow::runtime {
// A backend can request one additional algebraic form besides the heuristic
// and the source graph. The compiler runs its normal fusion hook on each form.
struct PlanSelection {
  using Cost = std::pair<std::uint64_t, std::uint64_t>; // bytes, launches
  std::function<std::optional<core::GraphSpec>(const GraphPlan &, const core::Registry &)>
      alternative;
  std::function<Cost(const GraphPlan &)>       cost;
  std::function<void(const nlohmann::json &)> observe;
  // Optional backend calibration. Zero keeps lexicographic bytes/launches.
  std::uint64_t launch_bytes{};
};
} // namespace holoflow::runtime
