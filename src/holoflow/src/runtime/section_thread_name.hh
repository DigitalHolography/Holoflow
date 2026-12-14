// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "holoflow/runtime/graph_exec_types.hh"
#include <format>
#include <set>
#include <string>

namespace holoflow::runtime::detail {

inline std::string section_thread_name(const Section &section, const GraphPlan &graph) {
  const auto &tasks    = section.sync_topo.empty() ? section.const_sync_topo : section.sync_topo;
  const auto  endpoint = [&](const auto &boundary, bool input) -> std::string {
    if (boundary.empty()) {
      if (tasks.empty())
        return {};
      return graph[input ? tasks.front() : tasks.back()].spec.name;
    }
    // Multiple output groups of one task can feed the same section.
    const std::set<GraphPlan::vertex_descriptor> nodes(boundary.begin(), boundary.end());
    const auto                                  &name = graph[boundary.front()].spec.name;
    return nodes.size() == 1 ? name : std::format("{} +{}", name, nodes.size() - 1);
  };
  const auto input  = endpoint(section.async_cons, true);
  const auto output = endpoint(section.async_prod, false);
  auto       label  = std::format("section-{}", section.id);
  if (!input.empty() || !output.empty())
    label += " | " + (input.empty() ? output : input);
  if (!input.empty() && !output.empty() && output != input)
    label += " -> " + output;
  return label;
}

} // namespace holoflow::runtime::detail
