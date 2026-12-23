// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "holoflow/core/registry.hh"
#include "holoflow/runtime/compiler.hh"
#include "holoflow/runtime/graph_exec_types.hh"
#include "holoflow/runtime/plan_selection.hh"

namespace numpy {
// Build an executable physical graph. Fusion may subsequently consume its alternatives.
std::optional<holoflow::core::GraphSpec>
simplify(const holoflow::runtime::GraphPlan &, const holoflow::core::Registry &, bool cooperative);

holoflow::runtime::PlanSelection plan_selection();

// Configure the same independent passes for embedded, Python and study users.
// The study can disable selection to measure the fixed heuristic alone.
void configure_passes(holoflow::runtime::Compiler::Config &, bool algebra, bool fusion,
                      bool joint_selection = true);

// Consider packet conversions while selecting cooperative execution regions.
std::optional<holoflow::core::GraphSpec> lower_cooperative(const holoflow::runtime::GraphPlan &,
                                                           const holoflow::core::Registry &);

// Extend an existing cooperative compiler without adding a dependency on its implementation.
holoflow::core::Registry::SyncPtr optimizer(const holoflow::core::Registry &,
                                            holoflow::core::Registry::SyncPtr fallback);
} // namespace numpy
