// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "bug.hh"
#include "holoflow/runtime/graph_exec.hh"
#include "holoflow/runtime/latency.hh"
#include "pipeline/settings.hh"

namespace holovibes::pipeline {

inline void
observe_preview_warmup(const Settings &settings, const holoflow::runtime::GraphPlan &graph,
                       holoflow::runtime::Scheduler                                 &scheduler,
                       const std::shared_ptr<holoflow::runtime::LatencyMeasurement> &latency) {
  if (!settings.live_fresnel() || settings.pp_accumulation <= 1)
    return;

  // Without fitted orders the delayed sensor path is independent of focus.
  const bool sensor  = settings.autofocus_enabled && !settings.autofocus_zernike_orders.empty();
  const auto skipped = uint64_t(settings.pp_accumulation - 1) * (sensor ? 2 : 1);
  for (auto v : boost::make_iterator_range(vertices(graph))) {
    const auto &spec = graph[v].spec;
    if (spec.kind != "semi_constant" || !spec.settings.value("acknowledge", false))
      continue;

    // This source runs once per delivered revision, before its first preview.
    // The latency marker already accounts for the initial warm-up.
    scheduler.observe_sync_node(v, false, [latency, skipped, first = true](auto) mutable {
      if (!first)
        latency->skip_outputs(skipped);
      first = false;
    });
    return;
  }
  HOLOVIBES_BUG("Missing focus acknowledgement at the preview latency probe");
}

} // namespace holovibes::pipeline
