// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "holonp/cooperative.hh"
#include "holonp/fft2.hh"
#include "holotask/syncs/conversion.hh"
#include "numpy/detail/decision.hh"
#include "numpy/nodes.hh"
#include "numpy/optimizer.hh"

namespace holovibes::pipeline {
class PreviewConversion : public holotask::syncs::ConversionFactory,
                          public numpy::detail::ConditionalDecision {
  using Strategy = holotask::syncs::ConversionSettings::Strategy;

public:
  bool sensitive(const nlohmann::json &settings) const override {
    return settings.at("strategy").get<Strategy>() == Strategy::Argument;
  }
  bool preview_quantization(const nlohmann::json &settings) const override {
    return settings.contains("_preview_only") && settings.at("_preview_only") == true &&
           settings.at("strategy").get<Strategy>() == Strategy::Scaled;
  }
};

// Register after the registry reaches its permanent address. The cooperative
// factory looks up primitive implementations there throughout compilation.
inline void register_array_compiler(holoflow::core::Registry &registry) {
  numpy::register_nodes(registry, holonp::fusion::make_array_fft2_host(),
                        holonp::fusion::make_array_sum_host(),
                        holonp::fusion::make_matmul_reduction_host());
  registry.register_sync(
      "CooperativeFusion",
      numpy::optimizer(registry, std::make_unique<holonp::fusion::Factory>(registry)));
}
} // namespace holovibes::pipeline
