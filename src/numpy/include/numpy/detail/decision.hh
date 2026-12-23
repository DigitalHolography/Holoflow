// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "holoflow/core/registry.hh"
#include <utility>

namespace numpy::detail {
// Attach a precision boundary at registration without changing the existing
// factory's public interface, layout or underlying task.
holoflow::core::Registry::SyncPtr decision(holoflow::core::Registry::SyncPtr);

template <class Factory, class... Args>
holoflow::core::Registry::SyncPtr decision_factory(Args &&...args) {
  return decision(std::make_unique<Factory>(std::forward<Args>(args)...));
}

// Inference can narrow the boundary to a specific port or strategy. Other
// operands and ordinary widening conversions retain their own eligibility.
struct ConditionalDecision {
  virtual ~ConditionalDecision() = default;
  virtual bool sensitive(const nlohmann::json &) const { return true; }
  virtual int input_port() const noexcept { return -1; } // all inputs
  virtual bool preview_quantization(const nlohmann::json &) const { return false; }
};

// Only the first input is a preview image. Other ports can carry parameters.
struct PreviewSink {
  virtual ~PreviewSink() = default;
};

template <class Factory, int Port>
holoflow::core::Registry::SyncPtr decision_input() {
  static_assert(Port >= 0);
  struct Selected final : Factory, ConditionalDecision {
    int input_port() const noexcept override { return Port; }
  };
  return std::make_unique<Selected>();
}

template <class Factory, class Strategy>
holoflow::core::Registry::SyncPtr decision_strategy(Strategy target) {
  struct Selected final : Factory, ConditionalDecision {
    Strategy target_;
    explicit Selected(Strategy value) : target_(value) {}
    bool sensitive(const nlohmann::json &settings) const override {
      return settings.at("strategy").get<Strategy>() == target_;
    }
  };
  return std::make_unique<Selected>(target);
}
} // namespace numpy::detail
