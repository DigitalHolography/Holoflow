// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "holoflow/core/cooperative_fusion.hh"

namespace holoflow::core::fusion::detail {
// A transform primitive owns its normalization arithmetic. A host that
// accepts an externally computed scale can preserve the primitive's rounding.
struct ScaledTransform {
  virtual ~ScaledTransform() = default;
  virtual std::unique_ptr<ISyncTask> build_scaled(const ScalarChain &, const nlohmann::json &,
                                                 std::span<const int>, const SyncCreateCtx &,
                                                 float scale) const = 0;
};
} // namespace holoflow::core::fusion::detail
