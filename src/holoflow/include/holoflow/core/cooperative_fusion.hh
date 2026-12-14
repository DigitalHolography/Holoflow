// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "holoflow/core/tasks.hh"

namespace holoflow::core::fusion {
// Axis reductions and spatial gathers can independently declare their iteration and arithmetic.
struct BoxFootprint {
  int   axis, radius;
  float weight;
  bool  symmetric; // Otherwise zero outside the input.
};
class Stencil {
public:
  virtual ~Stencil()                                                          = default;
  virtual std::optional<BoxFootprint> footprint(std::span<const TDesc>,
                                                const nlohmann::json &) const = 0;
};

struct AdditiveReduction {
  std::vector<int> axes;
  bool             mean, keepdims;
};
class Reduction {
public:
  virtual ~Reduction()                                              = default;
  virtual AdditiveReduction reduction(const nlohmann::json &) const = 0;
};

// A load stage consumes the preceding value at port zero. A binary stage also
// reads a contiguous trailing-shape operand at the same output coordinate.
struct LoadStage {
  ITaskFactory::ScalarFunction scalar;
  bool                         side_operand;
};
struct ScalarChain {
  TDesc                                     input;
  std::vector<ITaskFactory::ScalarFunction> stages;
  std::optional<TDesc>                      field, side;
  std::vector<LoadStage>                    load;
  std::optional<AdditiveReduction>           reduction;
};

// Each host examines its inferred scalar neighborhood. Exports are indices in
// graph order (including the anchor). An empty reason accepts this signature.
class Host {
public:
  // Both permits a load chain, a store chain, or one on each side.
  enum class Position { First, Last, Both };
  virtual ~Host()                      = default;
  virtual Position    position() const = 0;
  // In addition to its normal position, a host can consume a scalar chain
  // followed by a reduction. The host checks both input layouts in decline().
  virtual bool supports_reduction_epilogue() const { return false; }
  virtual std::string decline(const ScalarChain &, const TDesc &anchor_input,
                              const nlohmann::json &anchor, std::span<const int> exports) const = 0;
  virtual std::unique_ptr<ISyncTask> build(const ScalarChain &, const nlohmann::json &anchor,
                                           std::span<const int> exports,
                                           const SyncCreateCtx &) const                         = 0;
};

// Set during construction, before graph recording. The resident study reads it
// directly from the task it will time.
class ExecutionPath {
public:
  virtual ~ExecutionPath()                        = default;
  virtual std::string_view execution_path() const = 0;
};

} // namespace holoflow::core::fusion
