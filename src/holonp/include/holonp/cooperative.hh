// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "holoflow/core/cooperative_fusion.hh"
#include "holoflow/core/registry.hh"

namespace holonp::fusion {
namespace core = holoflow::core;

using core::fusion::ExecutionPath;
using core::fusion::Host;
using core::fusion::ScalarChain;

std::unique_ptr<Host> make_matmul_reduction_host();
// Contiguous array sums combine eight plane accumulators or one warp per row.
std::unique_ptr<Host> make_array_sum_host();

// CUDA wrappers shared by map, reduction and callback implementations.
std::string scalar_definitions(const ScalarChain &);
std::string scalar_expression(const ScalarChain &, std::string input);

class Factory final : public core::ISyncTaskFactory {
public:
  explicit Factory(const core::Registry &registry) : registry_(registry) {}
  core::InferResult infer(std::span<const core::TDesc>, const nlohmann::json &) const override;
  std::unique_ptr<core::ISyncTask> create(std::span<const core::TDesc>, const nlohmann::json &,
                                          const core::SyncCreateCtx &) const override;

private:
  const core::Registry &registry_;
};

std::unique_ptr<core::ISyncTask> make_map(const ScalarChain &, std::span<const int> exports,
                                          const core::SyncCreateCtx &);
std::string                      fft_load_function(const ScalarChain &);
std::unique_ptr<core::ISyncTask> make_fft_pre(const ScalarChain &, const core::SyncCreateCtx &);
std::unique_ptr<core::ISyncTask> make_fft_post(const ScalarChain &, float scale, bool spectrum,
                                               const core::SyncCreateCtx &);
std::unique_ptr<core::ISyncTask> make_sum(const ScalarChain &, int axis,
                                          const core::SyncCreateCtx &);
} // namespace holonp::fusion
