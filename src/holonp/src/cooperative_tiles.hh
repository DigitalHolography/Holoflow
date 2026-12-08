// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "holonp/cooperative.hh"

namespace holonp::fusion {
core::InferResult                infer_tile(const core::Registry &, std::span<const core::TDesc>,
                                            const nlohmann::json &);
std::unique_ptr<core::ISyncTask> build_tile(const core::Registry &, std::span<const core::TDesc>,
                                            const nlohmann::json &, const core::SyncCreateCtx &);
std::string                      cuda_type(core::DType);
bool                             compact_device(const core::TDesc &);
} // namespace holonp::fusion
