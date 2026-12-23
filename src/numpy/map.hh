// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "region.hh"

namespace numpy::opt {
TaskPtr make_map(const Region &, std::span<const int> exports, const hc::SyncCreateCtx &);
TaskPtr make_sums(const Region &, std::span<const int> exports, std::span<const int> reductions,
                  const hc::SyncCreateCtx &);
} // namespace numpy::opt
