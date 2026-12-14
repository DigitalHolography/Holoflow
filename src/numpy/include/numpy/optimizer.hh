// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "holoflow/core/registry.hh"

namespace numpy {
// Extend an existing cooperative compiler without adding a dependency on its implementation.
holoflow::core::Registry::SyncPtr optimizer(const holoflow::core::Registry &,
                                            holoflow::core::Registry::SyncPtr fallback);
} // namespace numpy
