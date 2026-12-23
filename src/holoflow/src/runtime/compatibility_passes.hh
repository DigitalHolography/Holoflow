// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "holoflow/runtime/compiler.hh"
#include <array>

namespace holoflow::runtime::detail {
// Preserve the historical Config fields and ordering for callers that still
// supply their own hooks. None are populated by the NumPy compiler policy.
struct CompatibilityPass {
  const char                              *name;
  const decltype(Compiler::Config::lower_tasks) &apply;
};

inline std::array<CompatibilityPass, 5> compatibility_passes(const Compiler::Config &config) {
  return {{{"Fuse Slope Tasks", config.lower_slope_tasks},
           {"Fuse FFT Tasks", config.lower_tasks},
           {"Specialize Matrix Multiplication", config.lower_matmul_tasks},
           {"Fuse Phase Correction", config.lower_phase_tasks},
           {"Fuse Spatial Flatfield", config.lower_spatial_flatfield_tasks}}};
}
} // namespace holoflow::runtime::detail
