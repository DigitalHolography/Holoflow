// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "fft_fusion.hh"
#include "holotask/syncs/filter2d.hh"
#include "holotask/syncs/flatfield.hh"
#include "holotask/syncs/matmul_lowering.hh"
#include "holotask/syncs/pca.hh"
#include "holotask/syncs/shack_hartmann_slopes.hh"
#include "holotask/syncs/zernike_from_slopes.hh"
#include "phase_fusion.hh"
#include "slope_fusion.hh"
#include "spatial_flatfield_fusion.hh"

// Regression fixtures explicitly traced under _legacy_operations retain
// their old comparison points without installing them for ordinary graphs.
namespace holoflow::python::legacy {
inline void register_factories(core::Registry &registry) {
  using namespace holotask::syncs;
  registry.register_sync("FusedSpatialFlatfield", std::make_unique<FusedSpatialFlatfieldFactory>());
  registry.register_sync("FusedPhaseCorrection", std::make_unique<FusedPhaseCorrectionFactory>());
  registry.register_sync("FusedFFT2", std::make_unique<FusedFft2Factory>(registry));
  registry.register_sync("FusedMatmul", std::make_unique<FusedMatmulFactory>());
  registry.register_sync("FusedFilter2D", std::make_unique<Filter2DFactory>(true));
  registry.register_sync("FusedShackHartmannSlopes", std::make_unique<ShackHartmannSlopesFactory>());
  registry.register_sync("FusedZernikeFromSlopes", std::make_unique<ZernikeFromSlopesFactory>());
}

inline void configure(runtime::Compiler::Config &config, bool fusion, bool specialized_fft) {
  if (specialized_fft)
    config.lower_tasks = fusion ? lower_specialized_fft_tasks : lower_fft_tasks;
  config.lower_matmul_tasks            = holotask::syncs::lower_matmul_tasks;
  config.lower_phase_tasks             = lower_phase_tasks;
  config.lower_spatial_flatfield_tasks = lower_spatial_flatfield_tasks;
  config.lower_slope_tasks             = lower_slope_tasks;
}
} // namespace holoflow::python::legacy
