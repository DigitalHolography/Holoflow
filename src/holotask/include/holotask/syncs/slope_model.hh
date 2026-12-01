// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "holotask/syncs/shack_hartmann_slopes.hh"
#include "holotask/syncs/zernike_from_slopes.hh"

namespace holotask::syncs {

std::vector<size_t> active_shack_hartmann_samples(const holoflow::core::TDesc      &input,
                                                  const ShackHartmannSlopeSettings &settings);

struct ZernikeFitModel {
  std::vector<size_t> active_samples;
  std::vector<float>  derivatives_transposed;
  std::vector<float>  regularized_gram;
  std::vector<size_t> observable_positions;
  float               radians_per_meter;
};

ZernikeFitModel make_zernike_fit_model(const holoflow::core::TDesc     &input,
                                       const ZernikeFromSlopesSettings &settings);

} // namespace holotask::syncs
