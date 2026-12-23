// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "pca_chirp_dx.hh"
#include "../../src/numpy/project_fft.hh"

#include <stdexcept>

namespace fusion_study {
PcaChirpLaunch make_pca_chirp(int batches, int height, int width, int strategy,
                              cudaStream_t stream, int retained, int start, bool magnitude) {
  constexpr int groups[] = {1, 4, 0, 8};
  if (strategy < 0 || strategy > 3 || start < 0 || start >= 32 || retained < 1 ||
      retained > 32 - start)
    throw std::invalid_argument("Invalid PCA chirp range or strategy");
  auto launch = numpy::opt::make_project_fft(
      {batches, height, width, retained, groups[strategy], 32 * 32, 1, 32, magnitude}, stream);
  return [=](const void *x, const float *basis, const float2 *qx, const float2 *qy,
             float2 *tmp, void *out) {
    launch(x, basis ? basis + start : nullptr, qx, qy, tmp, out);
  };
}
} // namespace fusion_study
