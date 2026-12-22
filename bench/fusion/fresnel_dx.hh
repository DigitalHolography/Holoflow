// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>
#include <functional>

namespace fusion_study {
inline int fresnel_group_size(int depth, int strategy) {
  return strategy == 3 ? depth : strategy == 4 ? 4 : 8;
}
void normalize_fresnel_sum(const float *sum, float *out, int pixels, int depth,
                           cudaStream_t stream);
using FresnelMeanLaunch = std::function<void(const void *, const void *, void *, void *, void *)>;

FresnelMeanLaunch make_fresnel_mean_launch(int depth, int height, int width, int strategy,
                                           bool real_field, cudaStream_t stream);
} // namespace fusion_study
