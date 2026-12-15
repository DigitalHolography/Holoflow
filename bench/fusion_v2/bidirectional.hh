// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>
#include <functional>

namespace fusion_study::doppler {
constexpr int H = 320, W = 512, P = H * W;
struct Resources {
  int threads, registers, local, shared;
};
struct Dx {
  Resources                                                       row, column;
  std::function<void(const void *, const void *, void *, void *)> launch;
};

Dx   prepare_dx(bool paired, bool parallel, int group, int maps, cudaStream_t stream);
void convert(const void *in, void *out, cudaStream_t stream);
void chirp(const void *in, const void *lens, void *out, bool dual, cudaStream_t stream);
void reduce(const void *in, void *out, bool power, int maps, cudaStream_t stream);
void cast(const void *sums, void *out, int maps, cudaStream_t stream);
} // namespace fusion_study::doppler
