// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>
#include <functional>

namespace fusion_study {
// X[B,32,H,W], eigenvectors[B,32,32] (columns), Qx[W], Qy[H],
// scratch[B,K,H,W], result[B,K,H,W]. Both transforms are unnormalized.
// Strategies 0, 1, 3 project K columns from start in groups of 1, 4, 8.
// Strategy 2 consumes projected F32 [B,K,H,W] instead of X and omits the basis.
// The final output is CF32 or its F32 magnitude.
using PcaChirpLaunch = std::function<void(const void *, const float *, const float2 *,
                                         const float2 *, float2 *, void *)>;
PcaChirpLaunch make_pca_chirp(int batches, int height, int width, int strategy,
                              cudaStream_t stream, int retained = 16, int start = 0,
                              bool magnitude = false);
} // namespace fusion_study
