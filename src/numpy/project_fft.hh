// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>
#include <functional>

namespace numpy::opt {
struct ProjectFFT {
  int   batches, height, width, modes, group;
  int   batch_stride, row_stride, col_stride; // [B,K,32] coefficient strides in floats.
  bool  magnitude;
  float scale = 1.f;
};

// Input [B,32,H*W] U8 and an already offset F32 coefficient pointer.
// Group zero consumes projected [B,K,H,W] F32 with no coefficients.
// Weights are CF32 [W], [H] or one CF32 [H,W] followed by nullptr.
// Scratch and output are [B,K,H,W] CF32, with F32 output for magnitude.
using ProjectFFTLaunch = std::function<void(const void *, const float *, const float2 *,
                                            const float2 *, float2 *, void *)>;
bool             supports_project_fft(const ProjectFFT &plan);
ProjectFFTLaunch make_project_fft(const ProjectFFT &plan, cudaStream_t stream);
} // namespace numpy::opt
