// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef __CUDACC__
#include <math_constants.h>
#endif

// Share the block reduction in the native and NVRTC kernels.
namespace numpy::extrema {
constexpr unsigned tiles = 128;
constexpr unsigned grid_threads = tiles * 256;
constexpr unsigned max_samples = grid_threads * 8;
#ifdef __CUDACC__
#define NUMPY_RANGE_FUNCTIONS(...) __VA_ARGS__
#else
#define NUMPY_RANGE_FUNCTIONS(...) inline constexpr const char *range_source = #__VA_ARGS__;
#endif
// clang-format off
NUMPY_RANGE_FUNCTIONS(
// Both extrema reduce the same masked samples, so a NaN invalidates both.
static __device__ float2 merge(float2 a, float2 b) {
  if (isnan(a.x) || isnan(b.x))
    return {CUDART_NAN_F, CUDART_NAN_F};
  return {fminf(a.x, b.x), fmaxf(a.y, b.y)};
}

static __device__ float2 reduce_warp(float2 v) {
  if (__any_sync(0xffffffff, isnan(v.x)))
    return {CUDART_NAN_F, CUDART_NAN_F};
  for (int d = 16; d; d >>= 1) {
    v.x = fminf(v.x, __shfl_down_sync(0xffffffff, v.x, d));
    v.y = fmaxf(v.y, __shfl_down_sync(0xffffffff, v.y, d));
  }
  return v;
}

static __device__ void publish(float2 v, float2 *partial) {
  __shared__ float2 warps[8];
  v = reduce_warp(v);
  if (threadIdx.x % 32 == 0)
    warps[threadIdx.x / 32] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    v = reduce_warp(threadIdx.x < 8 ? warps[threadIdx.x] : float2{CUDART_INF_F, -CUDART_INF_F});
    if (threadIdx.x == 0)
      partial[blockIdx.y * tiles + blockIdx.x] = v;
  }
}

// Recompute the final range in each block to avoid a separate reduction launch.
static __device__ float2 finish(const float2 *partial) {
  __shared__ float2 range;
  const unsigned    p = blockIdx.y;
  if (threadIdx.x < 32) {
    float2 v = partial[p * tiles + threadIdx.x];
    for (unsigned i = 32; i < tiles; i += 32)
      v = merge(v, partial[p * tiles + i + threadIdx.x]);
    v = reduce_warp(v);
    if (threadIdx.x == 0)
      range = v;
  }
  __syncthreads();
  return range;
}
)
// clang-format on
#undef NUMPY_RANGE_FUNCTIONS
} // namespace numpy::extrema
