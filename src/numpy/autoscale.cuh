// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "curaii/cuda.hh"
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace numpy::autoscale {
constexpr unsigned capacity = 16;
constexpr unsigned tiles    = 128;
struct Planes {
  const float *data[capacity]{};
  const float *divisors[capacity]{};

  __device__ float load(unsigned p, size_t i) const {
    const float x = data[p][i];
    if (!divisors[p])
      return x;
    const float d = divisors[p][i];
    return d == 0.f ? 0.f : x / d;
  }
};

static __device__ float2 merge(float2 a, float2 b) { return {fminf(a.x, b.x), fmaxf(a.y, b.y)}; }

static __device__ float2 reduce_warp(float2 v) {
  for (int d = 16; d; d >>= 1)
    v = merge(v, {__shfl_down_sync(0xffffffff, v.x, d), __shfl_down_sync(0xffffffff, v.y, d)});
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

static __device__ float level(float x, float2 range) {
  if (!isfinite(x) || !(range.y > range.x))
    return 0;
  const float scale = 255.f / (range.y - range.x);
  float y = (x - range.x) * scale;
  if (!isfinite(scale) || scale == 0.f)
    y = float((double(x) - range.x) * 255. / (double(range.y) - range.x));
  return floorf(fminf(255.f, fmaxf(0.f, y)) + 0.5f);
}

static __global__ void extrema(Planes planes, size_t pixels, float2 *partial) {
  float2 v{CUDART_INF_F, -CUDART_INF_F};
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < pixels; i += gridDim.x * blockDim.x) {
    const float x = planes.load(blockIdx.y, i);
    if (isfinite(x))
      v = merge(v, {x, x});
  }
  publish(v, partial);
}

template <typename T>
static __global__ void scale(Planes planes, size_t pixels, const float2 *partial, T *dst,
                             float2 bounds) {
  const unsigned p = blockIdx.y;
  const float2 range = partial ? finish(partial) : bounds;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < pixels; i += gridDim.x * blockDim.x)
    dst[p * pixels + i] = static_cast<T>(level(planes.load(p, i), range));
}

// Keep computed values across the grid barrier when the entire group fits on the GPU.
constexpr unsigned samples = 8;
static __global__ void fused(Planes planes, size_t pixels, float2 *partial, uint8_t *dst) {
  const unsigned p = blockIdx.y, first = blockIdx.x * blockDim.x + threadIdx.x;
  float values[samples];
  float2 v{CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
  for (unsigned k = 0; k < samples; ++k) {
    const unsigned i = first + k * tiles * 256;
    const float x = i < pixels ? planes.load(p, i) : CUDART_INF_F;
    values[k] = x;
    if (isfinite(x))
      v = merge(v, {x, x});
  }
  publish(v, partial);
  cooperative_groups::this_grid().sync();
  const float2 range = finish(partial);
#pragma unroll
  for (unsigned k = 0; k < samples; ++k) {
    const unsigned i = first + k * tiles * 256;
    if (i < pixels)
      dst[p * pixels + i] = static_cast<uint8_t>(level(values[k], range));
  }
}

static bool fits(unsigned count, size_t pixels) {
  if (pixels > tiles * 256 * samples)
    return false;
  int device, supported, sms, blocks;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device));
  if (!supported)
    return false;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fused, 256, 0));
  return tiles * count <= static_cast<unsigned>(sms * blocks);
}

static void launch(Planes planes, unsigned count, size_t pixels, float2 *partial, uint8_t *dst,
                   cudaStream_t stream, unsigned blocks = tiles, bool single = false) {
  if (single) {
    void *args[] = {&planes, &pixels, &partial, &dst};
    CUDA_CHECK(cudaLaunchCooperativeKernel(fused, dim3(tiles, count), 256, args, 0, stream));
    return;
  }
  extrema<<<dim3(tiles, count), 256, 0, stream>>>(planes, pixels, partial);
  CUDA_CHECK(cudaGetLastError());
  scale<<<dim3(blocks, count), 256, 0, stream>>>(planes, pixels, partial, dst, float2{});
  CUDA_CHECK(cudaGetLastError());
}
} // namespace numpy::autoscale
