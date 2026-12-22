// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "curaii/cuda.hh"

#include "../../src/numpy/range.cuh"
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace study::autoscale {
using namespace numpy::extrema;
static __device__ float level(float x, float2 range) {
  if (!isfinite(x) || !(range.y > range.x))
    return 0;
  const float y = (x - range.x) * (255.f / (range.y - range.x));
  return floorf(fminf(255.f, fmaxf(0.f, y)) + 0.5f);
}
constexpr unsigned capacity = 16;
struct Planes {
  const float     *data[capacity]{};
  __device__ float load(unsigned p, size_t i) const { return data[p][i]; }
};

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
  const unsigned p     = blockIdx.y;
  const float2   range = partial ? finish(partial) : bounds;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < pixels; i += gridDim.x * blockDim.x)
    dst[p * pixels + i] = static_cast<T>(level(planes.load(p, i), range));
}

// The grouped download benchmark also uses the unfused two-pass implementation.
static void launch(Planes planes, unsigned count, size_t pixels, float2 *partial, uint8_t *dst,
                   cudaStream_t stream, unsigned blocks = tiles) {
  extrema<<<dim3(tiles, count), 256, 0, stream>>>(planes, pixels, partial);
  CUDA_CHECK(cudaGetLastError());
  scale<<<dim3(blocks, count), 256, 0, stream>>>(planes, pixels, partial, dst, float2{});
  CUDA_CHECK(cudaGetLastError());
}
} // namespace study::autoscale
