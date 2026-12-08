// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "curaii/cuda.hh"
#include <cub/device/device_reduce.cuh>
#include <cuda/functional>
#include <thrust/iterator/transform_iterator.h>

namespace {
struct Abs {
  __host__ __device__ float operator()(float x) const { return fabsf(x); }
};
struct Fmax {
  __host__ __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};
} // namespace

size_t reduce_abs_max(void *scratch, size_t bytes, const float *input, float *output, size_t count,
                      bool use_iterator, bool use_fmax, cudaStream_t stream) {
  if (use_fmax) {
    CUDA_CHECK(cub::DeviceReduce::TransformReduce(scratch, bytes, input, output, count, Fmax{},
                                                  Abs{}, 0.0f, stream));
  } else if (use_iterator) {
    auto magnitudes = thrust::make_transform_iterator(input, Abs{});
    CUDA_CHECK(cub::DeviceReduce::Max(scratch, bytes, magnitudes, output, count, stream));
  } else {
    CUDA_CHECK(cub::DeviceReduce::TransformReduce(scratch, bytes, input, output, count,
                                                  cuda::maximum<>{}, Abs{}, 0.0f, stream));
  }
  return bytes;
}
