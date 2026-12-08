// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "curaii/cuda.hh"
#include <cub/device/device_reduce.cuh>
#include <cuda/iterator>
#include <cuda/std/tuple>
#include <limits>

namespace {
struct Stats {
  float min, max, sum;
};

struct Transform {
  __host__ __device__ Stats operator()(float x) const { return {x, x, x}; }
};

struct Reduce {
  __host__ __device__ Stats operator()(Stats a, Stats b) const {
    return {fminf(a.min, b.min), fmaxf(a.max, b.max), a.sum + b.sum};
  }
};

struct Finalize {
  float               inv_n;
  __host__ __device__ cuda::std::tuple<float, float, float> operator()(Stats s) const {
    return {s.min, s.max, s.sum * inv_n};
  }
};
} // namespace

size_t reduce_min_max_mean(void *scratch, size_t bytes, const float *input, float *minimum,
                           float *maximum, float *mean, size_t count, cudaStream_t stream) {
  constexpr auto inf = std::numeric_limits<float>::infinity();
  // Store directly into the three independently observable graph outputs.
  auto output = cuda::make_transform_output_iterator(
      cuda::make_zip_iterator(minimum, maximum, mean), Finalize{1.0f / static_cast<float>(count)});
  CUDA_CHECK(cub::DeviceReduce::TransformReduce(scratch, bytes, input, output, count, Reduce{},
                                                Transform{}, Stats{inf, -inf, 0.0f}, stream));
  return bytes;
}
