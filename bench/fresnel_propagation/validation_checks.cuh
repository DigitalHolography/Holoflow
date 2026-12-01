// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "kernels.cuh"

#include <cub/block/block_reduce.cuh>

namespace {
constexpr int validation_threads = 256;
constexpr int validation_blocks  = 128;

struct ValidationError {
  double error = 0, energy = 0;
  int    nonfinite = 0, nonfinite_reference = 0;

  double relative() const {
    if (nonfinite || nonfinite_reference)
      return INFINITY;
    return energy > 0 ? std::sqrt(error / energy) : (error == 0 ? 0 : INFINITY);
  }
};

struct AddValidationErrors {
  __device__ ValidationError operator()(ValidationError a, ValidationError b) const {
    return {a.error + b.error, a.energy + b.energy, a.nonfinite + b.nonfinite,
            a.nonfinite_reference + b.nonfinite_reference};
  }
};

__device__ float2 validation_value(float2 value) { return value; }

__device__ float2 validation_value(HalfComplex value) {
  return make_float2(__half2float(value.real), __half2float(value.imag));
}

template <typename T>
__global__ void compare_validation_values(const T *actual, const float2 *reference, int count,
                                          ValidationError *partials) {
  using Reduce = cub::BlockReduce<ValidationError, validation_threads>;
  __shared__ typename Reduce::TempStorage storage;
  ValidationError                         local;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const auto expected = reference[i];
    if (!isfinite(expected.x) || !isfinite(expected.y)) {
      ++local.nonfinite_reference;
      continue;
    }
    local.energy += double(expected.x) * expected.x + double(expected.y) * expected.y;
    const auto value = validation_value(actual[i]);
    if (!isfinite(value.x) || !isfinite(value.y)) {
      ++local.nonfinite;
      continue;
    }
    const double r = double(value.x) - expected.x, im = double(value.y) - expected.y;
    local.error += r * r + im * im;
  }
  const auto total = Reduce(storage).Reduce(local, AddValidationErrors{});
  if (threadIdx.x == 0)
    partials[blockIdx.x] = total;
}

__global__ void compare_validation_bits(const unsigned char *actual, const unsigned char *expected,
                                        size_t bytes, unsigned int flag, unsigned int *failures) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes; i += gridDim.x * blockDim.x) {
    if (actual[i] != expected[i]) {
      atomicOr(failures, flag);
      return;
    }
  }
}

class DeviceValidation {
public:
  enum Mismatch : unsigned int {
    FusedOutput  = 1u,
    ReplayOutput = 2u,
    HalfInput    = 4u,
    RealInput    = 8u,
  };

  explicit DeviceValidation(cudaStream_t stream) : stream_(stream) {}

  template <typename T> void compare(const T *actual, const float2 *reference, int count) {
    compare_validation_values<<<validation_blocks, validation_threads, 0, stream_>>>(
        actual, reference, count, partials_.get());
    CUDA_CHECK(cudaGetLastError());
  }

  void reset_mismatches() {
    CUDA_CHECK(cudaMemsetAsync(failures_.get(), 0, sizeof(unsigned int), stream_));
  }

  void compare_bits(const void *actual, const void *expected, size_t bytes, Mismatch flag) {
    compare_validation_bits<<<validation_blocks, validation_threads, 0, stream_>>>(
        static_cast<const unsigned char *>(actual), static_cast<const unsigned char *>(expected),
        bytes, flag, failures_.get());
    CUDA_CHECK(cudaGetLastError());
  }

  ValidationError read_error() {
    std::array<ValidationError, validation_blocks> partials;
    CUDA_CHECK(cudaMemcpyAsync(partials.data(), partials_.get(), sizeof(partials),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    ValidationError total;
    for (const auto &partial : partials) {
      total.error += partial.error;
      total.energy += partial.energy;
      total.nonfinite += partial.nonfinite;
      total.nonfinite_reference += partial.nonfinite_reference;
    }
    return total;
  }

  unsigned int read_mismatches() {
    unsigned int flags{};
    CUDA_CHECK(
        cudaMemcpyAsync(&flags, failures_.get(), sizeof(flags), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return flags;
  }

private:
  cudaStream_t                               stream_;
  curaii::unique_device_ptr<ValidationError> partials_ =
      curaii::make_unique_device_ptr<ValidationError>(validation_blocks);
  curaii::unique_device_ptr<unsigned int> failures_ =
      curaii::make_unique_device_ptr<unsigned int>(1);
};
} // namespace
