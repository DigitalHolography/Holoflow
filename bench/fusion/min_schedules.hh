// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cuda_runtime_api.h>

namespace min_study {
enum class Schedule { device, segmented, offsets, iterator, adjacent, split };
enum class Type { u8, u16, f32, cf32 };

// Fastest logical dimension first. Contiguous neighbors are collapsed on the host.
struct Index {
  int                     rank{}, extent[3]{}, stride[3]{};
  __host__ __device__ int operator()(int i) const {
    int offset = 0;
    for (int d = 0; d + 1 < rank; ++d) {
      offset += (i % extent[d]) * stride[d];
      i /= extent[d];
    }
    return rank ? offset + i * stride[rank - 1] : 0;
  }
};
struct Geometry {
  Index output, reduced;
  int   outputs{1}, length{1};
};
size_t run(Schedule schedule, Type type, Geometry geometry, const void *input, void *output,
           void *scratch, size_t bytes, cudaStream_t stream);
} // namespace min_study
