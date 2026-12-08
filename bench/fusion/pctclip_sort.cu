// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "curaii/cuda.hh"
#include <algorithm>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <math_constants.h>

size_t sort_pctclip_samples(void *scratch, size_t bytes, const float *input, float *sorted,
                            int count, cudaStream_t stream) {
  CUDA_CHECK(cub::DeviceRadixSort::SortKeys(scratch, bytes, input, sorted, count, 0, 32, stream));
  return bytes;
}

namespace {
constexpr int threads = 128, items = 16, tile = threads * items;

__global__ void gather_tails(const float *image, const unsigned *indices, float *kept, int plane,
                             int roi, int count, int low_count, int high_count) {
  using Sort = cub::BlockRadixSort<float, threads, items>;
  __shared__ typename Sort::TempStorage storage;
  const int                             begin = blockIdx.x * tile;
  const int                             size  = min(tile, count - begin);
  float                                 keys[items];
  for (int j = 0; j < items; ++j) {
    const int i = begin + j * threads + threadIdx.x;
    keys[j]     = i < count ? image[(i / roi) * plane + indices[i % roi]] : CUDART_INF_F;
  }
  Sort(storage).SortBlockedToStriped(keys);
  // Every global lower-tail key is in its block's lower tail, and likewise
  // for the upper tail. Emit overlapping tails only once on a short block.
  const int retain = min(size, low_count + high_count);
  const int offset = blockIdx.x * min(tile, low_count + high_count);
  for (int j = 0; j < items; ++j) {
    const int rank = j * threads + threadIdx.x;
    if (rank < min(size, low_count))
      kept[offset + rank] = keys[j];
    else if (rank >= size - high_count && rank < size)
      kept[offset + retain - (size - rank)] = keys[j];
  }
}
} // namespace

int pctclip_tail_count(int count, int low_count, int high_count) {
  return (count / tile) * std::min(tile, low_count + high_count) +
         std::min(count % tile, low_count + high_count);
}

void launch_pctclip_tails(const float *image, const unsigned *indices, float *kept, int plane,
                          int roi, int count, int low_count, int high_count, cudaStream_t stream) {
  gather_tails<<<(count - 1) / tile + 1, threads, 0, stream>>>(image, indices, kept, plane, roi,
                                                               count, low_count, high_count);
  CUDA_CHECK(cudaGetLastError());
}
