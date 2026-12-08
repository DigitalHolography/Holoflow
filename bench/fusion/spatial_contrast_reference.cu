// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
// Direct kernels from 3d87195eb124, spatial_contrast.cu. Benchmark-only U8 entry point.
#include <cstdint>
#include <cuda_runtime.h>

namespace {
template <typename InT>
__global__ void horizontal_sums_kernel(const InT *__restrict__ input, float2 *__restrict__ sums,
                                       int width, int height, int window_size,
                                       int64_t total_elements) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elements) {
    return;
  }

  const int64_t plane_size   = static_cast<int64_t>(width) * height;
  const int64_t plane_offset = (idx / plane_size) * plane_size;
  const int64_t pixel_idx    = idx - plane_offset;
  const int     y            = static_cast<int>(pixel_idx / width);
  const int     x            = static_cast<int>(pixel_idx % width);
  const int     radius       = window_size / 2;
  const int     x_begin      = x > radius ? x - radius : 0;
  const int     x_end        = (x + radius < width) ? x + radius : width - 1;

  float         sum         = 0.0F;
  float         squared_sum = 0.0F;
  const int64_t row_offset  = plane_offset + static_cast<int64_t>(y) * width;
  for (int sample_x = x_begin; sample_x <= x_end; ++sample_x) {
    const float value = static_cast<float>(input[row_offset + sample_x]);
    sum += value;
    squared_sum += value * value;
  }

  sums[idx] = make_float2(sum, squared_sum);
}

__global__ void contrast_from_sums_kernel(const float2 *__restrict__ horizontal_sums,
                                          float *__restrict__ output, int width, int height,
                                          int window_size, int temporal_window_size,
                                          int64_t output_elements) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= output_elements) {
    return;
  }

  const int64_t plane_size   = static_cast<int64_t>(width) * height;
  const int64_t plane_offset = (idx / plane_size) * plane_size;
  const int64_t pixel_idx    = idx - plane_offset;
  const int     y            = static_cast<int>(pixel_idx / width);
  const int     x            = static_cast<int>(pixel_idx % width);
  const int     radius       = window_size / 2;
  const int     y_begin      = y > radius ? y - radius : 0;
  const int     y_end        = (y + radius < height) ? y + radius : height - 1;
  const int     x_begin      = x > radius ? x - radius : 0;
  const int     x_end        = (x + radius < width) ? x + radius : width - 1;

  float sum         = 0.0F;
  float squared_sum = 0.0F;
  for (int time = 0; time < temporal_window_size; ++time) {
    const int64_t time_offset = static_cast<int64_t>(time) * plane_size;
    for (int sample_y = y_begin; sample_y <= y_end; ++sample_y) {
      const float2 row_sum =
          horizontal_sums[plane_offset + time_offset + static_cast<int64_t>(sample_y) * width + x];
      sum += row_sum.x;
      squared_sum += row_sum.y;
    }
  }

  const int64_t sample_count =
      static_cast<int64_t>(temporal_window_size) * (x_end - x_begin + 1) * (y_end - y_begin + 1);
  const float mean     = sum / static_cast<float>(sample_count);
  const float variance = fmaxf(squared_sum / static_cast<float>(sample_count) - mean * mean, 0.0F);
  output[idx]          = mean > 0.0F ? sqrtf(variance) / mean : 0.0F;
}

} // namespace

void launch_direct_contrast(const void *input, void *sums, void *output, int w, int h, int depth,
                            int size, cudaStream_t stream) {
  const int64_t pixels = int64_t(w) * h;
  horizontal_sums_kernel<<<unsigned((pixels * depth + 255) / 256), 256, 0, stream>>>(
      static_cast<const uint8_t *>(input), static_cast<float2 *>(sums), w, h, size, pixels * depth);
  contrast_from_sums_kernel<<<unsigned((pixels + 255) / 256), 256, 0, stream>>>(
      static_cast<const float2 *>(sums), static_cast<float *>(output), w, h, size, depth, pixels);
}
