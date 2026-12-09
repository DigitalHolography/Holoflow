// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "holotask/syncs/registration.hh"

#include <cub/cub.cuh>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "bug.hh"
#include "curaii/cuda.hh"
#include "curaii/cufft.hh"
#include "logger.hh"
#include "syncs/phase_correlation.cuh"

template <typename T> using DevPtr  = curaii::unique_device_ptr<T>;
template <typename T> using HostPtr = curaii::unique_host_ptr<T>;

using curaii::make_unique_device_ptr;

namespace holotask::syncs {

namespace {

struct RegistrationEstimate {
  float shift_x;
  float shift_y;
  float rotation_degrees;
  float rotation_score;
  float psr;
  int   accepted;
};

struct RegistrationTelemetry {
  HostPtr<RegistrationEstimate> estimate;
  cudaEvent_t                   ready = nullptr;
  size_t                        frame_index{};
  bool                          pending = false;
};

inline constexpr int   kRotationCandidateCount = 41;

template <typename T>
size_t reserve_buffer_region(size_t &size, size_t count, size_t alignment = alignof(T)) {
  const auto remainder = size % alignment;
  const auto padding   = remainder == 0 ? 0 : alignment - remainder;
  if (size > std::numeric_limits<size_t>::max() - padding)
    throw std::length_error("registration workspace size overflow");
  size += padding;
  const auto offset = size;
  if (count > (std::numeric_limits<size_t>::max() - size) / sizeof(T))
    throw std::length_error("registration workspace size overflow");
  size += count * sizeof(T);
  return offset;
}

struct RegistrationDeviceBufferLayout {
  size_t frequency1;
  size_t frequency2;
  size_t max_index;
  size_t mean_centered;
  size_t xcorr;
  size_t sum;
  size_t max_value;
  size_t psr_stats;
  size_t rotated;
  size_t reference_magnitude;
  size_t current_magnitude;
  size_t rotation_scores;
  size_t select_count;
  size_t estimate;
  size_t select_roi;
  size_t amax_temp;
  size_t total_bytes;

  RegistrationDeviceBufferLayout(size_t pixels, size_t frequency_size, size_t amax_temp_bytes) {
    // Keep higher-alignment regions first; reserve_buffer_region aligns every typed view.
    size_t size         = 0;
    frequency1          = reserve_buffer_region<cuFloatComplex>(size, frequency_size);
    frequency2          = reserve_buffer_region<cuFloatComplex>(size, frequency_size);
    max_index           = reserve_buffer_region<int64_t>(size, 1);
    mean_centered       = reserve_buffer_region<float>(size, pixels);
    xcorr               = reserve_buffer_region<float>(size, pixels);
    sum                 = reserve_buffer_region<float>(size, 1);
    max_value           = reserve_buffer_region<float>(size, 1);
    psr_stats           = reserve_buffer_region<float>(size, 2);
    rotated             = reserve_buffer_region<float>(size, pixels);
    reference_magnitude = reserve_buffer_region<float>(size, pixels);
    current_magnitude   = reserve_buffer_region<float>(size, pixels);
    rotation_scores     = reserve_buffer_region<float>(size, kRotationCandidateCount);
    select_count        = reserve_buffer_region<int>(size, 1);
    estimate            = reserve_buffer_region<RegistrationEstimate>(size, 1);
    select_roi          = reserve_buffer_region<uint8_t>(size, pixels);
    amax_temp   = reserve_buffer_region<uint8_t>(size, amax_temp_bytes, alignof(std::max_align_t));
    total_bytes = size;
  }
};

struct RegistrationDeviceBuffers {
  RegistrationDeviceBuffers(size_t pixels, size_t frequency_size, size_t amax_temp_bytes)
      : layout(pixels, frequency_size, amax_temp_bytes),
        storage(make_unique_device_ptr<uint8_t>(layout.total_bytes)) {
    auto *base          = storage.get();
    frequency1          = reinterpret_cast<cuFloatComplex *>(base + layout.frequency1);
    frequency2          = reinterpret_cast<cuFloatComplex *>(base + layout.frequency2);
    max_index           = reinterpret_cast<int64_t *>(base + layout.max_index);
    mean_centered       = reinterpret_cast<float *>(base + layout.mean_centered);
    xcorr               = reinterpret_cast<float *>(base + layout.xcorr);
    sum                 = reinterpret_cast<float *>(base + layout.sum);
    max_value           = reinterpret_cast<float *>(base + layout.max_value);
    select_count        = reinterpret_cast<int *>(base + layout.select_count);
    select_roi          = base + layout.select_roi;
    psr_stats           = reinterpret_cast<float *>(base + layout.psr_stats);
    estimate            = reinterpret_cast<RegistrationEstimate *>(base + layout.estimate);
    rotated             = reinterpret_cast<float *>(base + layout.rotated);
    reference_magnitude = reinterpret_cast<float *>(base + layout.reference_magnitude);
    current_magnitude   = reinterpret_cast<float *>(base + layout.current_magnitude);
    rotation_scores     = reinterpret_cast<float *>(base + layout.rotation_scores);
    amax_temp           = base + layout.amax_temp;
  }

  RegistrationDeviceBufferLayout layout;
  DevPtr<uint8_t>                storage;
  cuFloatComplex                *frequency1          = nullptr;
  cuFloatComplex                *frequency2          = nullptr;
  int64_t                       *max_index           = nullptr;
  float                         *mean_centered       = nullptr;
  float                         *xcorr               = nullptr;
  float                         *sum                 = nullptr;
  float                         *max_value           = nullptr;
  float                         *psr_stats           = nullptr;
  float                         *rotated             = nullptr;
  float                         *reference_magnitude = nullptr;
  float                         *current_magnitude   = nullptr;
  float                         *rotation_scores     = nullptr;
  int                           *select_count        = nullptr;
  RegistrationEstimate          *estimate            = nullptr;
  uint8_t                       *select_roi          = nullptr;
  uint8_t                       *amax_temp           = nullptr;
};

size_t query_amax_temp_bytes(size_t pixels, cudaStream_t stream) {
  size_t bytes = 0;
  CUDA_CHECK(cub::DeviceReduce::ArgMax(nullptr, bytes, static_cast<float *>(nullptr),
                                       static_cast<float *>(nullptr),
                                       static_cast<int64_t *>(nullptr), pixels, stream));
  return bytes;
}

inline constexpr float kRotationStepDegrees    = 0.25f;
inline constexpr int   kPsrPeakExclusionRadius = 5;
inline constexpr int   kPsrPeakExclusionSize   = 2 * kPsrPeakExclusionRadius + 1;
// Real recordings have a much flatter Fourier-magnitude correlation than the
// synthetic registration fixtures. Translation PSR and motion bounds remain
// the primary rejection criteria; this threshold only rejects unusable angular
// estimates.
// Rotation is more sensitive to weak spectral structure than translation. Keep
// accepting frames whose translation is reliable, but only apply a rotation
// when the angular correlation itself is strong enough to justify interpolation.
inline constexpr float kMinimumRotationApplicationScore = 0.10f;

__global__ void spectrum_magnitude_kernel(float *magnitude, const cuFloatComplex *frequency,
                                          int frequency_width, int width, int height) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= width * height)
    return;

  const int  x         = idx % width;
  const int  y         = idx / width;
  const int  kx        = x - width / 2;
  const int  ky        = y - height / 2;
  const int  source_kx = kx >= 0 ? kx : -kx;
  const int  source_ky = kx >= 0 ? ky : -ky;
  const int  source_y  = source_ky >= 0 ? source_ky : source_ky + height;
  const auto value     = frequency[source_y * frequency_width + source_kx];
  magnitude[idx]       = log1pf(sqrtf(value.x * value.x + value.y * value.y));
}

__global__ void rotation_scores_kernel(float *scores, const float *current, const float *reference,
                                       int width, int height) {
  __shared__ float sum_reference[256];
  __shared__ float sum_current[256];
  __shared__ float sum_reference_sq[256];
  __shared__ float sum_current_sq[256];
  __shared__ float sum_product[256];
  __shared__ int   sample_count[256];

  const int   candidate = blockIdx.x;
  const float degrees =
      (static_cast<float>(candidate) - 0.5f * (kRotationCandidateCount - 1)) * kRotationStepDegrees;
  const float radians = degrees * (CUDART_PI_F / 180.0f);
  const float cosine  = cosf(radians);
  const float sine    = sinf(radians);
  // The shifted spectrum has DC at the integer half-size. Rotate in cycles/pixel:
  // a frequency bin spans 1/width horizontally and 1/height vertically.
  const float     cx     = static_cast<float>(width / 2);
  const float     cy     = static_cast<float>(height / 2);
  constexpr float min_r2 = 0.01f;
  constexpr float max_r2 = 0.20f;

  float         sr            = 0.0f;
  float         sc            = 0.0f;
  float         srr           = 0.0f;
  float         scc           = 0.0f;
  float         src           = 0.0f;
  int           count         = 0;
  constexpr int sample_stride = 4;
  const int     sample_width  = (width + sample_stride - 1) / sample_stride;
  const int     sample_height = (height + sample_stride - 1) / sample_stride;
  for (int sample = threadIdx.x; sample < sample_width * sample_height; sample += blockDim.x) {
    const int   x   = (sample % sample_width) * sample_stride;
    const int   y   = (sample / sample_width) * sample_stride;
    const int   idx = y * width + x;
    const float dx  = (static_cast<float>(x) - cx) / width;
    const float dy  = (static_cast<float>(y) - cy) / height;
    const float r2  = dx * dx + dy * dy;
    if (r2 < min_r2 || r2 > max_r2)
      continue;

    const float sx = cx + width * (cosine * dx - sine * dy);
    const float sy = cy + height * (sine * dx + cosine * dy);
    const int   x0 = static_cast<int>(floorf(sx));
    const int   y0 = static_cast<int>(floorf(sy));
    if (x0 < 0 || x0 + 1 >= width || y0 < 0 || y0 + 1 >= height)
      continue;
    const float fx  = sx - static_cast<float>(x0);
    const float fy  = sy - static_cast<float>(y0);
    const float c00 = current[y0 * width + x0];
    const float c10 = current[y0 * width + x0 + 1];
    const float c01 = current[(y0 + 1) * width + x0];
    const float c11 = current[(y0 + 1) * width + x0 + 1];
    const float cv  = (1.0f - fx) * (1.0f - fy) * c00 + fx * (1.0f - fy) * c10 +
                      (1.0f - fx) * fy * c01 + fx * fy * c11;
    const float rv  = reference[idx];
    sr += rv;
    sc += cv;
    srr += rv * rv;
    scc += cv * cv;
    src += rv * cv;
    ++count;
  }

  sum_reference[threadIdx.x]    = sr;
  sum_current[threadIdx.x]      = sc;
  sum_reference_sq[threadIdx.x] = srr;
  sum_current_sq[threadIdx.x]   = scc;
  sum_product[threadIdx.x]      = src;
  sample_count[threadIdx.x]     = count;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sum_reference[threadIdx.x] += sum_reference[threadIdx.x + stride];
      sum_current[threadIdx.x] += sum_current[threadIdx.x + stride];
      sum_reference_sq[threadIdx.x] += sum_reference_sq[threadIdx.x + stride];
      sum_current_sq[threadIdx.x] += sum_current_sq[threadIdx.x + stride];
      sum_product[threadIdx.x] += sum_product[threadIdx.x + stride];
      sample_count[threadIdx.x] += sample_count[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float n         = static_cast<float>(sample_count[0]);
    const float numerator = n * sum_product[0] - sum_reference[0] * sum_current[0];
    const float denominator =
        sqrtf(fmaxf(0.0f, n * sum_reference_sq[0] - sum_reference[0] * sum_reference[0]) *
              fmaxf(0.0f, n * sum_current_sq[0] - sum_current[0] * sum_current[0]));
    scores[candidate] = denominator > 1e-12f ? numerator / denominator : -1.0f;
  }
}

__global__ void finalize_rotation_kernel(RegistrationEstimate *estimate, const float *scores) {
  if (blockIdx.x != 0 || threadIdx.x != 0)
    return;
  int best = 0;
  for (int i = 1; i < kRotationCandidateCount; ++i) {
    if (scores[i] > scores[best])
      best = i;
  }
  constexpr int zero_rotation = (kRotationCandidateCount - 1) / 2;
  // FFT magnitudes can have a broad angular maximum. Do not introduce a small,
  // interpolating rotation unless it improves the zero-rotation hypothesis by
  // a meaningful margin.
  if (!isfinite(scores[best]) || scores[best] < kMinimumRotationApplicationScore ||
      scores[best] - scores[zero_rotation] < 0.01f) {
    estimate->rotation_degrees = 0.0f;
    estimate->rotation_score   = scores[zero_rotation];
    return;
  }
  float offset = 0.0f;
  if (best > 0 && best + 1 < kRotationCandidateCount) {
    const float lower       = scores[best - 1];
    const float center      = scores[best];
    const float upper       = scores[best + 1];
    const float denominator = lower - 2.0f * center + upper;
    // Skip sub-step interpolation when the peak is too flat for a stable fit.
    if (isfinite(denominator) && fabsf(denominator) > 1e-12f)
      offset = fminf(0.5f, fmaxf(-0.5f, 0.5f * (lower - upper) / denominator));
  }
  estimate->rotation_degrees =
      (static_cast<float>(best) + offset - 0.5f * (kRotationCandidateCount - 1)) *
      kRotationStepDegrees;
  estimate->rotation_score = scores[best];
}

__global__ void rotate_image_kernel(float *output, const float *input,
                                    const RegistrationEstimate *estimate, int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;
  const float radians = estimate->rotation_degrees * (CUDART_PI_F / 180.0f);
  const float cosine  = cosf(radians);
  const float sine    = sinf(radians);
  const float cx      = 0.5f * static_cast<float>(width - 1);
  const float cy      = 0.5f * static_cast<float>(height - 1);
  const float dx      = static_cast<float>(x) - cx;
  const float dy      = static_cast<float>(y) - cy;
  const float sx      = cx + cosine * dx - sine * dy;
  const float sy      = cy + sine * dx + cosine * dy;
  const int   x0      = static_cast<int>(floorf(sx));
  const int   y0      = static_cast<int>(floorf(sy));
  if (x0 < 0 || x0 + 1 >= width || y0 < 0 || y0 + 1 >= height) {
    output[y * width + x] = 0.0f;
    return;
  }
  const float fx        = sx - static_cast<float>(x0);
  const float fy        = sy - static_cast<float>(y0);
  const float top    = (1.0f - fx) * input[y0 * width + x0] + fx * input[y0 * width + x0 + 1];
  const float bottom = (1.0f - fx) * input[(y0 + 1) * width + x0] +
                       fx * input[(y0 + 1) * width + x0 + 1];
  output[y * width + x] = (1.0f - fy) * top + fy * bottom;
}

__global__ void phase_cross_power_kernel(cuFloatComplex *current, const cuFloatComplex *reference,
                                         int frequency_width, int width, int height, int size) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= size)
    return;

  const int   kx                = idx % frequency_width;
  const int   row               = idx / frequency_width;
  const int   ky                = row <= height / 2 ? row : row - height;
  const float nx                = 2.0f * static_cast<float>(kx) / static_cast<float>(width);
  const float ny                = 2.0f * static_cast<float>(ky) / static_cast<float>(height);
  const float normalized_radius = sqrtf(nx * nx + ny * ny);
  const float cycles            = sqrtf(static_cast<float>(kx * kx + ky * ky));
  // Exclude the outer 10% of normalized frequency space, where high-frequency bins are less reliable.
  if (cycles < 2.0f || normalized_radius > 0.9f) {
    current[idx] = make_cuFloatComplex(0.0f, 0.0f);
    return;
  }

  current[idx] = detail::normalized_cross_power(current[idx], reference[idx]);
}

__global__ void psr_stats_kernel(const float *correlation, const int64_t *peak_index, float *stats,
                                 int width, int height) {
  const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
  const int peak  = static_cast<int>(*peak_index);
  const int px    = peak % width;
  const int py    = peak / width;
  float     value = 0.0f;
  if (idx < width * height) {
    const int dx = abs(idx % width - px);
    const int dy = abs(idx / width - py);
    if (min(dx, width - dx) > kPsrPeakExclusionRadius ||
        min(dy, height - dy) > kPsrPeakExclusionRadius)
      value = correlation[idx];
  }

  using BlockReduce = cub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage sum_storage;
  __shared__ typename BlockReduce::TempStorage squares_storage;
  const float                                  sum = BlockReduce(sum_storage).Sum(value);
  const float squares = BlockReduce(squares_storage).Sum(value * value);
  if (threadIdx.x == 0) {
    atomicAdd(&stats[0], sum);
    atomicAdd(&stats[1], squares);
  }
}

__global__ void finalize_estimate_kernel(RegistrationEstimate *estimate, const float *correlation,
                                         const float *peak_value, const int64_t *peak_index,
                                         const float *stats, const float *roi_sum, int width,
                                         int height, float max_translation) {
  if (blockIdx.x != 0 || threadIdx.x != 0)
    return;

  if (!isfinite(*roi_sum) || *peak_index < 0 || *peak_index >= int64_t(width) * height) {
    *estimate = {};
    return;
  }
  const int   peak    = static_cast<int>(*peak_index);
  const int   px      = peak % width;
  const int   py      = peak / width;
  const int   xm      = (px + width - 1) % width;
  const int   xp      = (px + 1) % width;
  const int   ym      = (py + height - 1) % height;
  const int   yp      = (py + 1) % height;
  const float center  = correlation[peak];
  float       shift_x = detail::circular_signed_coordinate(px, width);
  float       shift_y = detail::circular_signed_coordinate(py, height);
  shift_x += detail::parabolic_peak_offset(correlation[py * width + xm], center,
                                           correlation[py * width + xp]);
  shift_y += detail::parabolic_peak_offset(correlation[ym * width + px], center,
                                           correlation[yp * width + px]);

  // Phase correlation measured translation in the derotated frame. Convert it
  // to source-image axes for the final inverse warp and displacement bound.
  const float angle     = estimate->rotation_degrees * (CUDART_PI_F / 180.0f);
  const float source_dx = cosf(angle) * shift_x - sinf(angle) * shift_y;
  const float source_dy = sinf(angle) * shift_x + cosf(angle) * shift_y;

  const int   sidelobe_count =
      width * height - min(width, kPsrPeakExclusionSize) * min(height, kPsrPeakExclusionSize);
  const float mean = sidelobe_count > 0 ? stats[0] / static_cast<float>(sidelobe_count) : 0.0f;
  const float variance =
      sidelobe_count > 0 ? fmaxf(0.0f, stats[1] / static_cast<float>(sidelobe_count) - mean * mean)
                         : 0.0f;
  const float stddev   = sqrtf(variance);
  // Avoid dividing by negligible sidelobe noise; accept only peaks at least 8 standard deviations
  // above the sidelobe mean.
  const float psr      = stddev > 1e-12f ? (*peak_value - mean) / stddev : 0.0f;
  const bool  accepted = isfinite(shift_x) && isfinite(shift_y) && isfinite(psr) && psr >= 8.0f &&
                         isfinite(estimate->rotation_degrees) &&
                         fabsf(source_dx) <= max_translation && fabsf(source_dy) <= max_translation;
  estimate->shift_x    = source_dx;
  estimate->shift_y    = source_dy;
  estimate->psr        = psr;
  estimate->accepted   = accepted ? 1 : 0;
}

__global__ void f32_shift_subpixel_kernel(float *odata, uint8_t *valid, const float *idata,
                                          const RegistrationEstimate *estimate, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h)
    return;

  const float shift_x = estimate->accepted ? estimate->shift_x : 0.0f;
  const float shift_y = estimate->accepted ? estimate->shift_y : 0.0f;
  const float angle =
      estimate->accepted ? estimate->rotation_degrees * (CUDART_PI_F / 180.0f) : 0.0f;
  const float cosine = cosf(angle);
  const float sine   = sinf(angle);
  const float cx     = 0.5f * static_cast<float>(w - 1);
  const float cy     = 0.5f * static_cast<float>(h - 1);
  const float px     = static_cast<float>(x) - cx;
  const float py     = static_cast<float>(y) - cy;
  float       src_x  = cx + cosine * px - sine * py + shift_x;
  float       src_y  = cy + sine * px + cosine * py + shift_y;

  int x0 = static_cast<int>(floor(src_x));
  int y0 = static_cast<int>(floor(src_y));
  int x1 = x0 + 1;
  int y1 = y0 + 1;

  float dx = src_x - static_cast<float>(x0);
  float dy = src_y - static_cast<float>(y0);

  int dst_idx = y * w + x;

  auto wrap_coord = [](int coord, int size) {
    coord = coord % size;
    if (coord < 0)
      coord += size;
    return coord;
  };

  int x0_wrap = wrap_coord(x0, w);
  int x1_wrap = wrap_coord(x1, w);
  int y0_wrap = wrap_coord(y0, h);
  int y1_wrap = wrap_coord(y1, h);

  float i00 = idata[y0_wrap * w + x0_wrap];
  float i10 = idata[y0_wrap * w + x1_wrap];
  float i01 = idata[y1_wrap * w + x0_wrap];
  float i11 = idata[y1_wrap * w + x1_wrap];

  odata[dst_idx] = (1.0f - dx) * (1.0f - dy) * i00 + dx * (1.0f - dy) * i10 +
                   (1.0f - dx) * dy * i01 + dx * dy * i11;
  if (x == 0 && y == 0)
    valid[0] = estimate->accepted ? uint8_t{1} : uint8_t{0};
}

__device__ bool in_ellipse(int x, int y, int width, int height, float radius) {
  const float cx     = 0.5f * (width - 1);
  const float cy     = 0.5f * (height - 1);
  const float minDim = static_cast<float>(min(width, height));
  const float r      = radius * 0.5f * minDim;
  const float r2     = r * r;
  const float sx     = minDim / static_cast<float>(width);
  const float sy     = minDim / static_cast<float>(height);
  const float dx     = static_cast<float>(x) - cx;
  const float dy     = static_cast<float>(y) - cy;
  const float dxs    = dx * sx;
  const float dys    = dy * sy;
  return (dxs * dxs + dys * dys) <= r2;
}

__global__ void roi_sum_kernel(const float *idata, const uint8_t *roi, float *sum, int count,
                               int center) {
  __shared__ float partial[256];
  const int        idx   = blockIdx.x * blockDim.x + threadIdx.x;
  float            value = 0.0f;
  if (idx < count) {
    // Subtract a common baseline before summing so a uniform nonzero frame
    // remains exactly zero after centering. Any nonfinite pixel invalidates the frame.
    value = !isfinite(idata[idx]) ? CUDART_NAN_F : (roi[idx] ? idata[idx] - idata[center] : 0.0f);
  }
  partial[threadIdx.x] = value;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    atomicAdd(sum, partial[0]);
}

__global__ void f32_center_mask_kernel(float *odata, const float *idata, const uint8_t *roi,
                                       int width, int height, float radius, const float *sum,
                                       const int *roi_count) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= width * height) {
    return;
  }
  if (!roi[idx]) {
    odata[idx] = 0.0f;
    return;
  }

  const int   x                = idx % width;
  const int   y                = idx / width;
  const float cx               = 0.5f * static_cast<float>(width - 1);
  const float cy               = 0.5f * static_cast<float>(height - 1);
  const float rx               = 0.5f * radius * static_cast<float>(width);
  const float ry               = 0.5f * radius * static_cast<float>(height);
  const float dx               = (static_cast<float>(x) - cx) / rx;
  const float dy               = (static_cast<float>(y) - cy) / ry;
  const float squared_distance = dx * dx + dy * dy;
  const float mean             = *roi_count > 0 ? *sum / static_cast<float>(*roi_count) : 0.0f;
  odata[idx]                   = detail::preprocess_phase_correlation_value(
      idata[idx] - idata[(height / 2) * width + width / 2], mean, squared_distance);
}

__global__ void ellipse_mask_kernel(uint8_t *roi, int *roi_count, int width, int height,
                                    float radius) {
  const int  x        = blockIdx.x * blockDim.x + threadIdx.x;
  const int  y        = blockIdx.y * blockDim.y + threadIdx.y;
  const bool in_image = x < width && y < height;
  const bool selected = in_image && radius > 0.0f && in_ellipse(x, y, width, height, radius);
  if (in_image)
    roi[y * width + x] = selected;
  const int count = __syncthreads_count(selected);
  if (threadIdx.x == 0 && threadIdx.y == 0)
    atomicAdd(roi_count, count);
}

} // namespace

// -------------------------------------------------------------------------------------------------
// ExportRegistration task implementation
// -------------------------------------------------------------------------------------------------

class ExportRegistration : public holoflow::core::ISyncTask {
public:
  ExportRegistration(RegistrationSettings settings, holoflow::core::TDesc input_desc,
                     cudaStream_t stream)
      : settings_(settings), input_desc_(std::move(input_desc)), stream_(stream),
        freq_size_(input_desc_.shape[input_desc_.shape.size() - 2] *
                   (input_desc_.shape.back() / 2 + 1)),
        amax_tmp_bytes_(query_amax_temp_bytes(
            input_desc_.shape.back() * input_desc_.shape[input_desc_.shape.size() - 2], stream_)),
        device_buffers_(input_desc_.shape.back() * input_desc_.shape[input_desc_.shape.size() - 2],
                        freq_size_, amax_tmp_bytes_) {
    const auto width  = input_desc_.shape.back();
    const auto height = input_desc_.shape[input_desc_.shape.size() - 2];

    size_t work_size;
    CUFFT_CHECK(cufftMakePlan2d(r2c_handle_.get(), static_cast<int>(height),
                                static_cast<int>(width), CUFFT_R2C, &work_size));
    CUFFT_CHECK(cufftMakePlan2d(c2r_handle_.get(), static_cast<int>(height),
                                static_cast<int>(width), CUFFT_C2R, &work_size));
    update_stream(stream);
    CUDA_CHECK(cudaMemsetAsync(device_buffers_.select_count, 0, sizeof(int), stream_));
    const dim3 block_size(16, 16);
    const dim3 grid_size(static_cast<unsigned int>((width + block_size.x - 1) / block_size.x),
                         static_cast<unsigned int>((height + block_size.y - 1) / block_size.y));
    ellipse_mask_kernel<<<grid_size, block_size, 0, stream_>>>(
        device_buffers_.select_roi, device_buffers_.select_count, static_cast<int>(width),
        static_cast<int>(height), settings_.radius);
    CUDA_CHECK(cudaGetLastError());
    for (auto &slot : telemetry_) {
      slot.estimate = curaii::make_unique_host_ptr<RegistrationEstimate>(1);
      CUDA_CHECK(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming));
    }
  }

  ~ExportRegistration() override {
    for (auto &slot : telemetry_)
      if (slot.ready)
        cudaEventDestroy(slot.ready);
  }

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    handle_recording_events(ctx);
    flush_telemetry();
    if (ctx.cancelled && ctx.cancelled->load(std::memory_order_acquire)) {
      return holoflow::core::OpResult::Cancelled;
    }

    if (ctx.inputs.empty() || ctx.outputs.size() < 2) {
      return holoflow::core::OpResult::NotReady;
    }

    auto &input_view  = ctx.inputs[0];
    auto &output_view = ctx.outputs[0];

    float *input_data  = reinterpret_cast<float *>(input_view.data());
    float *output_data = reinterpret_cast<float *>(output_view.data());
    auto  *valid_data  = reinterpret_cast<uint8_t *>(ctx.outputs[1].data());

    // ExportRegistration is part of the live graph, but only needs to do the expensive
    // phase-correlation work while an image recording is active.
    if (!recording_) {
      CUDA_CHECK(cudaMemcpyAsync(output_data, input_data, input_desc_.num_bytes(),
                                 cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemsetAsync(valid_data, 0, sizeof(uint8_t), stream_));
      return holoflow::core::OpResult::Ok;
    }

    const auto width  = input_desc_.shape.back();
    const auto height = input_desc_.shape[input_desc_.shape.size() - 2];
    const auto batch  = input_desc_.rank() == 3 ? input_desc_.shape[0] : 1;

    center_mean(device_buffers_.mean_centered, input_data, batch, height, width);

    if (!ref_initialized_) {
      CUDA_CHECK(
          cudaMemsetAsync(device_buffers_.estimate, 0, sizeof(RegistrationEstimate), stream_));
      CUDA_CHECK(cudaMemcpyAsync(output_data, input_data, input_desc_.num_bytes(),
                                 cudaMemcpyDeviceToDevice, stream_));
      CUFFT_CHECK(cufftExecR2C(r2c_handle_.get(), device_buffers_.mean_centered,
                               device_buffers_.frequency2));
      // Require a usable autocorrelation peak before adopting a recording reference.
      // An unusable candidate is excluded from recording and the next frame is tried.
      CUDA_CHECK(cudaMemcpyAsync(device_buffers_.frequency1, device_buffers_.frequency2,
                                 freq_size_ * sizeof(cuFloatComplex), cudaMemcpyDeviceToDevice,
                                 stream_));
      inverse_cross_power(device_buffers_.xcorr);
      estimate_shift(width, height);
      int accepted = 0;
      CUDA_CHECK(cudaMemcpyAsync(&accepted, &device_buffers_.estimate->accepted, sizeof(accepted),
                                 cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      ref_initialized_ = accepted != 0;
      CUDA_CHECK(cudaMemsetAsync(valid_data, ref_initialized_ ? 1 : 0, sizeof(uint8_t), stream_));
      if (ref_initialized_)
        build_spectrum_magnitude(device_buffers_.reference_magnitude, device_buffers_.frequency2,
                                 width, height);
      logger()->debug("[ExportRegistration] Frame {}: reference candidate accepted={}",
                      frame_index_++, ref_initialized_);
      return holoflow::core::OpResult::Ok;
    }

    estimate_rotation(device_buffers_.mean_centered, width, height);
    rotate_for_correlation(device_buffers_.rotated, device_buffers_.mean_centered, width, height);
    xcorr(device_buffers_.xcorr, device_buffers_.rotated);
    estimate_shift(width, height);
    apply_shifts(output_data, valid_data, input_data, batch, height, width);
    CUDA_CHECK(cudaGetLastError());

    schedule_telemetry();
    ++frame_index_;
    return holoflow::core::OpResult::Ok;
  }

  void update_stream(cudaStream_t stream) {
    stream_ = stream;
    CUFFT_CHECK(cufftSetStream(r2c_handle_.get(), stream_));
    CUFFT_CHECK(cufftSetStream(c2r_handle_.get(), stream_));
  }

  const RegistrationSettings  &settings() const { return settings_; }
  const holoflow::core::TDesc &input_desc() const { return input_desc_; }

private:
  void flush_telemetry() {
    const auto now = std::chrono::steady_clock::now();
    for (auto &slot : telemetry_) {
      if (!slot.pending)
        continue;
      const auto status = cudaEventQuery(slot.ready);
      if (status == cudaErrorNotReady)
        continue;
      CUDA_CHECK(status);
      if (now - last_telemetry_time_ < std::chrono::seconds{1})
        continue;
      const auto &estimate = *slot.estimate;
      logger()->debug(
          "[ExportRegistration] Frame {}: shift=({:.3f}, {:.3f}), rotation={:.3f}, score={:.3f}, "
          "PSR={:.2f}, accepted={}",
          slot.frame_index, estimate.shift_x, estimate.shift_y, estimate.rotation_degrees,
          estimate.rotation_score, estimate.psr, estimate.accepted != 0);
      slot.pending         = false;
      last_telemetry_time_ = now;
      return;
    }
  }

  void schedule_telemetry() {
    if (!logger()->should_log(spdlog::level::debug))
      return;
    for (auto &slot : telemetry_) {
      if (slot.pending)
        return;
      slot.frame_index = frame_index_;
      slot.pending     = true;
      CUDA_CHECK(cudaMemcpyAsync(slot.estimate.get(), device_buffers_.estimate,
                                 sizeof(*slot.estimate), cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaEventRecord(slot.ready, stream_));
      return;
    }
    logger()->warn("[ExportRegistration] Telemetry queue full; frame {} telemetry dropped",
                   frame_index_);
  }

  void handle_recording_events(holoflow::core::SyncCtx &ctx) {
    if (!ctx.event_reader)
      return;
    while (auto event = ctx.event_reader->try_pop()) {
      const auto type = event->data.value("type", std::string{});
      if (type == "start_recording") {
        ref_initialized_ = false;
        recording_       = true;
        frame_index_     = 0;
        CUDA_CHECK(
            cudaMemsetAsync(device_buffers_.estimate, 0, sizeof(RegistrationEstimate), stream_));
        logger()->debug("[ExportRegistration] Received start_recording; reference reset");
      } else if (type == "stop_recording") {
        ref_initialized_ = false;
        recording_       = false;
        CUDA_CHECK(
            cudaMemsetAsync(device_buffers_.estimate, 0, sizeof(RegistrationEstimate), stream_));
        logger()->debug("[ExportRegistration] Received stop_recording; reference reset");
      }
    }
  }

  void xcorr(float *odata, const float *idata) {
    auto *idata_nc = const_cast<float *>(idata);
    CUFFT_CHECK(cufftExecR2C(r2c_handle_.get(), idata_nc, device_buffers_.frequency1));
    inverse_cross_power(odata);
  }

  void inverse_cross_power(float *odata) {
    int block_size = 256;
    int grid_size  = (static_cast<int>(freq_size_) + block_size - 1) / block_size;

    const auto width           = static_cast<int>(input_desc_.shape.back());
    const auto height          = static_cast<int>(input_desc_.shape[input_desc_.shape.size() - 2]);
    const auto frequency_width = width / 2 + 1;
    phase_cross_power_kernel<<<grid_size, block_size, 0, stream_>>>(
        device_buffers_.frequency1, device_buffers_.frequency2, frequency_width, width, height,
        static_cast<int>(freq_size_));

    CUFFT_CHECK(cufftExecC2R(c2r_handle_.get(), device_buffers_.frequency1, odata));
    CUDA_CHECK(cudaGetLastError());
  }

  void build_spectrum_magnitude(float *output, const cuFloatComplex *frequency, std::size_t width,
                                std::size_t height) {
    constexpr int block_size = 256;
    const int     grid_size  = (static_cast<int>(width * height) + block_size - 1) / block_size;
    spectrum_magnitude_kernel<<<grid_size, block_size, 0, stream_>>>(
        output, frequency, static_cast<int>(width / 2 + 1), static_cast<int>(width),
        static_cast<int>(height));
  }

  void estimate_rotation(const float *input, std::size_t width, std::size_t height) {
    auto *input_nc = const_cast<float *>(input);
    CUFFT_CHECK(cufftExecR2C(r2c_handle_.get(), input_nc, device_buffers_.frequency1));
    build_spectrum_magnitude(device_buffers_.current_magnitude, device_buffers_.frequency1, width,
                             height);
    rotation_scores_kernel<<<kRotationCandidateCount, 256, 0, stream_>>>(
        device_buffers_.rotation_scores, device_buffers_.current_magnitude,
        device_buffers_.reference_magnitude, static_cast<int>(width), static_cast<int>(height));
    finalize_rotation_kernel<<<1, 1, 0, stream_>>>(device_buffers_.estimate,
                                                   device_buffers_.rotation_scores);
    CUDA_CHECK(cudaGetLastError());
  }

  void rotate_for_correlation(float *output, const float *input, std::size_t width,
                              std::size_t height) {
    const dim3 block_size(16, 16);
    const dim3 grid_size(static_cast<unsigned int>((width + block_size.x - 1) / block_size.x),
                         static_cast<unsigned int>((height + block_size.y - 1) / block_size.y));
    rotate_image_kernel<<<grid_size, block_size, 0, stream_>>>(
        output, input, device_buffers_.estimate, static_cast<int>(width), static_cast<int>(height));
  }

  void estimate_shift(std::size_t width, std::size_t height) {
    CUDA_CHECK(cub::DeviceReduce::ArgMax(device_buffers_.amax_temp, amax_tmp_bytes_,
                                         device_buffers_.xcorr, device_buffers_.max_value,
                                         device_buffers_.max_index, width * height, stream_));
    CUDA_CHECK(cudaMemsetAsync(device_buffers_.psr_stats, 0, 2 * sizeof(float), stream_));
    constexpr int block_size = 256;
    const int     grid_size  = (static_cast<int>(width * height) + block_size - 1) / block_size;
    psr_stats_kernel<<<grid_size, block_size, 0, stream_>>>(
        device_buffers_.xcorr, device_buffers_.max_index, device_buffers_.psr_stats,
        static_cast<int>(width), static_cast<int>(height));
    const float max_translation =
        settings_.max_shift_fraction * static_cast<float>(std::min(width, height));
    finalize_estimate_kernel<<<1, 1, 0, stream_>>>(
        device_buffers_.estimate, device_buffers_.xcorr, device_buffers_.max_value,
        device_buffers_.max_index, device_buffers_.psr_stats, device_buffers_.sum,
        static_cast<int>(width), static_cast<int>(height), max_translation);
    CUDA_CHECK(cudaGetLastError());
  }

  void center_mean(float *odata, const float *idata, std::size_t b, std::size_t h, std::size_t w) {
    if (b != 1) {
      return;
    }

    const size_t  num_pixels = w * h;
    constexpr int block_dim  = 256;
    const size_t  grid_dim   = (num_pixels + block_dim - 1) / block_dim;

    CUDA_CHECK(cudaMemsetAsync(device_buffers_.sum, 0, sizeof(float), stream_));
    roi_sum_kernel<<<static_cast<unsigned int>(grid_dim), block_dim, 0, stream_>>>(
        idata, device_buffers_.select_roi, device_buffers_.sum, static_cast<int>(num_pixels),
        static_cast<int>((h / 2) * w + w / 2));
    f32_center_mask_kernel<<<static_cast<unsigned int>(grid_dim), block_dim, 0, stream_>>>(
        odata, idata, device_buffers_.select_roi, static_cast<int>(w), static_cast<int>(h),
        settings_.radius, device_buffers_.sum, device_buffers_.select_count);
    CUDA_CHECK(cudaGetLastError());
  }

  void apply_shifts(float *odata, uint8_t *valid, const float *idata, std::size_t b, std::size_t h,
                    std::size_t w) {
    if (b != 1) {
      return;
    }

    dim3 block_size(16, 16);
    dim3 grid_size(static_cast<unsigned int>((w + block_size.x - 1) / block_size.x),
                   static_cast<unsigned int>((h + block_size.y - 1) / block_size.y));
    f32_shift_subpixel_kernel<<<grid_size, block_size, 0, stream_>>>(
        odata, valid, idata, device_buffers_.estimate, static_cast<int>(w), static_cast<int>(h));
    CUDA_CHECK(cudaGetLastError());
  }

  RegistrationSettings                  settings_;
  holoflow::core::TDesc                 input_desc_;
  cudaStream_t                          stream_;
  size_t                                freq_size_;
  size_t                                amax_tmp_bytes_ = 0;
  RegistrationDeviceBuffers             device_buffers_;
  bool                                  ref_initialized_ = false;
  bool                                  recording_       = false;
  curaii::CufftHandle                   r2c_handle_;
  curaii::CufftHandle                   c2r_handle_;
  std::array<RegistrationTelemetry, 16> telemetry_;
  std::chrono::steady_clock::time_point last_telemetry_time_{};
  size_t                                frame_index_ = 0;
};

// -------------------------------------------------------------------------------------------------
// ExportRegistrationFactory
// -------------------------------------------------------------------------------------------------

holoflow::core::InferResult
ExportRegistrationFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                 const nlohmann::json                  &jsettings) const {
  auto inferred = RegistrationFactory{}.infer(input_descs, jsettings);
  const auto &input_desc = input_descs[0];
  const auto  height     = input_desc.shape[input_desc.rank() - 2];
  const auto  width      = input_desc.shape[input_desc.rank() - 1];
  if (width <= kPsrPeakExclusionSize && height <= kPsrPeakExclusionSize) {
    throw std::invalid_argument(
        "Export registration requires at least one image dimension greater than 11 pixels; "
        "images up to 11x11 have no correlation sidelobes for registration.");
  }
  inferred.output_descs[1] =
      holoflow::core::TDesc({1}, holoflow::core::DType::U8, holoflow::core::MemLoc::Device);
  return inferred;
}

std::unique_ptr<holoflow::core::ISyncTask>
ExportRegistrationFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                                  const nlohmann::json                  &jsettings,
                                  const holoflow::core::SyncCreateCtx   &ctx) const {
  (void)infer(input_descs, jsettings);
  return std::make_unique<ExportRegistration>(jsettings.get<RegistrationSettings>(), input_descs[0],
                                              ctx.stream);
}

std::unique_ptr<holoflow::core::ISyncTask>
ExportRegistrationFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                                  std::span<const holoflow::core::TDesc>     input_descs,
                                  const nlohmann::json                      &jsettings,
                                  const holoflow::core::SyncCreateCtx       &ctx) const {
  (void)infer(input_descs, jsettings);

  auto *old_registration = dynamic_cast<ExportRegistration *>(old_task.get());
  if (old_registration == nullptr) {
    return create(input_descs, jsettings, ctx);
  }

  const auto &new_input_desc = input_descs[0];
  const auto &old_input_desc = old_registration->input_desc();
  const auto  settings       = jsettings.get<RegistrationSettings>();
  const bool  can_reuse      = settings == old_registration->settings() &&
                               new_input_desc.shape == old_input_desc.shape &&
                               new_input_desc.strides == old_input_desc.strides &&
                               new_input_desc.dtype == old_input_desc.dtype &&
                               new_input_desc.mem_loc == old_input_desc.mem_loc;

  if (can_reuse) {
    old_registration->update_stream(ctx.stream);
    return old_task;
  }

  return create(input_descs, jsettings, ctx);
}

} // namespace holotask::syncs
