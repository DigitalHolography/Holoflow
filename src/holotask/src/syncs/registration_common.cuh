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

// Building blocks shared by the live Registration task and the ExportRegistration task.
//
// Both tasks follow the original Holovibes registration:
// - the frame is mean-centered inside an elliptical ROI (with a cosine taper),
// - it is matched against a reference with a plain (unwhitened) cross-correlation,
// - the reference is the average of the first registered frames and is then frozen.
//
// Phase correlation (normalizing the cross-power spectrum to unit magnitude) was used before.
// It gives speckle and other high-frequency noise the same weight as the large retinal
// structures, which makes the peak sharp but unstable on real Doppler images. The plain
// cross-correlation is dominated by low frequencies and is much more stable on such data.

#pragma once

#include <cub/cub.cuh>
#include <cuComplex.h>
#include <math_constants.h>

#include <cstdint>

#include "syncs/phase_correlation.cuh"

namespace holotask::syncs::registration_detail {

// Device-side result of one registration step. Kept on the device so the shift can be applied
// without a host round trip.
struct Estimate {
  float shift_x;
  float shift_y;
  float rotation_degrees;
  float rotation_score;
  // Normalized cross-correlation at the peak: 1 for identical frames, ~0 for unrelated frames.
  float score;
  int   accepted;
};

inline constexpr int kBlockSize = 256;

// A preprocessed frame with less energy than this is flat (blank frame, constant level) and
// cannot be registered or used as a reference.
inline constexpr float kMinimumEnergy = 1e-20f;

namespace {

// ---- ROI and preprocessing ----------------------------------------------------------------------

// Squared normalized distance to the center of the ellipse inscribed in the frame and scaled by
// radius. Values <= 1 are inside the ROI.
__device__ inline float roi_sq_distance(int x, int y, int width, int height, float radius) {
  if (radius <= 0.0f) {
    return CUDART_INF_F;
  }
  const float cx = 0.5f * static_cast<float>(width - 1);
  const float cy = 0.5f * static_cast<float>(height - 1);
  const float dx = (static_cast<float>(x) - cx) / (0.5f * radius * static_cast<float>(width));
  const float dy = (static_cast<float>(y) - cy) / (0.5f * radius * static_cast<float>(height));
  return dx * dx + dy * dy;
}

__global__ void roi_mask_kernel(uint8_t *roi, int *roi_count, int width, int height,
                                float radius) {
  const int  x        = blockIdx.x * blockDim.x + threadIdx.x;
  const int  y        = blockIdx.y * blockDim.y + threadIdx.y;
  const bool in_image = x < width && y < height;
  const bool selected = in_image && roi_sq_distance(x, y, width, height, radius) <= 1.0f;
  if (in_image)
    roi[y * width + x] = selected;
  const int count = __syncthreads_count(selected);
  if (threadIdx.x == 0 && threadIdx.y == 0)
    atomicAdd(roi_count, count);
}

// Sums the ROI after subtracting a common baseline (the center pixel), so a uniform frame stays
// exactly zero after centering. Any non-finite pixel makes the sum non-finite.
__global__ void roi_sum_kernel(float *sum, const float *idata, const uint8_t *roi, int count,
                               int center) {
  using BlockReduce = cub::BlockReduce<float, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage storage;

  const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
  float     value = 0.0f;
  if (idx < count) {
    value = !isfinite(idata[idx]) ? CUDART_NAN_F : (roi[idx] ? idata[idx] - idata[center] : 0.0f);
  }
  const float block_sum = BlockReduce(storage).Sum(value);
  if (threadIdx.x == 0)
    atomicAdd(sum, block_sum);
}

// Mean-centers the ROI, applies the cosine taper and accumulates the energy of the result.
__global__ void preprocess_kernel(float *odata, float *energy, const float *idata,
                                  const uint8_t *roi, const float *sum, const int *roi_count,
                                  int width, int height, float radius) {
  using BlockReduce = cub::BlockReduce<float, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage storage;

  const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
  float     value = 0.0f;
  if (idx < width * height && roi[idx]) {
    const int   x    = idx % width;
    const int   y    = idx / width;
    const float mean = *roi_count > 0 ? *sum / static_cast<float>(*roi_count) : 0.0f;
    value            = detail::preprocess_phase_correlation_value(
        idata[idx] - idata[(height / 2) * width + width / 2], mean,
        roi_sq_distance(x, y, width, height, radius));
  }
  if (idx < width * height)
    odata[idx] = value;

  const float block_energy = BlockReduce(storage).Sum(value * value);
  if (threadIdx.x == 0)
    atomicAdd(energy, block_energy);
}

// ---- Cross-correlation --------------------------------------------------------------------------

// Plain cross-power spectrum, as in the Holovibes xcorr2: moving * conj(reference).
__global__ void cross_power_kernel(cuFloatComplex *moving, const cuFloatComplex *reference,
                                   int size) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size)
    moving[idx] = cuCmulf(moving[idx], cuConjf(reference[idx]));
}

// Converts the correlation peak into a translation and decides whether it can be trusted.
// cuFFT's inverse transform is unnormalized, so the correlation is scaled by the pixel count.
// When the match is rejected and hold_last is set, the previously accepted shift is kept.
__global__ void finalize_translation_kernel(Estimate *estimate, const float *correlation,
                                            const float *peak_value, const int64_t *peak_index,
                                            const float *moving_energy,
                                            const float *reference_energy, int width, int height,
                                            float max_translation, float min_score,
                                            bool hold_last) {
  if (blockIdx.x != 0 || threadIdx.x != 0)
    return;

  const float pixel_count = static_cast<float>(width) * static_cast<float>(height);
  const float norm        = sqrtf(*moving_energy) * sqrtf(*reference_energy) * pixel_count;
  const bool  peak_valid  = *peak_index >= 0 && *peak_index < int64_t(width) * height;
  const float score = peak_valid && *moving_energy > kMinimumEnergy &&
                              *reference_energy > kMinimumEnergy && isfinite(norm)
                          ? *peak_value / norm
                          : 0.0f;

  float source_dx = 0.0f;
  float source_dy = 0.0f;
  if (peak_valid) {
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
    shift_x += fminf(0.5f, fmaxf(-0.5f, detail::parabolic_peak_offset(
                                            correlation[py * width + xm], center,
                                            correlation[py * width + xp])));
    shift_y += fminf(0.5f, fmaxf(-0.5f, detail::parabolic_peak_offset(
                                            correlation[ym * width + px], center,
                                            correlation[yp * width + px])));

    // The translation was measured on the derotated frame. Convert it to source-image axes for
    // the final inverse warp and the displacement bound.
    const float angle = estimate->rotation_degrees * (CUDART_PI_F / 180.0f);
    source_dx         = cosf(angle) * shift_x - sinf(angle) * shift_y;
    source_dy         = sinf(angle) * shift_x + cosf(angle) * shift_y;
  }

  const bool accepted = peak_valid && isfinite(score) && score >= min_score &&
                        isfinite(source_dx) && isfinite(source_dy) &&
                        isfinite(estimate->rotation_degrees) &&
                        fabsf(source_dx) <= max_translation && fabsf(source_dy) <= max_translation;

  estimate->score    = score;
  estimate->accepted = accepted ? 1 : 0;
  if (accepted) {
    estimate->shift_x = source_dx;
    estimate->shift_y = source_dy;
  } else if (!hold_last) {
    estimate->shift_x          = 0.0f;
    estimate->shift_y          = 0.0f;
    estimate->rotation_degrees = 0.0f;
  }
}

// ---- Warp ---------------------------------------------------------------------------------------

// Applies the estimated rigid transform with bilinear interpolation and wrap-around.
// With integer_shift and no rotation, the source coordinates are integers and the frame is copied
// exactly, as with the Holovibes circ_shift.
__global__ void warp_kernel(float *odata, uint8_t *valid, const float *idata,
                            const Estimate *estimate, int w, int h, bool integer_shift,
                            bool hold_last) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h)
    return;

  const bool apply   = hold_last || estimate->accepted;
  float      shift_x = apply ? estimate->shift_x : 0.0f;
  float      shift_y = apply ? estimate->shift_y : 0.0f;
  if (integer_shift) {
    shift_x = rintf(shift_x);
    shift_y = rintf(shift_y);
  }
  const float angle  = apply ? estimate->rotation_degrees * (CUDART_PI_F / 180.0f) : 0.0f;
  const float cosine = cosf(angle);
  const float sine   = sinf(angle);
  const float cx     = 0.5f * static_cast<float>(w - 1);
  const float cy     = 0.5f * static_cast<float>(h - 1);
  const float px     = static_cast<float>(x) - cx;
  const float py     = static_cast<float>(y) - cy;
  const float src_x  = cx + cosine * px - sine * py + shift_x;
  const float src_y  = cy + sine * px + cosine * py + shift_y;

  const int   x0 = static_cast<int>(floorf(src_x));
  const int   y0 = static_cast<int>(floorf(src_y));
  const float dx = src_x - static_cast<float>(x0);
  const float dy = src_y - static_cast<float>(y0);

  auto wrap = [](int coord, int size) {
    coord %= size;
    return coord < 0 ? coord + size : coord;
  };
  const int x0w = wrap(x0, w);
  const int x1w = wrap(x0 + 1, w);
  const int y0w = wrap(y0, h);
  const int y1w = wrap(y0 + 1, h);

  const float i00 = idata[y0w * w + x0w];
  const float i10 = idata[y0w * w + x1w];
  const float i01 = idata[y1w * w + x0w];
  const float i11 = idata[y1w * w + x1w];

  // Skip zero-weight samples so an exact integer shift copies the frame bit for bit.
  float value = (1.0f - dx) * (1.0f - dy) * i00;
  if (dx != 0.0f)
    value += dx * (1.0f - dy) * i10;
  if (dy != 0.0f)
    value += (1.0f - dx) * dy * i01;
  if (dx != 0.0f && dy != 0.0f)
    value += dx * dy * i11;
  odata[y * w + x] = value;

  if (valid != nullptr && x == 0 && y == 0)
    valid[0] = estimate->accepted ? uint8_t{1} : uint8_t{0};
}

// ---- Reference averaging ------------------------------------------------------------------------

// Adds an accepted registered frame to the running reference average.
__global__ void accumulate_reference_kernel(float *average, const float *frame,
                                            const Estimate *estimate, const int *count,
                                            int size) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= size || !estimate->accepted)
    return;
  average[idx] += (frame[idx] - average[idx]) / static_cast<float>(*count + 1);
}

__global__ void increment_reference_count_kernel(int *count, const Estimate *estimate) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && estimate->accepted)
    ++*count;
}

} // namespace

} // namespace holotask::syncs::registration_detail
