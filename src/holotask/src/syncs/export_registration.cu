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
#include <stdexcept>
#include <string>
#include <utility>

#include "bug.hh"
#include "curaii/cuda.hh"
#include "curaii/cufft.hh"
#include "logger.hh"
#include "syncs/registration_common.cuh"

template <typename T> using DevPtr  = curaii::unique_device_ptr<T>;
template <typename T> using HostPtr = curaii::unique_host_ptr<T>;

using curaii::make_unique_device_ptr;

namespace holotask::syncs {

namespace {

using registration_detail::Estimate;
using registration_detail::kBlockSize;
using registration_detail::kMinimumEnergy;

struct RegistrationTelemetry {
  HostPtr<Estimate> estimate;
  cudaEvent_t       ready = nullptr;
  size_t            frame_index{};
  bool              pending = false;
};

inline constexpr int   kRotationCandidateCount = 41;
inline constexpr float kRotationStepDegrees    = 0.25f;
// Images up to this size in both dimensions are too small to locate a correlation peak reliably.
inline constexpr size_t kMinimumImageSize = 11;
// Real recordings have a much flatter Fourier-magnitude correlation than the
// synthetic registration fixtures. Translation score and motion bounds remain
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

__global__ void finalize_rotation_kernel(Estimate *estimate, const float *scores) {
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
                                    const Estimate *estimate, int width, int height) {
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

} // namespace

// -------------------------------------------------------------------------------------------------
// ExportRegistration task implementation
// -------------------------------------------------------------------------------------------------

// Registration of recorded frames (motion-compensated average image). At recording start, the
// first usable frame seeds the reference; the next reference_frames - 1 accepted frames are
// registered and averaged into it, and it is then frozen for the rest of the recording.
// Rejected frames are passed through unchanged and flagged invalid so the recording skips them.
class ExportRegistration : public holoflow::core::ISyncTask {
public:
  ExportRegistration(RegistrationSettings settings, holoflow::core::TDesc input_desc,
                     cudaStream_t stream)
      : settings_(settings), input_desc_(std::move(input_desc)), stream_(stream) {
    const auto pixels      = width() * height();
    freq_size_             = height() * (width() / 2 + 1);
    d_moving_              = make_unique_device_ptr<float>(pixels);
    d_reference_           = make_unique_device_ptr<float>(pixels);
    d_reference_avg_       = make_unique_device_ptr<float>(pixels);
    d_xcorr_               = make_unique_device_ptr<float>(pixels);
    d_freq_moving_         = make_unique_device_ptr<cuFloatComplex>(freq_size_);
    d_freq_reference_      = make_unique_device_ptr<cuFloatComplex>(freq_size_);
    d_stats_               = make_unique_device_ptr<float>(kStatCount);
    d_max_                 = make_unique_device_ptr<float>(1);
    d_max_idx_             = make_unique_device_ptr<int64_t>(1);
    d_roi_count_           = make_unique_device_ptr<int>(1);
    d_roi_                 = make_unique_device_ptr<uint8_t>(pixels);
    d_reference_count_     = make_unique_device_ptr<int>(1);
    d_estimate_            = make_unique_device_ptr<Estimate>(1);
    d_rotated_             = make_unique_device_ptr<float>(pixels);
    d_reference_magnitude_ = make_unique_device_ptr<float>(pixels);
    d_current_magnitude_   = make_unique_device_ptr<float>(pixels);
    d_rotation_scores_     = make_unique_device_ptr<float>(kRotationCandidateCount);

    size_t work_size;
    CUFFT_CHECK(cufftMakePlan2d(r2c_handle_.get(), static_cast<int>(height()),
                                static_cast<int>(width()), CUFFT_R2C, &work_size));
    CUFFT_CHECK(cufftMakePlan2d(c2r_handle_.get(), static_cast<int>(height()),
                                static_cast<int>(width()), CUFFT_C2R, &work_size));
    update_stream(stream);
    CUDA_CHECK(cub::DeviceReduce::ArgMax(nullptr, amax_tmp_bytes_, d_xcorr_.get(), d_max_.get(),
                                         d_max_idx_.get(), pixels, stream_));
    d_amax_tmp_ = make_unique_device_ptr<uint8_t>(amax_tmp_bytes_);
    CUDA_CHECK(cudaMemsetAsync(d_roi_count_.get(), 0, sizeof(int), stream_));
    registration_detail::roi_mask_kernel<<<grid_2d(), block_2d(), 0, stream_>>>(
        d_roi_.get(), d_roi_count_.get(), static_cast<int>(width()), static_cast<int>(height()),
        settings_.radius);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemsetAsync(d_estimate_.get(), 0, sizeof(Estimate), stream_));
    for (auto &slot : telemetry_) {
      slot.estimate = curaii::make_unique_host_ptr<Estimate>(1);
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

    const float *input_data  = reinterpret_cast<const float *>(ctx.inputs[0].data());
    float       *output_data = reinterpret_cast<float *>(ctx.outputs[0].data());
    auto        *valid_data  = reinterpret_cast<uint8_t *>(ctx.outputs[1].data());

    // ExportRegistration is part of the live graph, but only needs to do the expensive
    // correlation work while an image recording is active.
    if (!recording_) {
      CUDA_CHECK(cudaMemcpyAsync(output_data, input_data, input_desc_.num_bytes(),
                                 cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemsetAsync(valid_data, 0, sizeof(uint8_t), stream_));
      return holoflow::core::OpResult::Ok;
    }

    // Reset only the moving-frame statistics; the reference ones persist between frames.
    CUDA_CHECK(cudaMemsetAsync(moving_sum(), 0, 2 * sizeof(float), stream_));
    preprocess(d_moving_.get(), moving_energy(), moving_sum(), input_data);

    if (!ref_initialized_) {
      // Only synchronizes until a usable reference frame has been seen. An unusable candidate
      // (blank, constant or non-finite) is excluded from the recording and the next one is tried.
      ref_initialized_ = try_initialize_reference(input_data);
      CUDA_CHECK(cudaMemcpyAsync(output_data, input_data, input_desc_.num_bytes(),
                                 cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemsetAsync(valid_data, ref_initialized_ ? 1 : 0, sizeof(uint8_t), stream_));
      logger()->debug("[ExportRegistration] Frame {}: reference candidate accepted={}",
                      frame_index_++, ref_initialized_);
      return holoflow::core::OpResult::Ok;
    }

    estimate_rotation(d_moving_.get());
    rotate_for_correlation(d_rotated_.get(), d_moving_.get());
    correlate(d_rotated_.get());
    estimate_translation();
    registration_detail::warp_kernel<<<grid_2d(), block_2d(), 0, stream_>>>(
        output_data, valid_data, input_data, d_estimate_.get(), static_cast<int>(width()),
        static_cast<int>(height()), false, false);
    CUDA_CHECK(cudaGetLastError());

    if (reference_updates_ < settings_.reference_frames) {
      add_to_reference(output_data);
      ++reference_updates_;
    }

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
  // d_stats_ layout: moving ROI sum, moving energy, reference ROI sum, reference energy.
  static constexpr int kStatCount = 4;

  float *moving_sum() { return d_stats_.get() + 0; }
  float *moving_energy() { return d_stats_.get() + 1; }
  float *reference_sum() { return d_stats_.get() + 2; }
  float *reference_energy() { return d_stats_.get() + 3; }

  size_t width() const { return input_desc_.shape.back(); }
  size_t height() const { return input_desc_.shape[input_desc_.shape.size() - 2]; }

  static dim3 block_2d() { return dim3(16, 16); }
  dim3        grid_2d() const {
    return dim3(static_cast<unsigned int>((width() + 15) / 16),
                static_cast<unsigned int>((height() + 15) / 16));
  }
  unsigned int grid_1d() const {
    return static_cast<unsigned int>((width() * height() + kBlockSize - 1) / kBlockSize);
  }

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
          "[ExportRegistration] Frame {}: shift=({:.3f}, {:.3f}), rotation={:.3f}, "
          "rotation_score={:.3f}, score={:.3f}, accepted={}",
          slot.frame_index, estimate.shift_x, estimate.shift_y, estimate.rotation_degrees,
          estimate.rotation_score, estimate.score, estimate.accepted != 0);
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
      CUDA_CHECK(cudaMemcpyAsync(slot.estimate.get(), d_estimate_.get(), sizeof(*slot.estimate),
                                 cudaMemcpyDeviceToHost, stream_));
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
        CUDA_CHECK(cudaMemsetAsync(d_estimate_.get(), 0, sizeof(Estimate), stream_));
        logger()->debug("[ExportRegistration] Received start_recording; reference reset");
      } else if (type == "stop_recording") {
        ref_initialized_ = false;
        recording_       = false;
        CUDA_CHECK(cudaMemsetAsync(d_estimate_.get(), 0, sizeof(Estimate), stream_));
        logger()->debug("[ExportRegistration] Received stop_recording; reference reset");
      }
    }
  }

  // Writes the mean-centered, tapered frame; sum and energy must be zeroed beforehand.
  void preprocess(float *odata, float *energy, float *sum, const float *idata) {
    const int pixels = static_cast<int>(width() * height());
    const int center = static_cast<int>((height() / 2) * width() + width() / 2);
    registration_detail::roi_sum_kernel<<<grid_1d(), kBlockSize, 0, stream_>>>(
        sum, idata, d_roi_.get(), pixels, center);
    registration_detail::preprocess_kernel<<<grid_1d(), kBlockSize, 0, stream_>>>(
        odata, energy, idata, d_roi_.get(), sum, d_roi_count_.get(), static_cast<int>(width()),
        static_cast<int>(height()), settings_.radius);
    CUDA_CHECK(cudaGetLastError());
  }

  bool try_initialize_reference(const float *input_data) {
    float energy = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&energy, moving_energy(), sizeof(float), cudaMemcpyDeviceToHost,
                               stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (!std::isfinite(energy) || energy <= kMinimumEnergy) {
      return false;
    }

    const int one = 1;
    CUDA_CHECK(cudaMemcpyAsync(d_reference_avg_.get(), input_data, input_desc_.num_bytes(),
                               cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(
        cudaMemcpyAsync(d_reference_count_.get(), &one, sizeof(int), cudaMemcpyHostToDevice,
                        stream_));
    CUDA_CHECK(cudaMemsetAsync(d_estimate_.get(), 0, sizeof(Estimate), stream_));
    rebuild_reference();
    // The first frame is the start of the average, so it counts as one reference frame.
    reference_updates_ = 1;
    // `one` lives on the stack; make sure the copy has completed before returning.
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return true;
  }

  void rebuild_reference() {
    CUDA_CHECK(cudaMemsetAsync(reference_sum(), 0, 2 * sizeof(float), stream_));
    preprocess(d_reference_.get(), reference_energy(), reference_sum(), d_reference_avg_.get());
    CUFFT_CHECK(cufftExecR2C(r2c_handle_.get(), d_reference_.get(), d_freq_reference_.get()));
    build_spectrum_magnitude(d_reference_magnitude_.get(), d_freq_reference_.get());
  }

  void add_to_reference(const float *registered) {
    registration_detail::accumulate_reference_kernel<<<grid_1d(), kBlockSize, 0, stream_>>>(
        d_reference_avg_.get(), registered, d_estimate_.get(), d_reference_count_.get(),
        static_cast<int>(width() * height()));
    registration_detail::increment_reference_count_kernel<<<1, 1, 0, stream_>>>(
        d_reference_count_.get(), d_estimate_.get());
    CUDA_CHECK(cudaGetLastError());
    rebuild_reference();
  }

  void correlate(const float *moving) {
    CUFFT_CHECK(cufftExecR2C(r2c_handle_.get(), const_cast<float *>(moving),
                             d_freq_moving_.get()));
    const int grid = (static_cast<int>(freq_size_) + kBlockSize - 1) / kBlockSize;
    registration_detail::cross_power_kernel<<<grid, kBlockSize, 0, stream_>>>(
        d_freq_moving_.get(), d_freq_reference_.get(), static_cast<int>(freq_size_));
    CUDA_CHECK(cudaGetLastError());
    CUFFT_CHECK(cufftExecC2R(c2r_handle_.get(), d_freq_moving_.get(), d_xcorr_.get()));
  }

  void build_spectrum_magnitude(float *output, const cuFloatComplex *frequency) {
    spectrum_magnitude_kernel<<<grid_1d(), kBlockSize, 0, stream_>>>(
        output, frequency, static_cast<int>(width() / 2 + 1), static_cast<int>(width()),
        static_cast<int>(height()));
  }

  void estimate_rotation(const float *input) {
    CUFFT_CHECK(cufftExecR2C(r2c_handle_.get(), const_cast<float *>(input), d_freq_moving_.get()));
    build_spectrum_magnitude(d_current_magnitude_.get(), d_freq_moving_.get());
    rotation_scores_kernel<<<kRotationCandidateCount, 256, 0, stream_>>>(
        d_rotation_scores_.get(), d_current_magnitude_.get(), d_reference_magnitude_.get(),
        static_cast<int>(width()), static_cast<int>(height()));
    finalize_rotation_kernel<<<1, 1, 0, stream_>>>(d_estimate_.get(), d_rotation_scores_.get());
    CUDA_CHECK(cudaGetLastError());
  }

  void rotate_for_correlation(float *output, const float *input) {
    rotate_image_kernel<<<grid_2d(), block_2d(), 0, stream_>>>(
        output, input, d_estimate_.get(), static_cast<int>(width()), static_cast<int>(height()));
  }

  void estimate_translation() {
    CUDA_CHECK(cub::DeviceReduce::ArgMax(d_amax_tmp_.get(), amax_tmp_bytes_, d_xcorr_.get(),
                                         d_max_.get(), d_max_idx_.get(), width() * height(),
                                         stream_));
    const float max_translation =
        settings_.max_shift_fraction * static_cast<float>(std::min(width(), height()));
    registration_detail::finalize_translation_kernel<<<1, 1, 0, stream_>>>(
        d_estimate_.get(), d_xcorr_.get(), d_max_.get(), d_max_idx_.get(), moving_energy(),
        reference_energy(), static_cast<int>(width()), static_cast<int>(height()),
        max_translation, settings_.min_score, false);
    CUDA_CHECK(cudaGetLastError());
  }

  RegistrationSettings                  settings_;
  holoflow::core::TDesc                 input_desc_;
  cudaStream_t                          stream_;
  bool                                  ref_initialized_   = false;
  bool                                  recording_         = false;
  int                                   reference_updates_ = 0;
  size_t                                freq_size_         = 0;
  curaii::CufftHandle                   r2c_handle_;
  curaii::CufftHandle                   c2r_handle_;
  DevPtr<float>                         d_moving_;
  DevPtr<float>                         d_reference_;
  DevPtr<float>                         d_reference_avg_;
  DevPtr<float>                         d_xcorr_;
  DevPtr<cuFloatComplex>                d_freq_moving_;
  DevPtr<cuFloatComplex>                d_freq_reference_;
  DevPtr<float>                         d_stats_;
  size_t                                amax_tmp_bytes_ = 0;
  DevPtr<uint8_t>                       d_amax_tmp_;
  DevPtr<float>                         d_max_;
  DevPtr<int64_t>                       d_max_idx_;
  DevPtr<int>                           d_roi_count_;
  DevPtr<uint8_t>                       d_roi_;
  DevPtr<int>                           d_reference_count_;
  DevPtr<Estimate>                      d_estimate_;
  DevPtr<float>                         d_rotated_;
  DevPtr<float>                         d_reference_magnitude_;
  DevPtr<float>                         d_current_magnitude_;
  DevPtr<float>                         d_rotation_scores_;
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
  if (width <= kMinimumImageSize && height <= kMinimumImageSize) {
    throw std::invalid_argument(
        "Export registration requires at least one image dimension greater than 11 pixels; "
        "smaller images are too small to locate a correlation peak reliably.");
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
