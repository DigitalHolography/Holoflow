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

#include "distance_input.hh"
#include "holotask/syncs/registration.hh"

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "bug.hh"
#include "curaii/cuda.hh"
#include "curaii/cufft.hh"
#include "logger.hh"
#include "syncs/registration_common.cuh"

template <typename T> using DevPtr = curaii::unique_device_ptr<T>;

using curaii::make_unique_device_ptr;

namespace holotask::syncs {

// -------------------------------------------------------------------------------------------------
// JSON serialization
// -------------------------------------------------------------------------------------------------

void to_json(nlohmann::json &j, const RegistrationSettings &s) {
  j = nlohmann::json{{"radius", s.radius},
                     {"max_shift_fraction", s.max_shift_fraction},
                     {"reference_frames", s.reference_frames},
                     {"min_score", s.min_score}};
}

void from_json(const nlohmann::json &j, RegistrationSettings &s) {
  const RegistrationSettings defaults{};
  j.at("radius").get_to(s.radius);
  // Preserve the settings-struct defaults for older configs that predate these options.
  s.max_shift_fraction = j.value("max_shift_fraction", defaults.max_shift_fraction);
  s.reference_frames   = j.value("reference_frames", defaults.reference_frames);
  s.min_score          = j.value("min_score", defaults.min_score);
}

namespace {

using registration_detail::Estimate;
using registration_detail::kBlockSize;
using registration_detail::kMinimumEnergy;

void check(bool condition, const std::string &message) {
  if (!condition) {
    logger()->error("[RegistrationFactory::infer] error: {}", message);
    throw std::invalid_argument("RegistrationFactory inference error: " + message);
  }
}

bool is_c_contiguous(const holoflow::core::TDesc &desc) {
  if (desc.shape.size() != desc.strides.size()) {
    return false;
  }

  size_t expected = holoflow::core::size_of(desc.dtype);
  for (size_t i = desc.shape.size(); i-- > 0;) {
    if (!std::cmp_equal(desc.strides[i], expected)) {
      return false;
    }
    expected *= desc.shape[i];
  }
  return true;
}

} // namespace

// -------------------------------------------------------------------------------------------------
// Registration task implementation
// -------------------------------------------------------------------------------------------------

// Live (preview) registration. Every frame is matched against a reference built from the first
// reference_frames registered frames and then frozen. A low-confidence match keeps the last
// accepted shift so a noisy frame cannot make the display jump or corrupt the reference.
class Registration : public holoflow::core::ISyncTask {
public:
  Registration(RegistrationSettings settings, holoflow::core::TDesc input_desc,
               cudaStream_t stream)
      : settings_(settings), input_desc_(std::move(input_desc)), stream_(stream) {
    const auto pixels = width() * height();
    freq_size_        = height() * (width() / 2 + 1);

    d_moving_         = make_unique_device_ptr<float>(pixels);
    d_reference_      = make_unique_device_ptr<float>(pixels);
    d_reference_avg_  = make_unique_device_ptr<float>(pixels);
    d_xcorr_          = make_unique_device_ptr<float>(pixels);
    d_freq_moving_    = make_unique_device_ptr<cuFloatComplex>(freq_size_);
    d_freq_reference_ = make_unique_device_ptr<cuFloatComplex>(freq_size_);
    d_roi_            = make_unique_device_ptr<uint8_t>(pixels);
    d_roi_count_      = make_unique_device_ptr<int>(1);
    d_stats_          = make_unique_device_ptr<float>(kStatCount);
    d_max_            = make_unique_device_ptr<float>(1);
    d_max_idx_        = make_unique_device_ptr<int64_t>(1);
    d_reference_count_ = make_unique_device_ptr<int>(1);
    d_estimate_       = make_unique_device_ptr<Estimate>(1);

    // cuFFT stores the second plan dimension contiguously. Our tensors are row-major [H][W], so
    // H is the slow dimension (nx) and W is the fast dimension (ny).
    size_t work_size = 0;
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
  }

  void prepare_parameters(holoflow::core::SyncCtx &) override { ref_initialized_ = false; }

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    if (ctx.cancelled && ctx.cancelled->load(std::memory_order_acquire)) {
      return holoflow::core::OpResult::Cancelled;
    }

    if (ctx.inputs.empty() || ctx.outputs.empty()) {
      return holoflow::core::OpResult::NotReady;
    }

    const float *input_data  = reinterpret_cast<const float *>(ctx.inputs[0].data());
    float       *output_data = reinterpret_cast<float *>(ctx.outputs[0].data());
    float       *debug_data =
        ctx.outputs.size() > 1 ? reinterpret_cast<float *>(ctx.outputs[1].data()) : nullptr;

    // A new stream epoch (source restarted or looped) starts a new reference.
    if (ctx.stream_epoch != nullptr) {
      const auto epoch = ctx.stream_epoch->load(std::memory_order_acquire);
      if (epoch != stream_epoch_) {
        ref_initialized_ = false;
        stream_epoch_    = epoch;
      }
    }

    // Reset only the moving-frame statistics; the reference ones persist between frames.
    CUDA_CHECK(cudaMemsetAsync(moving_sum(), 0, 2 * sizeof(float), stream_));
    preprocess(d_moving_.get(), moving_energy(), moving_sum(), input_data);

    if (!ref_initialized_) {
      // Only synchronizes until a usable reference frame has been seen.
      ref_initialized_ = try_initialize_reference(input_data);
      CUDA_CHECK(cudaMemcpyAsync(output_data, input_data, input_desc_.num_bytes(),
                                 cudaMemcpyDeviceToDevice, stream_));
      if (debug_data != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(debug_data, 0, input_desc_.num_bytes(), stream_));
      }
      return holoflow::core::OpResult::Ok;
    }

    correlate();

    // Expose the complete correlation matrix for debugging. The display graph applies the FFT
    // shift and converts the values for visualization.
    if (debug_data != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(debug_data, d_xcorr_.get(), input_desc_.num_bytes(),
                                 cudaMemcpyDeviceToDevice, stream_));
    }

    estimate_translation();

    // Integer shifts copy pixels exactly, as Holovibes' circ_shift does: bilinear subpixel
    // interpolation blurs each frame by a different amount and makes the preview flicker.
    registration_detail::warp_kernel<<<grid_2d(), block_2d(), 0, stream_>>>(
        output_data, nullptr, input_data, d_estimate_.get(), static_cast<int>(width()),
        static_cast<int>(height()), true, true);
    CUDA_CHECK(cudaGetLastError());

    if (reference_updates_ < settings_.reference_frames) {
      add_to_reference(output_data);
      ++reference_updates_;
    }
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
    // Wait for a usable frame rather than locking onto a blank or non-finite one.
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

  void correlate() {
    CUFFT_CHECK(cufftExecR2C(r2c_handle_.get(), d_moving_.get(), d_freq_moving_.get()));
    const int grid = (static_cast<int>(freq_size_) + kBlockSize - 1) / kBlockSize;
    registration_detail::cross_power_kernel<<<grid, kBlockSize, 0, stream_>>>(
        d_freq_moving_.get(), d_freq_reference_.get(), static_cast<int>(freq_size_));
    CUDA_CHECK(cudaGetLastError());
    CUFFT_CHECK(cufftExecC2R(c2r_handle_.get(), d_freq_moving_.get(), d_xcorr_.get()));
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
        max_translation, settings_.min_score, true);
    CUDA_CHECK(cudaGetLastError());
  }

  RegistrationSettings   settings_;
  holoflow::core::TDesc  input_desc_;
  cudaStream_t           stream_;
  bool                   ref_initialized_   = false;
  int                    reference_updates_ = 0;
  uint64_t               stream_epoch_      = 0;
  size_t                 freq_size_         = 0;
  curaii::CufftHandle    r2c_handle_;
  curaii::CufftHandle    c2r_handle_;
  DevPtr<float>          d_moving_;
  DevPtr<float>          d_reference_;
  DevPtr<float>          d_reference_avg_;
  DevPtr<float>          d_xcorr_;
  DevPtr<cuFloatComplex> d_freq_moving_;
  DevPtr<cuFloatComplex> d_freq_reference_;
  DevPtr<uint8_t>        d_roi_;
  DevPtr<int>            d_roi_count_;
  DevPtr<float>          d_stats_;
  size_t                 amax_tmp_bytes_ = 0;
  DevPtr<uint8_t>        d_amax_tmp_;
  DevPtr<float>          d_max_;
  DevPtr<int64_t>        d_max_idx_;
  DevPtr<int>            d_reference_count_;
  DevPtr<Estimate>       d_estimate_;
};

// -------------------------------------------------------------------------------------------------
// RegistrationFactory
// -------------------------------------------------------------------------------------------------

holoflow::core::InferResult
RegistrationFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                           const nlohmann::json                  &jsettings) const {
  if (input_descs.size() == 2) {
    auto result = infer(input_descs.first(1), jsettings);
    detail::bind_distance(result, input_descs[1]);
    return result;
  }
  check(!input_descs.empty(), "No input descriptors provided");
  check(input_descs.size() == 1, "Registration expects exactly one input");

  const auto &input_desc = input_descs[0];
  const auto  settings   = jsettings.get<RegistrationSettings>();

  check(input_desc.rank() == 2 || input_desc.rank() == 3, "Input must be rank 2 or 3");
  check(input_desc.dtype == holoflow::core::DType::F32, "Input must be F32 type");
  check(input_desc.mem_loc == holoflow::core::MemLoc::Device, "Input must be in device memory");
  check(settings.radius >= 0.0f && settings.radius <= 1.0f, "radius not in [0, 1]");
  check(settings.max_shift_fraction > 0.0f && settings.max_shift_fraction < 0.5f,
        "max_shift_fraction not in (0, 0.5)");
  check(settings.reference_frames >= 1, "reference_frames must be at least 1");
  check(settings.min_score >= 0.0f && settings.min_score <= 1.0f, "min_score not in [0, 1]");
  check(is_c_contiguous(input_desc), "Input must be C-contiguous");
  if (input_desc.rank() == 3) {
    check(input_desc.shape[0] == 1, "Only batch size 1 is supported");
  }

  holoflow::core::TDesc output_desc = input_desc;

  return holoflow::core::InferResult{
      .input_descs     = {input_desc},
      .output_descs    = {output_desc, output_desc},
      .in_place        = {},
      .owned_inputs    = {false},
      .owned_outputs   = {false, false},
      .kind            = holoflow::core::TaskKind::Sync,
      .retains_history = true,
  };
}

std::unique_ptr<holoflow::core::ISyncTask>
RegistrationFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                            const nlohmann::json                  &jsettings,
                            const holoflow::core::SyncCreateCtx   &ctx) const {
  logger()->info("Creating Registration sync task");
  (void)infer(input_descs, jsettings);
  return std::make_unique<Registration>(jsettings.get<RegistrationSettings>(), input_descs[0],
                                        ctx.stream);
}

std::unique_ptr<holoflow::core::ISyncTask>
RegistrationFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                            std::span<const holoflow::core::TDesc>     input_descs,
                            const nlohmann::json                      &jsettings,
                            const holoflow::core::SyncCreateCtx       &ctx) const {
  (void)infer(input_descs, jsettings);

  auto *old_registration = dynamic_cast<Registration *>(old_task.get());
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
