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

#include "holotask/syncs/spectral_cuts.hh"

#include <stdexcept>
#include <string>
#include <utility>

#include "curaii/cuda.hh"
#include "logger.hh"

namespace holotask::syncs {

// -------------------------------------------------------------------------------------------------
// JSON serialization
// -------------------------------------------------------------------------------------------------

void to_json(nlohmann::json &j, const SpectralCutsRanges &r) {
  j = nlohmann::json{{"x_begin", r.x_begin}, {"x_end", r.x_end},     {"y_begin", r.y_begin},
                     {"y_end", r.y_end},     {"z_begin", r.z_begin}, {"z_end", r.z_end}};
}

void from_json(const nlohmann::json &j, SpectralCutsRanges &r) {
  r.x_begin = j.at("x_begin").get<int>();
  r.x_end   = j.at("x_end").get<int>();
  r.y_begin = j.at("y_begin").get<int>();
  r.y_end   = j.at("y_end").get<int>();
  r.z_begin = j.at("z_begin").get<int>();
  r.z_end   = j.at("z_end").get<int>();
}

void to_json(nlohmann::json &j, const SpectralCutsSettings &s) {
  j = nlohmann::json{{"ranges", s.ranges},
                     {"mirror_z_band", s.mirror_z_band},
                     {"weight_power", s.weight_power},
                     {"frequency_step", s.frequency_step},
                     {"mirror_shift", s.mirror_shift}};
}

void from_json(const nlohmann::json &j, SpectralCutsSettings &s) {
  const SpectralCutsSettings defaults;
  s.ranges         = j.value("ranges", defaults.ranges);
  s.mirror_z_band  = j.value("mirror_z_band", defaults.mirror_z_band);
  s.weight_power   = j.value("weight_power", defaults.weight_power);
  s.frequency_step = j.value("frequency_step", defaults.frequency_step);
  s.mirror_shift   = j.value("mirror_shift", defaults.mirror_shift);
}

bool ranges_fit(const SpectralCutsRanges &r, size_t depth, size_t height, size_t width) {
  const auto fits = [](int begin, int end, size_t extent) {
    return begin >= 0 && begin < end && static_cast<size_t>(end) <= extent;
  };
  return fits(r.x_begin, r.x_end, width) && fits(r.y_begin, r.y_end, height) &&
         fits(r.z_begin, r.z_end, depth);
}

namespace {

constexpr int kRank       = 4;
constexpr int kBlockSize  = 256;
constexpr int kDepthAxis  = 1;
constexpr int kHeightAxis = 2;
constexpr int kWidthAxis  = 3;

inline void check(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::invalid_argument("SpectralCuts: " + msg);
  }
}

/// Element strides of the [N, Nz, Hy, Hx] input, which may be a strided view.
struct Strides {
  size_t n, z, y, x;
};

__device__ float weight(float frequency, int power) {
  return power == 0 ? 1.0f : (power == 1 ? frequency : frequency * frequency);
}

// ---- Kernels: one thread per output pixel -------------------------------------------------------

__global__ void xy_kernel(const float *__restrict__ volume, Strides s, float *__restrict__ output,
                          size_t frames, size_t depth, size_t height, size_t width, int z_begin,
                          int z_end, bool mirror, int power, float step, float mirror_shift) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= frames * height * width) {
    return;
  }
  const size_t x     = i % width;
  const size_t y     = (i / width) % height;
  const size_t n     = i / (width * height);
  const float *pixel = volume + n * s.n + y * s.y + x * s.x;

  float sum = 0.0f;
  for (int k = z_begin; k < z_end; ++k) {
    sum += weight(static_cast<float>(k) * step, power) * pixel[static_cast<size_t>(k) * s.z];
  }
  const int count = z_end - z_begin;
  if (mirror) {
    const size_t first = depth - static_cast<size_t>(z_end);
    for (int j = 0; j < count; ++j) {
      const float frequency = static_cast<float>(z_begin + j) * step - mirror_shift;
      sum += weight(frequency, power) * pixel[(first + static_cast<size_t>(j)) * s.z];
    }
  }
  output[i] = sum / static_cast<float>(mirror ? 2 * count : count);
}

__global__ void xz_kernel(const float *__restrict__ volume, Strides s, float *__restrict__ output,
                          size_t frames, size_t depth, size_t width, int y_begin, int y_end) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= depth * width) {
    return;
  }
  const size_t x   = i % width;
  const size_t z   = i / width;
  float        sum = 0.0f;
  for (size_t n = 0; n < frames; ++n) {
    for (int y = y_begin; y < y_end; ++y) {
      sum += volume[n * s.n + z * s.z + static_cast<size_t>(y) * s.y + x * s.x];
    }
  }
  output[i] = sum / static_cast<float>(frames * static_cast<size_t>(y_end - y_begin));
}

__global__ void yz_kernel(const float *__restrict__ volume, Strides s, float *__restrict__ output,
                          size_t frames, size_t depth, size_t height, int x_begin, int x_end) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= height * depth) {
    return;
  }
  const size_t z   = i % depth;
  const size_t y   = i / depth;
  float        sum = 0.0f;
  for (size_t n = 0; n < frames; ++n) {
    for (int x = x_begin; x < x_end; ++x) {
      sum += volume[n * s.n + z * s.z + y * s.y + static_cast<size_t>(x) * s.x];
    }
  }
  output[i] = sum / static_cast<float>(frames * static_cast<size_t>(x_end - x_begin));
}

int grid_for(size_t total) { return static_cast<int>((total + kBlockSize - 1) / kBlockSize); }

class SpectralCuts : public holoflow::core::ISyncTask {
public:
  SpectralCuts(const holoflow::core::TDesc &input, SpectralCutsSettings settings,
               cudaStream_t stream)
      : settings_(std::move(settings)), stream_(stream) {
    const size_t item = holoflow::core::size_of(input.dtype);
    strides_          = {input.strides[0] / item, input.strides[kDepthAxis] / item,
                         input.strides[kHeightAxis] / item, input.strides[kWidthAxis] / item};
    frames_           = input.shape[0];
    depth_            = input.shape[kDepthAxis];
    height_           = input.shape[kHeightAxis];
    width_            = input.shape[kWidthAxis];
  }

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    handle_events(ctx);

    const auto *volume = reinterpret_cast<const float *>(ctx.inputs[0].data());
    auto       *xy     = reinterpret_cast<float *>(ctx.outputs[0].data());
    auto       *xz     = reinterpret_cast<float *>(ctx.outputs[1].data());
    auto       *yz     = reinterpret_cast<float *>(ctx.outputs[2].data());
    const auto &r      = settings_.ranges;

    xy_kernel<<<grid_for(frames_ * height_ * width_), kBlockSize, 0, stream_>>>(
        volume, strides_, xy, frames_, depth_, height_, width_, r.z_begin, r.z_end,
        settings_.mirror_z_band, settings_.weight_power, settings_.frequency_step,
        settings_.mirror_shift);
    CUDA_CHECK(cudaGetLastError());
    xz_kernel<<<grid_for(depth_ * width_), kBlockSize, 0, stream_>>>(
        volume, strides_, xz, frames_, depth_, width_, r.y_begin, r.y_end);
    CUDA_CHECK(cudaGetLastError());
    yz_kernel<<<grid_for(height_ * depth_), kBlockSize, 0, stream_>>>(
        volume, strides_, yz, frames_, depth_, height_, r.x_begin, r.x_end);
    CUDA_CHECK(cudaGetLastError());
    return holoflow::core::OpResult::Ok;
  }

private:
  void handle_events(holoflow::core::SyncCtx &ctx) {
    if (!ctx.event_reader) {
      return;
    }
    // Only the latest bands matter when the user moves the cuts faster than the graph runs.
    while (auto event = ctx.event_reader->try_pop()) {
      if (event->direction != holoflow_event::EventDirection::ToNode ||
          event->data.value("type", std::string{}) != "set_cut_ranges") {
        continue;
      }
      try {
        const auto ranges = event->data.get<SpectralCutsRanges>();
        if (ranges_fit(ranges, depth_, height_, width_)) {
          settings_.ranges = ranges;
        } else {
          logger()->warn("[SpectralCuts] ignored cut ranges outside the volume");
        }
      } catch (const std::exception &e) {
        logger()->warn("[SpectralCuts] ignored malformed cut ranges: {}", e.what());
      }
    }
  }

  SpectralCutsSettings settings_;
  cudaStream_t         stream_;
  Strides              strides_{};
  size_t               frames_ = 0;
  size_t               depth_  = 0;
  size_t               height_ = 0;
  size_t               width_  = 0;
};

} // namespace

// -------------------------------------------------------------------------------------------------
// Factory
// -------------------------------------------------------------------------------------------------

holoflow::core::InferResult
SpectralCutsFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                           const nlohmann::json                  &jsettings) const {
  using holoflow::core::DType;
  using holoflow::core::TDesc;

  const auto s = jsettings.get<SpectralCutsSettings>();
  check(input_descs.size() == 1, "expected exactly 1 input");
  const auto &in = input_descs[0];
  check(in.rank() == kRank, "input must be a [N, Nz, Hy, Hx] volume");
  check(in.mem_loc == holoflow::core::MemLoc::Device, "only Device tensors are supported");
  check(in.dtype == DType::F32, "input must be F32");
  check(s.weight_power >= 0 && s.weight_power <= 2, "weight_power must be 0, 1 or 2");

  const size_t frames = in.shape[0];
  const size_t depth  = in.shape[kDepthAxis];
  const size_t height = in.shape[kHeightAxis];
  const size_t width  = in.shape[kWidthAxis];
  check(ranges_fit(s.ranges, depth, height, width), "cut ranges outside the volume");

  return holoflow::core::InferResult{
      .input_descs   = {in},
      .output_descs  = {TDesc({frames, 1, height, width}, DType::F32, in.mem_loc),
                        TDesc({1, depth, width}, DType::F32, in.mem_loc),
                        TDesc({1, height, depth}, DType::F32, in.mem_loc)},
      .in_place      = {},
      .owned_inputs  = {false},
      .owned_outputs = {false, false, false},
      .kind          = holoflow::core::TaskKind::Sync,
  };
}

std::unique_ptr<holoflow::core::ISyncTask>
SpectralCutsFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                            const nlohmann::json                  &jsettings,
                            const holoflow::core::SyncCreateCtx   &ctx) const {
  (void)infer(input_descs, jsettings);
  return std::make_unique<SpectralCuts>(input_descs[0], jsettings.get<SpectralCutsSettings>(),
                                        ctx.stream);
}

} // namespace holotask::syncs
