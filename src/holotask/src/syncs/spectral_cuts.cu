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

#include <cuComplex.h>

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
                     {"fft_shift_xy", s.fft_shift_xy},
                     {"weight_power", s.weight_power},
                     {"frequency_step", s.frequency_step},
                     {"mirror_shift", s.mirror_shift}};
}

void from_json(const nlohmann::json &j, SpectralCutsSettings &s) {
  const SpectralCutsSettings defaults;
  s.ranges         = j.value("ranges", defaults.ranges);
  s.mirror_z_band  = j.value("mirror_z_band", defaults.mirror_z_band);
  s.fft_shift_xy   = j.value("fft_shift_xy", defaults.fft_shift_xy);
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

/// Element strides of the [N, Nz, Hy, Hx] input, which may be a strided view, and the fftshift
/// offsets of the Y and X axes (0 when not shifted).
struct Layout {
  size_t n, z, y, x;
  size_t shift_y, shift_x;
  size_t height, width;
};

__device__ float weight(float frequency, int power) {
  return power == 0 ? 1.0f : (power == 1 ? frequency : frequency * frequency);
}

__device__ float magnitude(float v) { return v; }
__device__ float magnitude(cuFloatComplex v) { return sqrtf(v.x * v.x + v.y * v.y); }

/// Offset of the displayed (n, y, x) column, the Y and X shifts applied.
__device__ size_t column_offset(const Layout &l, size_t n, size_t y, size_t x) {
  const size_t src_y = y + l.shift_y < l.height ? y + l.shift_y : y + l.shift_y - l.height;
  const size_t src_x = x + l.shift_x < l.width ? x + l.shift_x : x + l.shift_x - l.width;
  return n * l.n + src_y * l.y + src_x * l.x;
}

// ---- Kernels: one thread per output pixel -------------------------------------------------------

template <typename T>
__global__ void xy_kernel(const T *__restrict__ volume, Layout l, float *__restrict__ output,
                          size_t frames, size_t depth, int z_begin, int z_end, bool mirror,
                          int power, float step, float mirror_shift) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= frames * l.height * l.width) {
    return;
  }
  const size_t x     = i % l.width;
  const size_t y     = (i / l.width) % l.height;
  const size_t n     = i / (l.width * l.height);
  const T     *pixel = volume + column_offset(l, n, y, x);

  float sum = 0.0f;
  for (int k = z_begin; k < z_end; ++k) {
    sum += weight(static_cast<float>(k) * step, power) *
           magnitude(pixel[static_cast<size_t>(k) * l.z]);
  }
  const int count = z_end - z_begin;
  if (mirror) {
    const size_t first = depth - static_cast<size_t>(z_end);
    for (int j = 0; j < count; ++j) {
      const float frequency = static_cast<float>(z_begin + j) * step - mirror_shift;
      sum += weight(frequency, power) * magnitude(pixel[(first + static_cast<size_t>(j)) * l.z]);
    }
  }
  output[i] = sum / static_cast<float>(mirror ? 2 * count : count);
}

template <typename T>
__global__ void xz_kernel(const T *__restrict__ volume, Layout l, float *__restrict__ output,
                          size_t frames, size_t depth, int y_begin, int y_end) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= depth * l.width) {
    return;
  }
  const size_t x   = i % l.width;
  const size_t z   = i / l.width;
  float        sum = 0.0f;
  for (size_t n = 0; n < frames; ++n) {
    for (int y = y_begin; y < y_end; ++y) {
      sum += magnitude(volume[column_offset(l, n, static_cast<size_t>(y), x) + z * l.z]);
    }
  }
  output[i] = sum / static_cast<float>(frames * static_cast<size_t>(y_end - y_begin));
}

template <typename T>
__global__ void yz_kernel(const T *__restrict__ volume, Layout l, float *__restrict__ output,
                          size_t frames, size_t depth, int x_begin, int x_end) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= l.height * depth) {
    return;
  }
  const size_t z   = i % depth;
  const size_t y   = i / depth;
  float        sum = 0.0f;
  for (size_t n = 0; n < frames; ++n) {
    for (int x = x_begin; x < x_end; ++x) {
      sum += magnitude(volume[column_offset(l, n, y, static_cast<size_t>(x)) + z * l.z]);
    }
  }
  output[i] = sum / static_cast<float>(frames * static_cast<size_t>(x_end - x_begin));
}

int grid_for(size_t total) { return static_cast<int>((total + kBlockSize - 1) / kBlockSize); }

class SpectralCuts : public holoflow::core::ISyncTask {
public:
  SpectralCuts(const holoflow::core::TDesc &input, SpectralCutsSettings settings,
               cudaStream_t stream)
      : settings_(std::move(settings)), stream_(stream),
        complex_(input.dtype == holoflow::core::DType::CF32) {
    const size_t item = holoflow::core::size_of(input.dtype);
    frames_           = input.shape[0];
    depth_            = input.shape[kDepthAxis];
    layout_.n         = input.strides[0] / item;
    layout_.z         = input.strides[kDepthAxis] / item;
    layout_.y         = input.strides[kHeightAxis] / item;
    layout_.x         = input.strides[kWidthAxis] / item;
    layout_.height    = input.shape[kHeightAxis];
    layout_.width     = input.shape[kWidthAxis];
    // Same offsets as holonp::fftshift: displayed index i reads source (i + n - n / 2) mod n.
    if (settings_.fft_shift_xy) {
      layout_.shift_y = layout_.height - layout_.height / 2;
      layout_.shift_x = layout_.width - layout_.width / 2;
    }
  }

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    handle_events(ctx);
    if (complex_) {
      launch(reinterpret_cast<const cuFloatComplex *>(ctx.inputs[0].data()), ctx);
    } else {
      launch(reinterpret_cast<const float *>(ctx.inputs[0].data()), ctx);
    }
    return holoflow::core::OpResult::Ok;
  }

private:
  template <typename T> void launch(const T *volume, holoflow::core::SyncCtx &ctx) {
    auto       *xy     = reinterpret_cast<float *>(ctx.outputs[0].data());
    auto       *xz     = reinterpret_cast<float *>(ctx.outputs[1].data());
    auto       *yz     = reinterpret_cast<float *>(ctx.outputs[2].data());
    const auto &r      = settings_.ranges;
    const auto  height = layout_.height;
    const auto  width  = layout_.width;

    xy_kernel<<<grid_for(frames_ * height * width), kBlockSize, 0, stream_>>>(
        volume, layout_, xy, frames_, depth_, r.z_begin, r.z_end, settings_.mirror_z_band,
        settings_.weight_power, settings_.frequency_step, settings_.mirror_shift);
    CUDA_CHECK(cudaGetLastError());
    xz_kernel<<<grid_for(depth_ * width), kBlockSize, 0, stream_>>>(volume, layout_, xz, frames_,
                                                                     depth_, r.y_begin, r.y_end);
    CUDA_CHECK(cudaGetLastError());
    yz_kernel<<<grid_for(height * depth_), kBlockSize, 0, stream_>>>(volume, layout_, yz, frames_,
                                                                      depth_, r.x_begin, r.x_end);
    CUDA_CHECK(cudaGetLastError());
  }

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
        if (ranges_fit(ranges, depth_, layout_.height, layout_.width)) {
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
  bool                 complex_ = false;
  Layout               layout_{};
  size_t               frames_ = 0;
  size_t               depth_  = 0;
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
  check(in.dtype == DType::F32 || in.dtype == DType::CF32, "input must be F32 or CF32");
  const size_t item = holoflow::core::size_of(in.dtype);
  check(in.strides.size() == kRank, "expected one stride per axis");
  for (const auto stride : in.strides)
    check(stride >= 0 && static_cast<size_t>(stride) % item == 0,
          "expected nonnegative whole-element strides");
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
