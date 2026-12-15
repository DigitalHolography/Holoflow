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

#include "oct_pipeline.hh"

#include <algorithm>
#include <cstdint>
#include <format>
#include <limits>
#include <stdexcept>

#include "graph_builder_tasks.hh"
#include "holofile/holofile.hh"

namespace holovibes::pipeline {

// -------------------------------------------------------------------------------------------------
// JSON serialization
// -------------------------------------------------------------------------------------------------

void to_json(nlohmann::json &j, const OctFilter &f) {
  j = nlohmann::json{{"inner", f.inner}, {"outer", f.outer}};
}

void from_json(const nlohmann::json &j, OctFilter &f) {
  const OctFilter defaults;
  f.inner = j.value("inner", defaults.inner);
  f.outer = j.value("outer", defaults.outer);
}

void to_json(nlohmann::json &j, const OctSettings &s) {
  j = nlohmann::json{{"window", s.window},
                     {"temporal_focus_m", s.temporal_focus_m},
                     {"temporal_pitch_m", s.temporal_pitch_m},
                     {"filter", s.filter ? nlohmann::json(*s.filter) : nlohmann::json(nullptr)},
                     {"playback", s.playback},
                     {"playback_fps", s.playback_fps}};
}

void from_json(const nlohmann::json &j, OctSettings &s) {
  const OctSettings defaults;
  s.window           = j.value("window", defaults.window);
  s.temporal_focus_m = j.value("temporal_focus_m", defaults.temporal_focus_m);
  s.temporal_pitch_m = j.value("temporal_pitch_m", defaults.temporal_pitch_m);
  s.filter           = defaults.filter;
  if (j.contains("filter")) {
    s.filter = j.at("filter").is_null() ? std::nullopt
                                        : std::optional<OctFilter>(j.at("filter").get<OctFilter>());
  }
  s.playback     = j.value("playback", defaults.playback);
  s.playback_fps = j.value("playback_fps", defaults.playback_fps);
}

namespace {

// The Angular Spectrum frequency shift is only an exact half-turn for even frame sides.
constexpr int kFrameSideMultiple = 2;
// Time is the batch axis of the [window, height, width] stack.
constexpr int kTimeAxis = 0;

// Bytes per pixel of the tensors alive at once. Each is window x height x width and none is
// computed in place: the raw frames (up to 16 bits), the F32 input, the CF32 Angular Spectrum and
// FFT outputs, the F32 magnitude and the F32 volume kept by the sink.
constexpr std::uint64_t kRawFrameBytesPerPixel = 2;
const std::uint64_t     kWorkingBytesPerPixel =
    kRawFrameBytesPerPixel + 3 * holoflow::core::size_of(holoflow::core::DType::F32) +
    2 * holoflow::core::size_of(holoflow::core::DType::CF32);

/// The reader paces frames, the viewer windows.
int frames_per_second(const OctSettings &settings) {
  const std::int64_t frames = std::int64_t{settings.playback_fps} * settings.window;
  return static_cast<int>(std::min<std::int64_t>(frames, std::numeric_limits<int>::max()));
}

class OctGraphBuilder : public GraphBuilderTasks {
public:
  using GraphBuilderTasks::GraphBuilderTasks;

  holoflow::core::GraphSpec build(const std::filesystem::path &path, const OctSource &source,
                                  const OctSettings &settings, float wavelength_m) {
    using holotask::syncs::AngularSpectrumSettings;
    using holotask::syncs::ConversionSettings;

    const TDesc frames =
        holofile_read({.path        = path.string(),
                       .load_kind   = holotask::sources::HolofileSettings::LoadKind::Live,
                       .start_frame = 0,
                       .end_frame   = source.frames,
                       .batch_size  = settings.window,
                       .max_fps     = frames_per_second(settings),
                       .keep_cursor = false});
    const TDesc device = memcpy(frames, {holotask::syncs::MemcpySettings::Target::Device});
    const TDesc real =
        convert(device, {ConversionSettings::Target::F32, ConversionSettings::Strategy::Real});

    std::optional<AngularSpectrumSettings::Filter> filter;
    if (settings.filter) {
      filter = AngularSpectrumSettings::Filter{.r_inner = settings.filter->inner,
                                               .r_outer = settings.filter->outer};
    }
    const auto  pitch = static_cast<float>(settings.temporal_pitch_m);
    const TDesc focused =
        angular_spectrum(real, {.lambda = wavelength_m,
                                .dx     = pitch,
                                .dy     = pitch,
                                .z      = static_cast<float>(settings.temporal_focus_m),
                                .filter = filter});
    const TDesc spectrum  = fft(focused, {.axis = kTimeAxis});
    const TDesc magnitude = abs(spectrum, {});
    make_unary_sync_node(kOctVolumeKind, kOctVolumeKind, kOctVolumeKind, magnitude,
                         nlohmann::json::object());
    return g_;
  }
};

} // namespace

// -------------------------------------------------------------------------------------------------
// Source inspection and validation
// -------------------------------------------------------------------------------------------------

OctSource inspect_oct_source(const std::filesystem::path &path) {
  const auto header = holofile::Reader(path.string()).header();
  return {.width  = static_cast<int>(header.frame_width),
          .height = static_cast<int>(header.frame_height),
          .frames = static_cast<int>(header.frame_count)};
}

void validate_oct_settings(const OctSettings &settings, const OctSource &source) {
  if (source.width % kFrameSideMultiple != 0 || source.height % kFrameSideMultiple != 0) {
    throw std::invalid_argument(std::format(
        "OCT needs even frame dimensions, the recording is {} x {}.", source.width, source.height));
  }
  if (settings.window < kOctMinWindow || settings.window > source.frames) {
    throw std::invalid_argument(
        std::format("OCT window must be between {} and {} frames.", kOctMinWindow, source.frames));
  }
  const std::uint64_t working_bytes = std::uint64_t(settings.window) * std::uint64_t(source.width) *
                                      std::uint64_t(source.height) * kWorkingBytesPerPixel;
  if (working_bytes > kOctMaxWorkingBytes) {
    throw std::invalid_argument(
        std::format("OCT window of {} frames needs {} MiB of GPU memory, the limit is {} MiB.",
                    settings.window, working_bytes >> 20, kOctMaxWorkingBytes >> 20));
  }
}

holoflow::core::GraphSpec build_oct_graph(holoflow::core::Registry    &registry,
                                          const std::filesystem::path &path,
                                          const OctSource &source, const OctSettings &settings,
                                          float wavelength_m) {
  return OctGraphBuilder(registry).build(path, source, settings, wavelength_m);
}

} // namespace holovibes::pipeline
