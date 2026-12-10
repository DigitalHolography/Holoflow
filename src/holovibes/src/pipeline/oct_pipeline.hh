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

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>

#include <nlohmann/json.hpp>

#include "holoflow/core/graph_spec.hh"

namespace holoflow::core {
class Registry;
}

namespace holovibes::pipeline {

// -------------------------------------------------------------------------------------------------
// OCT settings
// -------------------------------------------------------------------------------------------------

/// Ring band-pass applied in the Angular Spectrum frequency plane, radii in frequency pixels.
struct OctFilter {
  int inner = 20;
  int outer = 362;

  bool operator==(const OctFilter &) const = default;
};

/// Reconstruction of one OCT volume: `window` frames are propagated to the temporal focus, then
/// Fourier-transformed along time so that each temporal frequency is one depth plane.
struct OctSettings {
  int                      window           = 512;
  double                   temporal_focus_m = 0.002;
  double                   temporal_pitch_m = 12e-6;
  std::optional<OctFilter> filter           = OctFilter{};
  bool                     playback         = true;
  int                      playback_fps     = 20; ///< Reconstructed windows per second.

  bool operator==(const OctSettings &) const = default;
};

void to_json(nlohmann::json &j, const OctFilter &f);
void from_json(const nlohmann::json &j, OctFilter &f);
void to_json(nlohmann::json &j, const OctSettings &s);
void from_json(const nlohmann::json &j, OctSettings &s);

// -------------------------------------------------------------------------------------------------
// OCT reconstruction graph
// -------------------------------------------------------------------------------------------------

/// The FFT over time needs at least two frames to separate depth from the DC plane.
inline constexpr int kOctMinWindow = 2;

/// Fastest window playback the OCT viewer offers.
inline constexpr int kMaxOctPlaybackFps = 240;

/// Largest complex working tensor (window x height x width CF32) the reconstruction may allocate.
inline constexpr std::uint64_t kOctMaxWorkingBytes = std::uint64_t{4} << 30;

/// Registry kind of the sink that receives the reconstructed [window, height, width] F32 volume.
inline constexpr std::string_view kOctVolumeKind = "OctVolume";

/// Frame geometry of a recording, read from its header.
struct OctSource {
  int width  = 0;
  int height = 0;
  int frames = 0;
};

OctSource inspect_oct_source(const std::filesystem::path &path);

/// Throws std::invalid_argument when the settings cannot be reconstructed from `source`.
void validate_oct_settings(const OctSettings &settings, const OctSource &source);

/// Holofile -> device -> F32 -> Angular Spectrum -> FFT over time -> magnitude -> OctVolume.
/// One batch is one window; the reader walks the whole recording, wraps to its start when no full
/// window remains, and paces itself to `settings.playback_fps` windows per second.
/// `settings` must already have passed validate_oct_settings for `source`.
holoflow::core::GraphSpec build_oct_graph(holoflow::core::Registry    &registry,
                                          const std::filesystem::path &path,
                                          const OctSource &source, const OctSettings &settings,
                                          float wavelength_m);

} // namespace holovibes::pipeline
