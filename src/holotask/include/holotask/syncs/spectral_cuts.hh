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

#include <nlohmann/json.hpp>
#include <span>

#include "holoflow/core/tasks.hh"

namespace holotask::syncs {

// -------------------------------------------------------------------------------------------------
// Settings
// -------------------------------------------------------------------------------------------------

/// Half-open X, Y and Z bands of a spectral volume. They can change while the graph runs: a
/// "set_cut_ranges" event carrying these fields replaces them from the next execution on.
struct SpectralCutsRanges {
  int x_begin = 0;
  int x_end   = 1;
  int y_begin = 0;
  int y_end   = 1;
  int z_begin = 0;
  int z_end   = 1;

  bool operator==(const SpectralCutsRanges &) const = default;
};

/// Builds the three views of a device [N, Nz, Hy, Hx] spectral volume. An F32 volume is read as
/// is; a CF32 volume is read as its magnitude, so no separate abs pass is needed:
///   - output 0, XY [N, 1, Hy, Hx]: weighted mean of the Z band, per frame;
///   - output 1, XZ [1, Nz, Hx]: mean of the Y band and of the frames;
///   - output 2, YZ [1, Hy, Nz]: mean of the X band and of the frames.
/// The output shapes do not depend on the bands, so they can move without rebuilding the graph.
struct SpectralCutsSettings {
  SpectralCutsRanges ranges;

  /// Also averages the mirrored band [Nz - z_end, Nz - z_begin) into XY (two-sided FFT).
  bool mirror_z_band = false;
  /// XY weights bin k by f^weight_power, with f = k * frequency_step (0, 1 or 2).
  int weight_power = 0;
  /// Reads the volume fftshifted along Y and X, so the bands are in the shifted coordinates.
  bool fft_shift_xy = false;
  /// Frequency step between two bins of the Z axis.
  float frequency_step = 1.0f;
  /// The j-th mirrored bin is weighted with f = (z_begin + j) * frequency_step - mirror_shift.
  float mirror_shift = 0.0f;

  bool operator==(const SpectralCutsSettings &) const = default;
};

void to_json(nlohmann::json &j, const SpectralCutsRanges &r);
void from_json(const nlohmann::json &j, SpectralCutsRanges &r);
void to_json(nlohmann::json &j, const SpectralCutsSettings &s);
void from_json(const nlohmann::json &j, SpectralCutsSettings &s);

/// True when every band is non-empty and inside a [Nz, Hy, Hx] volume.
bool ranges_fit(const SpectralCutsRanges &r, size_t depth, size_t height, size_t width);

// -------------------------------------------------------------------------------------------------
// Factory
// -------------------------------------------------------------------------------------------------

class SpectralCutsFactory : public holoflow::core::ISyncTaskFactory {
public:
  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc> input_descs,
                                    const nlohmann::json &jsettings) const override;

  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
         const holoflow::core::SyncCreateCtx &ctx) const override;
};

} // namespace holotask::syncs
