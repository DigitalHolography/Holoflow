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

#include <filesystem>
#include <memory>

#include <QByteArray>

#include "curaii/cuda.hh"
#include "holoflow/core/registry.hh"
#include "oct_geometry.hh"
#include "oct_pipeline.hh"
#include "tasks/sinks/oct_volume.hh"

namespace holoflow::runtime {
struct CompilerOutput;
}

namespace holovibes::pipeline {

/// Offline OCT viewer state: reconstructs one window of a recording into a GPU volume, keeps it,
/// and extracts display slices from it without reconstructing again.
class OctSession {
public:
  OctSession();
  ~OctSession();

  OctSession(const OctSession &)            = delete;
  OctSession &operator=(const OctSession &) = delete;

  /// Reconstruct the first window of `path`. Throws std::invalid_argument on unusable settings.
  void reconstruct(const std::filesystem::path &path, const OctSettings &settings,
                   float wavelength_m);
  /// Reconstruct the next window, starting over when the recording has no full window left.
  void advance();
  /// Host copy of one F32 slice, `cut.width` x `cut.height`, row-major.
  [[nodiscard]] QByteArray slice(const OctCut &cut);

  [[nodiscard]] const OctGeometry &geometry() const { return geometry_; }
  [[nodiscard]] int                first_frame() const { return first_frame_; }

private:
  void run_window(int first_frame);

  holoflow::core::Registry                           registry_;
  tasks::sinks::OctVolume                            volume_;
  std::unique_ptr<holoflow::runtime::CompilerOutput> compiled_;
  std::filesystem::path                              path_;
  OctSettings                                        settings_;
  OctSource                                          source_;
  float                                              wavelength_m_ = 0.0f;
  int                                                first_frame_  = 0;
  OctGeometry                                        geometry_{0, 0, 0};
  curaii::CudaStream                                 slice_stream_;
  curaii::unique_device_ptr<float>                   plane_;
  size_t                                             plane_capacity_ = 0;
};

} // namespace holovibes::pipeline
