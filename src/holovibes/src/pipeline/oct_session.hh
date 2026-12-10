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

#include <condition_variable>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>

#include <QByteArray>

#include "curaii/cuda.hh"
#include "holoflow/core/registry.hh"
#include "oct_geometry.hh"
#include "oct_pipeline.hh"
#include "tasks/sinks/oct_volume.hh"

namespace holoflow::runtime {
struct CompilerOutput;
class Scheduler;
} // namespace holoflow::runtime

namespace holovibes::pipeline {

/// Offline OCT viewer state: one running graph reconstructs the recording window after window
/// into a GPU volume, which display slices are extracted from without reconstructing again.
class OctSession {
public:
  /// Called on the graph thread after each new volume.
  using VolumeCallback = std::function<void()>;

  OctSession();
  ~OctSession();

  OctSession(const OctSession &)            = delete;
  OctSession &operator=(const OctSession &) = delete;

  /// Start playing `path` from its first window, replacing any running reconstruction, and return
  /// once the first volume is ready. Throws std::invalid_argument on unusable settings.
  void start(const std::filesystem::path &path, const OctSettings &settings, float wavelength_m,
             VolumeCallback on_volume);
  /// Stop producing volumes; the current one stays available to slice().
  void pause();
  /// Continue with the window after the current one.
  void resume();
  /// Host copy of one F32 slice of the current volume, `cut.width` x `cut.height`, row-major.
  [[nodiscard]] QByteArray slice(const OctCut &cut);

  [[nodiscard]] const OctGeometry &geometry() const { return geometry_; }

private:
  void stop();

  holoflow::core::Registry                           registry_;
  tasks::sinks::OctVolume                            volume_;
  std::unique_ptr<holoflow::runtime::CompilerOutput> compiled_;
  std::unique_ptr<holoflow::runtime::Scheduler>      scheduler_;
  OctGeometry                                        geometry_{0, 0, 0};
  curaii::CudaStream                                 slice_stream_;
  curaii::unique_device_ptr<float>                   plane_;
  size_t                                             plane_capacity_ = 0;

  // Lets start() wait for the first volume of a new run.
  std::mutex              first_volume_mutex_;
  std::condition_variable first_volume_ready_;
  bool                    first_volume_written_ = false;
};

} // namespace holovibes::pipeline
