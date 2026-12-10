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

#include "oct_session.hh"

#include <array>
#include <atomic>
#include <chrono>
#include <string>

#include "holoflow/runtime/compiler.hh"
#include "holoflow/runtime/graph_exec.hh"
#include "holonp/abs.hh"
#include "holonp/fft.hh"
#include "holotask/sources/holofile.hh"
#include "holotask/syncs/angular_spectrum.hh"
#include "holotask/syncs/conversion.hh"
#include "holotask/syncs/memcpy.hh"
#include "holotask/syncs/volume_slice.hh"

namespace holovibes::pipeline {

namespace {

// Axes of the [depth, height, width] OCT volume.
constexpr size_t kDepthAxis  = 0;
constexpr size_t kHeightAxis = 1;
constexpr size_t kWidthAxis  = 2;
// Scheduler metrics are never read for an offline window; keep the scheduler's default period.
constexpr std::chrono::milliseconds kMetricsInterval{1000};

void register_oct_tasks(holoflow::core::Registry &registry, tasks::sinks::OctVolume *volume) {
  registry.register_sync("Holofile", std::make_unique<holotask::sources::HolofileFactory>());
  registry.register_sync("Memcpy", std::make_unique<holotask::syncs::MemcpyFactory>());
  registry.register_sync("Conversion", std::make_unique<holotask::syncs::ConversionFactory>());
  registry.register_sync("AngularSpectrum",
                         std::make_unique<holotask::syncs::AngularSpectrumFactory>());
  registry.register_sync("FFT", std::make_unique<holonp::FFTFactory>());
  registry.register_sync("Abs", std::make_unique<holonp::AbsFactory>());
  registry.register_sync(std::string(kOctVolumeKind),
                         std::make_unique<tasks::sinks::OctVolumeFactory>(volume));
}

} // namespace

OctSession::OctSession() { register_oct_tasks(registry_, &volume_); }

OctSession::~OctSession() = default;

void OctSession::reconstruct(const std::filesystem::path &path, const OctSettings &settings,
                             float wavelength_m) {
  const OctSource source = inspect_oct_source(path);
  validate_oct_settings(settings, source);
  path_         = path;
  settings_     = settings;
  source_       = source;
  wavelength_m_ = wavelength_m;
  run_window(0);
}

void OctSession::advance() {
  const int next = first_frame_ + settings_.window;
  run_window(next + settings_.window <= source_.frames ? next : 0);
}

void OctSession::run_window(int first_frame) {
  const auto spec = build_oct_graph(registry_, path_, settings_, wavelength_m_, first_frame);
  holoflow::runtime::Compiler compiler(registry_,
                                       {.verbose_tracing = false, .enable_profiling = false});
  compiled_ = compiler.compile(spec, std::move(compiled_));

  // The OctVolume sink ends the run after one window. Like the live pipeline, a task failure at
  // run time aborts the process: unusable settings are rejected by validate_oct_settings first.
  holoflow::runtime::Scheduler scheduler(compiled_->graph, compiled_->sections,
                                         compiled_->resources, kMetricsInterval, {});
  scheduler.start();
  scheduler.wait();
  for (auto &[id, stream] : compiled_->resources.streams) {
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  }

  const auto &shape = volume_.desc.shape;
  geometry_ = OctGeometry(static_cast<int>(shape[kDepthAxis]), static_cast<int>(shape[kHeightAxis]),
                          static_cast<int>(shape[kWidthAxis]));
  first_frame_ = first_frame;
}

QByteArray OctSession::slice(const OctCut &cut) {
  const holotask::syncs::VolumeSliceSettings settings{
      .axis = cut.axis, .index = cut.index, .count = cut.count, .transpose_output = cut.transpose};
  const holotask::syncs::VolumeSliceFactory factory;
  const nlohmann::json                      jsettings = settings;
  const auto infer = factory.infer(std::array{volume_.desc}, jsettings);
  const auto task  = factory.create(std::array{volume_.desc}, jsettings, {slice_stream_.get()});

  const auto &plane_desc = infer.output_descs[0];
  const auto  pixels     = plane_desc.num_bytes() / sizeof(float);
  if (pixels > plane_capacity_) {
    plane_          = curaii::make_unique_device_ptr<float>(pixels);
    plane_capacity_ = pixels;
  }

  holoflow::core::Storage volume_storage{.mem_loc = holoflow::core::MemLoc::Device,
                                         .bytes   = volume_.desc.num_bytes(),
                                         .ptr = reinterpret_cast<std::byte *>(volume_.data.get())};
  holoflow::core::Storage plane_storage{.mem_loc = holoflow::core::MemLoc::Device,
                                        .bytes   = plane_desc.num_bytes(),
                                        .ptr     = reinterpret_cast<std::byte *>(plane_.get())};
  std::array        inputs{holoflow::core::TView{.desc = volume_.desc, .storage = &volume_storage}};
  std::array        outputs{holoflow::core::TView{.desc = plane_desc, .storage = &plane_storage}};
  std::atomic<bool> cancelled{false};
  holoflow::core::SyncCtx ctx{.inputs = inputs, .outputs = outputs, .cancelled = &cancelled};
  (void)task->execute(ctx);

  QByteArray bytes(static_cast<qsizetype>(plane_desc.num_bytes()), Qt::Uninitialized);
  CUDA_CHECK(cudaMemcpyAsync(bytes.data(), plane_.get(), plane_desc.num_bytes(),
                             cudaMemcpyDeviceToHost, slice_stream_.get()));
  CUDA_CHECK(cudaStreamSynchronize(slice_stream_.get()));
  return bytes;
}

} // namespace holovibes::pipeline
