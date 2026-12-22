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

#include <cstddef>
#include <memory>
#include <vector>

#include "holoflow/runtime/probes.hh"
#include "pipeline/graph_builder_tasks.hh"

// Registry fakes shared by the graph builder tests: they infer shapes without touching any device.
namespace holovibes::pipeline::test_support {

constexpr size_t kFrameSize = 4;

// Only the file reader and UI display are replaced; all processing inference is real.
class SourceFactory final : public holoflow::core::ISyncTaskFactory {
public:
  explicit SourceFactory(holoflow::core::DType dtype = holoflow::core::DType::U8,
                         size_t width = kFrameSize, size_t height = kFrameSize)
      : dtype_(dtype), height_(height), width_(width) {}

  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc>,
                                    const nlohmann::json &settings) const override {
    using namespace holoflow::core;
    const auto source = settings.get<holotask::sources::HolofileSettings>();
    const auto location =
        source.load_kind == holotask::sources::HolofileSettings::LoadKind::GPUCached
            ? MemLoc::Device
            : MemLoc::Host;
    return {.input_descs   = {},
            .output_descs  = {TDesc({static_cast<size_t>(source.batch_size), height_, width_},
                                    dtype_, location)},
            .in_place      = {},
            .owned_inputs  = {},
            .owned_outputs = {false},
            .kind          = TaskKind::Sync};
  }
  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc>, const nlohmann::json &,
         const holoflow::core::SyncCreateCtx &) const override {
    return nullptr;
  }

private:
  holoflow::core::DType dtype_;
  size_t                height_;
  size_t                width_;
};

// Display task that drops its frames, so graphs that run can still reach their views.
class DiscardDisplay final : public holoflow::core::ISyncTask {
public:
  holoflow::core::OpResult execute(holoflow::core::SyncCtx &) override {
    return holoflow::core::OpResult::Ok;
  }
};

class DisplayFactory final : public holoflow::core::ISyncTaskFactory {
public:
  // When given, receives the shape of the tensor the view would display.
  explicit DisplayFactory(std::vector<size_t> *received_shape = nullptr)
      : received_shape_(received_shape) {}

  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc> inputs,
                                    const nlohmann::json &) const override {
    if (received_shape_ != nullptr) {
      *received_shape_ = inputs.front().shape;
    }
    return {.input_descs   = {inputs.begin(), inputs.end()},
            .output_descs  = {},
            .in_place      = {},
            .owned_inputs  = {false},
            .owned_outputs = {},
            .kind          = holoflow::core::TaskKind::Sync};
  }
  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc>, const nlohmann::json &,
         const holoflow::core::SyncCreateCtx &) const override {
    return std::make_unique<DiscardDisplay>();
  }

private:
  std::vector<size_t> *received_shape_;
};

// Registers every processing task of the Fresnel + FFT pipeline; sources and displays excluded.
inline void register_processing_tasks(holoflow::core::Registry &registry) {
  holoflow::runtime::register_probes(registry);
  registry.register_sync("Memcpy", std::make_unique<holotask::syncs::MemcpyFactory>());
  registry.register_sync("Conversion", std::make_unique<holotask::syncs::ConversionFactory>());
  registry.register_sync("Reshape", std::make_unique<holonp::ReshapeFactory>());
  registry.register_sync("FFT", std::make_unique<holonp::FFTFactory>());
  registry.register_sync("Slice", std::make_unique<holonp::SliceFactory>());
  registry.register_sync("Copy", std::make_unique<holonp::CopyFactory>());
  registry.register_sync("AsContiguousArray", std::make_unique<holonp::AsContiguousArrayFactory>());
  registry.register_sync("Transpose", std::make_unique<holonp::TransposeFactory>());
  registry.register_sync("Concatenate", std::make_unique<holonp::ConcatenateFactory>());
  registry.register_sync("FresnelDiffraction",
                         std::make_unique<holotask::syncs::FresnelDiffractionFactory>());
  registry.register_sync("Mean", std::make_unique<holonp::MeanFactory>());
  registry.register_sync("Abs", std::make_unique<holonp::AbsFactory>());
  registry.register_sync("AngularSpectrum",
                         std::make_unique<holotask::syncs::AngularSpectrumFactory>());
  registry.register_sync("PctClip", std::make_unique<holotask::syncs::PctClipFactory>());
  registry.register_sync("SpectralCuts", std::make_unique<holotask::syncs::SpectralCutsFactory>());
  registry.register_sync("FfmpegWriter", std::make_unique<holotask::sinks::FfmpegFactory>());
  registry.register_async("BatchQueue", std::make_unique<holotask::asyncs::BatchQueueFactory>());
  registry.register_async("DualReaderBatchQueue",
                          std::make_unique<holotask::asyncs::DualReaderBatchQueueFactory>());
  registry.register_async("SlidingAverage",
                          std::make_unique<holotask::asyncs::SlidingAverageFactory>());
}

} // namespace holovibes::pipeline::test_support
