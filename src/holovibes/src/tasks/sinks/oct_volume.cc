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

#include "oct_volume.hh"

#include <stdexcept>

namespace holovibes::tasks::sinks {

namespace {

constexpr size_t kVolumeRank = 3;

class OctVolumeCopy : public holoflow::core::ISyncTask {
public:
  OctVolumeCopy(OctVolume *target, cudaStream_t stream) : target_(target), stream_(stream) {}

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    {
      // Readers must never see a half-copied volume.
      const std::lock_guard lock(target_->mutex);
      CUDA_CHECK(cudaMemcpyAsync(target_->data.get(), ctx.inputs[0].data(),
                                 target_->desc.num_bytes(), cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    if (target_->on_written) {
      target_->on_written();
    }
    return holoflow::core::OpResult::Ok;
  }

private:
  OctVolume   *target_;
  cudaStream_t stream_;
};

} // namespace

OctVolumeFactory::OctVolumeFactory(OctVolume *target) : target_(target) {}

holoflow::core::InferResult
OctVolumeFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                        const nlohmann::json &) const {
  using holoflow::core::DType;
  using holoflow::core::MemLoc;
  if (input_descs.size() != 1) {
    throw std::invalid_argument("OctVolume: expected exactly 1 input");
  }
  const auto &in         = input_descs[0];
  const auto  contiguous = holoflow::core::TDesc(in.shape, in.dtype, in.mem_loc);
  if (in.rank() != kVolumeRank || in.dtype != DType::F32 || in.mem_loc != MemLoc::Device ||
      in.strides != contiguous.strides) {
    throw std::invalid_argument(
        "OctVolume: input must be a contiguous device F32 [Z, Y, X] volume");
  }
  return holoflow::core::InferResult{
      .input_descs   = {in},
      .output_descs  = {},
      .in_place      = {},
      .owned_inputs  = {false},
      .owned_outputs = {},
      .kind          = holoflow::core::TaskKind::Sync,
  };
}

std::unique_ptr<holoflow::core::ISyncTask>
OctVolumeFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                         const nlohmann::json                  &jsettings,
                         const holoflow::core::SyncCreateCtx   &ctx) const {
  (void)infer(input_descs, jsettings);
  const auto &in = input_descs[0];
  if (!target_->data || target_->desc.shape != in.shape) {
    target_->data.reset();
    target_->data = curaii::make_unique_device_ptr<float>(in.num_bytes() / sizeof(float));
    target_->desc = holoflow::core::TDesc(in.shape, in.dtype, in.mem_loc);
  }
  return std::make_unique<OctVolumeCopy>(target_, ctx.stream);
}

} // namespace holovibes::tasks::sinks
