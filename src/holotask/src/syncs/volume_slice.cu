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

#include "holotask/syncs/volume_slice.hh"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "curaii/cuda.hh"

namespace holotask::syncs {

// -------------------------------------------------------------------------------------------------
// JSON serialization
// -------------------------------------------------------------------------------------------------

void to_json(nlohmann::json &j, const VolumeSliceSettings &s) {
  j = nlohmann::json{{"axis", s.axis},
                     {"index", s.index},
                     {"count", s.count},
                     {"transpose_output", s.transpose_output}};
}

void from_json(const nlohmann::json &j, VolumeSliceSettings &s) {
  const VolumeSliceSettings defaults;
  s.axis             = j.value("axis", defaults.axis);
  s.index            = j.value("index", defaults.index);
  s.count            = j.value("count", defaults.count);
  s.transpose_output = j.value("transpose_output", defaults.transpose_output);
}

namespace {

constexpr int kVolumeRank = 3;
constexpr int kZAxis      = 0;
constexpr int kYAxis      = 1;
constexpr int kBlockSize  = 256;

inline void check(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::invalid_argument("VolumeSlice: " + msg);
  }
}

bool is_c_contiguous(const holoflow::core::TDesc &desc) {
  if (desc.shape.size() != desc.strides.size()) {
    return false;
  }
  size_t expected = holoflow::core::size_of(desc.dtype);
  for (size_t i = desc.shape.size(); i-- > 0;) {
    if (desc.strides[i] < 0 || static_cast<size_t>(desc.strides[i]) != expected) {
      return false;
    }
    expected *= desc.shape[i];
  }
  return true;
}

// ---- Kernel: one thread per output pixel --------------------------------------------------------

__global__ void slice_kernel(const float *__restrict__ volume, float *__restrict__ output,
                             size_t rows, size_t cols, size_t height, size_t width, int axis,
                             int index, int count, bool transpose) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * cols) {
    return;
  }
  // (a, b): coordinates along the first and second remaining axes, before the optional swap.
  const size_t a = transpose ? i % cols : i / cols;
  const size_t b = transpose ? i / cols : i % cols;
  size_t       z = a, y = b, x = b;
  if (axis == kZAxis) {
    z = static_cast<size_t>(index);
    y = a;
  } else if (axis == kYAxis) {
    y = static_cast<size_t>(index);
  } else {
    y = b;
    x = static_cast<size_t>(index);
  }
  const size_t first  = (z * height + y) * width + x;
  const size_t stride = axis == kZAxis ? height * width : (axis == kYAxis ? width : 1);
  float        sum    = 0.0f;
  for (int plane = 0; plane < count; ++plane) {
    sum += volume[first + static_cast<size_t>(plane) * stride];
  }
  output[i] = sum / static_cast<float>(count);
}

class VolumeSlice : public holoflow::core::ISyncTask {
public:
  VolumeSlice(holoflow::core::TDesc input, VolumeSliceSettings settings, cudaStream_t stream)
      : input_(std::move(input)), settings_(settings), stream_(stream) {}

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    const auto  &out   = ctx.outputs[0].desc;
    const size_t rows  = out.shape[0];
    const size_t cols  = out.shape[1];
    const auto   total = rows * cols;
    const int    grid  = static_cast<int>((total + kBlockSize - 1) / kBlockSize);
    slice_kernel<<<grid, kBlockSize, 0, stream_>>>(
        reinterpret_cast<const float *>(ctx.inputs[0].data()),
        reinterpret_cast<float *>(ctx.outputs[0].data()), rows, cols, input_.shape[kYAxis],
        input_.shape[kVolumeRank - 1], settings_.axis, settings_.index, settings_.count,
        settings_.transpose_output);
    CUDA_CHECK(cudaGetLastError());
    return holoflow::core::OpResult::Ok;
  }

private:
  holoflow::core::TDesc input_;
  VolumeSliceSettings   settings_;
  cudaStream_t          stream_;
};

} // namespace

// -------------------------------------------------------------------------------------------------
// Factory
// -------------------------------------------------------------------------------------------------

holoflow::core::InferResult
VolumeSliceFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                          const nlohmann::json                  &jsettings) const {
  const auto s = jsettings.get<VolumeSliceSettings>();
  check(input_descs.size() == 1, "expected exactly 1 input");
  const auto &in = input_descs[0];
  check(in.rank() == kVolumeRank, "input must be a [Z, Y, X] volume");
  check(in.mem_loc == holoflow::core::MemLoc::Device, "only Device tensors are supported");
  check(in.dtype == holoflow::core::DType::F32, "input must be F32");
  check(is_c_contiguous(in), "input must be C-contiguous");
  check(s.axis >= 0 && s.axis < kVolumeRank, "axis out of range");
  const size_t extent = in.shape[static_cast<size_t>(s.axis)];
  check(s.index >= 0 && static_cast<size_t>(s.index) < extent, "index out of range");
  check(s.count > 0 && static_cast<size_t>(s.count) <= extent - static_cast<size_t>(s.index),
        "averaged band exceeds the volume");

  std::vector<size_t> shape;
  for (int axis = 0; axis < kVolumeRank; ++axis) {
    if (axis != s.axis) {
      shape.push_back(in.shape[static_cast<size_t>(axis)]);
    }
  }
  if (s.transpose_output) {
    std::swap(shape[0], shape[1]);
  }
  return holoflow::core::InferResult{
      .input_descs   = {in},
      .output_descs  = {holoflow::core::TDesc(shape, holoflow::core::DType::F32, in.mem_loc)},
      .in_place      = {},
      .owned_inputs  = {false},
      .owned_outputs = {false},
      .kind          = holoflow::core::TaskKind::Sync,
  };
}

std::unique_ptr<holoflow::core::ISyncTask>
VolumeSliceFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                           const nlohmann::json                  &jsettings,
                           const holoflow::core::SyncCreateCtx   &ctx) const {
  (void)infer(input_descs, jsettings);
  return std::make_unique<VolumeSlice>(input_descs[0], jsettings.get<VolumeSliceSettings>(),
                                       ctx.stream);
}

} // namespace holotask::syncs
