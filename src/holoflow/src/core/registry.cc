// Copyright 2025 Digital Holography Foundation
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

#include "holoflow/core/registry.hh"

#include "parameter.hh"

#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include <limits>
#include <stdexcept>
#include <utility>

namespace holoflow::core {
namespace {

template <typename T> void encode_integer(ParameterValue &bytes, double value) {
  if (value < 0 || value > std::numeric_limits<T>::max() || std::trunc(value) != value)
    throw std::invalid_argument("Expected an unsigned integer in range for the parameter dtype");
  const auto scalar = static_cast<T>(value);
  std::memcpy(bytes.data(), &scalar, sizeof(scalar));
}

} // namespace

ParameterValue encode_parameter(const nlohmann::json &settings, const nlohmann::json &value) {
  const auto dtype    = settings.value("dtype", DType::F32);
  const bool complex  = dtype == DType::CF16 || dtype == DType::CF32;
  const bool positive = settings.value("positive", false);
  if (positive && complex)
    throw std::invalid_argument("A complex parameter cannot require a positive value");
  if (!value.is_number() && !(complex && value.is_array() && value.size() == 2 &&
                              value[0].is_number() && value[1].is_number()))
    throw std::invalid_argument("Expected a numeric scalar or a complex [real, imaginary] pair");

  ParameterValue bytes{};
  bool           nonzero = false;
  for (size_t i = 0; i < (value.is_array() ? 2U : 1U); ++i) {
    double x = (value.is_array() ? value[i] : value).get<double>();
    if (!std::isfinite(x))
      throw std::invalid_argument("Expected a finite parameter");
    switch (dtype) {
    case DType::U8:
      encode_integer<uint8_t>(bytes, x);
      break;
    case DType::U16:
      encode_integer<uint16_t>(bytes, x);
      break;
    case DType::U32:
      encode_integer<uint32_t>(bytes, x);
      break;
    case DType::F16:
    case DType::CF16: {
      const auto scalar = __double2half(x);
      x                 = __half2float(scalar);
      std::memcpy(bytes.data() + i * sizeof(scalar), &scalar, sizeof(scalar));
      break;
    }
    case DType::F32:
    case DType::CF32: {
      const auto scalar = static_cast<float>(x);
      x                 = scalar;
      std::memcpy(bytes.data() + i * sizeof(scalar), &scalar, sizeof(scalar));
      break;
    }
    }
    if (!std::isfinite(x) || (positive && x <= 0))
      throw std::invalid_argument("Invalid parameter after conversion to its dtype");
    nonzero |= x != 0;
  }
  if (settings.value("nonzero", false) && !nonzero)
    throw std::invalid_argument("Expected a nonzero parameter");
  return bytes;
}

namespace {

class SemiConstant final : public ISyncTask {
public:
  SemiConstant(cudaStream_t stream, const nlohmann::json &settings)
      : stream_(stream), key_(settings.at("key").get<std::string>()),
        size_(size_of(settings.value("dtype", DType::F32))) {
    if (settings.value("mem_loc", MemLoc::Device) == MemLoc::Device)
      staging_ = curaii::make_unique_host_ptr<std::byte>(slots * size_);
  }

  OpResult execute(SyncCtx &ctx) override {
    auto       *output = ctx.outputs[0].data();
    const auto &bytes  = ctx.parameter.values->at(key_).bytes;
    if (staging_) {
      // The scheduler retires a slot before admitting a third in-flight iteration.
      // Reusing a staging cell after two *changes* is therefore safe even across pauses.
      auto *cell = staging_.get() + next_ * size_;
      next_      = (next_ + 1) % slots;
      std::memcpy(cell, bytes.data(), size_);
      CUDA_CHECK(cudaMemcpyAsync(output, cell, size_, cudaMemcpyHostToDevice, stream_));
    } else {
      std::memcpy(output, bytes.data(), size_);
    }
    return OpResult::Ok;
  }

private:
  static constexpr size_t            slots = 2;
  cudaStream_t                       stream_;
  std::string                        key_;
  size_t                             size_;
  curaii::unique_host_ptr<std::byte> staging_;
  size_t                             next_ = 0;
};

class SemiConstantFactory final : public ISyncTaskFactory {
public:
  InferResult infer(std::span<const TDesc> inputs, const nlohmann::json &settings) const override {
    if (!inputs.empty() || settings.at("key").get<std::string>().empty())
      throw std::invalid_argument("Expected a named semi_constant source");
    const auto location = settings.value("mem_loc", MemLoc::Device);
    const auto dtype    = settings.value("dtype", DType::F32);
    encode_parameter(settings, settings.at("initial"));
    InferResult result{
        .output_descs  = {TDesc({1}, dtype, location)},
        .owned_outputs = {false},
        .kind          = TaskKind::Sync,
        .constness     = ConstInferenceState::Mutable,
    };
    return result;
  }

  std::unique_ptr<ISyncTask> create(std::span<const TDesc>, const nlohmann::json &settings,
                                    const SyncCreateCtx &ctx) const override {
    return std::make_unique<SemiConstant>(ctx.stream, settings);
  }
};

} // namespace

Registry::Registry() { register_sync("semi_constant", std::make_unique<SemiConstantFactory>()); }

void Registry::register_sync(const Key &kind, SyncPtr factory) {
  if (!factory) {
    throw std::invalid_argument("null sync factory");
  }
  if (sync_factories_.find(kind) != sync_factories_.end() ||
      async_factories_.find(kind) != async_factories_.end()) {
    throw std::invalid_argument("factory kind already registered: " + kind);
  }
  sync_factories_.emplace(kind, std::move(factory));
}

void Registry::register_async(const Key &kind, AsyncPtr factory) {
  if (!factory) {
    throw std::invalid_argument("null async factory");
  }
  if (sync_factories_.find(kind) != sync_factories_.end() ||
      async_factories_.find(kind) != async_factories_.end()) {
    throw std::invalid_argument("factory kind already registered: " + kind);
  }
  async_factories_.emplace(kind, std::move(factory));
}

const ISyncTaskFactory &Registry::get_sync(const Key &kind) const {
  auto it = sync_factories_.find(kind);
  if (it == sync_factories_.end()) {
    throw std::out_of_range("unknown sync kind: " + kind);
  }
  return *(it->second);
}

const IAsyncTaskFactory &Registry::get_async(const Key &kind) const {
  auto it = async_factories_.find(kind);
  if (it == async_factories_.end()) {
    throw std::out_of_range("unknown async kind: " + kind);
  }
  return *(it->second);
}

const ITaskFactory &Registry::get(const Key &kind) const {
  if (is_sync_registered(kind)) {
    return get_sync(kind);
  }
  if (is_async_registered(kind)) {
    return get_async(kind);
  }
  throw std::out_of_range("unknown kind: " + kind);
}

bool Registry::is_sync_registered(const Key &kind) const noexcept {
  return sync_factories_.find(kind) != sync_factories_.end();
}

bool Registry::is_async_registered(const Key &kind) const noexcept {
  return async_factories_.find(kind) != async_factories_.end();
}

bool Registry::is_registered(const Key &kind) const noexcept {
  return is_sync_registered(kind) || is_async_registered(kind);
}

} // namespace holoflow::core
