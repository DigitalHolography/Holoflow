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

#include "holotask/syncs/conversion.hh"

#include <cuComplex.h>
#include <cub/cub.cuh>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <list>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "bug.hh"
#include "curaii/cuda.hh"
#include "holoflow/core/tasks.hh"
#include "logger.hh"

namespace holotask::syncs {

template <typename T> using DevPtr = curaii::unique_device_ptr<T>;

// -------------------------------------------------------------------------------------------------
// JSON serialization
// -------------------------------------------------------------------------------------------------

void to_json(nlohmann::json &j, const ConversionSettings::Target &t) {
  static const std::map<ConversionSettings::Target, std::string> target_to_string{
      {ConversionSettings::Target::U8, "U8"},   {ConversionSettings::Target::U16, "U16"},
      {ConversionSettings::Target::F32, "F32"}, {ConversionSettings::Target::CF32, "CF32"},
      {ConversionSettings::Target::F16, "F16"}, {ConversionSettings::Target::CF16, "CF16"},
  };

  HOLOVIBES_CHECK(target_to_string.contains(t), "Unknown target type for conversion");
  j = target_to_string.at(t);
}

void from_json(const nlohmann::json &j, ConversionSettings::Target &t) {
  static const std::map<std::string, ConversionSettings::Target> string_to_target{
      {"U8", ConversionSettings::Target::U8},   {"U16", ConversionSettings::Target::U16},
      {"F32", ConversionSettings::Target::F32}, {"CF32", ConversionSettings::Target::CF32},
      {"F16", ConversionSettings::Target::F16}, {"CF16", ConversionSettings::Target::CF16},
  };

  const std::string s = j.get<std::string>();
  if (!string_to_target.contains(s)) {
    throw std::invalid_argument("Unknown target type for conversion: " + s);
  }

  t = string_to_target.at(s);
}

void to_json(nlohmann::json &j, const ConversionSettings::Strategy &s) {
  static const std::map<ConversionSettings::Strategy, std::string> strategy_to_string{
      {ConversionSettings::Strategy::Real, "Real"},
      {ConversionSettings::Strategy::Scaled, "Scaled"},
      {ConversionSettings::Strategy::FixedRange, "FixedRange"},
      {ConversionSettings::Strategy::Modulus, "Modulus"},
      {ConversionSettings::Strategy::Argument, "Argument"},
  };

  HOLOVIBES_CHECK(strategy_to_string.contains(s), "Unknown strategy type for conversion");
  j = strategy_to_string.at(s);
}

void from_json(const nlohmann::json &j, ConversionSettings::Strategy &s) {
  static const std::map<std::string, ConversionSettings::Strategy> string_to_strategy{
      {"Real", ConversionSettings::Strategy::Real},
      {"Scaled", ConversionSettings::Strategy::Scaled},
      {"FixedRange", ConversionSettings::Strategy::FixedRange},
      {"Modulus", ConversionSettings::Strategy::Modulus},
      {"Argument", ConversionSettings::Strategy::Argument},
  };

  const std::string str = j.get<std::string>();
  if (!string_to_strategy.contains(str)) {
    throw std::invalid_argument("Unknown strategy type for conversion: " + str);
  }

  s = string_to_strategy.at(str);
}

void to_json(nlohmann::json &j, const ConversionSettings &s) {
  j = nlohmann::json{{"target", s.target}, {"strategy", s.strategy}};
  if (s.strategy == ConversionSettings::Strategy::FixedRange) {
    j["max_value"] = s.max_value;
    j["invert"]    = s.invert;
  }
}

void from_json(const nlohmann::json &j, ConversionSettings &s) {
  j.at("target").get_to(s.target);
  j.at("strategy").get_to(s.strategy);
  if (s.strategy == ConversionSettings::Strategy::FixedRange) {
    j.at("max_value").get_to(s.max_value);
    s.invert = j.value("invert", false);
  }
}

namespace {

// -------------------------------------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------------------------------------

using holoflow::core::DType;
using Target   = ConversionSettings::Target;
using Strategy = ConversionSettings::Strategy;
using Cfg      = std::tuple<DType, Target, Strategy>;

void check(bool condition, const std::string &msg) {
  if (!condition) {
    logger()->error("[ConversionFactory::infer] error: {}", msg);
    throw std::invalid_argument("ConversionFactory inference error: " + msg);
  }
}

bool is_c_contiguous(const holoflow::core::TDesc &desc) {
  if (desc.shape.size() != desc.strides.size()) {
    return false;
  }

  size_t expected = holoflow::core::size_of(desc.dtype);
  for (size_t i = desc.shape.size(); i-- > 0;) {
    if (!std::cmp_equal(desc.strides[i], expected)) {
      return false;
    }
    expected *= desc.shape[i];
  }
  return true;
}

const std::map<Cfg, DType> &cfg_to_dtype() {
  static const std::map<Cfg, DType> map{
      {{DType::U8, Target::F32, Strategy::Real}, DType::F32},
      {{DType::U16, Target::F32, Strategy::Real}, DType::F32},
      {{DType::U8, Target::F16, Strategy::Real}, DType::F16},
      {{DType::U16, Target::F16, Strategy::Real}, DType::F16},
      {{DType::F32, Target::F16, Strategy::Real}, DType::F16},
      {{DType::F16, Target::F32, Strategy::Real}, DType::F32},
      {{DType::U8, Target::CF16, Strategy::Real}, DType::CF16},
      {{DType::U16, Target::CF16, Strategy::Real}, DType::CF16},
      {{DType::F32, Target::CF16, Strategy::Real}, DType::CF16},
      {{DType::F16, Target::CF16, Strategy::Real}, DType::CF16},
      {{DType::F16, Target::CF32, Strategy::Real}, DType::CF32},
      {{DType::CF16, Target::CF32, Strategy::Real}, DType::CF32},
      {{DType::CF32, Target::CF16, Strategy::Real}, DType::CF16},

      {{DType::U8, Target::CF32, Strategy::Real}, DType::CF32},
      {{DType::U16, Target::CF32, Strategy::Real}, DType::CF32},
      {{DType::F32, Target::U8, Strategy::Scaled}, DType::U8},
      {{DType::F32, Target::U8, Strategy::FixedRange}, DType::U8},
      {{DType::F32, Target::U16, Strategy::Scaled}, DType::U16},
      {{DType::F32, Target::CF32, Strategy::Real}, DType::CF32},
      {{DType::CF32, Target::F32, Strategy::Modulus}, DType::F32},
      {{DType::CF32, Target::F32, Strategy::Argument}, DType::F32},
  };
  return map;
}

// -------------------------------------------------------------------------------------------------
// Device kernels
// -------------------------------------------------------------------------------------------------

template <class T> __device__ float2 half_conversion_read(T v) {
  return make_float2(float(v), 0.f);
}
template <> __device__ float2 half_conversion_read(__half2 v) { return __half22float2(v); }
template <> __device__ float2 half_conversion_read(cuFloatComplex v) {
  return make_float2(v.x, v.y);
}
template <class T> __device__ T half_conversion_write(float2 v);
template <> __device__ float    half_conversion_write<float>(float2 v) { return v.x; }
template <> __device__ __half   half_conversion_write<__half>(float2 v) {
  return __float2half_rn(v.x);
}
template <> __device__ __half2 half_conversion_write<__half2>(float2 v) {
  return __floats2half2_rn(v.x, v.y);
}
template <> __device__ cuFloatComplex half_conversion_write<cuFloatComplex>(float2 v) {
  return make_cuFloatComplex(v.x, v.y);
}
template <class In, class Out>
__global__ void half_conversion_kernel(const In *input, Out *output, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = half_conversion_write<Out>(half_conversion_read(input[i]));
}

__global__ void u8_f32_real_kernel(const uint8_t *idata, float *odata, int size) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    odata[idx] = static_cast<float>(idata[idx]);
  }
}

__global__ void u16_f32_real_kernel(const uint16_t *idata, float *odata, int size) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    odata[idx] = static_cast<float>(idata[idx]);
  }
}

__global__ void u8_cf32_real_kernel(const uint8_t *idata, cuFloatComplex *odata, int size) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    odata[idx] = make_cuFloatComplex(static_cast<float>(idata[idx]), 0.0f);
  }
}

__global__ void u16_cf32_real_kernel(const uint16_t *idata, cuFloatComplex *odata, int size) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    odata[idx] = make_cuFloatComplex(static_cast<float>(idata[idx]), 0.0f);
  }
}

__global__ void f32_u8_scaled_kernel(const float *idata, uint8_t *odata, int size, float *min_val,
                                     float *max_val) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    if (*max_val <= *min_val) {
      odata[idx] = 0;
      return;
    }
    float scale = 255.f / (*max_val - *min_val);
    int   val   = static_cast<int>((idata[idx] - *min_val) * scale + 0.5f);
    odata[idx]  = static_cast<uint8_t>(fminf(fmaxf(val, 0), 255));
  }
}

__global__ void f32_u8_fixed_range_kernel(const float *idata, uint8_t *odata, int size,
                                          float max_value, bool invert) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    const float value = idata[idx];
    uint8_t     mapped;
    if (isnan(value) || value <= 0.0f) {
      mapped = 0;
    } else if (value >= max_value) {
      mapped = 255;
    } else {
      mapped = static_cast<uint8_t>(value / max_value * 255.0f + 0.5f);
    }
    odata[idx] = invert ? static_cast<uint8_t>(255 - mapped) : mapped;
  }
}

__global__ void f32_u16_scaled_kernel(const float *idata, uint16_t *odata, int size, float *min_val,
                                      float *max_val) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    float scale = 65535.f / (*max_val - *min_val);
    int   val   = static_cast<int>((idata[idx] - *min_val) * scale + 0.5f);
    odata[idx]  = static_cast<uint16_t>(fminf(fmaxf(val, 0), 65535));
  }
}

__global__ void f32_cf32_real_kernel(const float *idata, cuFloatComplex *odata, int size) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    odata[idx] = make_cuFloatComplex(idata[idx], 0.0f);
  }
}

__global__ void cf32_f32_modulus_kernel(const cuFloatComplex *idata, float *odata, int size) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    odata[idx] = hypotf(idata[idx].x, idata[idx].y);
  }
}

__global__ void cf32_f32_argument_kernel(const cuFloatComplex *idata, float *odata, int size) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    odata[idx] = atan2f(idata[idx].y, idata[idx].x);
  }
}

// -------------------------------------------------------------------------------------------------
// CUDA Graph helpers
// -------------------------------------------------------------------------------------------------

using GraphAddresses = std::array<const void *, 2>;

template <typename Enqueue> cudaGraph_t capture_graph(cudaStream_t stream, Enqueue &&enqueue) {
  cudaGraph_t graph     = nullptr;
  bool        capturing = false;
  try {
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    capturing = true;
    std::forward<Enqueue>(enqueue)();
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    capturing = false;
    return graph;
  } catch (...) {
    if (capturing) {
      cudaGraph_t discarded = nullptr;
      (void)cudaStreamEndCapture(stream, &discarded);
      if (discarded != nullptr) {
        CUDA_CHECK_NT(cudaGraphDestroy(discarded));
      }
    } else if (graph != nullptr) {
      CUDA_CHECK_NT(cudaGraphDestroy(graph));
    }
    throw;
  }
}

class SingleKernelCudaGraph {
public:
  SingleKernelCudaGraph() = default;
  ~SingleKernelCudaGraph() noexcept { reset(); }

  SingleKernelCudaGraph(const SingleKernelCudaGraph &)            = delete;
  SingleKernelCudaGraph &operator=(const SingleKernelCudaGraph &) = delete;

  [[nodiscard]] bool ready() const noexcept { return executable_ != nullptr; }
  [[nodiscard]] bool matches(const GraphAddresses &addresses) const noexcept {
    return ready() && addresses_ == addresses;
  }

  void launch(cudaStream_t stream) const { CUDA_CHECK(cudaGraphLaunch(executable_, stream)); }

  void update(const cudaKernelNodeParams &params, const GraphAddresses &addresses) {
    CUDA_CHECK(cudaGraphExecKernelNodeSetParams(executable_, kernel_node_, &params));
    addresses_ = addresses;
  }

  template <typename Enqueue>
  void capture(cudaStream_t stream, const GraphAddresses &addresses, Enqueue &&enqueue) {
    cudaGraph_t     graph      = capture_graph(stream, std::forward<Enqueue>(enqueue));
    cudaGraphExec_t executable = nullptr;
    try {
      size_t node_count = 0;
      CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
      std::vector<cudaGraphNode_t> nodes(node_count);
      CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));

      cudaGraphNode_t kernel_node = nullptr;
      for (const auto node : nodes) {
        cudaGraphNodeType type{};
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeKernel) {
          HOLOVIBES_CHECK(kernel_node == nullptr,
                          "Single-kernel conversion graph contains multiple kernel nodes");
          kernel_node = node;
        }
      }
      HOLOVIBES_CHECK(kernel_node != nullptr,
                      "Single-kernel conversion graph contains no kernel node");
      CUDA_CHECK(cudaGraphInstantiateWithFlags(&executable, graph, 0));

      reset();
      graph_       = graph;
      executable_  = executable;
      kernel_node_ = kernel_node;
      addresses_   = addresses;
    } catch (...) {
      if (executable != nullptr) {
        CUDA_CHECK_NT(cudaGraphExecDestroy(executable));
      }
      CUDA_CHECK_NT(cudaGraphDestroy(graph));
      throw;
    }
  }

  void reset() noexcept {
    if (executable_ != nullptr) {
      CUDA_CHECK_NT(cudaGraphExecDestroy(executable_));
      executable_ = nullptr;
    }
    if (graph_ != nullptr) {
      CUDA_CHECK_NT(cudaGraphDestroy(graph_));
      graph_ = nullptr;
    }
    kernel_node_ = nullptr;
    addresses_   = {};
  }

private:
  cudaGraph_t     graph_       = nullptr;
  cudaGraphExec_t executable_  = nullptr;
  cudaGraphNode_t kernel_node_ = nullptr;
  GraphAddresses  addresses_   = {};
};

class ScaledCudaGraph {
public:
  explicit ScaledCudaGraph(GraphAddresses addresses) : addresses_(addresses) {}
  ~ScaledCudaGraph() noexcept {
    if (executable_ != nullptr) {
      CUDA_CHECK_NT(cudaGraphExecDestroy(executable_));
    }
  }

  ScaledCudaGraph(const ScaledCudaGraph &)            = delete;
  ScaledCudaGraph &operator=(const ScaledCudaGraph &) = delete;

  [[nodiscard]] bool matches(const GraphAddresses &addresses) const noexcept {
    return executable_ != nullptr && addresses_ == addresses;
  }

  void launch(cudaStream_t stream) const { CUDA_CHECK(cudaGraphLaunch(executable_, stream)); }

  template <typename Enqueue> void capture(cudaStream_t stream, Enqueue &&enqueue) {
    cudaGraph_t graph = capture_graph(stream, std::forward<Enqueue>(enqueue));
    try {
      CUDA_CHECK(cudaGraphInstantiateWithFlags(&executable_, graph, 0));
      CUDA_CHECK_NT(cudaGraphDestroy(graph));
    } catch (...) {
      CUDA_CHECK_NT(cudaGraphDestroy(graph));
      throw;
    }
  }

private:
  GraphAddresses  addresses_  = {};
  cudaGraphExec_t executable_ = nullptr;
};

} // namespace

// -------------------------------------------------------------------------------------------------
// Conversion task implementation
// -------------------------------------------------------------------------------------------------

class Conversion : public holoflow::core::ISyncTask {
public:
  Conversion(ConversionSettings settings, holoflow::core::TDesc idesc,
             size_t min_temp_storage_bytes, DevPtr<uint8_t> &&d_min_temp_storage,
             DevPtr<std::byte> &&d_min, size_t max_temp_storage_bytes,
             DevPtr<uint8_t> &&d_max_temp_storage, DevPtr<std::byte> &&d_max, cudaStream_t stream)
      : settings_(std::move(settings)), idesc_(std::move(idesc)),
        min_temp_storage_bytes_(min_temp_storage_bytes),
        d_min_temp_storage_(std::move(d_min_temp_storage)), d_min_(std::move(d_min)),
        max_temp_storage_bytes_(max_temp_storage_bytes),
        d_max_temp_storage_(std::move(d_max_temp_storage)), d_max_(std::move(d_max)),
        stream_(stream) {}

  bool supports_cuda_graph() const noexcept override { return true; }

  void record_cuda_graph(holoflow::core::CudaGraphCtx &ctx) override {
    std::atomic<bool>       cancelled{false};
    holoflow::core::SyncCtx execution{ctx.inputs, ctx.outputs, &cancelled, nullptr, nullptr};
    (void)enqueue(execution);
  }

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    if (ctx.inputs[0].desc.dtype == DType::F16 || ctx.inputs[0].desc.dtype == DType::CF16 ||
        settings_.target == Target::F16 || settings_.target == Target::CF16)
      return enqueue(ctx);
    const GraphAddresses addresses{ctx.inputs[0].data(), ctx.outputs[0].data()};
    if (stream_ == nullptr) {
      return enqueue(ctx);
    }

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream_, &capture_status));
    if (capture_status != cudaStreamCaptureStatusNone) {
      return enqueue(ctx);
    }

    if (settings_.strategy == Strategy::Scaled) {
      return execute_scaled(ctx, addresses);
    }

    if (single_graph_.ready()) {
      if (!single_graph_.matches(addresses)) {
        try {
          update_single_graph(ctx, addresses);
        } catch (const std::exception &error) {
          logger()->warn("[Conversion] CUDA Graph parameter update failed; recapturing: {}",
                         error.what());
          single_graph_.reset();
        }
      }
      if (single_graph_.ready()) {
        single_graph_.launch(stream_);
        return holoflow::core::OpResult::Ok;
      }
    }

    const auto result = enqueue(ctx);
    if (result == holoflow::core::OpResult::Ok && graph_capture_enabled_) {
      try_capture_single(ctx, addresses);
    }
    return result;
  }

  void update_stream(cudaStream_t stream) {
    if (stream_ != stream) {
      graph_capture_enabled_ = true;
      stream_                = stream;
    }
  }

  const ConversionSettings    &settings() const { return settings_; }
  const holoflow::core::TDesc &idesc() const { return idesc_; }

private:
  // CUB's captured reduction nodes embed their input addresses and cannot be updated like the
  // custom single-kernel paths. Cache the finite set of rotating pipeline buffers instead.
  static constexpr size_t scaled_graph_cache_capacity = 128;

  holoflow::core::OpResult enqueue(holoflow::core::SyncCtx &ctx) {
    auto in  = ctx.inputs[0];
    auto out = ctx.outputs[0];

    const auto count = in.desc.num_elements();
    if (in.desc.dtype == DType::U8 && settings_.target == Target::F16 &&
        settings_.strategy == Strategy::Real) {
      half_conversion_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          reinterpret_cast<const uint8_t *>(in.data()), reinterpret_cast<__half *>(out.data()),
          count);
      CUDA_CHECK(cudaGetLastError());
      return holoflow::core::OpResult::Ok;
    }
    if (in.desc.dtype == DType::U16 && settings_.target == Target::F16 &&
        settings_.strategy == Strategy::Real) {
      half_conversion_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          reinterpret_cast<const uint16_t *>(in.data()), reinterpret_cast<__half *>(out.data()),
          count);
      CUDA_CHECK(cudaGetLastError());
      return holoflow::core::OpResult::Ok;
    }
    if (in.desc.dtype == DType::F32 && settings_.target == Target::F16 &&
        settings_.strategy == Strategy::Real) {
      half_conversion_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          reinterpret_cast<const float *>(in.data()), reinterpret_cast<__half *>(out.data()),
          count);
      CUDA_CHECK(cudaGetLastError());
      return holoflow::core::OpResult::Ok;
    }
    if (in.desc.dtype == DType::F16 && settings_.target == Target::F32 &&
        settings_.strategy == Strategy::Real) {
      half_conversion_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          reinterpret_cast<const __half *>(in.data()), reinterpret_cast<float *>(out.data()),
          count);
      CUDA_CHECK(cudaGetLastError());
      return holoflow::core::OpResult::Ok;
    }
    if (in.desc.dtype == DType::U8 && settings_.target == Target::CF16 &&
        settings_.strategy == Strategy::Real) {
      half_conversion_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          reinterpret_cast<const uint8_t *>(in.data()), reinterpret_cast<__half2 *>(out.data()),
          count);
      CUDA_CHECK(cudaGetLastError());
      return holoflow::core::OpResult::Ok;
    }
    if (in.desc.dtype == DType::U16 && settings_.target == Target::CF16 &&
        settings_.strategy == Strategy::Real) {
      half_conversion_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          reinterpret_cast<const uint16_t *>(in.data()), reinterpret_cast<__half2 *>(out.data()),
          count);
      CUDA_CHECK(cudaGetLastError());
      return holoflow::core::OpResult::Ok;
    }
    if (in.desc.dtype == DType::F32 && settings_.target == Target::CF16 &&
        settings_.strategy == Strategy::Real) {
      half_conversion_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          reinterpret_cast<const float *>(in.data()), reinterpret_cast<__half2 *>(out.data()),
          count);
      CUDA_CHECK(cudaGetLastError());
      return holoflow::core::OpResult::Ok;
    }
    if (in.desc.dtype == DType::F16 && settings_.target == Target::CF16 &&
        settings_.strategy == Strategy::Real) {
      half_conversion_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          reinterpret_cast<const __half *>(in.data()), reinterpret_cast<__half2 *>(out.data()),
          count);
      CUDA_CHECK(cudaGetLastError());
      return holoflow::core::OpResult::Ok;
    }
    if (in.desc.dtype == DType::F16 && settings_.target == Target::CF32 &&
        settings_.strategy == Strategy::Real) {
      half_conversion_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          reinterpret_cast<const __half *>(in.data()),
          reinterpret_cast<cuFloatComplex *>(out.data()), count);
      CUDA_CHECK(cudaGetLastError());
      return holoflow::core::OpResult::Ok;
    }
    if (in.desc.dtype == DType::CF16 && settings_.target == Target::CF32 &&
        settings_.strategy == Strategy::Real) {
      half_conversion_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          reinterpret_cast<const __half2 *>(in.data()),
          reinterpret_cast<cuFloatComplex *>(out.data()), count);
      CUDA_CHECK(cudaGetLastError());
      return holoflow::core::OpResult::Ok;
    }
    if (in.desc.dtype == DType::CF32 && settings_.target == Target::CF16 &&
        settings_.strategy == Strategy::Real) {
      half_conversion_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          reinterpret_cast<const cuFloatComplex *>(in.data()),
          reinterpret_cast<__half2 *>(out.data()), count);
      CUDA_CHECK(cudaGetLastError());
      return holoflow::core::OpResult::Ok;
    }
    using LaunchFn = void (Conversion::*)(holoflow::core::TView, holoflow::core::TView);
    static const std::map<Cfg, LaunchFn> launch_map{
        {{DType::U8, Target::F32, Strategy::Real}, &Conversion::launch_u8_f32_real},
        {{DType::U16, Target::F32, Strategy::Real}, &Conversion::launch_u16_f32_real},
        {{DType::U8, Target::CF32, Strategy::Real}, &Conversion::launch_u8_cf32_real},
        {{DType::U16, Target::CF32, Strategy::Real}, &Conversion::launch_u16_cf32_real},
        {{DType::F32, Target::U8, Strategy::Scaled}, &Conversion::launch_f32_u8_scaled},
        {{DType::F32, Target::U8, Strategy::FixedRange}, &Conversion::launch_f32_u8_fixed_range},
        {{DType::F32, Target::U16, Strategy::Scaled}, &Conversion::launch_f32_u16_scaled},
        {{DType::F32, Target::CF32, Strategy::Real}, &Conversion::launch_f32_cf32_real},
        {{DType::CF32, Target::F32, Strategy::Modulus}, &Conversion::launch_cf32_f32_modulus},
        {{DType::CF32, Target::F32, Strategy::Argument}, &Conversion::launch_cf32_f32_argument},
    };

    const Cfg cfg{in.desc.dtype, settings_.target, settings_.strategy};
    HOLOVIBES_CHECK(launch_map.contains(cfg), "Unsupported conversion configuration");
    const LaunchFn launch_fn = launch_map.at(cfg);
    (this->*launch_fn)(in, out);
    return holoflow::core::OpResult::Ok;
  }

  holoflow::core::OpResult execute_scaled(holoflow::core::SyncCtx &ctx,
                                          const GraphAddresses    &addresses) {
    const auto graph = std::find_if(
        scaled_graphs_.begin(), scaled_graphs_.end(),
        [&addresses](const ScaledCudaGraph &candidate) { return candidate.matches(addresses); });
    if (graph != scaled_graphs_.end()) {
      graph->launch(stream_);
      scaled_graphs_.splice(scaled_graphs_.begin(), scaled_graphs_, graph);
      return holoflow::core::OpResult::Ok;
    }

    const auto result = enqueue(ctx);
    if (result != holoflow::core::OpResult::Ok || !graph_capture_enabled_) {
      return result;
    }

    scaled_graphs_.emplace_front(addresses);
    try {
      scaled_graphs_.front().capture(stream_, [&]() { (void)enqueue(ctx); });
      if (scaled_graphs_.size() > scaled_graph_cache_capacity) {
        scaled_graphs_.pop_back();
      }
    } catch (const std::exception &error) {
      scaled_graphs_.pop_front();
      graph_capture_enabled_ = false;
      logger()->warn("[Conversion] CUDA Graph capture disabled: {}", error.what());
    }
    return result;
  }

  void try_capture_single(holoflow::core::SyncCtx &ctx, const GraphAddresses &addresses) {
    try {
      single_graph_.capture(stream_, addresses, [&]() { (void)enqueue(ctx); });
    } catch (const std::exception &error) {
      graph_capture_enabled_ = false;
      logger()->warn("[Conversion] CUDA Graph capture disabled: {}", error.what());
    }
  }

  template <typename... Args>
  void set_single_graph_params(const void *kernel, int num_blocks, const GraphAddresses &addresses,
                               Args &...args) {
    void                      *kernel_args[] = {&args...};
    const cudaKernelNodeParams params{
        .func           = const_cast<void *>(kernel),
        .gridDim        = {static_cast<unsigned int>(num_blocks), 1, 1},
        .blockDim       = {256, 1, 1},
        .sharedMemBytes = 0,
        .kernelParams   = kernel_args,
        .extra          = nullptr,
    };
    single_graph_.update(params, addresses);
  }

  void update_single_graph(holoflow::core::SyncCtx &ctx, const GraphAddresses &addresses) {
    auto      in         = ctx.inputs[0];
    auto      out        = ctx.outputs[0];
    int       size       = static_cast<int>(in.desc.num_elements());
    int       num_blocks = (size + 255) / 256;
    const Cfg cfg{in.desc.dtype, settings_.target, settings_.strategy};

    if (cfg == Cfg{DType::U8, Target::F32, Strategy::Real}) {
      auto *idata = reinterpret_cast<const uint8_t *>(in.data());
      auto *odata = reinterpret_cast<float *>(out.data());
      set_single_graph_params(reinterpret_cast<const void *>(u8_f32_real_kernel), num_blocks,
                              addresses, idata, odata, size);
      return;
    }
    if (cfg == Cfg{DType::U16, Target::F32, Strategy::Real}) {
      auto *idata = reinterpret_cast<const uint16_t *>(in.data());
      auto *odata = reinterpret_cast<float *>(out.data());
      set_single_graph_params(reinterpret_cast<const void *>(u16_f32_real_kernel), num_blocks,
                              addresses, idata, odata, size);
      return;
    }
    if (cfg == Cfg{DType::U8, Target::CF32, Strategy::Real}) {
      auto *idata = reinterpret_cast<const uint8_t *>(in.data());
      auto *odata = reinterpret_cast<cuFloatComplex *>(out.data());
      set_single_graph_params(reinterpret_cast<const void *>(u8_cf32_real_kernel), num_blocks,
                              addresses, idata, odata, size);
      return;
    }
    if (cfg == Cfg{DType::U16, Target::CF32, Strategy::Real}) {
      auto *idata = reinterpret_cast<const uint16_t *>(in.data());
      auto *odata = reinterpret_cast<cuFloatComplex *>(out.data());
      set_single_graph_params(reinterpret_cast<const void *>(u16_cf32_real_kernel), num_blocks,
                              addresses, idata, odata, size);
      return;
    }
    if (cfg == Cfg{DType::F32, Target::CF32, Strategy::Real}) {
      auto *idata = reinterpret_cast<const float *>(in.data());
      auto *odata = reinterpret_cast<cuFloatComplex *>(out.data());
      set_single_graph_params(reinterpret_cast<const void *>(f32_cf32_real_kernel), num_blocks,
                              addresses, idata, odata, size);
      return;
    }
    if (cfg == Cfg{DType::F32, Target::U8, Strategy::FixedRange}) {
      auto *idata     = reinterpret_cast<const float *>(in.data());
      auto *odata     = reinterpret_cast<uint8_t *>(out.data());
      float max_value = settings_.max_value;
      bool  invert    = settings_.invert;
      set_single_graph_params(reinterpret_cast<const void *>(f32_u8_fixed_range_kernel), num_blocks,
                              addresses, idata, odata, size, max_value, invert);
      return;
    }
    if (cfg == Cfg{DType::CF32, Target::F32, Strategy::Modulus}) {
      auto *idata = reinterpret_cast<const cuFloatComplex *>(in.data());
      auto *odata = reinterpret_cast<float *>(out.data());
      set_single_graph_params(reinterpret_cast<const void *>(cf32_f32_modulus_kernel), num_blocks,
                              addresses, idata, odata, size);
      return;
    }
    if (cfg == Cfg{DType::CF32, Target::F32, Strategy::Argument}) {
      auto *idata = reinterpret_cast<const cuFloatComplex *>(in.data());
      auto *odata = reinterpret_cast<float *>(out.data());
      set_single_graph_params(reinterpret_cast<const void *>(cf32_f32_argument_kernel), num_blocks,
                              addresses, idata, odata, size);
      return;
    }

    HOLOVIBES_UNREACHABLE();
  }

  void launch_u8_f32_real(holoflow::core::TView in, holoflow::core::TView out) {
    auto *idata = reinterpret_cast<const uint8_t *>(in.data());
    auto *odata = reinterpret_cast<float *>(out.data());
    int   size  = static_cast<int>(in.desc.num_elements());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    u8_f32_real_kernel<<<num_blocks, block_size, 0, stream_>>>(idata, odata, size);
    CUDA_CHECK(cudaGetLastError());
  }

  void launch_u16_f32_real(holoflow::core::TView in, holoflow::core::TView out) {
    auto *idata = reinterpret_cast<const uint16_t *>(in.data());
    auto *odata = reinterpret_cast<float *>(out.data());
    int   size  = static_cast<int>(in.desc.num_elements());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    u16_f32_real_kernel<<<num_blocks, block_size, 0, stream_>>>(idata, odata, size);
    CUDA_CHECK(cudaGetLastError());
  }

  void launch_u8_cf32_real(holoflow::core::TView in, holoflow::core::TView out) {
    auto *idata = reinterpret_cast<const uint8_t *>(in.data());
    auto *odata = reinterpret_cast<cuFloatComplex *>(out.data());
    int   size  = static_cast<int>(in.desc.num_elements());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    u8_cf32_real_kernel<<<num_blocks, block_size, 0, stream_>>>(idata, odata, size);
    CUDA_CHECK(cudaGetLastError());
  }

  void launch_u16_cf32_real(holoflow::core::TView in, holoflow::core::TView out) {
    auto *idata = reinterpret_cast<const uint16_t *>(in.data());
    auto *odata = reinterpret_cast<cuFloatComplex *>(out.data());
    int   size  = static_cast<int>(in.desc.num_elements());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    u16_cf32_real_kernel<<<num_blocks, block_size, 0, stream_>>>(idata, odata, size);
    CUDA_CHECK(cudaGetLastError());
  }

  void launch_f32_u8_scaled(holoflow::core::TView in, holoflow::core::TView out) {
    auto *idata = reinterpret_cast<float *>(const_cast<std::byte *>(in.data()));
    auto *odata = reinterpret_cast<uint8_t *>(out.data());
    int   size  = static_cast<int>(in.desc.num_elements());

    // Match the count type used by the CUB workspace queries.
    const size_t count             = in.desc.num_elements();
    size_t       min_storage_bytes = min_temp_storage_bytes_;
    size_t       max_storage_bytes = max_temp_storage_bytes_;
    uint8_t     *d_min_storage     = d_min_temp_storage_.get();
    uint8_t     *d_max_storage     = d_max_temp_storage_.get();
    float       *d_min             = reinterpret_cast<float *>(d_min_.get());
    float       *d_max             = reinterpret_cast<float *>(d_max_.get());
    CUDA_CHECK(
        cub::DeviceReduce::Min(d_min_storage, min_storage_bytes, idata, d_min, count, stream_));
    CUDA_CHECK(
        cub::DeviceReduce::Max(d_max_storage, max_storage_bytes, idata, d_max, count, stream_));

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    f32_u8_scaled_kernel<<<num_blocks, block_size, 0, stream_>>>(idata, odata, size, d_min, d_max);
    CUDA_CHECK(cudaGetLastError());
  }

  void launch_f32_u8_fixed_range(holoflow::core::TView in, holoflow::core::TView out) {
    auto *idata = reinterpret_cast<const float *>(in.data());
    auto *odata = reinterpret_cast<uint8_t *>(out.data());
    int   size  = static_cast<int>(in.desc.num_elements());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    f32_u8_fixed_range_kernel<<<num_blocks, block_size, 0, stream_>>>(
        idata, odata, size, settings_.max_value, settings_.invert);
    CUDA_CHECK(cudaGetLastError());
  }

  void launch_f32_u16_scaled(holoflow::core::TView in, holoflow::core::TView out) {
    auto *idata = reinterpret_cast<const float *>(in.data());
    auto *odata = reinterpret_cast<uint16_t *>(out.data());
    int   size  = static_cast<int>(in.desc.num_elements());

    // Match the count type used by the CUB workspace queries.
    const size_t count             = in.desc.num_elements();
    size_t       min_storage_bytes = min_temp_storage_bytes_;
    size_t       max_storage_bytes = max_temp_storage_bytes_;
    uint8_t     *d_min_storage     = d_min_temp_storage_.get();
    uint8_t     *d_max_storage     = d_max_temp_storage_.get();
    float       *d_min             = reinterpret_cast<float *>(d_min_.get());
    float       *d_max             = reinterpret_cast<float *>(d_max_.get());
    CUDA_CHECK(
        cub::DeviceReduce::Min(d_min_storage, min_storage_bytes, idata, d_min, count, stream_));
    CUDA_CHECK(
        cub::DeviceReduce::Max(d_max_storage, max_storage_bytes, idata, d_max, count, stream_));

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    f32_u16_scaled_kernel<<<num_blocks, block_size, 0, stream_>>>(idata, odata, size, d_min, d_max);
    CUDA_CHECK(cudaGetLastError());
  }

  void launch_f32_cf32_real(holoflow::core::TView in, holoflow::core::TView out) {
    auto *idata = reinterpret_cast<const float *>(in.data());
    auto *odata = reinterpret_cast<cuFloatComplex *>(out.data());
    int   size  = static_cast<int>(in.desc.num_elements());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    f32_cf32_real_kernel<<<num_blocks, block_size, 0, stream_>>>(idata, odata, size);
    CUDA_CHECK(cudaGetLastError());
  }

  void launch_cf32_f32_modulus(holoflow::core::TView in, holoflow::core::TView out) {
    auto *idata = reinterpret_cast<const cuFloatComplex *>(in.data());
    auto *odata = reinterpret_cast<float *>(out.data());
    int   size  = static_cast<int>(in.desc.num_elements());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    cf32_f32_modulus_kernel<<<num_blocks, block_size, 0, stream_>>>(idata, odata, size);
    CUDA_CHECK(cudaGetLastError());
  }

  void launch_cf32_f32_argument(holoflow::core::TView in, holoflow::core::TView out) {
    auto *idata = reinterpret_cast<const cuFloatComplex *>(in.data());
    auto *odata = reinterpret_cast<float *>(out.data());
    int   size  = static_cast<int>(in.desc.num_elements());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    cf32_f32_argument_kernel<<<num_blocks, block_size, 0, stream_>>>(idata, odata, size);
    CUDA_CHECK(cudaGetLastError());
  }

  ConversionSettings         settings_;
  holoflow::core::TDesc      idesc_;
  size_t                     min_temp_storage_bytes_;
  DevPtr<uint8_t>            d_min_temp_storage_;
  DevPtr<std::byte>          d_min_;
  size_t                     max_temp_storage_bytes_;
  DevPtr<uint8_t>            d_max_temp_storage_;
  DevPtr<std::byte>          d_max_;
  cudaStream_t               stream_;
  bool                       graph_capture_enabled_ = true;
  SingleKernelCudaGraph      single_graph_;
  std::list<ScaledCudaGraph> scaled_graphs_;
};

// -------------------------------------------------------------------------------------------------
// ConversionFactory
// -------------------------------------------------------------------------------------------------

holoflow::core::InferResult
ConversionFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                         const nlohmann::json                  &jsettings) const {
  const auto settings = jsettings.get<ConversionSettings>();

  check(input_descs.size() == 1, "Expected exactly one input tensor");
  const auto &idesc = input_descs[0];
  check(idesc.mem_loc == holoflow::core::MemLoc::Device, "Input tensor must be in device memory");
  check(is_c_contiguous(idesc), "Input tensor must be C-contiguous");

  const auto cfg = Cfg{idesc.dtype, settings.target, settings.strategy};
  check(cfg_to_dtype().contains(cfg), "Unsupported conversion configuration");
  if (settings.strategy == Strategy::FixedRange) {
    check(std::isfinite(settings.max_value) && settings.max_value >= 0.0f,
          "FixedRange max_value must be finite and nonnegative");
  }

  holoflow::core::TDesc odesc(idesc.shape, cfg_to_dtype().at(cfg), holoflow::core::MemLoc::Device);
  return holoflow::core::InferResult{
      .input_descs        = {idesc},
      .output_descs       = {odesc},
      .in_place           = {},
      .owned_inputs       = {false},
      .owned_outputs      = {false},
      .kind               = holoflow::core::TaskKind::Sync,
      .supports_on_change = true,
  };
}

std::unique_ptr<holoflow::core::ISyncTask>
ConversionFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                          const nlohmann::json                  &jsettings,
                          const holoflow::core::SyncCreateCtx   &ctx) const {
  CUDA_CHECK(cudaGetLastError());

  (void)infer(input_descs, jsettings);
  auto        settings = jsettings.get<ConversionSettings>();
  const auto &idesc    = input_descs[0];
  auto        count    = idesc.num_elements();

  size_t            min_storage_bytes = 0;
  DevPtr<uint8_t>   d_min_storage;
  DevPtr<std::byte> d_min;
  float            *fnull = nullptr;
  if (settings.strategy == ConversionSettings::Strategy::Scaled) {
    CUDA_CHECK(cub::DeviceReduce::Min(nullptr, min_storage_bytes, fnull, fnull, count, ctx.stream));
    d_min_storage = curaii::make_unique_device_ptr<uint8_t>(min_storage_bytes);
    d_min         = curaii::make_unique_device_ptr<std::byte>(sizeof(float));
  }

  size_t            max_storage_bytes = 0;
  DevPtr<uint8_t>   d_max_storage;
  DevPtr<std::byte> d_max;
  if (settings.strategy == ConversionSettings::Strategy::Scaled) {
    CUDA_CHECK(cub::DeviceReduce::Max(nullptr, max_storage_bytes, fnull, fnull, count, ctx.stream));
    d_max_storage = curaii::make_unique_device_ptr<uint8_t>(max_storage_bytes);
    d_max         = curaii::make_unique_device_ptr<std::byte>(sizeof(float));
  }

  return std::make_unique<Conversion>(settings, idesc, min_storage_bytes, std::move(d_min_storage),
                                      std::move(d_min), max_storage_bytes, std::move(d_max_storage),
                                      std::move(d_max), ctx.stream);
}

std::unique_ptr<holoflow::core::ISyncTask>
ConversionFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                          std::span<const holoflow::core::TDesc>     input_descs,
                          const nlohmann::json                      &jsettings,
                          const holoflow::core::SyncCreateCtx       &ctx) const {
  holoflow::core::ExecutionUpdateGuard update_guard(ctx.execution_invalidation);
  (void)infer(input_descs, jsettings);

  auto *old_conversion = dynamic_cast<Conversion *>(old_task.get());
  if (old_conversion == nullptr) {
    ctx.invalidate_execution();
    return create(input_descs, jsettings, ctx);
  }

  const auto &new_idesc = input_descs[0];
  const auto &old_idesc = old_conversion->idesc();
  const auto  settings  = jsettings.get<ConversionSettings>();
  const bool  can_reuse =
      settings == old_conversion->settings() && new_idesc.shape == old_idesc.shape &&
      new_idesc.strides == old_idesc.strides && new_idesc.dtype == old_idesc.dtype &&
      new_idesc.mem_loc == old_idesc.mem_loc;

  if (can_reuse) {
    old_conversion->update_stream(ctx.stream);
    return old_task;
  }

  ctx.invalidate_execution();

  return create(input_descs, jsettings, ctx);
}

} // namespace holotask::syncs
