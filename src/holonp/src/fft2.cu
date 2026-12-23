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

#include "holonp/fft2.hh"
#include "holoflow/core/scaled_transform.hh"
#include "utils/fft_callback.hh"
#include "utils/tensor_common.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cuComplex.h>
#include <numeric>
#include "../../logging/console_sink.hh"
#include <stdexcept>
#include <vector>

#include "curaii/cuda.hh"
#include "curaii/cufft.hh"

namespace holonp {

// -----------------------------------------------------------------------------
// JSON Serialization
// -----------------------------------------------------------------------------

void to_json(nlohmann::json &j, const FFT2Settings &s) {
  j = nlohmann::json{{"axes", s.axes}, {"norm", s.norm}, {"inverse", s.inverse}};
  if (!s.projection.empty())
    j["projection"] = s.projection;
  if (!s.load.empty())
    j["load"] = s.load;
}

void from_json(const nlohmann::json &j, FFT2Settings &s) {
  if (j.contains("axes"))
    j.at("axes").get_to(s.axes);
  else
    s.axes.clear();
  if (j.contains("norm"))
    j.at("norm").get_to(s.norm);
  else
    s.norm = FftNorm::Backward;
  s.inverse    = j.value("inverse", false);
  s.projection = j.value("projection", std::string{});
  s.load       = j.value("load", std::string{});
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

namespace {

struct LaunchOffset {
  size_t in_bytes;
  size_t out_bytes;
};

inline void check(bool cond, const std::string &msg) {
  if (!cond)
    throw std::invalid_argument("FFT2: " + msg);
}

enum class LoadOp { None, CenterRoi, ConjProduct, PhaseMultiply };

LoadOp load_op(const FFT2Settings &settings) {
  if (settings.load.empty())
    return LoadOp::None;
  if (settings.load == "center_roi")
    return LoadOp::CenterRoi;
  if (settings.load == "conj_product")
    return LoadOp::ConjProduct;
  if (settings.load == "phase_multiply")
    return LoadOp::PhaseMultiply;
  throw std::invalid_argument("FFT2: unknown load operation " + settings.load);
}

inline float get_norm_scale(FftNorm norm, size_t n_fft) {
  if (norm == FftNorm::Backward)
    return 1.0f;
  const double n = static_cast<double>(n_fft);
  if (norm == FftNorm::Forward)
    return static_cast<float>(1.0 / n);
  return static_cast<float>(1.0 / std::sqrt(n));
}

inline float get_norm_scale(FftNorm norm, size_t n_fft, bool inverse) {
  if (!inverse)
    return get_norm_scale(norm, n_fft);
  if (norm == FftNorm::Backward)
    return static_cast<float>(1.0 / static_cast<double>(n_fft));
  if (norm == FftNorm::Forward)
    return 1.0f;
  return static_cast<float>(1.0 / std::sqrt(static_cast<double>(n_fft)));
}

void generate_offsets_recursive(const std::vector<size_t> &shape,
                                const std::vector<size_t> &in_strides,
                                const std::vector<size_t> &out_strides,
                                const std::vector<int> &outer_dims, size_t dim_idx,
                                size_t current_in, size_t current_out,
                                std::vector<LaunchOffset> &out_offsets) {
  if (dim_idx == outer_dims.size()) {
    out_offsets.push_back({current_in, current_out});
    return;
  }
  int d = outer_dims[dim_idx];
  for (size_t i = 0; i < shape[d]; ++i) {
    generate_offsets_recursive(shape, in_strides, out_strides, outer_dims, dim_idx + 1,
                               current_in + i * in_strides[d], current_out + i * out_strides[d],
                               out_offsets);
  }
}

__global__ void scale_kernel(cuFloatComplex *__restrict__ data, size_t n, float scale) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    data[idx].x *= scale;
    data[idx].y *= scale;
  }
}

struct CallbackBuffers {
  float        scale;
  float       *output;
  const void  *operand;
  const float *mean;
};

__global__ void bind_callback_buffers(CallbackBuffers *info, float *output, const void *operand,
                                      const float *mean) {
  info->output  = output;
  info->operand = operand;
  info->mean    = mean;
}

// Shared by the runtime-compiled callback and the separate-kernel fallback.
#define FFT2_PREPROCESS_BODY                                                                       \
  if constexpr (op == LoadOp::CenterRoi) {                                                         \
    const float centered = __fsub_rn(static_cast<const float *>(input)[idx], *mean);               \
    return make_cuFloatComplex(centered * static_cast<const float *>(operand)[idx], 0.0f);         \
  } else {                                                                                         \
    const auto  value  = static_cast<const cuFloatComplex *>(input)[idx];                          \
    const auto *factor = static_cast<const cuFloatComplex *>(operand);                             \
    if constexpr (op == LoadOp::ConjProduct)                                                       \
      return cuCmulf(value, cuConjf(factor[idx]));                                                 \
    else                                                                                           \
      return cuCmulf(value, factor[idx % plane]);                                                  \
  }

template <LoadOp op>
__device__ cuFloatComplex preprocess(const void *input, size_t idx, const void *operand,
                                     const float *mean, size_t plane) {
  FFT2_PREPROCESS_BODY
}

template <LoadOp op>
__global__ void preprocess_kernel(const void *input, const void *operand, const float *mean,
                                  cuFloatComplex *out, size_t n, size_t plane) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    out[idx] = preprocess<op>(input, idx, operand, mean, plane);
}

__global__ void project_kernel(const cuFloatComplex *data, float *out, size_t n, float scale,
                               bool magnitude) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    const float re = data[idx].x * scale;
    const float im = data[idx].y * scale;
    out[idx]       = magnitude ? sqrtf(re * re + im * im) : re;
  }
}

using holoflow::runtime::detail::CachedLto;
using holoflow::runtime::detail::configure_callback_plan;

constexpr auto callback_preamble = R"(
#include <cuComplex.h>

struct CallbackBuffers {
  float scale;
  float *output;
  const void *operand;
  const float *mean;
};
)";

CachedLto projection_lto(bool magnitude, const fusion::ScalarChain *chain, float scale) {
  if (chain) {
    auto src = fusion::scalar_definitions(*chain) + callback_preamble + R"(
__device__ void store_projection(void *, unsigned long long offset, cuFloatComplex element,
                                 void *caller_info, void *) {
  const auto *info = static_cast<const CallbackBuffers *>(caller_info);
  const float sample = )" +
               fusion::scalar_expression(*chain, scale == 1.f ? "element" :
                   "make_cuFloatComplex(element.x * info->scale, element.y * info->scale)") + ";";
    if (chain->reduction) {
      auto pixels = chain->input.num_elements() / chain->input.shape.front();
      // Global float atomicAdd flushes subnormal contributions and partial sums to zero.
      // Compare integer bits so a NaN accumulator can also finish the retry loop.
      src += R"(
  auto *bits = reinterpret_cast<unsigned int *>(info->output + offset % )" +
             std::to_string(pixels) + R"(ULL);
  unsigned int expected = 0;
  for (;;) {
    const float sum = __fadd_rn(__uint_as_float(expected), sample);
    const auto previous = atomicCAS(bits, expected, __float_as_uint(sum));
    if (previous == expected)
      break;
    expected = previous;
  }
}
)";
    } else {
      src += "info->output[offset] = sample;}";
    }
    return utils::compile_fft_callback(src, "fft2_store_chain.cu");
  }
  std::string src = magnitude ? "#define FFT_MAGNITUDE\n" : "";
  src += callback_preamble;
  src += R"(
__device__ void store_projection(void *, unsigned long long offset, cuFloatComplex element,
                                 void *caller_info, void *) {
  const auto *info = static_cast<const CallbackBuffers *>(caller_info);
  const float re = element.x * info->scale;
#ifdef FFT_MAGNITUDE
  const float im = element.y * info->scale;
  info->output[offset] = sqrtf(re * re + im * im);
#else
  info->output[offset] = re;
#endif
}
)";
  return utils::compile_fft_callback(src, "fft2_store_projection.cu");
}

CachedLto registration_load_lto(LoadOp op, size_t plane) {
  auto src = std::string(callback_preamble) + R"(
enum class LoadOp { None, CenterRoi, ConjProduct, PhaseMultiply };

template <LoadOp op>
__device__ cuFloatComplex preprocess(const void *input, unsigned long long idx, const void *operand,
                                     const float *mean, unsigned long long plane) {
)";
#define FFT2_STRINGIFY_IMPL(...) #__VA_ARGS__
#define FFT2_STRINGIFY(...) FFT2_STRINGIFY_IMPL(__VA_ARGS__)
  src += FFT2_STRINGIFY(FFT2_PREPROCESS_BODY);
#undef FFT2_STRINGIFY
#undef FFT2_STRINGIFY_IMPL
#undef FFT2_PREPROCESS_BODY
  src += R"(
}

__device__ cuFloatComplex load_registration(void *input, unsigned long long idx, void *caller_info,
                                            void *) {
  const auto *info = static_cast<const CallbackBuffers *>(caller_info);
)";
  const char *name = op == LoadOp::CenterRoi     ? "CenterRoi"
                     : op == LoadOp::ConjProduct ? "ConjProduct"
                                                 : "PhaseMultiply";
  src += "return preprocess<LoadOp::" + std::string(name) +
         ">(input, idx, info->operand, "
         "info->mean, " +
         std::to_string(plane) + "ull);\n}\n";
  return utils::compile_fft_callback(src, "fft2_load_registration.cu");
}

class FFT2 : public holoflow::core::ISyncTask, public fusion::ExecutionPath {
public:
  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    enqueue(ctx.inputs, ctx.outputs[0]);
    return holoflow::core::OpResult::Ok;
  }
  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(holoflow::core::CudaGraphCtx &ctx) override {
    enqueue(ctx.inputs, ctx.outputs[0]);
  }

  std::string_view execution_path() const override {
    if (reduce_)
      return callback_buffers_ ? "cufft2-atomic-sum" : "fft2-separate-sum";
    if (has_load_chain_) {
      if (!callback_buffers_)
        return "fft2-separate-map";
      return projection_scratch_ ? "cufft2-load-store-callbacks" : "cufft2-load-callback";
    }
    return callback_buffers_ ? "cufft2-store-callback" : post_ ? "fft2-separate-map" : "cufft2";
  }

  FFT2(FFT2Settings settings, holoflow::core::TDesc idesc, curaii::CufftHandle &&plan, size_t n_fft,
       std::vector<LaunchOffset> offsets, cudaStream_t stream,
       curaii::unique_device_ptr<cuFloatComplex>  load_scratch,
       curaii::unique_device_ptr<cuFloatComplex>  projection_scratch,
       curaii::unique_device_ptr<CallbackBuffers> callback_buffers,
       std::array<std::vector<char>, 2> lto, std::unique_ptr<fusion::core::ISyncTask> post,
       bool has_load_chain, std::unique_ptr<fusion::core::ISyncTask> pre, bool reduce, float scale,
       curaii::unique_device_ptr<uint8_t> aligned)
      : settings_(std::move(settings)), idesc_(std::move(idesc)), plan_(std::move(plan)),
        n_fft_(n_fft), offsets_(std::move(offsets)), stream_(stream), load_(load_op(settings_)),
        load_scratch_(std::move(load_scratch)), projection_scratch_(std::move(projection_scratch)),
        callback_buffers_(std::move(callback_buffers)), lto_(std::move(lto)),
        post_(std::move(post)), has_load_chain_(has_load_chain), pre_(std::move(pre)), reduce_(reduce),
        scale_(scale), aligned_(std::move(aligned)) {}

  const holoflow::core::TDesc &idesc() const { return idesc_; }
  const FFT2Settings          &settings() const { return settings_; }
  void                         update_stream(cudaStream_t stream);

private:
  void         enqueue(std::span<holoflow::core::TView> inputs, holoflow::core::TView &output);
  FFT2Settings settings_;
  holoflow::core::TDesc                      idesc_;
  curaii::CufftHandle                        plan_;
  size_t                                     n_fft_;
  std::vector<LaunchOffset>                  offsets_;
  cudaStream_t                               stream_;
  LoadOp                                     load_;
  curaii::unique_device_ptr<cuFloatComplex>  load_scratch_;
  curaii::unique_device_ptr<cuFloatComplex>  projection_scratch_;
  curaii::unique_device_ptr<CallbackBuffers> callback_buffers_;
  std::array<std::vector<char>, 2>           lto_;
  std::unique_ptr<fusion::core::ISyncTask>   post_;
  bool                                       has_load_chain_;
  std::unique_ptr<fusion::core::ISyncTask>   pre_;
  bool                                       reduce_;
  float                                      scale_;
  curaii::unique_device_ptr<uint8_t>          aligned_;
};

} // namespace

// -----------------------------------------------------------------------------
// FFT2 Implementation
// -----------------------------------------------------------------------------

void FFT2::update_stream(cudaStream_t stream) {
  if (stream_ != stream) {
    stream_ = stream;
    CUFFT_CHECK(cufftSetStream(plan_.get(), stream_));
  }
}

void FFT2::enqueue(std::span<holoflow::core::TView> inputs, holoflow::core::TView &output) {
  auto *idata_base    = reinterpret_cast<uint8_t *>(inputs[0].data());
  auto *odata_base    = projection_scratch_ ? reinterpret_cast<uint8_t *>(projection_scratch_.get())
                                            : reinterpret_cast<uint8_t *>(output.data());
  auto *projected     = reinterpret_cast<float *>(output.data());
  const void *operand = inputs.size() > 1 ? inputs[1].data() : nullptr;
  const auto *mean =
      inputs.size() > 2 ? reinterpret_cast<const float *>(inputs[2].data()) : nullptr;
  // The graph can rebind the destination on every replay. Clear the current plane in-stream.
  if (reduce_ && callback_buffers_)
    CUDA_CHECK(cudaMemsetAsync(projected, 0, output.desc.num_bytes(), stream_));
  const auto    total = idesc_.num_elements();
  constexpr int block = 256;
  const auto    grid  = static_cast<unsigned int>((total + block - 1) / block);

  if (aligned_ && reinterpret_cast<uintptr_t>(idata_base) % alignof(cuFloatComplex)) {
    // A compact prefix of a rotating queue slot can start between complex
    // elements. cuFFT still requires complex alignment for a custom load.
    CUDA_CHECK(cudaMemcpyAsync(aligned_.get(), idata_base, inputs.front().desc.logical_bytes(),
                               cudaMemcpyDeviceToDevice, stream_));
    idata_base = aligned_.get();
  }

  if (load_scratch_) {
    auto *prepared = load_scratch_.get();
    if (pre_) {
      using namespace holoflow::core;
      Storage storage{MemLoc::Device, idesc_.num_bytes(), reinterpret_cast<std::byte *>(prepared)};
      TView   intermediate{idesc_, &storage};
      SyncCtx ctx{.inputs = inputs, .outputs = std::span(&intermediate, 1)};
      if (pre_->execute(ctx) != OpResult::Ok)
        throw std::runtime_error("FFT2 pre-map failed");
    } else
      switch (load_) {
      case LoadOp::CenterRoi:
        preprocess_kernel<LoadOp::CenterRoi>
            <<<grid, block, 0, stream_>>>(idata_base, operand, mean, prepared, total, n_fft_);
        break;
      case LoadOp::ConjProduct:
        preprocess_kernel<LoadOp::ConjProduct>
            <<<grid, block, 0, stream_>>>(idata_base, operand, mean, prepared, total, n_fft_);
        break;
      case LoadOp::PhaseMultiply:
        preprocess_kernel<LoadOp::PhaseMultiply>
            <<<grid, block, 0, stream_>>>(idata_base, operand, mean, prepared, total, n_fft_);
        break;
      case LoadOp::None:
        break;
      }
    idata_base = reinterpret_cast<uint8_t *>(prepared);
  }

  // Loop over outer fragmented memory blocks
  for (const auto &offset : offsets_) {
    auto *in_ptr  = reinterpret_cast<cuFloatComplex *>(idata_base + offset.in_bytes);
    auto *out_ptr = reinterpret_cast<cuFloatComplex *>(odata_base + offset.out_bytes);
    if (callback_buffers_)
      bind_callback_buffers<<<1, 1, 0, stream_>>>(
          callback_buffers_.get(),
          projection_scratch_ ? projected + offset.out_bytes / sizeof(cuFloatComplex) : nullptr,
          operand, mean);
    CUFFT_CHECK(cufftXtExec(plan_.get(), in_ptr, out_ptr,
                            settings_.inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
  }

  // Normalization applies to the entire contiguous output buffer at once
  const float scale = scale_;
  if (post_) {
    using namespace holoflow::core;
    Storage storage{MemLoc::Device, idesc_.num_bytes(),
                    reinterpret_cast<std::byte *>(projection_scratch_.get())};
    TView   view{idesc_, &storage};
    SyncCtx ctx{.inputs = std::span(&view, 1), .outputs = std::span(&output, 1)};
    if (post_->execute(ctx) != OpResult::Ok)
      throw std::runtime_error("FFT2 post-map failed");
  } else if (projection_scratch_ && !callback_buffers_) {
    project_kernel<<<grid, block, 0, stream_>>>(projection_scratch_.get(), projected, total, scale,
                                                settings_.projection == "abs");
  } else if (!projection_scratch_ && scale != 1.0f) {
    auto *odata_full = reinterpret_cast<cuFloatComplex *>(odata_base);
    scale_kernel<<<grid, block, 0, stream_>>>(odata_full, total, scale);
  }

  CUDA_CHECK(cudaGetLastError());
}

// -----------------------------------------------------------------------------
// Factory Implementation
// -----------------------------------------------------------------------------

holoflow::core::InferResult FFT2Factory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                               const nlohmann::json &jsettings) const {
  const auto   settings = jsettings.get<FFT2Settings>();
  const auto   load     = load_op(settings);
  const size_t count    = load == LoadOp::None ? 1 : (load == LoadOp::CenterRoi ? 3 : 2);
  check(input_descs.size() == count, "incorrect input count for load operation");
  using namespace holoflow::core;
  const auto &idesc = input_descs[0];

  check(idesc.mem_loc == MemLoc::Device, "device memory only");
  check(idesc.dtype == (load == LoadOp::CenterRoi ? DType::F32 : DType::CF32),
        "input dtype does not match the transform");
  check(idesc.shape.size() >= 2, "ndim must be >= 2");
  if (load != LoadOp::None) {
    for (const auto &desc : input_descs)
      check(desc.mem_loc == MemLoc::Device && desc.num_elements() &&
                desc.strides == TDesc(desc.shape, desc.dtype, MemLoc::Device).strides,
            "fused loads require nonempty contiguous device tensors");
    const auto &operand = input_descs[1];
    switch (load) {
    case LoadOp::CenterRoi:
      check(!settings.inverse && idesc.rank() == 2 && operand.shape == idesc.shape &&
                operand.dtype == DType::F32 && input_descs[2].dtype == DType::F32 &&
                input_descs[2].num_elements() == 1,
            "center_roi requires a forward transform, a matching F32 ROI, and one F32 mean");
      break;
    case LoadOp::ConjProduct:
      check(settings.inverse && idesc.rank() == 2 && operand.shape == idesc.shape &&
                operand.dtype == DType::CF32,
            "conj_product requires an inverse transform and a matching CF32 reference");
      break;
    case LoadOp::PhaseMultiply:
      check(settings.inverse && operand.dtype == DType::CF32 && operand.rank() == 2 &&
                std::equal(operand.shape.begin(), operand.shape.end(), idesc.shape.end() - 2),
            "phase_multiply requires an inverse transform and a matching 2-D CF32 ramp");
      break;
    case LoadOp::None:
      break;
    }
  }

  check(settings.projection.empty() ||
            (settings.inverse && (settings.projection == "abs" || settings.projection == "real")),
        "projection requires an inverse FFT and either abs or real");
  holoflow::core::TDesc odesc(idesc.shape,
                              settings.projection.empty() ? holoflow::core::DType::CF32
                                                          : holoflow::core::DType::F32,
                              holoflow::core::MemLoc::Device);

  return holoflow::core::InferResult{.input_descs   = {input_descs.begin(), input_descs.end()},
                                     .output_descs  = {odesc},
                                     .in_place      = {},
                                     .owned_inputs  = std::vector<bool>(count, false),
                                     .owned_outputs = {false},
                                     .kind          = holoflow::core::TaskKind::Sync};
}

std::unique_ptr<holoflow::core::ISyncTask>
create_fft2(std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
            const holoflow::core::SyncCreateCtx &ctx, const fusion::ScalarChain *chain,
            std::optional<float> primitive_scale = {}) {
  const auto   settings  = jsettings.get<FFT2Settings>();
  const auto   load      = load_op(settings);
  const auto  &idesc     = input_descs[0];
  const int    ndim      = static_cast<int>(idesc.shape.size());
  const size_t elem_size = sizeof(cuFloatComplex);

  const size_t h           = idesc.shape[ndim - 2];
  const size_t w           = idesc.shape[ndim - 1];
  const size_t n_fft_elems = h * w;
  const auto scale =
      primitive_scale.value_or(get_norm_scale(settings.norm, n_fft_elems, settings.inverse));

  // Output is physically dense
  std::vector<size_t> out_strides_bytes(ndim);
  size_t              acc = elem_size;
  for (int i = ndim - 1; i >= 0; --i) {
    out_strides_bytes[i] = acc;
    acc *= idesc.shape[i];
  }
  // The centered load supplies complex values to the plan from a real buffer.
  const auto in_strides_bytes =
      load == LoadOp::CenterRoi ? out_strides_bytes : utils::get_byte_strides(idesc);

  if (in_strides_bytes[ndim - 2] % in_strides_bytes[ndim - 1] != 0) {
    throw std::invalid_argument(
        "FFT2: Last two dimensions must have compatible strides (H stride % W stride == 0)");
  }

  const long long istride = static_cast<long long>(in_strides_bytes[ndim - 1] / elem_size);
  const long long inembed_h =
      static_cast<long long>(in_strides_bytes[ndim - 2] / in_strides_bytes[ndim - 1]);

  // 1. Group contiguous batch dimensions
  struct BatchGroup {
    size_t    size;
    long long idist_elem;
    long long odist_elem;
    int       start_dim;
    int       end_dim;
  };

  std::vector<BatchGroup> groups;
  if (ndim > 2) {
    int end   = ndim - 3;
    int start = end;
    for (int i = ndim - 4; i >= 0; --i) {
      if (in_strides_bytes[i] == in_strides_bytes[i + 1] * idesc.shape[i + 1]) {
        start = i;
      } else {
        size_t size = 1;
        for (int d = start; d <= end; ++d)
          size *= idesc.shape[d];
        groups.push_back({size, static_cast<long long>(in_strides_bytes[end] / elem_size),
                          static_cast<long long>(out_strides_bytes[end] / elem_size), start, end});
        end   = i;
        start = i;
      }
    }
    size_t size = 1;
    for (int d = start; d <= end; ++d)
      size *= idesc.shape[d];
    groups.push_back({size, static_cast<long long>(in_strides_bytes[end] / elem_size),
                      static_cast<long long>(out_strides_bytes[end] / elem_size), start, end});
  }

  // 2. Select the group that gives the largest inner batch
  BatchGroup best_group = {1, static_cast<long long>(n_fft_elems),
                           static_cast<long long>(n_fft_elems), -1, -1};
  for (const auto &g : groups) {
    if (g.size > best_group.size)
      best_group = g;
  }

  // 3. Keep the non-grouped dims for the outer loop
  std::vector<int> outer_dims;
  for (int i = 0; i < ndim - 2; ++i) {
    if (i < best_group.start_dim || i > best_group.end_dim) {
      outer_dims.push_back(i);
    }
  }

  // 4. Precalculate offsets for the outer loop launches
  std::vector<LaunchOffset> offsets;
  generate_offsets_recursive(idesc.shape, in_strides_bytes, out_strides_bytes, outer_dims, 0, 0, 0,
                             offsets);
  if (offsets.empty()) {
    offsets.push_back({0, 0});
  }

  // 5. Create Plan
  curaii::CufftHandle plan;
  size_t              work_size = 0;

  long long n[2]       = {static_cast<long long>(h), static_cast<long long>(w)};
  long long inembed[2] = {0, inembed_h};
  long long onembed[2] = {static_cast<long long>(h), static_cast<long long>(w)};

  const auto make_plan = [&] {
    CUFFT_CHECK(cufftXtMakePlanMany(plan.get(), 2, n, inembed, istride, best_group.idist_elem,
                                    CUDA_C_32F, onembed, 1, best_group.odist_elem, CUDA_C_32F,
                                    static_cast<long long>(best_group.size), &work_size,
                                    CUDA_C_32F));
  };
  CachedLto                                  load_lto, store_lto;
  curaii::unique_device_ptr<CallbackBuffers> callback_buffers;
  curaii::unique_device_ptr<cuFloatComplex>  load_scratch, projection_scratch;
  const bool                                 pre_chain = chain && !chain->load.empty();
  const bool project = (chain && !chain->stages.empty()) || !settings.projection.empty();
  // cuFFT can use the complex destination as temporary storage for a multi-kernel transform.
  if (project)
    projection_scratch =
        curaii::make_unique_device_ptr<cuFloatComplex>(idesc.num_elements(), ctx.stream);
  if (pre_chain || load != LoadOp::None || project) {
    try {
      if (chain && (!jsettings.value("allow_store_callback", true) ||
                    (pre_chain && !jsettings.value("allow_load_callback", true))))
        throw std::runtime_error("Callbacks disabled for this host");
      if (pre_chain) {
        auto source = fusion::fft_load_function(*chain) + callback_preamble + R"(
__device__ cuFloatComplex load_registration(void *field, unsigned long long offset,
                                            void *caller_info, void *) {
  return load_value(field, static_cast<const CallbackBuffers*>(caller_info)->operand, offset);
}
)";
        load_lto    = utils::compile_fft_callback(source, "fft2_load_chain.cu");
      } else if (load != LoadOp::None)
        load_lto = registration_load_lto(load, n_fft_elems);
      if (project)
        store_lto = projection_lto(settings.projection == "abs", chain, scale);
      callback_buffers = curaii::make_unique_device_ptr<CallbackBuffers>(1, ctx.stream);
      const CallbackBuffers info{scale, nullptr, nullptr, nullptr};
      CUDA_CHECK(cudaMemcpyAsync(callback_buffers.get(), &info, sizeof(info),
                                 cudaMemcpyHostToDevice, ctx.stream));
      configure_callback_plan(plan, ctx.stream, {&load_lto, &store_lto}, [&] {
        auto *caller_info = static_cast<void *>(callback_buffers.get());
        if (pre_chain || load != LoadOp::None)
          CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), "load_registration", load_lto.data(),
                                            load_lto.size(), CUFFT_CB_LD_COMPLEX, &caller_info));
        if (project)
          CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), "store_projection", store_lto.data(),
                                            store_lto.size(), CUFFT_CB_ST_COMPLEX, &caller_info));
        make_plan();
      });
    } catch (const std::exception &error) {
      holoflow::logging::sink_diagnostics()->warn(
          "[FFT2] Callbacks unavailable (load='{}', projection='{}'), using separate kernels: {}",
          settings.load, settings.projection, error.what());
      plan = curaii::CufftHandle{};
      callback_buffers.reset();
      load_lto  = CachedLto{};
      store_lto = CachedLto{};
    }
  }
  if (!callback_buffers) {
    if (pre_chain || load != LoadOp::None)
      load_scratch =
          curaii::make_unique_device_ptr<cuFloatComplex>(idesc.num_elements(), ctx.stream);
    CUFFT_CHECK(cufftSetStream(plan.get(), ctx.stream));
    make_plan();
  }

  curaii::unique_device_ptr<uint8_t> aligned;
  if (callback_buffers && pre_chain && chain->field &&
      holoflow::core::size_of(chain->field->dtype) < alignof(cuFloatComplex))
    aligned = curaii::make_unique_device_ptr<uint8_t>(chain->field->logical_bytes(), ctx.stream);
  auto post = chain && project && !callback_buffers
                  ? fusion::make_fft_post(*chain, scale, false, ctx) : nullptr;
  auto pre = pre_chain && !callback_buffers ? fusion::make_fft_pre(*chain, ctx) : nullptr;
  return std::unique_ptr<holoflow::core::ISyncTask>(
      new FFT2(settings, idesc, std::move(plan), n_fft_elems, std::move(offsets), ctx.stream,
               std::move(load_scratch), std::move(projection_scratch), std::move(callback_buffers),
               {load_lto.take(), store_lto.take()}, std::move(post), pre_chain, std::move(pre),
               chain && chain->reduction.has_value(), scale, std::move(aligned)));
}

std::unique_ptr<holoflow::core::ISyncTask>
FFT2Factory::create(std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &settings,
                    const holoflow::core::SyncCreateCtx &ctx) const {
  return create_fft2(inputs, settings, ctx, nullptr);
}

std::string FFT2Factory::decline(const fusion::ScalarChain &chain, const fusion::core::TDesc &input,
                                 const nlohmann::json &json, std::span<const int> exports) const {
  const auto settings = json.get<FFT2Settings>();
  if (!settings.load.empty() || !settings.projection.empty() ||
      input.dtype != fusion::core::DType::CF32 ||
      (!chain.stages.empty() && chain.stages.back().output != fusion::core::DType::F32))
    return "FFT2 host requires a plain CF32 transform with any post-chain ending in F32";
  if (exports.size() != 1)
    return "FFT2 host exports only the terminal value";
  if (chain.reduction) {
    const auto &r = *chain.reduction;
    const bool enabled = json.value("allow_atomic_sum", atomic_sum_ == AtomicSum::Automatic);
    if (!enabled || settings.inverse || input.rank() != 3 ||
        chain.stages.empty() || r.mean || r.axes.size() != 1 ||
        (r.axes[0] != 0 && r.axes[0] != -3))
      return "FFT2 atomic stores require an enabled forward batch and leading float32 sum";
  }
  return {};
}
std::unique_ptr<fusion::core::ISyncTask>
FFT2Factory::build(const fusion::ScalarChain &chain, const nlohmann::json  &json,
                   std::span<const int>, const fusion::core::SyncCreateCtx &ctx) const {
  return create_fft2(std::span(&chain.input, 1), json, ctx, &chain);
}

namespace {
struct ArrayFFT2Host final : FFT2Factory, holoflow::core::fusion::detail::ScaledTransform {
  ArrayFFT2Host() : FFT2Factory(AtomicSum::Automatic) {}
  std::unique_ptr<fusion::core::ISyncTask>
  build_scaled(const fusion::ScalarChain &chain, const nlohmann::json &settings,
               std::span<const int>, const fusion::core::SyncCreateCtx &ctx,
               float scale) const override {
    return create_fft2(std::span(&chain.input, 1), settings, ctx, &chain, scale);
  }
};
} // namespace

std::unique_ptr<fusion::Host> fusion::make_array_fft2_host() {
  return std::make_unique<ArrayFFT2Host>();
}

std::unique_ptr<holoflow::core::ISyncTask>
FFT2Factory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                    std::span<const holoflow::core::TDesc>     input_descs,
                    const nlohmann::json                      &jsettings,
                    const holoflow::core::SyncCreateCtx       &ctx) const {

  auto *old_fft = dynamic_cast<FFT2 *>(old_task.get());
  if (old_fft != nullptr && !input_descs.empty()) {

    const auto  new_settings = jsettings.get<FFT2Settings>();
    const auto &new_idesc    = input_descs[0];
    const auto &old_idesc    = old_fft->idesc();

    bool can_reuse =
        (new_settings == old_fft->settings()) && utils::same_desc(new_idesc, old_idesc);

    if (can_reuse) {
      old_fft->update_stream(ctx.stream);
      return old_task;
    }
  }

  // Fallback: Structural change detected or invalid old task.
  return create(input_descs, jsettings, ctx);
}

namespace {
nlohmann::json inverse_settings(const nlohmann::json &settings) {
  auto result       = settings;
  result["inverse"] = true;
  return result;
}
} // namespace

holoflow::core::InferResult IFFT2Factory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                                const nlohmann::json &jsettings) const {
  return FFT2Factory{}.infer(input_descs, inverse_settings(jsettings));
}

std::unique_ptr<holoflow::core::ISyncTask>
IFFT2Factory::create(std::span<const holoflow::core::TDesc> input_descs,
                     const nlohmann::json                  &jsettings,
                     const holoflow::core::SyncCreateCtx   &ctx) const {
  return FFT2Factory{}.create(input_descs, inverse_settings(jsettings), ctx);
}

std::unique_ptr<holoflow::core::ISyncTask>
IFFT2Factory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                     std::span<const holoflow::core::TDesc>     input_descs,
                     const nlohmann::json                      &jsettings,
                     const holoflow::core::SyncCreateCtx       &ctx) const {
  return FFT2Factory{}.update(std::move(old_task), input_descs, inverse_settings(jsettings), ctx);
}

} // namespace holonp
