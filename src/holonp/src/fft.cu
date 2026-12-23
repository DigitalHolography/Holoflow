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

#include "holonp/fft.hh"
#include "utils/fft_callback.hh"
#include "utils/fft_common.hh"
#include "utils/tensor_common.hh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cuComplex.h>
#include <limits>
#include <numeric>
#include "../../logging/console_sink.hh"
#include <stdexcept>
#include <string>
#include <vector>

#include "curaii/cuda.hh"
#include "curaii/cufft.hh"
#include "holoflow/runtime/detail/cached_lto.hh"

namespace holonp {

void to_json(nlohmann::json &j, const FFTSettings &s) {
  j = nlohmann::json{
      {"axis", s.axis},
      {"norm", s.norm},
      {"inverse", s.inverse},
  };
  if (s.power)
    j["power"] = true;
  if (!s.power_bands.empty())
    j["power_bands"] = s.power_bands;
}

void from_json(const nlohmann::json &j, FFTSettings &s) {
  if (j.contains("axis")) {
    j.at("axis").get_to(s.axis);
  } else {
    s.axis = -1;
  }

  if (j.contains("norm")) {
    j.at("norm").get_to(s.norm);
  } else {
    s.norm = FftNorm::Backward;
  }

  s.inverse     = j.value("inverse", false);
  s.power       = j.value("power", false);
  s.power_bands = j.value("power_bands", decltype(s.power_bands){});
}

namespace {

constexpr int kMaxNDim = 16;

template <typename T> using DevPtr = curaii::unique_device_ptr<T>;

inline void check(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::invalid_argument("FFT: " + msg);
  }
}

inline float norm_scale(FftNorm norm, size_t n_fft, bool inverse) {
  if (inverse) {
    if (norm == FftNorm::Backward) {
      return static_cast<float>(1.0 / static_cast<double>(n_fft));
    }
    if (norm == FftNorm::Forward) {
      return 1.0f;
    }
    return static_cast<float>(1.0 / std::sqrt(static_cast<double>(n_fft)));
  }
  if (norm == FftNorm::Backward) {
    return 1.0f;
  }
  const double n = static_cast<double>(n_fft);
  if (norm == FftNorm::Forward) {
    return static_cast<float>(1.0 / n);
  }
  return static_cast<float>(1.0 / std::sqrt(n));
}

struct FFTStoreCallbackInfo {
  float      scale        = 1.0f;
  float     *power_output = nullptr;
  const int *bin_map      = nullptr;
};

__global__ void set_power_output(FFTStoreCallbackInfo *info, float *output) {
  info->power_output = output;
}

__global__ void fft_power_kernel(const cuFloatComplex *input, float *output, size_t count,
                                 const int *bin_map, size_t plane) {
  const auto i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    size_t dst = i;
    if (bin_map) {
      const auto bin = bin_map[i / plane];
      if (bin < 0)
        return;
      dst = static_cast<size_t>(bin) * plane + i % plane;
    }
    const auto value     = input[i];
    const auto magnitude = sqrtf(value.x * value.x + value.y * value.y);
    output[dst]          = magnitude * magnitude;
  }
}

using holoflow::runtime::detail::CachedLto;
using holoflow::runtime::detail::configure_callback_plan;

/// Load callback reading a real F32, U8 or U16 sample as a complex one, so camera integers go
/// into the FFT without a separate conversion pass.
CachedLto load_real_as_complex_lto(holoflow::core::DType dtype) {
  const std::string src = R"(
#include <cuComplex.h>

__device__ cuFloatComplex load_real_as_complex_callback(
    void *data, unsigned long long offset, void *callerInfo, void *sharedPtr) {
  return make_cuComplex(static_cast<float>(((const )" +
                          std::string{real_sample_type(dtype)} + R"( *)data)[offset]), 0.0f);
}
)";

  return utils::compile_fft_callback(src, "load_real_as_complex_callback.cu");
}

CachedLto store_scaled_complex_lto() {
  std::string src = R"(
#include <cuComplex.h>

struct FFTStoreCallbackInfo {
  float scale;
};

__device__ void store_scaled_complex_callback(
    void *dataOut, unsigned long long offset, cuFloatComplex element, void *callerInfo,
    void *sharedPtr) {
  auto *info = (FFTStoreCallbackInfo *)callerInfo;
  ((cuFloatComplex *)dataOut)[offset] = make_cuComplex(element.x * info->scale,
                                                       element.y * info->scale);
}
)";

  return utils::compile_fft_callback(src, "store_scaled_complex_callback.cu");
}

CachedLto store_power_lto(size_t packed_plane) {
  std::string src =
      packed_plane ? "#define FFT_PACKED_PLANE " + std::to_string(packed_plane) + "u\n" : "";
  src += R"(
#include <cuComplex.h>

struct FFTStoreCallbackInfo {
  float scale;
  float *power_output;
  const int *bin_map;
};

__device__ void store_power_callback(
    void *dataOut, unsigned long long offset, cuFloatComplex element, void *callerInfo,
    void *sharedPtr) {
  auto *info = (FFTStoreCallbackInfo *)callerInfo;
#ifdef FFT_PACKED_PLANE
  const auto i = static_cast<unsigned int>(offset);
  const auto bin = info->bin_map[i / FFT_PACKED_PLANE];
  if (bin < 0)
    return;
  offset = static_cast<unsigned int>(bin) * FFT_PACKED_PLANE + i % FFT_PACKED_PLANE;
#endif
  const float re = element.x * info->scale;
  const float im = element.y * info->scale;
  const float magnitude = sqrtf(re * re + im * im);
  info->power_output[offset] = magnitude * magnitude;
}
)";

  return utils::compile_fft_callback(src, "store_power_callback.cu");
}

CachedLto store_chain_lto(const fusion::ScalarChain &chain, bool spectrum) {
  auto source = fusion::scalar_definitions(chain) + R"(
struct StoreInfo { float scale; float *output; };
__device__ void store_power_callback(void *dataOut, unsigned long long offset,
    cuFloatComplex element, void *callerInfo, void *) {
  auto *info = (StoreInfo *)callerInfo;
  auto value = make_cuFloatComplex(element.x * info->scale, element.y * info->scale);
)";
  if (spectrum)
    source += "((cuFloatComplex*)dataOut)[offset] = value;";
  source += "info->output[offset] = " + fusion::scalar_expression(chain, "value") + ";}";
  return utils::compile_fft_callback(source, "cooperative_fft_store.cu");
}

class FFT : public holoflow::core::ISyncTask, public fusion::ExecutionPath {
public:
  FFT(FFTSettings settings, holoflow::core::TDesc idesc, curaii::CufftHandle &&plan, size_t n_fft,
      size_t exec_count, size_t exec_stride, holoflow::core::DType input_dtype, cudaStream_t stream,
      std::vector<char> load_lto, std::vector<char> store_lto,
      DevPtr<FFTStoreCallbackInfo> d_store_info, DevPtr<cuFloatComplex> power_scratch,
      DevPtr<int> bin_map, bool power_callback, bool spectrum,
      std::unique_ptr<fusion::core::ISyncTask> post)
      : settings_(std::move(settings)), idesc_(std::move(idesc)), plan_(std::move(plan)),
        n_fft_(n_fft), exec_count_(exec_count), exec_stride_(exec_stride),
        input_dtype_(input_dtype), stream_(stream), load_lto_(std::move(load_lto)),
        store_lto_(std::move(store_lto)), d_store_info_(std::move(d_store_info)),
        power_scratch_(std::move(power_scratch)), bin_map_(std::move(bin_map)),
        power_callback_(power_callback), spectrum_(spectrum), post_(std::move(post)) {}
  std::string_view execution_path() const override {
    return post_ ? "fft-separate-map" : power_callback_ ? "cufft-store-callback" : "cufft";
  }

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override;
  bool                     supports_cuda_graph() const noexcept override { return true; }
  void                     record_cuda_graph(holoflow::core::CudaGraphCtx &ctx) override {
    enqueue(ctx.inputs[0], ctx.outputs);
  }

  const FFTSettings           &settings() const { return settings_; }
  const holoflow::core::TDesc &idesc() const { return idesc_; }
  void                         update_stream(cudaStream_t stream) {
    if (stream_ != stream) {
      stream_ = stream;
      CUFFT_CHECK(cufftSetStream(plan_.get(), stream_));
    }
  }

private:
  void        enqueue(holoflow::core::TView &input, std::span<holoflow::core::TView> outputs);
  FFTSettings settings_;
  holoflow::core::TDesc                    idesc_;
  curaii::CufftHandle                      plan_;
  size_t                                   n_fft_;
  size_t                                   exec_count_;
  size_t                                   exec_stride_;
  holoflow::core::DType                    input_dtype_;
  cudaStream_t                             stream_;
  std::vector<char>                        load_lto_;
  std::vector<char>                        store_lto_;
  DevPtr<FFTStoreCallbackInfo>             d_store_info_;
  DevPtr<cuFloatComplex>                   power_scratch_;
  DevPtr<int>                              bin_map_;
  bool                                     power_callback_;
  bool                                     spectrum_;
  std::unique_ptr<fusion::core::ISyncTask> post_;
};

} // namespace

holoflow::core::OpResult FFT::execute(holoflow::core::SyncCtx &ctx) {
  enqueue(ctx.inputs[0], ctx.outputs);
  return holoflow::core::OpResult::Ok;
}

void FFT::enqueue(holoflow::core::TView &input, std::span<holoflow::core::TView> outputs) {
  auto *idata = input.data();
  auto *odata = outputs.back().data();

  auto      *in_bytes = static_cast<std::byte *>(idata);
  auto      *out_c    = reinterpret_cast<cuFloatComplex *>(odata);
  auto      *out_f    = reinterpret_cast<float *>(odata);
  const auto item     = holoflow::core::size_of(input_dtype_);

  for (size_t i = 0; i < exec_count_; ++i) {
    const auto offset  = i * exec_stride_;
    auto      *in_ptr  = static_cast<void *>(in_bytes + offset * item);
    auto *out_ptr = spectrum_ ? reinterpret_cast<cuFloatComplex *>(outputs.front().data()) + offset
                    : settings_.power ? power_scratch_.get() + offset
                                      : out_c + offset;
    if (power_callback_)
      set_power_output<<<1, 1, 0, stream_>>>(d_store_info_.get(), out_f + offset);
    CUFFT_CHECK(cufftXtExec(plan_.get(), in_ptr, out_ptr,
                            settings_.inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
  }

  if (post_) {
    using namespace holoflow::core;
    auto *raw =
        spectrum_ ? outputs.front().data() : reinterpret_cast<std::byte *>(power_scratch_.get());
    Storage storage{MemLoc::Device, idesc_.num_bytes(), raw};
    TView   view{idesc_, &storage};
    SyncCtx ctx{.inputs = std::span(&view, 1), .outputs = outputs};
    if (post_->execute(ctx) != OpResult::Ok)
      throw std::runtime_error("FFT post-map failed");
  } else if (settings_.power && !power_callback_) {
    constexpr int block = 256;
    const auto    count = idesc_.num_elements();
    const auto    grid  = static_cast<unsigned int>((count + block - 1) / block);
    fft_power_kernel<<<grid, block, 0, stream_>>>(power_scratch_.get(), out_f, count,
                                                  bin_map_.get(), count / n_fft_);
  }

  CUDA_CHECK(cudaGetLastError());
}

holoflow::core::InferResult FFTFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                              const nlohmann::json &jsettings) const {
  const auto settings = jsettings.get<FFTSettings>();

  check(input_descs.size() == 1, "expected exactly 1 input");
  const auto &idesc = input_descs[0];

  check(idesc.mem_loc == holoflow::core::MemLoc::Device, "only Device tensors are supported");
  check(utils::is_c_contiguous(idesc), "input must be C-contiguous");
  check(idesc.dtype == holoflow::core::DType::CF32 || is_real_fft_input(idesc.dtype),
        "input dtype must be U8, U16, F32 or CF32");
  check(!settings.inverse || idesc.dtype == holoflow::core::DType::CF32,
        "inverse FFT input must be CF32");

  const int ndim = static_cast<int>(idesc.shape.size());
  check(ndim > 0, "input ndim must be > 0");
  check(ndim <= kMaxNDim, "input ndim too large");

  const int axis = utils::normalize_axis(settings.axis, ndim);
  check(axis >= 0 && axis < ndim, "axis out of range");

  const auto total = utils::product_shape(idesc.shape);
  check(total > 0, "input tensor has zero elements");

  // cuFFT needs aligned input pointers, so integer samples are transformed in one call from the
  // start of the buffer: every axis before the transform axis must have size 1.
  if (idesc.dtype == holoflow::core::DType::U8 || idesc.dtype == holoflow::core::DType::U16) {
    for (int i = 0; i < axis; ++i) {
      check(idesc.shape[static_cast<size_t>(i)] == 1,
            "U8/U16 input needs size 1 on every axis before the transform axis");
    }
  }

  auto shape = idesc.shape;
  if (!settings.power_bands.empty()) {
    check(settings.power && !settings.inverse && axis == 0 &&
              total <= std::numeric_limits<unsigned int>::max() &&
              shape[0] <= static_cast<size_t>(std::numeric_limits<int>::max()),
          "packed power requires a forward FFT over axis zero with 32-bit offsets");
    const auto length   = shape[0];
    size_t     previous = 0;
    shape[0]            = 0;
    for (const auto &[begin, end] : settings.power_bands) {
      check(previous <= begin && begin < end && end <= length,
            "packed power bands must be sorted, disjoint, and within the FFT length");
      shape[0] += end - begin;
      previous = end;
    }
  }
  holoflow::core::TDesc odesc(
      std::move(shape), settings.power ? holoflow::core::DType::F32 : holoflow::core::DType::CF32,
      holoflow::core::MemLoc::Device);

  return holoflow::core::InferResult{
      .input_descs   = {idesc},
      .output_descs  = {odesc},
      .in_place      = {},
      .owned_inputs  = {false},
      .owned_outputs = {false},
      .kind          = holoflow::core::TaskKind::Sync,
  };
}

std::unique_ptr<holoflow::core::ISyncTask>
create_fft(std::span<const holoflow::core::TDesc> input_descs, const FFTSettings &settings,
           const holoflow::core::SyncCreateCtx &ctx, const fusion::ScalarChain *chain,
           bool spectrum, bool force_fallback) {
  const auto &idesc = input_descs[0];
  const int   ndim  = static_cast<int>(idesc.shape.size());

  const int axis = utils::normalize_axis(settings.axis, ndim);
  check(axis >= 0 && axis < ndim, "axis out of range");

  const auto n_fft = idesc.shape[static_cast<size_t>(axis)];
  size_t     outer = 1;
  for (int i = 0; i < axis; ++i) {
    outer *= idesc.shape[static_cast<size_t>(i)];
  }
  size_t inner = 1;
  for (int i = axis + 1; i < ndim; ++i) {
    inner *= idesc.shape[static_cast<size_t>(i)];
  }

  check(n_fft > 0, "invalid FFT length");
  check(n_fft <= static_cast<size_t>(std::numeric_limits<int>::max()),
        "FFT length exceeds cuFFT limits");

  const auto kIntMax = static_cast<size_t>(std::numeric_limits<int>::max());
  check(inner <= kIntMax, "FFT stride exceeds cuFFT limits");

  const bool can_loop_inner    = (outer <= kIntMax) && (n_fft <= kIntMax / inner);
  const bool prefer_loop_inner = inner <= outer;

  int    batch_i     = 0;
  int    istride     = static_cast<int>(inner);
  int    idist       = 0;
  size_t exec_count  = 0;
  size_t exec_stride = 0;

  if (can_loop_inner && prefer_loop_inner) {
    batch_i     = static_cast<int>(outer);
    idist       = static_cast<int>(n_fft * inner);
    exec_count  = inner;
    exec_stride = 1;
  } else {
    batch_i     = static_cast<int>(inner);
    idist       = 1;
    exec_count  = outer;
    exec_stride = n_fft * inner;
  }

  int           rank          = 1;
  long long int n[1]          = {static_cast<long long int>(n_fft)};
  long long int inembed[1]    = {static_cast<long long int>(n_fft)};
  cudaDataType  inputtype     = CUDA_C_32F;
  long long int onembed[1]    = {static_cast<long long int>(n_fft)};
  int           ostride       = istride;
  int           odist         = idist;
  cudaDataType  outputtype    = CUDA_C_32F;
  size_t        work_size     = 0;
  cudaDataType  executiontype = CUDA_C_32F;

  curaii::CufftHandle plan;

  CachedLto load_lto;
  if (is_real_fft_input(idesc.dtype)) {
    load_lto = load_real_as_complex_lto(idesc.dtype);
  }

  CachedLto                    store_lto;
  DevPtr<FFTStoreCallbackInfo> d_store_info;
  DevPtr<int>                  bin_map;
  if (!settings.power_bands.empty()) {
    std::vector<int> mapping(n_fft, -1);
    int              next = 0;
    for (const auto &[begin, end] : settings.power_bands)
      for (size_t bin = begin; bin < end; ++bin)
        mapping[bin] = next++;
    bin_map = curaii::make_unique_device_ptr<int>(n_fft, ctx.stream);
    CUDA_CHECK(cudaMemcpyAsync(bin_map.get(), mapping.data(), n_fft * sizeof(int),
                               cudaMemcpyHostToDevice, ctx.stream));
  }
  const float scale = norm_scale(settings.norm, n_fft, settings.inverse);
  if (scale != 1.0f || settings.power) {
    d_store_info = curaii::make_unique_device_ptr<FFTStoreCallbackInfo>(1, ctx.stream);
    FFTStoreCallbackInfo info{
        .scale   = scale,
        .bin_map = bin_map.get(),
    };
    CUDA_CHECK(cudaMemcpyAsync(d_store_info.get(), &info, sizeof(info), cudaMemcpyHostToDevice,
                               ctx.stream));
  }

  const auto configure = [&](bool power_callback) {
    const bool use_store = (scale != 1.0f && !chain) || power_callback;
    if (use_store)
      store_lto = power_callback ? (chain ? store_chain_lto(*chain, spectrum)
                                          : store_power_lto(bin_map ? inner : 0))
                                 : store_scaled_complex_lto();
    configure_callback_plan(plan, ctx.stream, {&load_lto, &store_lto}, [&] {
      if (is_real_fft_input(idesc.dtype)) {
        CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), "load_real_as_complex_callback",
                                          load_lto.data(), load_lto.size(), CUFFT_CB_LD_COMPLEX,
                                          nullptr));
      }
      if (use_store) {
        const auto *callback =
            power_callback ? "store_power_callback" : "store_scaled_complex_callback";
        auto *d_store_info_ptr = reinterpret_cast<void *>(d_store_info.get());
        CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), callback, store_lto.data(), store_lto.size(),
                                          CUFFT_CB_ST_COMPLEX, &d_store_info_ptr));
      }
      CUFFT_CHECK(cufftXtMakePlanMany(plan.get(), rank, n, inembed, istride, idist, inputtype,
                                      onembed, ostride, odist, outputtype, batch_i, &work_size,
                                      executiontype));
    });
  };
  bool power_callback = settings.power && !force_fallback;
  if (power_callback) {
    try {
      configure(true);
    } catch (const std::exception &error) {
      if (chain)
        holoflow::logging::sink_diagnostics()->warn("[FFT] Cooperative store callback unavailable, using separate map: {}",
                     error.what());
      else
        holoflow::logging::sink_diagnostics()->warn("[FFT] Power store callback unavailable, using power kernel: {}",
                     error.what());
      power_callback = false;
      store_lto      = CachedLto{};
      plan           = curaii::CufftHandle{};
      configure(false);
    }
  } else {
    configure(false);
  }

  // cuFFT can use the complex output buffer for intermediate steps before invoking the callback.
  DevPtr<cuFloatComplex> power_scratch;
  if (settings.power && !spectrum)
    power_scratch =
        curaii::make_unique_device_ptr<cuFloatComplex>(idesc.num_elements(), ctx.stream);

  return std::unique_ptr<holoflow::core::ISyncTask>(new FFT(
      settings, idesc, std::move(plan), n_fft, exec_count, exec_stride, idesc.dtype, ctx.stream,
      load_lto.take(), store_lto.take(), std::move(d_store_info), std::move(power_scratch),
      std::move(bin_map), power_callback, spectrum,
      chain && !power_callback ? fusion::make_fft_post(*chain, scale, spectrum, ctx) : nullptr));
}

std::unique_ptr<holoflow::core::ISyncTask>
FFTFactory::create(std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                   const holoflow::core::SyncCreateCtx &ctx) const {
  (void)infer(inputs, json);
  return create_fft(inputs, json.get<FFTSettings>(), ctx, nullptr, false, false);
}

std::string FFTFactory::decline(const fusion::ScalarChain &chain, const fusion::core::TDesc &input,
                                const nlohmann::json &json, std::span<const int> exports) const {
  const auto settings = json.get<FFTSettings>();
  if (settings.inverse || settings.power || input.dtype != fusion::core::DType::CF32 ||
      chain.stages.back().output != fusion::core::DType::F32)
    return "FFT host requires forward CF32 input and F32 post-chain output";
  if (exports.size() > 2 || (exports.size() == 2 && exports.front() != 0))
    return "FFT host can export the spectrum and terminal value only";
  return {};
}
std::unique_ptr<fusion::core::ISyncTask>
FFTFactory::build(const fusion::ScalarChain &chain, const nlohmann::json &json,
                  std::span<const int> exports, const fusion::core::SyncCreateCtx &ctx) const {
  auto settings  = json.get<FFTSettings>();
  settings.power = true;
  return create_fft(std::span(&chain.input, 1), settings, ctx, &chain, exports.size() == 2,
                    !json.value("allow_store_callback", true));
}

std::unique_ptr<holoflow::core::ISyncTask>
FFTFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                   std::span<const holoflow::core::TDesc>     input_descs,
                   const nlohmann::json                      &jsettings,
                   const holoflow::core::SyncCreateCtx       &ctx) const {
  (void)infer(input_descs, jsettings);

  auto *old_fft = dynamic_cast<FFT *>(old_task.get());
  if (old_fft != nullptr && input_descs.size() == 1) {
    const auto settings = jsettings.get<FFTSettings>();
    if (settings == old_fft->settings() && utils::same_desc(input_descs[0], old_fft->idesc())) {
      old_fft->update_stream(ctx.stream);
      return old_task;
    }
  }

  return create(input_descs, jsettings, ctx);
}

namespace {
nlohmann::json inverse_settings(const nlohmann::json &settings) {
  auto result       = settings;
  result["inverse"] = true;
  return result;
}
} // namespace

holoflow::core::InferResult IFFTFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                               const nlohmann::json &jsettings) const {
  return FFTFactory{}.infer(input_descs, inverse_settings(jsettings));
}

std::unique_ptr<holoflow::core::ISyncTask>
IFFTFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                    const nlohmann::json                  &jsettings,
                    const holoflow::core::SyncCreateCtx   &ctx) const {
  return FFTFactory{}.create(input_descs, inverse_settings(jsettings), ctx);
}

std::unique_ptr<holoflow::core::ISyncTask>
IFFTFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                    std::span<const holoflow::core::TDesc>     input_descs,
                    const nlohmann::json                      &jsettings,
                    const holoflow::core::SyncCreateCtx       &ctx) const {
  return FFTFactory{}.update(std::move(old_task), input_descs, inverse_settings(jsettings), ctx);
}

} // namespace holonp
