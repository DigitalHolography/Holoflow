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
#include "utils/fft_callback.hh"
#include "utils/tensor_common.hh"

#include <algorithm>
#include <cmath>
#include <cuComplex.h>
#include <numeric>
#include <spdlog/spdlog.h>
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

struct ProjectionOutput {
  float  scale;
  float *output;
};

__global__ void bind_projection_output(ProjectionOutput *info, float *output) {
  info->output = output;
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

CachedLto projection_lto(bool magnitude) {
  std::string src = magnitude ? "#define FFT_MAGNITUDE\n" : "";
  src += R"(
#include <cuComplex.h>

struct ProjectionOutput {
  float scale;
  float *output;
};

__device__ void store_projection(void *, unsigned long long offset, cuFloatComplex element,
                                 void *caller_info, void *) {
  const auto *info = static_cast<const ProjectionOutput *>(caller_info);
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

class FFT2 : public holoflow::core::ISyncTask {
public:
  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    enqueue(ctx.inputs[0], ctx.outputs[0]);
    return holoflow::core::OpResult::Ok;
  }
  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(holoflow::core::CudaGraphCtx &ctx) override {
    enqueue(ctx.inputs[0], ctx.outputs[0]);
  }

  FFT2(FFT2Settings settings, holoflow::core::TDesc idesc, curaii::CufftHandle &&plan, size_t n_fft,
       std::vector<LaunchOffset> offsets, cudaStream_t stream,
       curaii::unique_device_ptr<cuFloatComplex>   scratch,
       curaii::unique_device_ptr<ProjectionOutput> projection_info, std::vector<char> lto)
      : settings_(std::move(settings)), idesc_(std::move(idesc)), plan_(std::move(plan)),
        n_fft_(n_fft), offsets_(std::move(offsets)), stream_(stream), scratch_(std::move(scratch)),
        projection_info_(std::move(projection_info)), lto_(std::move(lto)) {}

  const holoflow::core::TDesc &idesc() const { return idesc_; }
  const FFT2Settings          &settings() const { return settings_; }
  void                         update_stream(cudaStream_t stream);

private:
  void                      enqueue(holoflow::core::TView &input, holoflow::core::TView &output);
  FFT2Settings              settings_;
  holoflow::core::TDesc     idesc_;
  curaii::CufftHandle       plan_;
  size_t                    n_fft_;
  std::vector<LaunchOffset> offsets_;
  cudaStream_t              stream_;
  curaii::unique_device_ptr<cuFloatComplex>   scratch_;
  curaii::unique_device_ptr<ProjectionOutput> projection_info_;
  std::vector<char>                           lto_;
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

void FFT2::enqueue(holoflow::core::TView &input, holoflow::core::TView &output) {
  auto *idata_base = reinterpret_cast<uint8_t *>(input.data());
  auto *odata_base = reinterpret_cast<uint8_t *>(scratch_ ? static_cast<void *>(scratch_.get())
                                                          : static_cast<void *>(output.data()));
  auto *projected  = reinterpret_cast<float *>(output.data());

  // Loop over outer fragmented memory blocks
  for (const auto &offset : offsets_) {
    auto *in_ptr  = reinterpret_cast<cuFloatComplex *>(idata_base + offset.in_bytes);
    auto *out_ptr = reinterpret_cast<cuFloatComplex *>(odata_base + offset.out_bytes);
    if (projection_info_)
      bind_projection_output<<<1, 1, 0, stream_>>>(
          projection_info_.get(), projected + offset.out_bytes / sizeof(cuFloatComplex));
    CUFFT_CHECK(cufftXtExec(plan_.get(), in_ptr, out_ptr,
                            settings_.inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
  }

  // Normalization applies to the entire contiguous output buffer at once
  const float scale = get_norm_scale(settings_.norm, n_fft_, settings_.inverse);
  if (scratch_ && !projection_info_) {
    const auto    total = output.desc.num_elements();
    constexpr int block = 256;
    const auto    grid  = static_cast<unsigned int>((total + block - 1) / block);
    project_kernel<<<grid, block, 0, stream_>>>(scratch_.get(), projected, total, scale,
                                                settings_.projection == "abs");
  } else if (!scratch_ && scale != 1.0f) {
    auto        *odata_full = reinterpret_cast<cuFloatComplex *>(odata_base);
    const size_t total      = output.desc.num_elements();
    const int    block      = 256;
    const int    grid       = (int)((total + block - 1) / block);
    scale_kernel<<<grid, block, 0, stream_>>>(odata_full, total, scale);
  }

  CUDA_CHECK(cudaGetLastError());
}

// -----------------------------------------------------------------------------
// Factory Implementation
// -----------------------------------------------------------------------------

holoflow::core::InferResult FFT2Factory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                               const nlohmann::json &jsettings) const {
  const auto settings = jsettings.get<FFT2Settings>();
  check(input_descs.size() == 1, "expected 1 input");
  const auto &idesc = input_descs[0];

  check(idesc.mem_loc == holoflow::core::MemLoc::Device, "device memory only");
  check(idesc.dtype == holoflow::core::DType::CF32, "input must be CF32");
  check(idesc.shape.size() >= 2, "ndim must be >= 2");

  check(settings.projection.empty() ||
            (settings.inverse && (settings.projection == "abs" || settings.projection == "real")),
        "projection requires an inverse FFT and either abs or real");
  holoflow::core::TDesc odesc(idesc.shape,
                              settings.projection.empty() ? holoflow::core::DType::CF32
                                                          : holoflow::core::DType::F32,
                              holoflow::core::MemLoc::Device);

  return holoflow::core::InferResult{.input_descs   = {idesc},
                                     .output_descs  = {odesc},
                                     .in_place      = {},
                                     .owned_inputs  = {false},
                                     .owned_outputs = {false},
                                     .kind          = holoflow::core::TaskKind::Sync};
}

std::unique_ptr<holoflow::core::ISyncTask>
FFT2Factory::create(std::span<const holoflow::core::TDesc> input_descs,
                    const nlohmann::json                  &jsettings,
                    const holoflow::core::SyncCreateCtx   &ctx) const {

  const auto   settings  = jsettings.get<FFT2Settings>();
  const auto  &idesc     = input_descs[0];
  const int    ndim      = static_cast<int>(idesc.shape.size());
  const size_t elem_size = sizeof(cuFloatComplex);

  const size_t h           = idesc.shape[ndim - 2];
  const size_t w           = idesc.shape[ndim - 1];
  const size_t n_fft_elems = h * w;

  auto in_strides_bytes = utils::get_byte_strides(idesc);

  // Output is physically dense
  std::vector<size_t> out_strides_bytes(ndim);
  size_t              acc = elem_size;
  for (int i = ndim - 1; i >= 0; --i) {
    out_strides_bytes[i] = acc;
    acc *= idesc.shape[i];
  }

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
  CachedLto                                   lto;
  curaii::unique_device_ptr<ProjectionOutput> projection_info;
  curaii::unique_device_ptr<cuFloatComplex>   scratch;
  if (!settings.projection.empty()) {
    // cuFFT can use the complex destination as temporary storage for a multi-kernel transform.
    scratch = curaii::make_unique_device_ptr<cuFloatComplex>(idesc.num_elements(), ctx.stream);
    try {
      lto             = projection_lto(settings.projection == "abs");
      projection_info = curaii::make_unique_device_ptr<ProjectionOutput>(1, ctx.stream);
      const ProjectionOutput info{get_norm_scale(settings.norm, n_fft_elems, settings.inverse),
                                  nullptr};
      CUDA_CHECK(cudaMemcpyAsync(projection_info.get(), &info, sizeof(info), cudaMemcpyHostToDevice,
                                 ctx.stream));
      configure_callback_plan(plan, ctx.stream, {&lto}, [&] {
        auto *caller_info = static_cast<void *>(projection_info.get());
        CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), "store_projection", lto.data(), lto.size(),
                                          CUFFT_CB_ST_COMPLEX, &caller_info));
        make_plan();
      });
    } catch (const std::exception &error) {
      spdlog::warn("[FFT2] Projection store callback unavailable, using projection kernel: {}",
                   error.what());
      plan = curaii::CufftHandle{};
      projection_info.reset();
      lto = CachedLto{};
    }
  }
  if (!projection_info) {
    CUFFT_CHECK(cufftSetStream(plan.get(), ctx.stream));
    make_plan();
  }

  return std::unique_ptr<holoflow::core::ISyncTask>(
      new FFT2(settings, idesc, std::move(plan), n_fft_elems, std::move(offsets), ctx.stream,
               std::move(scratch), std::move(projection_info), lto.take()));
}

std::unique_ptr<holoflow::core::ISyncTask>
FFT2Factory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                    std::span<const holoflow::core::TDesc>     input_descs,
                    const nlohmann::json                      &jsettings,
                    const holoflow::core::SyncCreateCtx       &ctx) const {

  auto *old_fft = dynamic_cast<FFT2 *>(old_task.get());
  if (old_fft != nullptr && input_descs.size() == 1) {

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
