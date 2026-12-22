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

#include "distance_input.hh"
#include "fresnel_callback_source.hh"
#include "fresnel_diffraction/fused_f16.hh"
#include "holotask/syncs/fresnel_diffraction.hh"
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <list>
#include <mutex>
#include <ranges>
#include <string>
#include <vector>

#include <math_constants.h>

#include "bug.hh"
#include "logger.hh"
#include "runtime_assets.hh"

#include "curaii/cuda.hh"
#include "curaii/cufft.hh"
#include "fresnel_cuda_graph.cuh"
#include "holoflow/runtime/detail/cached_lto.hh"

template <typename T> using DevPtr = curaii::unique_device_ptr<T>;

namespace holotask::syncs {

// -------------------------------------------------------------------------------------------------
// JSON serialization
// -------------------------------------------------------------------------------------------------

void to_json(nlohmann::json &j, const FresnelDiffractionSettings &fds) {
  j = {
      {"lambda", fds.lambda},
      {"dx", fds.dx},
      {"dy", fds.dy},
      {"z", fds.z},
      {"axes", fds.axes},
      {"skip_phase_shift", fds.skip_phase_shift},
      {"output_magnitude", fds.output_magnitude},
      {"use_fused_f16", fds.use_fused_f16},
      {"reduce_magnitude", fds.reduce_magnitude},
  };
}

void from_json(const nlohmann::json &j, FresnelDiffractionSettings &fds) {
  j.at("lambda").get_to(fds.lambda);
  j.at("dx").get_to(fds.dx);
  j.at("dy").get_to(fds.dy);
  j.at("z").get_to(fds.z);

  if (j.contains("axes"))
    j.at("axes").get_to(fds.axes);
  if (j.contains("skip_phase_shift"))
    j.at("skip_phase_shift").get_to(fds.skip_phase_shift);
  if (j.contains("output_magnitude"))
    j.at("output_magnitude").get_to(fds.output_magnitude);
  fds.use_fused_f16    = j.value("use_fused_f16", false);
  fds.reduce_magnitude = j.value("reduce_magnitude", false);
}

// -------------------------------------------------------------------------------------------------
// Private implementation types
// -------------------------------------------------------------------------------------------------

namespace {

struct LaunchOffset {
  size_t in_bytes;
  size_t out_bytes;
};

struct BatchGroup {
  size_t           size      = 1;
  long long int    in_idist  = 0;
  long long int    out_idist = 0;
  std::vector<int> dims;
};

// Minimized CallerInfo struct. All dimensions are injected via macros.
struct ApplyLensCallerInfo {
  cuFloatComplex *lens;
  float          *magnitude_output;
};

__global__ void set_magnitude_output_kernel(ApplyLensCallerInfo *info, float *output,
                                            cuFloatComplex *lens) {
  if (lens)
    info->lens = lens;
  info->magnitude_output = output;
}

// -------------------------------------------------------------------------------------------------
// Validation
// -------------------------------------------------------------------------------------------------

void check(bool condition, const std::string &msg) {
  if (!condition) {
    logger()->error("[FresnelDiffractionFactory::infer] error: {}", msg);
    throw std::invalid_argument("FresnelDiffractionFactory inference error: " + msg);
  }
}

// -------------------------------------------------------------------------------------------------
// Stride / axis helpers
// -------------------------------------------------------------------------------------------------

std::vector<size_t> get_strides_bytes(const holoflow::core::TDesc &desc) {
  if (!desc.strides.empty())
    return {desc.strides.begin(), desc.strides.end()};

  std::vector<size_t> strides(desc.shape.size());
  size_t              acc = holoflow::core::size_of(desc.dtype);
  for (size_t i = desc.shape.size(); i-- > 0;) {
    strides[i] = acc;
    acc *= desc.shape[i];
  }
  return strides;
}

std::pair<int, int> normalize_axes(const FresnelDiffractionSettings &settings, int rank) {
  auto axes = settings.axes.empty() ? std::vector<int>{-2, -1} : settings.axes;
  check(axes.size() == 2, "axes must contain exactly two dimensions");

  int ax0 = axes[0] < 0 ? axes[0] + rank : axes[0];
  int ax1 = axes[1] < 0 ? axes[1] + rank : axes[1];
  check(ax0 >= 0 && ax0 < rank && ax1 >= 0 && ax1 < rank, "axes out of bounds");
  check(ax0 != ax1, "axes must be distinct");
  return {ax0, ax1};
}

// -------------------------------------------------------------------------------------------------
// Launch offset enumeration
// -------------------------------------------------------------------------------------------------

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

BatchGroup select_best_batch_group(const std::vector<size_t> &shape,
                                   const std::vector<size_t> &in_strides_bytes,
                                   const std::vector<size_t> &out_strides_bytes,
                                   const std::vector<int> &outer_dims, size_t in_elem_size,
                                   size_t out_elem_size, long long int default_in_idist,
                                   long long int default_out_idist) {
  BatchGroup best{
      .size      = 1,
      .in_idist  = default_in_idist,
      .out_idist = default_out_idist,
      .dims      = {},
  };

  if (outer_dims.empty())
    return best;

  auto sorted = outer_dims;
  std::sort(sorted.begin(), sorted.end(),
            [&](int lhs, int rhs) { return in_strides_bytes[lhs] < in_strides_bytes[rhs]; });

  for (size_t start = 0; start < sorted.size(); ++start) {
    int dim = sorted[start];

    BatchGroup current;
    current.size      = shape[dim];
    current.in_idist  = static_cast<long long int>(in_strides_bytes[dim] / in_elem_size);
    current.out_idist = static_cast<long long int>(out_strides_bytes[dim] / out_elem_size);
    current.dims.push_back(dim);

    // Skip dimensions interleaved inside the spatial ones.
    if (current.in_idist < default_in_idist || current.out_idist < default_out_idist)
      continue;

    if (current.size > best.size)
      best = current;

    size_t accumulated = current.size;
    for (size_t next = start + 1; next < sorted.size(); ++next) {
      int           nd  = sorted[next];
      long long int nii = static_cast<long long int>(in_strides_bytes[nd] / in_elem_size);
      long long int noi = static_cast<long long int>(out_strides_bytes[nd] / out_elem_size);

      bool contiguous_in  = (nii == current.in_idist * static_cast<long long int>(accumulated));
      bool contiguous_out = (noi == current.out_idist * static_cast<long long int>(accumulated));
      if (!contiguous_in || !contiguous_out)
        break;

      accumulated *= shape[nd];
      current.size = accumulated;
      current.dims.push_back(nd);

      if (current.size > best.size)
        best = current;
    }
  }

  return best;
}

// -------------------------------------------------------------------------------------------------
// NVRTC / JIT-callback compilation
// -------------------------------------------------------------------------------------------------

std::string get_compute_arch() {
  int device{};
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  return "compute_" + std::to_string(prop.major) + std::to_string(prop.minor);
}

std::vector<std::string> get_nvrtc_args() {
  return {
      "-I" + holotask::detail::cuda_include_directory().string(),
      "-arch=" + get_compute_arch(),
      "--std=c++20",
      "--relocatable-device-code=true",
      "-default-device",
      "-dlto",
  };
}

using holoflow::runtime::detail::CachedLto;
using holoflow::runtime::detail::configure_callback_plan;

CachedLto compile_source_to_lto(const std::string &source, const std::string &name) {
  return CachedLto(source, name, get_nvrtc_args());
}

CachedLto apply_lens_lto(bool is_fast, std::string_view input_type, unsigned int width,
                         unsigned long long idist, unsigned long long stride_h,
                         unsigned long long istride, std::string_view load,
                         std::string_view store) {
  // Inject compile-time constants for the NVRTC compiler
  std::string src = "#define WIDTH " + std::to_string(width) + "u\n" + "#define IDIST " +
                    std::to_string(idist) + "ull\n" + "#define STRIDE_H " +
                    std::to_string(stride_h) + "ull\n" + "#define ISTRIDE " +
                    std::to_string(istride) + "ull\n";

  if (!input_type.empty())
    src += "#define FRESNEL_REAL_TYPE " + std::string(input_type) + "\n";
  src += "#define FRESNEL_CONTIGUOUS " + std::to_string(is_fast ? 1 : 0) + "\n";
  src += holotask::detail::fresnel_callback_source;

  if (!load.empty()) {
    const auto magnitude = store.empty() ? "cuCabsf" : "fused_magnitude";
    auto       source = "#include <cuComplex.h>\n" + std::string(load) + "\n" + std::string(store) +
                        "\n#define FRESNEL_MULTIPLY fused_multiply\n"
                        "#define FRESNEL_MAGNITUDE " +
                        magnitude + "\n" + src;
    return compile_source_to_lto(source, "fused_fft2_callbacks.cu");
  }
  return compile_source_to_lto(src, "apply_lens_callback2.cu");
}

// -------------------------------------------------------------------------------------------------
// Device kernels
// -------------------------------------------------------------------------------------------------

__global__ void quadratic_lens_kernel(cuFloatComplex *lens, int width, int height, float lambda,
                                      float z, float dx, float dy) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= width || row >= height)
    return;

  int   size     = width > height ? width : height;
  int   offset_x = (size - width) / 2;
  int   offset_y = (size - height) / 2;
  float x        = ((col + offset_x) - size / 2.0f) * dx;
  float y        = ((row + offset_y) - size / 2.0f) * dy;

  float phase             = CUDART_PI_F / (lambda * z) * (x * x + y * y);
  lens[row * width + col] = make_cuComplex(cosf(phase), sinf(phase));
}

void update_quadratic_lens(cuFloatComplex *lens, int width, int height,
                           const FresnelDiffractionSettings &settings, cudaStream_t stream) {
  dim3 block(16, 16);
  dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
  quadratic_lens_kernel<<<grid, block, 0, stream>>>(lens, width, height, settings.lambda,
                                                    settings.z, settings.dx, settings.dy);
}

DevPtr<cuFloatComplex> make_quadratic_lens(int width, int height,
                                           const FresnelDiffractionSettings &settings,
                                           cudaStream_t                      stream) {
  auto d_lens = curaii::make_unique_device_ptr<cuFloatComplex>(static_cast<size_t>(width) * height);
  update_quadratic_lens(d_lens.get(), width, height, settings, stream);
  return d_lens;
}

__global__ void apply_output_phase_shift_kernel(cuFloatComplex *output, const cuFloatComplex *lens,
                                                size_t batch, int height, int width,
                                                long long int idist, long long int stride_h,
                                                long long int istride) {
  auto linear_idx = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  auto plane_size = static_cast<unsigned long long>(height) * width;
  auto total_size = static_cast<unsigned long long>(batch) * plane_size;
  if (linear_idx >= total_size)
    return;

  auto batch_idx = linear_idx / plane_size;
  auto local_idx = linear_idx % plane_size;
  int  row       = static_cast<int>(local_idx / width);
  int  col       = static_cast<int>(local_idx % width);

  auto out_idx = static_cast<unsigned long long>(batch_idx) * idist +
                 static_cast<unsigned long long>(row) * stride_h +
                 static_cast<unsigned long long>(col) * istride;

  output[out_idx] =
      cuCmulf(output[out_idx], lens[static_cast<unsigned long long>(row) * width + col]);
}

// -------------------------------------------------------------------------------------------------
// FresnelDiffraction task implementation (private to this translation unit)
// -------------------------------------------------------------------------------------------------

class FresnelDiffraction : public holoflow::core::ISyncTask {
public:
  // -- Configuration ------------------------------------------------------------------------------
  FresnelDiffractionSettings settings;
  holoflow::core::TDesc      idesc;
  curaii::CufftHandle        fft_handle;

  // -- Launch geometry ----------------------------------------------------------------------------
  std::vector<LaunchOffset> offsets;
  size_t                    inner_batch;
  int                       height;
  int                       width;
  long long int             out_idist;
  long long int             out_stride_h;
  long long int             out_istride;

  // -- Device resources ---------------------------------------------------------------------------
  cudaStream_t                        stream;
  DevPtr<cuFloatComplex>              d_lens;
  DevPtr<cuFloatComplex>              d_fft_output;
  DevPtr<void>                        d_caller_info;
  std::vector<char>                   lto;
  static constexpr size_t             graph_cache_capacity = 128;
  std::list<detail::FresnelCudaGraph> graphs;
  bool                                graph_capture_enabled = true;
  std::mutex                          focus_mutex;

  // -- ISyncTask interface ------------------------------------------------------------------------
  bool supports_cuda_graph() const noexcept override { return true; }

  void prepare_cuda_graph_launch(holoflow::core::SyncCtx &ctx) override {
    process_focus_updates(ctx);
  }

  void record_cuda_graph(holoflow::core::CudaGraphCtx &ctx) override {
    std::atomic<bool>       cancelled{false};
    holoflow::core::SyncCtx execution{ctx.inputs, ctx.outputs, &cancelled, nullptr, nullptr};
    (void)enqueue(execution);
  }

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    process_focus_updates(ctx);
    if (stream == nullptr)
      return enqueue(ctx);

    const detail::FresnelCudaGraph::Addresses addresses{
        ctx.inputs[0].data(), ctx.outputs[0].data(),
        detail::has_external_lens(ctx.inputs) ? ctx.inputs[1].data() : nullptr};
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
    if (capture_status != cudaStreamCaptureStatusNone)
      return enqueue(ctx);

    const auto graph = std::find_if(graphs.begin(), graphs.end(),
                                    [&addresses](const detail::FresnelCudaGraph &candidate) {
                                      return candidate.matches(addresses);
                                    });
    if (graph != graphs.end()) {
      graph->launch(stream);
      graphs.splice(graphs.begin(), graphs, graph);
      return holoflow::core::OpResult::Ok;
    }

    const auto result = enqueue(ctx);
    if (result == holoflow::core::OpResult::Ok && graph_capture_enabled) {
      try {
        graphs.emplace_front(stream, addresses, [&]() { (void)enqueue(ctx); });
        if (graphs.size() > graph_cache_capacity)
          graphs.pop_back();
      } catch (const std::exception &error) {
        graph_capture_enabled = false;
        logger()->warn("[FresnelDiffraction] CUDA Graph capture disabled: {}", error.what());
      }
    }
    return result;
  }

  holoflow::core::OpResult enqueue(holoflow::core::SyncCtx &ctx) {
    auto *idata_base = reinterpret_cast<uint8_t *>(ctx.inputs[0].data());
    auto *odata_base = reinterpret_cast<uint8_t *>(ctx.outputs[0].data());
    auto *lens       = detail::has_external_lens(ctx.inputs)
                           ? reinterpret_cast<cuFloatComplex *>(ctx.inputs[1].data())
                           : nullptr;
    if (lens && !settings.output_magnitude)
      set_magnitude_output_kernel<<<1, 1, 0, stream>>>(
          static_cast<ApplyLensCallerInfo *>(d_caller_info.get()), nullptr, lens);

    for (const auto &offset : offsets) {
      auto *in_ptr  = idata_base + offset.in_bytes;
      auto *out_ptr = odata_base + offset.out_bytes;
      auto *fft_out = reinterpret_cast<cuFloatComplex *>(out_ptr);
      if (settings.output_magnitude) {
        auto *magnitude_output = reinterpret_cast<float *>(out_ptr);
        set_magnitude_output_kernel<<<1, 1, 0, stream>>>(
            static_cast<ApplyLensCallerInfo *>(d_caller_info.get()), magnitude_output, lens);
        fft_out = d_fft_output.get();
      }
      CUFFT_CHECK(cufftXtExec(fft_handle.get(), in_ptr, fft_out, CUFFT_FORWARD));

      if (!settings.output_magnitude && !settings.skip_phase_shift) {
        constexpr int block_size = 256;
        auto          total      = inner_batch * static_cast<size_t>(height) * width;
        int           grid_size  = static_cast<int>((total + block_size - 1) / block_size);
        apply_output_phase_shift_kernel<<<grid_size, block_size, 0, stream>>>(
            fft_out, d_lens.get(), inner_batch, height, width, out_idist, out_stride_h,
            out_istride);
      }
    }

    CUDA_CHECK(cudaGetLastError());
    return holoflow::core::OpResult::Ok;
  }

  // -- Update utilities ---------------------------------------------------------------------------
  void prepare_parameters(holoflow::core::SyncCtx &ctx) override {
    auto next = settings;
    next.z    = detail::distance(ctx.inputs[1]);
    if (next.z != settings.z)
      update_propagation_distance(next, stream);
  }

  void process_focus_updates(holoflow::core::SyncCtx &ctx) {
    if (ctx.inputs.size() == 2 || !ctx.event_reader)
      return;

    std::unique_lock lock(focus_mutex, std::try_to_lock);
    if (!lock.owns_lock())
      return;

    bool updated = false;
    while (auto event = ctx.event_reader->try_pop()) {
      if (event->direction == holoflow_event::EventDirection::ToNode &&
          event->data.value("type", std::string{}) == "focus_update") {
        settings.z = event->data.at("z").get<float>();
        updated    = true;
      }
    }

    if (updated)
      update_quadratic_lens(d_lens.get(), width, height, settings, stream);
  }

  void update_stream(cudaStream_t new_stream) {
    if (stream != new_stream) {
      stream = new_stream;
      CUFFT_CHECK(cufftSetStream(fft_handle.get(), new_stream));
      graph_capture_enabled = true;
    }
  }

  void update_propagation_distance(const FresnelDiffractionSettings &new_settings,
                                   cudaStream_t                      new_stream) {
    std::lock_guard lock(focus_mutex);
    update_stream(new_stream);
    update_quadratic_lens(d_lens.get(), width, height, new_settings, stream);
    settings = new_settings;
  }
};

__global__ void widen_fresnel_half(const __half *input, float *output, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = __half2float(input[i]);
}
__global__ void fresnel_mean_f32(const float *input, float *output, size_t count, int components,
                                 size_t spatial) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    size_t outer = i / spatial, local = i % spatial;
    float  sum = 0;
    for (int c = 0; c < components; ++c)
      sum += input[(outer * components + c) * spatial + local];
    output[i] = sum / components;
  }
}
class LegacyHalfFresnel final : public holoflow::core::ISyncTask {
  cudaStream_t                               stream_;
  int                                        components_;
  size_t                                     spatial_;
  bool                                       half_, complex_half_, reduce_;
  std::unique_ptr<holoflow::core::Tensor>    widened_, magnitudes_;
  std::unique_ptr<holoflow::core::ISyncTask> legacy_;

public:
  LegacyHalfFresnel(const holoflow::core::TDesc &input, FresnelDiffractionSettings settings,
                    const holoflow::core::SyncCreateCtx &ctx)
      : stream_(ctx.stream),
        components_(input.rank() >= 3 ? int(input.shape[input.rank() - 3]) : 1),
        spatial_(input.shape[input.rank() - 2] * input.shape.back()),
        half_(input.dtype == holoflow::core::DType::F16 ||
              input.dtype == holoflow::core::DType::CF16),
        complex_half_(input.dtype == holoflow::core::DType::CF16),
        reduce_(settings.reduce_magnitude) {
    auto desc = input;
    if (half_) {
      desc = holoflow::core::TDesc(
          input.shape, complex_half_ ? holoflow::core::DType::CF32 : holoflow::core::DType::F32,
          input.mem_loc);
      widened_ = std::make_unique<holoflow::core::Tensor>(desc);
    }
    settings.use_fused_f16    = false;
    settings.reduce_magnitude = false;
    FresnelDiffractionFactory factory;
    auto inference = factory.infer(std::span<const holoflow::core::TDesc>(&desc, 1), settings);
    if (reduce_)
      magnitudes_ = std::make_unique<holoflow::core::Tensor>(inference.output_descs[0]);
    legacy_ = factory.create(std::span<const holoflow::core::TDesc>(&desc, 1), settings, ctx);
  }
  void prepare_parameters(holoflow::core::SyncCtx &ctx) override {
    legacy_->prepare_parameters(ctx);
  }
  ~LegacyHalfFresnel() override { CUDA_CHECK_NT(cudaStreamSynchronize(stream_)); }
  void prepare_cuda_graph_launch(holoflow::core::SyncCtx &ctx) override {
    legacy_->prepare_cuda_graph_launch(ctx);
  }
  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(holoflow::core::CudaGraphCtx &ctx) override {
    std::atomic<bool>       cancel{false};
    holoflow::core::SyncCtx call{ctx.inputs, ctx.outputs, &cancel, nullptr, nullptr};
    execute(call);
  }
  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    auto in = ctx.inputs[0], out = ctx.outputs[0];
    if (half_) {
      const size_t count = in.desc.num_elements() * (complex_half_ ? 2 : 1);
      widen_fresnel_half<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          reinterpret_cast<const __half *>(in.data()), static_cast<float *>(widened_->data()),
          count);
      in = widened_->view();
    }
    if (reduce_)
      out = magnitudes_->view();
    holoflow::core::SyncCtx call{std::span<holoflow::core::TView>(&in, 1),
                                 std::span<holoflow::core::TView>(&out, 1), ctx.cancelled,
                                 ctx.event_writer, ctx.event_reader};
    auto                    result = legacy_->execute(call);
    if (reduce_) {
      size_t count = ctx.outputs[0].desc.num_elements();
      fresnel_mean_f32<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream_>>>(
          static_cast<const float *>(magnitudes_->data()),
          reinterpret_cast<float *>(ctx.outputs[0].data()), count, components_, spatial_);
    }
    CUDA_CHECK(cudaGetLastError());
    return result;
  }
};

bool same_settings_except_z(FresnelDiffractionSettings lhs, FresnelDiffractionSettings rhs) {
  rhs.z = lhs.z;
  return lhs == rhs;
}

} // namespace

// -------------------------------------------------------------------------------------------------
// FresnelDiffractionFactory
// -------------------------------------------------------------------------------------------------

holoflow::core::InferResult
FresnelDiffractionFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                 const nlohmann::json                  &jsettings) const {
  if (input_descs.size() == 2) {
    auto result = infer(input_descs.first(1), jsettings);
    detail::bind_distance(result, input_descs[1]);
    return result;
  }
  auto settings = jsettings.get<FresnelDiffractionSettings>();

  // clang-format off
  check(input_descs.size() == 1, "expected exactly one input");
  const auto &idesc = input_descs[0];
  check(idesc.rank() >= 2, "input must be a tensor of rank 2 or higher");
  check(idesc.dtype == holoflow::core::DType::CF32 || idesc.dtype == holoflow::core::DType::F32 || idesc.dtype == holoflow::core::DType::F16 || idesc.dtype == holoflow::core::DType::CF16, "input must be CF32, CF16, F32, or F16");
  check(idesc.mem_loc == holoflow::core::MemLoc::Device, "input must be in device memory");

  if (idesc.dtype == holoflow::core::DType::F16 || idesc.dtype == holoflow::core::DType::CF16) {
    const holoflow::core::TDesc contiguous(idesc.shape, idesc.dtype, idesc.mem_loc, idesc.offset);
    check(idesc.strides == contiguous.strides, "Half-precision input must be contiguous");
  }
  auto [ax0, ax1] = normalize_axes(settings, static_cast<int>(idesc.rank()));
  auto in_strides = get_strides_bytes(idesc);
  check(in_strides[ax0] % in_strides[ax1] == 0, "stride of ax0 (H) must be a multiple of stride of ax1 (W) for cuFFT to run without copying");

  check(settings.lambda > 0.0f, "wavelength must be positive");
  check(settings.dx > 0.0f, "dx must be positive");
  check(settings.dy > 0.0f, "dy must be positive");
  // clang-format on

  holoflow::core::TDesc odesc;
  if (settings.output_magnitude)
    odesc = holoflow::core::TDesc(idesc.shape, holoflow::core::DType::F32, idesc.mem_loc);
  else if (idesc.dtype == holoflow::core::DType::CF32)
    odesc = idesc;
  else
    odesc = holoflow::core::TDesc(idesc.shape, holoflow::core::DType::CF32, idesc.mem_loc);

  if (settings.reduce_magnitude) {
    check(settings.output_magnitude && idesc.rank() >= 3,
          "magnitude reduction requires rank >= 3 and magnitude output");
    auto shape              = odesc.shape;
    shape[shape.size() - 3] = 1;
    odesc = holoflow::core::TDesc(shape, holoflow::core::DType::F32, odesc.mem_loc);
  }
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
FresnelDiffractionFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                                  const nlohmann::json                  &jsettings,
                                  const holoflow::core::SyncCreateCtx   &ctx) const {
  if (input_descs.size() == 2) {
    (void)infer(input_descs, jsettings);
    input_descs = input_descs.first(1);
  }
  return create_with_lens(input_descs, jsettings, ctx, {}, {});
}

std::unique_ptr<holoflow::core::ISyncTask> FresnelDiffractionFactory::create_with_lens(
    std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
    const holoflow::core::SyncCreateCtx &ctx, std::string_view load, std::string_view store) const {
  const bool external_lens = !load.empty();
  check(input_descs.size() == (external_lens ? 2 : 1), "unexpected number of inputs");
  if (external_lens)
    input_descs = input_descs.first(1);
  const auto  requested = jsettings.get<FresnelDiffractionSettings>();
  const auto &idesc     = input_descs[0];
  const bool  integer_input =
      idesc.dtype == holoflow::core::DType::U8 || idesc.dtype == holoflow::core::DType::U16;
  auto infer = external_lens && integer_input
                   ? this->infer(std::array{holoflow::core::TDesc(
                                     idesc.shape, holoflow::core::DType::F32, idesc.mem_loc)},
                                 jsettings)
                   : this->infer(input_descs, jsettings);
  check(!external_lens || requested.output_magnitude || requested.skip_phase_shift,
        "An external input lens cannot supply the complex output phase");
  if (external_lens && requested.use_fused_f16)
    return create_fused_f16_fresnel(input_descs[0], requested, ctx, true, load, store);
  if (requested.use_fused_f16 && supports_fused_f16_fresnel(input_descs[0], requested)) {
    try {
      auto task = create_fused_f16_fresnel(input_descs[0], requested, ctx);
      logger()->info("[Fresnel] fused F16{}",
                     requested.reduce_magnitude ? " + magnitude mean" : "");
      return task;
    } catch (const std::exception &error) {
      logger()->warn("[Fresnel] F16 setup failed; using FP32: {}", error.what());
    }
  }
  if (input_descs[0].dtype == holoflow::core::DType::F16 ||
      input_descs[0].dtype == holoflow::core::DType::CF16 || requested.reduce_magnitude)
    return std::make_unique<LegacyHalfFresnel>(input_descs[0], requested, ctx);
  const auto &settings = requested;
  const auto &odesc    = infer.output_descs[0];
  const int   rank     = static_cast<int>(idesc.rank());
  auto [ax0, ax1]      = normalize_axes(settings, rank);

  const int H = static_cast<int>(idesc.shape[ax0]);
  const int W = static_cast<int>(idesc.shape[ax1]);

  const size_t in_elem_size  = holoflow::core::size_of(idesc.dtype);
  const size_t out_elem_size = settings.output_magnitude ? sizeof(float) : sizeof(cuFloatComplex);

  auto in_strides_bytes  = get_strides_bytes(idesc);
  auto out_strides_bytes = get_strides_bytes(odesc);
  check(in_strides_bytes[ax0] % in_strides_bytes[ax1] == 0,
        "input strides for the selected axes are incompatible");
  check(out_strides_bytes[ax0] % out_strides_bytes[ax1] == 0,
        "output strides for the selected axes are incompatible");

  // -- Stride geometry ----------------------------------------------------------------------------
  long long int in_istride   = static_cast<long long int>(in_strides_bytes[ax1] / in_elem_size);
  long long int in_stride_h  = static_cast<long long int>(in_strides_bytes[ax0] / in_elem_size);
  long long int inembed_h    = in_stride_h / in_istride;
  long long int transform_in = in_stride_h * H;

  long long int out_istride   = static_cast<long long int>(out_strides_bytes[ax1] / out_elem_size);
  long long int out_stride_h  = static_cast<long long int>(out_strides_bytes[ax0] / out_elem_size);
  long long int onembed_h     = out_stride_h / out_istride;
  long long int transform_out = out_stride_h * H;

  // -- Batch group selection ----------------------------------------------------------------------
  std::vector<int> outer_dims;
  outer_dims.reserve(static_cast<size_t>(rank) - 2);
  for (int i = 0; i < rank; ++i)
    if (i != ax0 && i != ax1)
      outer_dims.push_back(i);

  auto best_group =
      select_best_batch_group(idesc.shape, in_strides_bytes, out_strides_bytes, outer_dims,
                              in_elem_size, out_elem_size, transform_in, transform_out);

  std::vector<int> launch_dims;
  launch_dims.reserve(outer_dims.size());
  for (int dim : outer_dims)
    if (std::find(best_group.dims.begin(), best_group.dims.end(), dim) == best_group.dims.end())
      launch_dims.push_back(dim);

  std::vector<LaunchOffset> offsets;
  generate_offsets_recursive(idesc.shape, in_strides_bytes, out_strides_bytes, launch_dims, 0, 0, 0,
                             offsets);
  if (offsets.empty())
    offsets.push_back({0, 0});

  // -- JIT callback -------------------------------------------------------------------------------
  std::string_view input_type;
  switch (idesc.dtype) {
  case holoflow::core::DType::U8:
    input_type = "unsigned char";
    break;
  case holoflow::core::DType::U16:
    input_type = "unsigned short";
    break;
  case holoflow::core::DType::F32:
    input_type = "float";
    break;
  default:
    break;
  }
  bool is_fast = (in_istride == 1 && inembed_h == W);
  auto lto     = apply_lens_lto(is_fast, input_type, static_cast<unsigned int>(W),
                                static_cast<unsigned long long>(best_group.in_idist),
                                static_cast<unsigned long long>(in_stride_h),
                                static_cast<unsigned long long>(in_istride), load, store);
  auto d_lens =
      external_lens ? DevPtr<cuFloatComplex>{} : make_quadratic_lens(W, H, settings, ctx.stream);

  ApplyLensCallerInfo info{
      .lens             = d_lens.get(),
      .magnitude_output = nullptr,
  };
  auto d_info = curaii::make_unique_device_ptr<ApplyLensCallerInfo>(1);
  auto e = cudaMemcpyAsync(d_info.get(), &info, sizeof(info), cudaMemcpyHostToDevice, ctx.stream);
  CUDA_CHECK(e);

  // -- cuFFT plan ---------------------------------------------------------------------------------
  curaii::CufftHandle plan;

  size_t        work_size     = 0;
  long long int n[2]          = {H, W};
  long long int inembed[2]    = {H, inembed_h};
  long long int onembed[2]    = {H, onembed_h};
  cudaDataType  inputtype     = CUDA_C_32F;
  cudaDataType  outputtype    = CUDA_C_32F;
  cudaDataType  executiontype = CUDA_C_32F;

  configure_callback_plan(plan, ctx.stream, {&lto}, [&] {
    auto *d_info_ptr = reinterpret_cast<void *>(d_info.get());
    CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), "apply_lens_callback2", lto.data(), lto.size(),
                                      CUFFT_CB_LD_COMPLEX, &d_info_ptr));
    if (settings.output_magnitude) {
      CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), "store_magnitude_callback", lto.data(),
                                        lto.size(), CUFFT_CB_ST_COMPLEX, &d_info_ptr));
    }
    CUFFT_CHECK(cufftXtMakePlanMany(plan.get(), 2, n, inembed, in_istride, best_group.in_idist,
                                    inputtype, onembed, out_istride, best_group.out_idist,
                                    outputtype, static_cast<long long int>(best_group.size),
                                    &work_size, executiontype));
  });

  auto task          = std::make_unique<FresnelDiffraction>();
  task->settings     = settings;
  task->idesc        = idesc;
  task->fft_handle   = std::move(plan);
  task->offsets      = std::move(offsets);
  task->inner_batch  = best_group.size;
  task->height       = H;
  task->width        = W;
  task->out_idist    = best_group.out_idist;
  task->out_stride_h = out_stride_h;
  task->out_istride  = out_istride;
  task->stream       = ctx.stream;
  task->d_lens       = std::move(d_lens);
  if (settings.output_magnitude) {
    task->d_fft_output =
        curaii::make_unique_device_ptr<cuFloatComplex>(best_group.size * best_group.out_idist);
  }
  task->d_caller_info = std::move(d_info);
  task->lto           = lto.take();

  return task;
}

std::unique_ptr<holoflow::core::ISyncTask>
FresnelDiffractionFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                                  std::span<const holoflow::core::TDesc>     input_descs,
                                  const nlohmann::json                      &jsettings,
                                  const holoflow::core::SyncCreateCtx       &ctx) const {
  holoflow::core::ExecutionUpdateGuard update_guard(ctx.execution_invalidation);
  (void)infer(input_descs, jsettings);
  if (old_task && update_fused_f16_fresnel(*old_task, input_descs[0],
                                           jsettings.get<FresnelDiffractionSettings>(), ctx.stream))
    return old_task;
  auto *old_fresnel = dynamic_cast<FresnelDiffraction *>(old_task.get());
  if (old_fresnel == nullptr || input_descs.size() != 1) {
    ctx.invalidate_execution();
    return create(input_descs, jsettings, ctx);
  }

  const auto &new_idesc = input_descs[0];
  const auto &old_idesc = old_fresnel->idesc;
  auto        settings  = jsettings.get<FresnelDiffractionSettings>();

  bool same_settings = settings == old_fresnel->settings;
  bool same_shape    = (new_idesc.shape == old_idesc.shape);
  bool same_strides  = (new_idesc.strides == old_idesc.strides);
  bool same_dtype    = (new_idesc.dtype == old_idesc.dtype);
  bool same_mem_loc  = (new_idesc.mem_loc == old_idesc.mem_loc);
  bool can_reuse     = same_settings && same_shape && same_strides && same_dtype && same_mem_loc;
  bool z_only_change = same_settings_except_z(settings, old_fresnel->settings) && same_shape &&
                       same_strides && same_dtype && same_mem_loc;

  if (can_reuse) {
    old_fresnel->update_stream(ctx.stream);
    return old_task;
  }

  if (z_only_change) {
    old_fresnel->update_propagation_distance(settings, ctx.stream);
    return old_task;
  }

  ctx.invalidate_execution();

  return create(input_descs, jsettings, ctx);
}

} // namespace holotask::syncs
