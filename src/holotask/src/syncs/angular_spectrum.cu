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

#include "holotask/syncs/angular_spectrum.hh"

#include <climits>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

#include <math_constants.h>

#include "bug.hh"
#include "logger.hh"

#include "curaii/cuda.hh"
#include "curaii/cufft.hh"
#include "holoflow/runtime/detail/cached_lto.hh"
#include "holoflow/runtime/detail/runtime_assets.hh"

template <typename T> using DevPtr = curaii::unique_device_ptr<T>;

namespace holotask::syncs {

// -------------------------------------------------------------------------------------------------
// JSON serialization
// -------------------------------------------------------------------------------------------------

void to_json(nlohmann::json &j, const AngularSpectrumSettings::Filter &f) {
  j = {
      {"r_inner", f.r_inner},
      {"r_outer", f.r_outer},
      {"s_inner", f.s_inner},
      {"s_outer", f.s_outer},
  };
}

void from_json(const nlohmann::json &j, AngularSpectrumSettings::Filter &f) {
  j.at("r_inner").get_to(f.r_inner);
  j.at("r_outer").get_to(f.r_outer);
  j.at("s_inner").get_to(f.s_inner);
  j.at("s_outer").get_to(f.s_outer);
}

void to_json(nlohmann::json &j, const AngularSpectrumSettings::Padding &p) {
  j = {
      {"width", p.width},
      {"height", p.height},
  };
}

void from_json(const nlohmann::json &j, AngularSpectrumSettings::Padding &p) {
  j.at("width").get_to(p.width);
  j.at("height").get_to(p.height);
}

void to_json(nlohmann::json &j, const AngularSpectrumSettings &as) {
  j = {
      {"lambda", as.lambda},
      {"dx", as.dx},
      {"dy", as.dy},
      {"z", as.z},
  };
  if (as.filter.has_value()) {
    j["filter"] = as.filter.value();
  }
  if (as.padding.has_value()) {
    j["padding"] = as.padding.value();
  }
}

void from_json(const nlohmann::json &j, AngularSpectrumSettings &as) {
  j.at("lambda").get_to(as.lambda);
  j.at("dx").get_to(as.dx);
  j.at("dy").get_to(as.dy);
  j.at("z").get_to(as.z);
  if (j.contains("filter")) {
    as.filter = AngularSpectrumSettings::Filter{};
    j.at("filter").get_to(as.filter.value());
  } else {
    as.filter = std::nullopt;
  }
  if (j.contains("padding")) {
    as.padding = AngularSpectrumSettings::Padding{};
    j.at("padding").get_to(as.padding.value());
  } else {
    as.padding = std::nullopt;
  }
}

// -------------------------------------------------------------------------------------------------
// Private implementation types
// -------------------------------------------------------------------------------------------------

namespace {

// Minimized CallerInfo struct. Dimensions are injected via macros.
struct ApplyTransferFunctionCallerInfo {
  cuFloatComplex *transfer_function;
  const int      *signed_planes;
};

// -------------------------------------------------------------------------------------------------
// Validation
// -------------------------------------------------------------------------------------------------

void check(bool condition, const std::string &msg) {
  if (!condition) {
    logger()->error("[AngularSpectrumFactory::infer] error: {}", msg);
    throw std::invalid_argument("AngularSpectrumFactory inference error: " + msg);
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

// cuFFT uses an int batch here. Both plane kernels and the plan's
// distance use int pixel indices. Validate before narrowing either.
int fft_batch(const std::vector<size_t> &shape) {
  int batch = 1;
  for (size_t i = 0; i + 2 < shape.size(); ++i) {
    check(shape[i] && shape[i] <= size_t(INT_MAX / batch), "batch exceeds FFT limits");
    batch *= static_cast<int>(shape[i]);
  }
  auto h = shape[shape.size() - 2], w = shape.back();
  check(h && w && h <= INT_MAX / w, "spatial plane exceeds FFT limits");
  return batch;
}

std::vector<int> plane_indices(const nlohmann::json &settings) {
  if (!settings.contains("signed_planes"))
    return {};
  const auto &indices = settings.at("signed_planes");
  check(indices.is_array() && indices.size() <= INT_MAX, "invalid signed plane list");
  std::vector<int> result;
  result.reserve(indices.size());
  for (const auto &k : indices) {
    check(k.is_number_integer() && (!k.is_number_unsigned() || k.get<uint64_t>() <= INT_MAX),
          "invalid signed plane index");
    const auto index = k.get<int64_t>();
    check(index != 0 && index >= -INT_MAX && index <= INT_MAX, "invalid signed plane index");
    result.push_back(static_cast<int>(index));
  }
  return result;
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
      "-I" + holoflow::runtime::detail::cuda_include_directory().string(),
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

CachedLto load_input_lto(bool is_real, int input_width, int input_height, int output_width,
                         int output_height) {
  std::string src = "#define ANGULAR_SPECTRUM_INPUT_IS_REAL " + std::to_string(is_real ? 1 : 0) +
                    "\n" + "#define INPUT_WIDTH " + std::to_string(input_width) + "ull\n" +
                    "#define INPUT_HEIGHT " + std::to_string(input_height) + "ull\n" +
                    "#define OUTPUT_WIDTH " + std::to_string(output_width) + "ull\n" +
                    "#define OUTPUT_HEIGHT " + std::to_string(output_height) + "ull\n" +
                    "#define INPUT_PLANE_SIZE (INPUT_WIDTH * INPUT_HEIGHT)\n" +
                    "#define OUTPUT_PLANE_SIZE (OUTPUT_WIDTH * OUTPUT_HEIGHT)\n";

  src += R"(
#include <cuComplex.h>

__device__ cuFloatComplex load_angular_spectrum_input_callback(
    void *data, unsigned long long offset, void *callerInfo, void *sharedPtr) {
  const unsigned long long batch = offset / OUTPUT_PLANE_SIZE;
  const unsigned long long plane_offset = offset % OUTPUT_PLANE_SIZE;
  const unsigned long long output_x = plane_offset % OUTPUT_WIDTH;
  const unsigned long long output_y = plane_offset / OUTPUT_WIDTH;
  const unsigned long long offset_x = (OUTPUT_WIDTH - INPUT_WIDTH) / 2;
  const unsigned long long offset_y = (OUTPUT_HEIGHT - INPUT_HEIGHT) / 2;

  if (output_x < offset_x || output_x >= offset_x + INPUT_WIDTH ||
      output_y < offset_y || output_y >= offset_y + INPUT_HEIGHT) {
    return make_cuComplex(0.0f, 0.0f);
  }

  const unsigned long long input_x = output_x - offset_x;
  const unsigned long long input_y = output_y - offset_y;
  const unsigned long long input_offset =
      batch * INPUT_PLANE_SIZE + input_y * INPUT_WIDTH + input_x;
#if ANGULAR_SPECTRUM_INPUT_IS_REAL
  return make_cuComplex(((float *)data)[input_offset], 0.0f);
#else
  return ((cuFloatComplex *)data)[input_offset];
#endif
}
)";

  return compile_source_to_lto(src, "load_angular_spectrum_input_callback.cu");
}

CachedLto apply_transfer_function_lto(int width, int height, int compact, int expanded) {
  std::string src = "#define WIDTH " + std::to_string(width) + "ull\n" + "#define HEIGHT " +
                    std::to_string(height) + "ull\n" +
                    "#define TRANSFER_FUNCTION_SIZE (WIDTH * HEIGHT)\n";
  if (expanded)
    src += "#define COMPACT " + std::to_string(compact) + "ull\n#define EXPANDED " +
           std::to_string(expanded) + "ull\n";

  // Common header — struct definition shared with the host side
  src += R"(
#include <cuComplex.h>

struct ApplyTransferFunctionCallerInfo {
  cuFloatComplex *transfer_function;
  const int      *signed_planes;
};

__device__ cuFloatComplex apply_transfer_function_callback(
    void *data, unsigned long long offset, void *callerInfo, void *sharedPtr) {
  auto *info = (ApplyTransferFunctionCallerInfo *)callerInfo;
  const unsigned long long transfer_idx = offset % TRANSFER_FUNCTION_SIZE;
#ifdef EXPANDED
  // F(conj(x))[q] = conj(F(x)[-q]). Reflect both spatial axes before
  // applying the transfer, which can be complex and asymmetric.
  const auto plane = offset / TRANSFER_FUNCTION_SIZE;
  int index = info->signed_planes[plane % EXPANDED];
  const auto source = (plane / EXPANDED) * COMPACT + (index < 0 ? -index : index) - 1;
  auto p = transfer_idx;
  if (index < 0) {
    auto x = p % WIDTH, y = p / WIDTH;
    p = (y ? HEIGHT-y : 0)*WIDTH + (x ? WIDTH-x : 0);
  }
  auto val = ((cuFloatComplex *)data)[source * TRANSFER_FUNCTION_SIZE + p];
  if (index < 0) val.y = -val.y;
#else
  const auto val = ((cuFloatComplex *)data)[offset];
#endif

  return cuCmulf(val, info->transfer_function[transfer_idx]);
}
)";

  return compile_source_to_lto(src, "apply_transfer_function_callback.cu");
}

// -------------------------------------------------------------------------------------------------
// Device kernels
// -------------------------------------------------------------------------------------------------

// Generate the transfer in cuFFT storage order. Swapping equal-sized
// quadrants cannot represent the final row/column for odd lengths.
__device__ int frequency_bin(int index, int length) {
  return index <= (length - 1) / 2 ? index : index - length;
}

__global__ void spectral_lens_kernel(cuFloatComplex *lens, int width, int height, float lambda,
                                     float z, float dx, float dy) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= width || row >= height)
    return;

  // z / wavelength is commonly > 100,000 turns. A float phase loses
  // optical detail before sin/cos. Round only the final complex transfer.
  const double du         = 1.0 / (width * static_cast<double>(dx));
  const double dv         = 1.0 / (height * static_cast<double>(dy));
  const double u          = frequency_bin(col, width) * du;
  const double v          = frequency_bin(row, height) * dv;
  const double wavelength = lambda;
  const double axial      = fmax(0.0, 1.0 - wavelength * wavelength * (u * u + v * v));
  const double phase      = 2.0 * CUDART_PI * z / wavelength * sqrt(axial);
  double sine, cosine;
  sincos(phase, &sine, &cosine);
  lens[row * width + col] = make_cuComplex(static_cast<float>(cosine), static_cast<float>(sine));
}

__global__ void multiply_filter_2d_kernel(cuFloatComplex *transfer_function, const uint32_t width,
                                          const uint32_t height, const uint32_t r_inner,
                                          const uint32_t r_outer, const uint32_t smooth_inner,
                                          const uint32_t smooth_outer) {
  const uint32_t x   = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t y   = blockIdx.y * blockDim.y + threadIdx.y;
  const uint32_t idx = y * width + x;

  if (x >= width || y >= height)
    return;

  const float r_x  = static_cast<float>(frequency_bin(x, width));
  const float r_y  = static_cast<float>(frequency_bin(y, height));
  const float dist = hypotf(r_x, r_y);

  // Transition boundaries
  const float inner_start = static_cast<float>(r_inner) - static_cast<float>(smooth_inner);
  const float inner_end   = static_cast<float>(r_inner) + static_cast<float>(smooth_inner);
  const float outer_start = static_cast<float>(r_outer) - static_cast<float>(smooth_outer);
  const float outer_end   = static_cast<float>(r_outer) + static_cast<float>(smooth_outer);

  // Define named zones
  const bool in_inner_hole       = (dist < inner_start);
  const bool in_inner_transition = (dist >= inner_start && dist < inner_end);
  const bool in_plateau          = (dist >= inner_end && dist < outer_start);
  const bool in_outer_transition = (dist >= outer_start && dist < outer_end);

  float val = 0.0f;

  if (in_inner_hole) {
    // Before inner radius
    val = 0.0f;
  } else if (in_inner_transition) {
    // Fade in
    val = 0.5f * (1.0f + sinf(CUDART_PI_F / (2.0f * smooth_inner) * (dist - inner_start)));
  } else if (in_plateau) {
    // Select region
    val = 1.0f;
  } else if (in_outer_transition) {
    // Fade out
    val = 0.5f * (1.0f + sinf(CUDART_PI_F / (2.0f * smooth_outer) * (outer_end - dist)));
  } else {
    // Beyond outer radius
    val = 0.0f;
  }

  const float weight = val * val;
  transfer_function[idx].x *= weight;
  transfer_function[idx].y *= weight;
}


DevPtr<cuFloatComplex> make_transfer_function(int width, int height,
                                              const AngularSpectrumSettings &settings) {
  auto d_transfer_function =
      curaii::make_unique_device_ptr<cuFloatComplex>(static_cast<size_t>(width) * height);

  dim3 block(16, 16);
  dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
  spectral_lens_kernel<<<grid, block>>>(d_transfer_function.get(), width, height, settings.lambda,
                                        settings.z, settings.dx, settings.dy);

  if (settings.filter.has_value()) {
    const auto &f = settings.filter.value();
    multiply_filter_2d_kernel<<<grid, block>>>(
        d_transfer_function.get(), static_cast<uint32_t>(width), static_cast<uint32_t>(height),
        static_cast<uint32_t>(f.r_inner), static_cast<uint32_t>(f.r_outer),
        static_cast<uint32_t>(f.s_inner), static_cast<uint32_t>(f.s_outer));
  }

  CUDA_CHECK(cudaGetLastError());
  return d_transfer_function;
}

// -------------------------------------------------------------------------------------------------
// AngularSpectrum task implementation (private to this translation unit)
// -------------------------------------------------------------------------------------------------

class AngularSpectrum : public holoflow::core::ISyncTask {
public:
  // -- Configuration ------------------------------------------------------------------------------
  AngularSpectrumSettings settings;
  holoflow::core::TDesc   idesc;
  curaii::CufftHandle     fwd_plan;
  curaii::CufftHandle     inv_plan;

  // -- Device resources ---------------------------------------------------------------------------
  DevPtr<cuFloatComplex> d_transfer_function;
  // The inverse reads arbitrary representatives. Keep its input separate
  // from every output, including for a permutation with no size change.
  DevPtr<cuFloatComplex> spectrum;
  DevPtr<int>            d_planes;
  std::vector<int>       signed_planes;
  DevPtr<void>           d_caller_info;
  std::vector<char>      load_lto;
  std::vector<char>      transfer_function_lto;
  cudaStream_t           stream_ = nullptr;

  // -- ISyncTask interface ------------------------------------------------------------------------
  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    while (ctx.event_reader) {
      auto event = ctx.event_reader->try_pop();
      if (!event)
        break;
      if (event->direction == holoflow_event::EventDirection::ToNode &&
          event->data.value("type", std::string{}) == "focus_update") {
        settings.z   = event->data.at("z").get<float>();
        auto updated = make_transfer_function(
            settings.padding.has_value() ? settings.padding->width
                                         : static_cast<int>(idesc.shape[idesc.rank() - 1]),
            settings.padding.has_value() ? settings.padding->height
                                         : static_cast<int>(idesc.shape[idesc.rank() - 2]),
            settings);
        d_transfer_function = std::move(updated);
        ApplyTransferFunctionCallerInfo info{d_transfer_function.get(), d_planes.get()};
        CUDA_CHECK(cudaMemcpyAsync(d_caller_info.get(), &info, sizeof(info), cudaMemcpyHostToDevice,
                                   stream_));
      }
    }
    auto *odata = reinterpret_cast<cuFloatComplex *>(ctx.outputs[0].data());

    if (spectrum) {
      CUFFT_CHECK(cufftXtExec(fwd_plan.get(), ctx.inputs[0].data(), spectrum.get(), CUFFT_FORWARD));
      CUFFT_CHECK(cufftXtExec(inv_plan.get(), spectrum.get(), odata, CUFFT_INVERSE));
    } else if (settings.padding.has_value()) {
      if (idesc.dtype == holoflow::core::DType::F32) {
        auto *idata = reinterpret_cast<float *>(ctx.inputs[0].data());
        CUFFT_CHECK(cufftXtExec(fwd_plan.get(), idata, odata, CUFFT_FORWARD));
      } else {
        auto *idata = reinterpret_cast<cuFloatComplex *>(ctx.inputs[0].data());
        CUFFT_CHECK(cufftXtExec(fwd_plan.get(), idata, odata, CUFFT_FORWARD));
      }
      CUFFT_CHECK(cufftXtExec(inv_plan.get(), odata, odata, CUFFT_INVERSE));
    } else if (idesc.dtype == holoflow::core::DType::F32) {
      auto *idata = reinterpret_cast<float *>(ctx.inputs[0].data());
      CUFFT_CHECK(cufftXtExec(fwd_plan.get(), idata, odata, CUFFT_FORWARD));
      CUFFT_CHECK(cufftXtExec(inv_plan.get(), odata, odata, CUFFT_INVERSE));
    } else {
      auto *idata = reinterpret_cast<cuFloatComplex *>(ctx.inputs[0].data());
      CUFFT_CHECK(cufftXtExec(fwd_plan.get(), idata, idata, CUFFT_FORWARD));
      CUFFT_CHECK(cufftXtExec(inv_plan.get(), idata, odata, CUFFT_INVERSE));
    }

    return holoflow::core::OpResult::Ok;
  }

  // -- Update utilities ---------------------------------------------------------------------------
  void update_stream(cudaStream_t new_stream) {
    stream_ = new_stream;
    CUFFT_CHECK(cufftSetStream(fwd_plan.get(), new_stream));
    CUFFT_CHECK(cufftSetStream(inv_plan.get(), new_stream));
  }
};

} // namespace

// -------------------------------------------------------------------------------------------------
// AngularSpectrumFactory
// -------------------------------------------------------------------------------------------------

holoflow::core::InferResult
AngularSpectrumFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                              const nlohmann::json                  &jsettings) const {
  auto settings = jsettings.get<AngularSpectrumSettings>();

  // clang-format off
  check(input_descs.size() == 1, "expected exactly one input");
  const auto &idesc = input_descs[0];
  check(idesc.rank() >= 2, "input must be a tensor of rank 2 or higher");
  auto forward_batch = fft_batch(idesc.shape);
  check(idesc.dtype == holoflow::core::DType::CF32 || idesc.dtype == holoflow::core::DType::F32, "input must be complex float32 or real float32");
  check(idesc.mem_loc == holoflow::core::MemLoc::Device, "input must be in device memory");
  check(is_c_contiguous(idesc), "input must be C-contiguous");
  check(settings.lambda > 0.0f, "wavelength must be positive");
  check(settings.dx > 0.0f, "dx must be positive");
  check(settings.dy > 0.0f, "dy must be positive");
  if (settings.padding.has_value()) {
    const auto &padding = settings.padding.value();
    const auto  height  = static_cast<int64_t>(idesc.shape[idesc.rank() - 2]);
    const auto  width   = static_cast<int64_t>(idesc.shape[idesc.rank() - 1]);
    check(padding.width > 0, "padding width must be positive");
    check(padding.height > 0, "padding height must be positive");
    check(padding.width >= width, "padding width must be at least the input width");
    check(padding.height >= height, "padding height must be at least the input height");
    check((padding.width - width) % 2 == 0, "horizontal padding must be even");
    check((padding.height - height) % 2 == 0, "vertical padding must be even");
  }
  // clang-format on

  auto output_shape = idesc.shape;
  auto planes = plane_indices(jsettings);
  if (!planes.empty()) {
    check(idesc.rank() >= 3 && idesc.dtype == holoflow::core::DType::CF32,
          "signed spatial planes require a complex stack");
    auto &depth = output_shape[idesc.rank() - 3];
    for (auto k : planes)
      check(k >= -int(depth) && k <= int(depth), "invalid signed plane index");
    depth = planes.size();
  }
  if (settings.padding.has_value()) {
    output_shape[output_shape.size() - 2] = static_cast<size_t>(settings.padding->height);
    output_shape[output_shape.size() - 1] = static_cast<size_t>(settings.padding->width);
  }
  auto inverse_batch = fft_batch(output_shape);
  auto pixels = output_shape[output_shape.size() - 2] * output_shape.back();
  check(size_t((std::max)(forward_batch, inverse_batch)) <= SIZE_MAX / sizeof(cuFloatComplex) / pixels,
        "padded spectrum exceeds allocation limits");
  holoflow::core::TDesc odesc(output_shape, holoflow::core::DType::CF32, idesc.mem_loc);
  std::vector<holoflow::core::InPlace> in_place;
  if (planes.empty() && idesc.dtype == holoflow::core::DType::CF32 && !settings.padding.has_value()) {
    in_place.push_back({0, 0});
  }

  return holoflow::core::InferResult{
      .input_descs   = {idesc},
      .output_descs  = {odesc},
      .in_place      = std::move(in_place),
      .owned_inputs  = {false},
      .owned_outputs = {false},
      .kind          = holoflow::core::TaskKind::Sync,
  };
}

std::unique_ptr<holoflow::core::ISyncTask>
AngularSpectrumFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                               const nlohmann::json                  &jsettings,
                               const holoflow::core::SyncCreateCtx   &ctx) const {
  auto        infer       = this->infer(input_descs, jsettings);
  auto        settings    = jsettings.get<AngularSpectrumSettings>();
  const auto &idesc       = input_descs[0];
  const auto  tensor_rank = idesc.rank();
  const bool  is_real     = idesc.dtype == holoflow::core::DType::F32;
  const int B = fft_batch(idesc.shape);
  const int inverse_batch = fft_batch(infer.output_descs.front().shape);
  const int H  = static_cast<int>(idesc.shape[tensor_rank - 2]);
  const int W  = static_cast<int>(idesc.shape[tensor_rank - 1]);
  const int OH = settings.padding.has_value() ? settings.padding->height : H;
  const int OW = settings.padding.has_value() ? settings.padding->width : W;

  // -- JIT callback -------------------------------------------------------------------------------
  const bool needs_input_callback = is_real || settings.padding.has_value();
  auto       load_lto = needs_input_callback ? load_input_lto(is_real, W, H, OW, OH) : CachedLto{};
  auto       planes = plane_indices(jsettings);
  const int  depth = planes.empty() ? 0 : int(idesc.shape[tensor_rank - 3]);
  auto       transfer_function_lto = apply_transfer_function_lto(OW, OH, depth, int(planes.size()));
  auto       d_transfer_function   = make_transfer_function(OW, OH, settings);
  auto task = std::make_unique<AngularSpectrum>();
  if (!planes.empty()) {
    // Both cuFFT calls have a valid nominal allocation even if the lookup
    // selects fewer output planes than there are representatives.
    task->spectrum = curaii::make_unique_device_ptr<cuFloatComplex>(
        size_t((std::max)(B, inverse_batch)) * OW * OH, ctx.stream);
    task->signed_planes = std::move(planes);
    task->d_planes = curaii::make_unique_device_ptr<int>(task->signed_planes.size(), ctx.stream);
    CUDA_CHECK(cudaMemcpyAsync(task->d_planes.get(), task->signed_planes.data(),
                               task->signed_planes.size() * sizeof(int), cudaMemcpyHostToDevice,
                               ctx.stream));
  }

  ApplyTransferFunctionCallerInfo info{
      .transfer_function = d_transfer_function.get(),
      .signed_planes = task->d_planes.get(),
  };
  auto d_info = curaii::make_unique_device_ptr<ApplyTransferFunctionCallerInfo>(1);
  auto e = cudaMemcpyAsync(d_info.get(), &info, sizeof(info), cudaMemcpyHostToDevice, ctx.stream);
  CUDA_CHECK(e);

  // -- cuFFT plans --------------------------------------------------------------------------------
  int           rank          = 2;
  long long int n[2]          = {OH, OW};
  long long int inembed[2]    = {OH, OW};
  int           istride       = 1;
  int           idist         = OH * OW;
  cudaDataType  inputtype     = CUDA_C_32F;
  long long int onembed[2]    = {OH, OW};
  int           ostride       = 1;
  int           odist         = OH * OW;
  cudaDataType  outputtype    = CUDA_C_32F;
  int           batch         = B;
  size_t        work_size     = 0;
  cudaDataType  executiontype = CUDA_C_32F;

  curaii::CufftHandle fwd_plan;
  curaii::CufftHandle inv_plan;
  configure_callback_plan(fwd_plan, ctx.stream, {&load_lto}, [&] {
    if (needs_input_callback) {
      CUFFT_CHECK(cufftXtSetJITCallback(fwd_plan.get(), "load_angular_spectrum_input_callback",
                                        load_lto.data(), load_lto.size(), CUFFT_CB_LD_COMPLEX,
                                        nullptr));
    }
    CUFFT_CHECK(cufftXtMakePlanMany(fwd_plan.get(), rank, n, inembed, istride, idist, inputtype,
                                    onembed, ostride, odist, outputtype, batch, &work_size,
                                    executiontype));
  });
  configure_callback_plan(inv_plan, ctx.stream, {&transfer_function_lto}, [&] {
    auto *d_info_ptr = reinterpret_cast<void *>(d_info.get());
    CUFFT_CHECK(cufftXtSetJITCallback(inv_plan.get(), "apply_transfer_function_callback",
                                      transfer_function_lto.data(), transfer_function_lto.size(),
                                      CUFFT_CB_LD_COMPLEX, &d_info_ptr));
    CUFFT_CHECK(cufftXtMakePlanMany(inv_plan.get(), rank, n, inembed, istride, idist, inputtype,
                                    onembed, ostride, odist, outputtype, inverse_batch, &work_size,
                                    executiontype));
  });

  // Construct task directly
  task->settings              = settings;
  task->idesc                 = idesc;
  task->fwd_plan              = std::move(fwd_plan);
  task->inv_plan              = std::move(inv_plan);
  task->d_transfer_function   = std::move(d_transfer_function);
  task->d_caller_info         = std::move(d_info);
  task->load_lto              = load_lto.take();
  task->transfer_function_lto = transfer_function_lto.take();
  task->stream_               = ctx.stream;

  return task;
}

std::unique_ptr<holoflow::core::ISyncTask>
AngularSpectrumFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                               std::span<const holoflow::core::TDesc>     input_descs,
                               const nlohmann::json                      &jsettings,
                               const holoflow::core::SyncCreateCtx       &ctx) const {
  auto *old_angular = dynamic_cast<AngularSpectrum *>(old_task.get());
  if (old_angular == nullptr || input_descs.size() != 1) {
    return create(input_descs, jsettings, ctx);
  }

  const auto &new_idesc = input_descs[0];
  const auto &old_idesc = old_angular->idesc;
  auto        settings  = jsettings.get<AngularSpectrumSettings>();

  bool same_settings = settings == old_angular->settings &&
                       plane_indices(jsettings) == old_angular->signed_planes;
  bool same_shape    = (new_idesc.shape == old_idesc.shape);
  bool same_strides  = (new_idesc.strides == old_idesc.strides);
  bool same_dtype    = (new_idesc.dtype == old_idesc.dtype);
  bool same_mem_loc  = (new_idesc.mem_loc == old_idesc.mem_loc);
  bool can_reuse     = same_settings && same_shape && same_strides && same_dtype && same_mem_loc;

  if (can_reuse) {
    old_angular->update_stream(ctx.stream);
    return old_task;
  }

  return create(input_descs, jsettings, ctx);
}

} // namespace holotask::syncs
