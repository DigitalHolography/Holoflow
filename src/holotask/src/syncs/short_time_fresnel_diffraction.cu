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
#include "holotask/syncs/short_time_fresnel_diffraction.hh"

#include <utility>
#include <algorithm>
#include <cstdlib>
#include <list>
#include <ranges>
#include <stdexcept>
#include <string>
#include <vector>

#include <math_constants.h>

#include "logger.hh"

#include "curaii/cuda.hh"
#include "curaii/cufft.hh"
#include "fresnel_cuda_graph.cuh"
#include "holoflow/runtime/detail/cached_lto.hh"

template <typename T> using DevPtr = curaii::unique_device_ptr<T>;

namespace holotask::syncs {

// -------------------------------------------------------------------------------------------------
// JSON serialization
// -------------------------------------------------------------------------------------------------

void to_json(nlohmann::json &j, const ShortTimeFresnelDiffractionSettings &s) {
  j = {{"lambda", s.lambda},
       {"dx", s.dx},
       {"dy", s.dy},
       {"z", s.z},
       {"win_h", s.win_h},
       {"win_w", s.win_w},
       {"stride_y", s.stride_y},
       {"stride_x", s.stride_x},
       {"phase_ref", s.phase_ref},
       {"skip_phase_shift", s.skip_phase_shift},
       {"output_magnitude", s.output_magnitude},
       {"axes", s.axes}};
}

void from_json(const nlohmann::json &j, ShortTimeFresnelDiffractionSettings &s) {
  j.at("lambda").get_to(s.lambda);
  j.at("dx").get_to(s.dx);
  j.at("dy").get_to(s.dy);
  j.at("z").get_to(s.z);
  j.at("win_h").get_to(s.win_h);
  j.at("win_w").get_to(s.win_w);
  j.at("stride_y").get_to(s.stride_y);
  j.at("stride_x").get_to(s.stride_x);
  if (j.contains("phase_ref"))
    j.at("phase_ref").get_to(s.phase_ref);
  if (j.contains("skip_phase_shift"))
    j.at("skip_phase_shift").get_to(s.skip_phase_shift);
  if (j.contains("output_magnitude"))
    j.at("output_magnitude").get_to(s.output_magnitude);
  if (j.contains("axes"))
    j.at("axes").get_to(s.axes);
}

// -------------------------------------------------------------------------------------------------
// Internal types (shared layout with NVRTC source — must stay in sync)
// -------------------------------------------------------------------------------------------------

namespace {

struct LaunchOffset {
  size_t in_bytes;
  size_t out_bytes;
};

// Caller-info struct embedded verbatim into the NVRTC source string.
// Minimized to just the pointer. All structure params are macro-injected.
struct STFTCallerInfo {
  cuFloatComplex *precomputed_lens;
  float          *magnitude_output;
};

__global__ void set_stft_magnitude_output_kernel(STFTCallerInfo *info, float *output,
                                                 cuFloatComplex *lens) {
  info->magnitude_output = output;
  if (lens)
    info->precomputed_lens = lens;
}

// Shared header for both callback variants.
constexpr const char *k_stft_callback_header = R"(
#include <cuComplex.h>
#include <cuda_fp16.h>

struct STFTCallerInfo {
  cuFloatComplex *precomputed_lens;
  float          *magnitude_output;
};

// Decode a flat cuFFT offset using 32-bit macro math to prevent register spills and dynamic division
__device__ __forceinline__ void stft_decode_32bit(
    unsigned int offset,
    unsigned int &b, unsigned int &gx, unsigned int &gy,
    unsigned int &i,  unsigned int &j)
{
  unsigned int lf = offset % TILE;
  i  = lf % WIN_W;
  j  = lf / WIN_W;
  unsigned int sf = (offset / TILE) % GRID;
  gx = sf % NX_WIN;
  gy = sf / NX_WIN;
  b  = offset / (TILE * GRID);
}
)";

std::string get_stft_load_body(bool is_global, holoflow::core::DType dtype) {
  std::string src = R"(
__device__ cuFloatComplex )";
  src += is_global ? "stft_load_global" : "stft_load_local";
  src += R"((
    void *data, size_t offset, void *callerInfo, void *sharedPtr)
{
    auto *info = (STFTCallerInfo *)callerInfo;
    unsigned int b, gx, gy, i, j;
    stft_decode_32bit((unsigned int)offset, b, gx, gy, i, j);

    // Use MACROS for all layout calculations
    unsigned long long src = b * FIELD_IDIST
                             + (unsigned long long)(gy * STRIDE_Y + j) * FIELD_W
                             + (unsigned long long)(gx * STRIDE_X + i);
)";

  // The Magic Cast: Handle real vs complex loads
  if (dtype == holoflow::core::DType::F16) {
    src += "    cuFloatComplex val = make_cuComplex(__half2float(((const __half *)data)[src]), "
           "0.0f);\n";
  } else if (dtype == holoflow::core::DType::F32) {
    src += "    cuFloatComplex val = make_cuComplex(((float *)data)[src], 0.0f);\n";
  } else {
    src += "    cuFloatComplex val = ((cuFloatComplex *)data)[src];\n";
  }

  // Phase applications
  if (is_global) {
    src += R"(
    unsigned int global_idx = (gy * STRIDE_Y + j) * FIELD_W + (gx * STRIDE_X + i);
    return cuCmulf(val, info->precomputed_lens[global_idx]);
}
)";
  } else {
    src += R"(
    unsigned int local_idx = j * WIN_W + i;
    return cuCmulf(val, info->precomputed_lens[local_idx]);
}
)";
  }
  return src;
}

// -------------------------------------------------------------------------------------------------
// NVRTC helpers  (mirrors fresnel_diffraction.cu)
// -------------------------------------------------------------------------------------------------

std::string get_compute_arch() {
  int            device{};
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  return "compute_" + std::to_string(prop.major) + std::to_string(prop.minor);
}

using holoflow::runtime::detail::CachedLto;
using holoflow::runtime::detail::configure_callback_plan;

CachedLto compile_lto(const std::string &src, const std::string &name) {
  auto CUDA_PATH = std::getenv("CUDA_PATH");
  if (CUDA_PATH == nullptr)
    throw std::runtime_error("CUDA_PATH environment variable not set");

  std::vector<std::string> args_str = {
      "-I" + std::string{CUDA_PATH} + "/include",
      "-arch=" + get_compute_arch(),
      "--std=c++20",
      "--relocatable-device-code=true",
      "-default-device",
      "-dlto",
      "--generate-line-info",
  };

  return CachedLto(src, name, std::move(args_str));
}

CachedLto build_stft_lto(bool is_global, holoflow::core::DType dtype, unsigned int win_w,
                         unsigned int win_h, unsigned int nx_win, unsigned int ny_win,
                         unsigned int stride_x, unsigned int stride_y, unsigned int field_W,
                         unsigned long long field_idist) {

  // clang-format off
  std::string src =
      "#define WIN_W "                 + std::to_string(win_w)       + "u\n"   +
      "#define WIN_H "                 + std::to_string(win_h)       + "u\n"   +
      "#define NX_WIN "                + std::to_string(nx_win)      + "u\n"   +
      "#define NY_WIN "                + std::to_string(ny_win)      + "u\n"   +
      "#define STRIDE_X "              + std::to_string(stride_x)    + "u\n"   +
      "#define STRIDE_Y "              + std::to_string(stride_y)    + "u\n"   +
      "#define FIELD_W "               + std::to_string(field_W)     + "u\n"   +
      "#define FIELD_IDIST "           + std::to_string(field_idist) + "ull\n" +
      "#define TILE (WIN_W * WIN_H)\n"                                         + 
      "#define GRID (NX_WIN * NY_WIN)\n";
  // clang-format on

  src += k_stft_callback_header;
  src += get_stft_load_body(is_global, dtype);
  src += R"(
__device__ void stft_store_magnitude(
    void *data, unsigned long long offset, cuFloatComplex element,
    void *callerInfo, void *sharedPtr) {
  auto *info = (STFTCallerInfo *)callerInfo;
  info->magnitude_output[offset] = cuCabsf(element);
}
)";

  const char *name = is_global ? "stft_load_global.cu" : "stft_load_local.cu";
  logger()->debug("[ShortTimeFresnelDiffraction] Source for {} callback:\n{}", name, src);
  return compile_lto(src, name);
}

// -------------------------------------------------------------------------------------------------
// Batch-grouping helpers  (identical logic to fresnel_diffraction.cu)
// -------------------------------------------------------------------------------------------------

struct BatchGroup {
  size_t           size      = 1;
  long long int    in_idist  = 0;
  long long int    out_idist = 0;
  std::vector<int> dims;
};

std::vector<size_t> strides_bytes(const holoflow::core::TDesc &d) {
  if (!d.strides.empty())
    return {d.strides.begin(), d.strides.end()};
  std::vector<size_t> s(d.shape.size());
  size_t              acc = holoflow::core::size_of(d.dtype);
  for (size_t i = d.shape.size(); i-- > 0;) {
    s[i] = acc;
    acc *= d.shape[i];
  }
  return s;
}

BatchGroup select_batch_group(const std::vector<size_t> &shape, const std::vector<size_t> &in_sb,
                              const std::vector<size_t> &out_sb, const std::vector<int> &outer_dims,
                              size_t in_esz, size_t out_esz, long long int def_in_idist,
                              long long int def_out_idist) {
  BatchGroup best{1, def_in_idist, def_out_idist, {}};
  if (outer_dims.empty())
    return best;

  auto sorted = outer_dims;
  std::sort(sorted.begin(), sorted.end(), [&](int a, int b) { return in_sb[a] < in_sb[b]; });

  for (size_t start = 0; start < sorted.size(); ++start) {
    int        d = sorted[start];
    BatchGroup cur;
    cur.size      = shape[d];
    cur.in_idist  = static_cast<long long>(in_sb[d] / in_esz);
    cur.out_idist = static_cast<long long>(out_sb[d] / out_esz);
    cur.dims.push_back(d);

    if (cur.in_idist < def_in_idist || cur.out_idist < def_out_idist)
      continue;
    if (cur.size > best.size)
      best = cur;

    size_t acc = cur.size;
    for (size_t nxt = start + 1; nxt < sorted.size(); ++nxt) {
      int  nd  = sorted[nxt];
      auto nii = static_cast<long long>(in_sb[nd] / in_esz);
      auto noi = static_cast<long long>(out_sb[nd] / out_esz);
      if (nii != cur.in_idist * static_cast<long long>(acc))
        break;
      if (noi != cur.out_idist * static_cast<long long>(acc))
        break;
      acc *= shape[nd];
      cur.size = acc;
      cur.dims.push_back(nd);
      if (cur.size > best.size)
        best = cur;
    }
  }
  return best;
}

void gen_offsets(const std::vector<size_t> &shape, const std::vector<size_t> &in_sb,
                 const std::vector<size_t> &out_sb, const std::vector<int> &dims, size_t dim_idx,
                 size_t cur_in, size_t cur_out, std::vector<LaunchOffset> &out) {
  if (dim_idx == dims.size()) {
    out.push_back({cur_in, cur_out});
    return;
  }
  int d = dims[dim_idx];
  for (size_t i = 0; i < shape[d]; ++i)
    gen_offsets(shape, in_sb, out_sb, dims, dim_idx + 1, cur_in + i * in_sb[d],
                cur_out + i * out_sb[d], out);
}

// -------------------------------------------------------------------------------------------------
// Input-plane quadratic phase kernel (for the JIT callback to read from)
// -------------------------------------------------------------------------------------------------

__global__ void stft_input_phase_kernel(cuFloatComplex *lens, int width, int height, float dx,
                                        float dy, float x_origin, float y_origin,
                                        float pi_over_lz) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= width || row >= height)
    return;
  float x = col * dx + x_origin;
  float y = row * dy + y_origin;
  float s, c;
  sincosf(pi_over_lz * (x * x + y * y), &s, &c);
  lens[row * width + col] = make_cuComplex(c, s);
}

struct InputLensGeometry {
  float x_origin;
  float y_origin;
  int   width;
  int   height;
};

InputLensGeometry input_lens_geometry(const ShortTimeFresnelDiffractionSettings &s, int field_w,
                                      int field_h) {
  if (s.phase_ref == STFDPhaseReference::LOCAL) {
    // Frame: window centered. Convention identical to make_quadratic_lens in FresnelDiffraction.
    int loc_size  = s.win_w > s.win_h ? static_cast<int>(s.win_w) : static_cast<int>(s.win_h);
    int loc_off_x = (loc_size - static_cast<int>(s.win_w)) / 2;
    int loc_off_y = (loc_size - static_cast<int>(s.win_h)) / 2;
    return {
        .x_origin = (loc_off_x - loc_size / 2.0f) * s.dx,
        .y_origin = (loc_off_y - loc_size / 2.0f) * s.dy,
        .width    = static_cast<int>(s.win_w),
        .height   = static_cast<int>(s.win_h),
    };
  }

  // Frame: full field centered. Same convention: largest dimension sets the scale.
  int glo_size  = field_w > field_h ? field_w : field_h;
  int glo_off_x = (glo_size - field_w) / 2;
  int glo_off_y = (glo_size - field_h) / 2;
  return {
      .x_origin = (glo_off_x - glo_size / 2.0f) * s.dx,
      .y_origin = (glo_off_y - glo_size / 2.0f) * s.dy,
      .width    = field_w,
      .height   = field_h,
  };
}

void update_input_lens(cuFloatComplex *lens, int width, int height, float dx, float dy,
                       float x_origin, float y_origin, float lambda, float z, cudaStream_t stream) {
  dim3  block(16, 16);
  dim3  grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
  float pi_over_lz = CUDART_PI_F / (lambda * z);
  stft_input_phase_kernel<<<grid, block, 0, stream>>>(lens, width, height, dx, dy, x_origin,
                                                      y_origin, pi_over_lz);
}

DevPtr<cuFloatComplex> make_input_lens(int width, int height, float dx, float dy, float x_origin,
                                       float y_origin, float lambda, float z, cudaStream_t stream) {
  auto d = curaii::make_unique_device_ptr<cuFloatComplex>(static_cast<size_t>(width) * height);
  update_input_lens(d.get(), width, height, dx, dy, x_origin, y_origin, lambda, z, stream);
  return d;
}

// -------------------------------------------------------------------------------------------------
// Output-plane quadratic phase kernel  (identical to fresnel_diffraction.cu)
// -------------------------------------------------------------------------------------------------

__global__ void stft_output_phase_kernel(cuFloatComplex *output, const cuFloatComplex *lens,
                                         size_t batch, int height, int width, long long int idist,
                                         long long int stride_h, long long int istride) {
  auto lid   = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  auto total = static_cast<unsigned long long>(batch) * height * width;
  if (lid >= total)
    return;
  auto b      = lid / (static_cast<unsigned long long>(height) * width);
  auto loc    = lid % (static_cast<unsigned long long>(height) * width);
  auto row    = static_cast<int>(loc / width);
  auto col    = static_cast<int>(loc % width);
  auto idx    = b * idist + static_cast<unsigned long long>(row) * stride_h +
                static_cast<unsigned long long>(col) * istride;
  output[idx] = cuCmulf(output[idx], lens[static_cast<unsigned long long>(row) * width + col]);
}

__global__ void stft_win_lens_kernel(cuFloatComplex *lens, int width, int height, float lambda,
                                     float z, float dx, float dy) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= width || row >= height)
    return;

  int   size              = width > height ? width : height;
  int   off_x             = (size - width) / 2;
  int   off_y             = (size - height) / 2;
  float x                 = ((col + off_x) - size / 2.0f) * dx;
  float y                 = ((row + off_y) - size / 2.0f) * dy;
  float phase             = CUDART_PI_F / (lambda * z) * (x * x + y * y);
  lens[row * width + col] = make_cuComplex(cosf(phase), sinf(phase));
}

void update_win_lens(cuFloatComplex *lens, int win_w, int win_h, float lambda, float z, float dx,
                     float dy, cudaStream_t stream) {
  dim3 block(16, 16);
  dim3 grid((win_w + block.x - 1) / block.x, (win_h + block.y - 1) / block.y);
  stft_win_lens_kernel<<<grid, block, 0, stream>>>(lens, win_w, win_h, lambda, z, dx, dy);
}

// Build the output-plane quadratic lens for a window (same convention as classic Fresnel).
DevPtr<cuFloatComplex> make_win_lens(int win_w, int win_h, float lambda, float z, float dx,
                                     float dy, cudaStream_t stream) {
  auto d = curaii::make_unique_device_ptr<cuFloatComplex>(static_cast<size_t>(win_w) * win_h);
  update_win_lens(d.get(), win_w, win_h, lambda, z, dx, dy, stream);
  return d;
}

// -------------------------------------------------------------------------------------------------
// Axis helpers
// -------------------------------------------------------------------------------------------------

void check(bool cond, const std::string &msg) {
  if (!cond) {
    logger()->error("[ShortTimeFresnelDiffractionFactory] {}", msg);
    throw std::invalid_argument("ShortTimeFresnelDiffractionFactory: " + msg);
  }
}

std::pair<int, int> normalize_axes(const ShortTimeFresnelDiffractionSettings &s, int rank) {
  auto axes = s.axes.empty() ? std::vector<int>{-2, -1} : s.axes;
  check(axes.size() == 2, "axes must contain exactly two elements");
  int ax0 = axes[0] < 0 ? axes[0] + rank : axes[0];
  int ax1 = axes[1] < 0 ? axes[1] + rank : axes[1];
  check(ax0 >= 0 && ax0 < rank && ax1 >= 0 && ax1 < rank, "axes out of bounds");
  check(ax0 != ax1, "axes must be distinct");
  return {ax0, ax1};
}

bool is_c_contiguous(const holoflow::core::TDesc &desc) {
  size_t expected = size_of(desc.dtype);
  for (size_t i = desc.rank(); i-- > 0;) {
    if (!std::cmp_equal(desc.strides[i], expected))
      return false;
    expected *= desc.shape[i];
  }
  return true;
}

bool same_desc(const holoflow::core::TDesc &a, const holoflow::core::TDesc &b) {
  return a.shape == b.shape && a.strides == b.strides && a.dtype == b.dtype &&
         a.mem_loc == b.mem_loc;
}

bool same_settings_except_z(ShortTimeFresnelDiffractionSettings lhs,
                            ShortTimeFresnelDiffractionSettings rhs) {
  rhs.z = lhs.z;
  return lhs == rhs;
}

} // namespace

// -------------------------------------------------------------------------------------------------
// ShortTimeFresnelDiffractionImpl
// -------------------------------------------------------------------------------------------------

struct ShortTimeFresnelDiffractionImpl {
  ShortTimeFresnelDiffractionSettings settings;
  holoflow::core::TDesc               idesc;
  curaii::CufftHandle                 fft_handle;

  // Launch geometry
  std::vector<LaunchOffset> offsets;
  size_t                    inner_batch; // batch items per cufftXtExec (folded outer dims)
  size_t                    ny_win, nx_win;
  int                       win_h, win_w;
  long long int             out_idist; // win_h * win_w (elements between windows in output)
  long long int             out_stride_h;
  long long int             out_istride;

  // Device resources
  cudaStream_t                        stream;
  DevPtr<cuFloatComplex>              d_win_lens;   // output-plane quadratic lens [win_h, win_w]
  DevPtr<cuFloatComplex>              d_input_lens; // input phase shift (local or global)
  DevPtr<cuFloatComplex>              d_fft_output;
  DevPtr<void>                        d_caller_info;
  std::vector<char>                   lto;
  static constexpr size_t             graph_cache_capacity = 128;
  std::list<detail::FresnelCudaGraph> graphs;
  bool                                graph_capture_enabled = true;
};

// -------------------------------------------------------------------------------------------------
// ShortTimeFresnelDiffraction
// -------------------------------------------------------------------------------------------------

class ShortTimeFresnelDiffraction : public holoflow::core::ISyncTask {
public:
  explicit ShortTimeFresnelDiffraction(std::unique_ptr<ShortTimeFresnelDiffractionImpl> impl);
  ~ShortTimeFresnelDiffraction() override;

  bool supports_cuda_graph() const noexcept override { return true; }

  void prepare_parameters(holoflow::core::SyncCtx &ctx) override {
    auto next = impl_->settings;
    next.z    = detail::distance(ctx.inputs[1]);
    if (next.z != impl_->settings.z)
      update_propagation_distance(next, impl_->stream);
  }

  void record_cuda_graph(holoflow::core::CudaGraphCtx &ctx) override {
    holoflow::core::SyncCtx execution{ctx.inputs, ctx.outputs, nullptr, nullptr, nullptr};
    (void)enqueue(execution);
  }

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override;

  const holoflow::core::TDesc               &idesc() const;
  const ShortTimeFresnelDiffractionSettings &settings() const;
  void                                       update_stream(cudaStream_t stream);
  void update_propagation_distance(const ShortTimeFresnelDiffractionSettings &settings,
                                   cudaStream_t                               stream);

private:
  holoflow::core::OpResult enqueue(holoflow::core::SyncCtx &ctx);

  std::unique_ptr<ShortTimeFresnelDiffractionImpl> impl_;
};

ShortTimeFresnelDiffraction::ShortTimeFresnelDiffraction(
    std::unique_ptr<ShortTimeFresnelDiffractionImpl> impl)
    : impl_(std::move(impl)) {}

ShortTimeFresnelDiffraction::~ShortTimeFresnelDiffraction() = default;

const holoflow::core::TDesc &ShortTimeFresnelDiffraction::idesc() const { return impl_->idesc; }
const ShortTimeFresnelDiffractionSettings &ShortTimeFresnelDiffraction::settings() const {
  return impl_->settings;
}

void ShortTimeFresnelDiffraction::update_stream(cudaStream_t stream) {
  if (impl_->stream != stream) {
    impl_->stream = stream;
    CUFFT_CHECK(cufftSetStream(impl_->fft_handle.get(), stream));
    impl_->graph_capture_enabled = true;
  }
}

void ShortTimeFresnelDiffraction::update_propagation_distance(
    const ShortTimeFresnelDiffractionSettings &settings, cudaStream_t stream) {
  update_stream(stream);

  auto     &im      = *impl_;
  const int rank    = static_cast<int>(im.idesc.rank());
  auto [ax0, ax1]   = normalize_axes(settings, rank);
  const int field_h = static_cast<int>(im.idesc.shape[ax0]);
  const int field_w = static_cast<int>(im.idesc.shape[ax1]);
  auto      input   = input_lens_geometry(settings, field_w, field_h);

  update_input_lens(im.d_input_lens.get(), input.width, input.height, settings.dx, settings.dy,
                    input.x_origin, input.y_origin, settings.lambda, settings.z, im.stream);
  if (!settings.output_magnitude) {
    update_win_lens(im.d_win_lens.get(), im.win_w, im.win_h, settings.lambda, settings.z,
                    settings.dx, settings.dy, im.stream);
  }
  im.settings = settings;
}

holoflow::core::OpResult ShortTimeFresnelDiffraction::execute(holoflow::core::SyncCtx &ctx) {
  auto &im = *impl_;

  if (im.stream == nullptr)
    return enqueue(ctx);

  const detail::FresnelCudaGraph::Addresses addresses{
      ctx.inputs[0].data(), ctx.outputs[0].data(),
      detail::has_external_lens(ctx.inputs) ? ctx.inputs[1].data() : nullptr};
  cudaStreamCaptureStatus                   capture_status = cudaStreamCaptureStatusNone;
  CUDA_CHECK(cudaStreamIsCapturing(im.stream, &capture_status));
  if (capture_status != cudaStreamCaptureStatusNone)
    return enqueue(ctx);

  const auto graph = std::find_if(im.graphs.begin(), im.graphs.end(),
                                  [&addresses](const detail::FresnelCudaGraph &candidate) {
                                    return candidate.matches(addresses);
                                  });
  if (graph != im.graphs.end()) {
    graph->launch(im.stream);
    im.graphs.splice(im.graphs.begin(), im.graphs, graph);
    return holoflow::core::OpResult::Ok;
  }

  const auto result = enqueue(ctx);
  if (result == holoflow::core::OpResult::Ok && im.graph_capture_enabled) {
    try {
      im.graphs.emplace_front(im.stream, addresses, [&]() { (void)enqueue(ctx); });
      if (im.graphs.size() > ShortTimeFresnelDiffractionImpl::graph_cache_capacity)
        im.graphs.pop_back();
    } catch (const std::exception &error) {
      im.graph_capture_enabled = false;
      logger()->warn("[ShortTimeFresnelDiffraction] CUDA Graph capture disabled: {}", error.what());
    }
  }
  return result;
}

holoflow::core::OpResult ShortTimeFresnelDiffraction::enqueue(holoflow::core::SyncCtx &ctx) {
  auto &im = *impl_;

  auto *idata = reinterpret_cast<uint8_t *>(ctx.inputs[0].data());
  auto *odata = reinterpret_cast<uint8_t *>(ctx.outputs[0].data());

  for (const auto &off : im.offsets) {
    auto *in_ptr  = idata + off.in_bytes;
    auto *out_ptr = odata + off.out_bytes;
    auto *fft_out = reinterpret_cast<cuFloatComplex *>(out_ptr);
    if (im.settings.output_magnitude) {
      auto *magnitude_output = reinterpret_cast<float *>(out_ptr);
      set_stft_magnitude_output_kernel<<<1, 1, 0, im.stream>>>(
          static_cast<STFTCallerInfo *>(im.d_caller_info.get()), magnitude_output,
          detail::has_external_lens(ctx.inputs)
              ? reinterpret_cast<cuFloatComplex *>(ctx.inputs[1].data())
              : nullptr);
      fft_out = im.d_fft_output.get();
    }

    CUFFT_CHECK(cufftXtExec(im.fft_handle.get(), in_ptr, fft_out, CUFFT_FORWARD));

    if (!im.settings.output_magnitude && !im.settings.skip_phase_shift) {
      constexpr int block_size = 256;
      auto          total_wins = im.inner_batch * im.ny_win * im.nx_win;
      auto          total      = total_wins * static_cast<size_t>(im.win_h) * im.win_w;
      int           grid_size  = static_cast<int>((total + block_size - 1) / block_size);
      stft_output_phase_kernel<<<grid_size, block_size, 0, im.stream>>>(
          fft_out, im.d_win_lens.get(), total_wins, im.win_h, im.win_w, im.out_idist,
          im.out_stride_h, im.out_istride);
    }
  }

  CUDA_CHECK(cudaGetLastError());
  return holoflow::core::OpResult::Ok;
}

// -------------------------------------------------------------------------------------------------
// Factory: infer
// -------------------------------------------------------------------------------------------------

holoflow::core::InferResult
ShortTimeFresnelDiffractionFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                          const nlohmann::json                  &jsettings) const {
  if (input_descs.size() == 2) {
    auto result = infer(input_descs.first(1), jsettings);
    detail::bind_distance(result, input_descs[1]);
    return result;
  }
  auto s = jsettings.get<ShortTimeFresnelDiffractionSettings>();

  // clang-format off
  check(input_descs.size() == 1, "expected exactly one input");
  const auto &id = input_descs[0];
  check(id.rank() >= 2, "input must be rank ≥ 2");
  check(id.dtype == holoflow::core::DType::CF32 || id.dtype == holoflow::core::DType::F32 || id.dtype == holoflow::core::DType::F16, "input must be CF32, F32, or F16");
  check(id.mem_loc == holoflow::core::MemLoc::Device, "input must be on device");
  check(is_c_contiguous(id), "input must be C-contiguous");
  check(s.lambda > 0.f, "lambda must be positive");
  check(s.dx > 0.f, "dx must be positive");
  check(s.dy > 0.f, "dy must be positive");
  check(s.z != 0.f, "z must be non-zero");
  check(s.win_h >= 1 && s.win_w >= 1, "window dimensions must be ≥ 1");
  check(s.stride_y >= 1 && s.stride_x >= 1, "strides must be ≥ 1");

  auto [ax0, ax1] = normalize_axes(s, static_cast<int>(id.rank()));
  check(ax0 == static_cast<int>(id.rank()) - 2 && ax1 == static_cast<int>(id.rank()) - 1,
        "only trailing axes (-2, -1) are supported");
  const size_t H  = id.shape[ax0];
  const size_t W  = id.shape[ax1];
  check(s.win_h <= H && s.win_w <= W, "window dimensions exceed field size");

  const size_t ny_win = (H - s.win_h) / s.stride_y + 1;
  const size_t nx_win = (W - s.win_w) / s.stride_x + 1;

  std::vector<size_t> out_shape(id.shape.begin(), id.shape.end() - 2);
  out_shape.push_back(ny_win);
  out_shape.push_back(nx_win);
  out_shape.push_back(s.win_h);
  out_shape.push_back(s.win_w);
  // clang-format on

  auto output_dtype = s.output_magnitude ? holoflow::core::DType::F32 : holoflow::core::DType::CF32;
  holoflow::core::TDesc odesc(out_shape, output_dtype, holoflow::core::MemLoc::Device);

  return {.input_descs   = {id},
          .output_descs  = {odesc},
          .in_place      = {},
          .owned_inputs  = {false},
          .owned_outputs = {false},
          .kind          = holoflow::core::TaskKind::Sync};
}

// -------------------------------------------------------------------------------------------------
// Factory: create
// -------------------------------------------------------------------------------------------------

std::unique_ptr<holoflow::core::ISyncTask>
ShortTimeFresnelDiffractionFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                                           const nlohmann::json                  &jsettings,
                                           const holoflow::core::SyncCreateCtx   &ctx) const {
  (void)infer(input_descs, jsettings);
  return create_with_lens(input_descs.first(1), jsettings, ctx);
}

std::unique_ptr<holoflow::core::ISyncTask> ShortTimeFresnelDiffractionFactory::create_with_lens(
    std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
    const holoflow::core::SyncCreateCtx &ctx) const {
  check(input_descs.size() == 1 || input_descs.size() == 2, "expected a field and optional lens");
  auto inf = this->infer(input_descs.first(1), jsettings);
  auto s   = jsettings.get<ShortTimeFresnelDiffractionSettings>();

  const auto &idesc         = input_descs[0];
  const bool  external_lens = input_descs.size() == 2;
  if (external_lens) {
    const auto               &lens = input_descs[1];
    const std::vector<size_t> spatial_shape{idesc.shape[idesc.rank() - 2], idesc.shape.back()};
    check(s.phase_ref == STFDPhaseReference::GLOBAL && s.output_magnitude,
          "external lens requires global phase reference and magnitude output");
    check(lens.shape == spatial_shape && lens.dtype == holoflow::core::DType::CF32 &&
              lens.mem_loc == holoflow::core::MemLoc::Device && is_c_contiguous(lens),
          "external lens must be contiguous complex FP32 on the field's spatial grid");
  }
  const auto &odesc = inf.output_descs[0];
  const int   rank  = static_cast<int>(idesc.rank());
  auto [ax0, ax1]   = normalize_axes(s, rank);

  const int    H      = static_cast<int>(idesc.shape[ax0]);
  const int    W      = static_cast<int>(idesc.shape[ax1]);
  const int    win_h  = static_cast<int>(s.win_h);
  const int    win_w  = static_cast<int>(s.win_w);
  const size_t ny_win = (H - win_h) / s.stride_y + 1;
  const size_t nx_win = (W - win_w) / s.stride_x + 1;

  const size_t in_esz  = holoflow::core::size_of(idesc.dtype);
  const size_t out_esz = s.output_magnitude ? sizeof(float) : sizeof(cuFloatComplex);

  auto in_sb  = strides_bytes(idesc);
  auto out_sb = strides_bytes(odesc);

  // Outer dims: everything except ax0 and ax1.
  std::vector<int> outer_dims;
  outer_dims.reserve(static_cast<size_t>(rank) - 2);
  for (int i = 0; i < rank; ++i)
    if (i != ax0 && i != ax1)
      outer_dims.push_back(i);

  // Per-field memory span in the original field (real input side).
  // Per-field output span: all window data for one field.
  const long long def_in_idist  = static_cast<long long>(in_sb[ax0] / in_esz) * H;
  const long long def_out_idist = static_cast<long long>(ny_win * nx_win * win_h * win_w);

  auto group = select_batch_group(idesc.shape, in_sb, out_sb, outer_dims, in_esz, out_esz,
                                  def_in_idist, def_out_idist);

  // Dims not folded into the inner batch → one cufftXtExec per combination.
  std::vector<int> launch_dims;
  for (int d : outer_dims)
    if (std::find(group.dims.begin(), group.dims.end(), d) == group.dims.end())
      launch_dims.push_back(d);

  std::vector<LaunchOffset> offsets;
  gen_offsets(idesc.shape, in_sb, out_sb, launch_dims, 0, 0, 0, offsets);
  if (offsets.empty())
    offsets.push_back({0, 0});

  // -- Output strides (contiguous layout for the output array) -----------------------------------
  const long long out_win_idist = static_cast<long long>(win_h) * win_w;
  const long long out_stride_h  = static_cast<long long>(win_w);
  const long long out_istride   = 1LL;

  // -- Caller-info struct & Precomputation ------------------------------------------------------
  auto input_lens = input_lens_geometry(s, W, H);
  auto d_input_lens =
      external_lens
          ? DevPtr<cuFloatComplex>{}
          : make_input_lens(input_lens.width, input_lens.height, s.dx, s.dy, input_lens.x_origin,
                            input_lens.y_origin, s.lambda, s.z, ctx.stream);

  STFTCallerInfo info{
      .precomputed_lens = d_input_lens.get(),
      .magnitude_output = nullptr,
  };
  auto d_info = curaii::make_unique_device_ptr<STFTCallerInfo>(1);
  CUDA_CHECK(
      cudaMemcpyAsync(d_info.get(), &info, sizeof(info), cudaMemcpyHostToDevice, ctx.stream));

  // -- LTO compilation --------------------------------------------------------------------------
  bool is_global = (s.phase_ref == STFDPhaseReference::GLOBAL);
  // Pass all layout parameters directly to the JIT builder to bake them as macros
  auto lto = build_stft_lto(is_global, idesc.dtype, static_cast<unsigned>(win_w),
                            static_cast<unsigned>(win_h), static_cast<unsigned>(nx_win),
                            static_cast<unsigned>(ny_win), static_cast<unsigned>(s.stride_x),
                            static_cast<unsigned>(s.stride_y), static_cast<unsigned>(W),
                            static_cast<unsigned long long>(group.in_idist));

  // -- Window-lens for output phase shift -------------------------------------------------------
  DevPtr<cuFloatComplex> d_win_lens;
  if (!s.output_magnitude)
    d_win_lens = make_win_lens(win_w, win_h, s.lambda, s.z, s.dx, s.dy, ctx.stream);

  // -- cuFFT plan -------------------------------------------------------------------------------
  curaii::CufftHandle plan;

  // Virtual input layout (overridden by callback): [inner_batch*ny_win*nx_win, win_h, win_w].
  long long int n[2]       = {win_h, win_w};
  long long int inembed[2] = {win_h, win_w}; // unused by callback but must be valid
  long long int onembed[2] = {win_h, win_w};
  size_t        work_size  = 0;

  long long batch = static_cast<long long>(group.size) * static_cast<long long>(ny_win * nx_win);

  configure_callback_plan(plan, ctx.stream, {&lto}, [&] {
    void       *d_info_ptr = reinterpret_cast<void *>(d_info.get());
    const char *cb_name    = is_global ? "stft_load_global" : "stft_load_local";
    CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), cb_name, lto.data(), lto.size(),
                                      CUFFT_CB_LD_COMPLEX, &d_info_ptr));
    if (s.output_magnitude) {
      CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), "stft_store_magnitude", lto.data(), lto.size(),
                                        CUFFT_CB_ST_COMPLEX, &d_info_ptr));
    }
    CUFFT_CHECK(cufftXtMakePlanMany(plan.get(), 2, n, inembed, 1LL,
                                    static_cast<long long>(win_h * win_w),
                                    CUDA_C_32F,                              // input (virtual)
                                    onembed, 1LL, out_win_idist, CUDA_C_32F, // output (real)
                                    batch, &work_size, CUDA_C_32F));
  });

  logger()->debug("[ShortTimeFresnelDiffractionFactory] Settings: \n{}\n", jsettings.dump(2));

  auto impl = std::make_unique<ShortTimeFresnelDiffractionImpl>(ShortTimeFresnelDiffractionImpl{
      .settings      = s,
      .idesc         = idesc,
      .fft_handle    = std::move(plan),
      .offsets       = std::move(offsets),
      .inner_batch   = group.size,
      .ny_win        = ny_win,
      .nx_win        = nx_win,
      .win_h         = win_h,
      .win_w         = win_w,
      .out_idist     = out_win_idist,
      .out_stride_h  = out_stride_h,
      .out_istride   = out_istride,
      .stream        = ctx.stream,
      .d_win_lens    = std::move(d_win_lens),
      .d_input_lens  = std::move(d_input_lens),
      .d_fft_output  = s.output_magnitude
                           ? curaii::make_unique_device_ptr<cuFloatComplex>(
                                 static_cast<size_t>(batch) * static_cast<size_t>(out_win_idist))
                           : DevPtr<cuFloatComplex>{},
      .d_caller_info = std::move(d_info),
      .lto           = lto.take(),
  });

  return std::make_unique<ShortTimeFresnelDiffraction>(std::move(impl));
}

// -------------------------------------------------------------------------------------------------
// Factory: update
// -------------------------------------------------------------------------------------------------

std::unique_ptr<holoflow::core::ISyncTask>
ShortTimeFresnelDiffractionFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                                           std::span<const holoflow::core::TDesc>     input_descs,
                                           const nlohmann::json                      &jsettings,
                                           const holoflow::core::SyncCreateCtx       &ctx) const {
  holoflow::core::ExecutionUpdateGuard update_guard(ctx.execution_invalidation);
  auto *old = dynamic_cast<ShortTimeFresnelDiffraction *>(old_task.get());
  if (old == nullptr) {
    ctx.invalidate_execution();
    return create(input_descs, jsettings, ctx);
  }

  auto inf = infer(input_descs, jsettings);
  (void)inf;

  const auto &nid = input_descs[0];
  const auto &oid = old->idesc();
  auto        s   = jsettings.get<ShortTimeFresnelDiffractionSettings>();

  bool reusable      = (s == old->settings()) && same_desc(nid, oid);
  bool z_only_change = same_settings_except_z(s, old->settings()) && same_desc(nid, oid);

  if (reusable) {
    old->update_stream(ctx.stream);
    return old_task;
  }

  if (z_only_change) {
    old->update_propagation_distance(s, ctx.stream);
    return old_task;
  }

  ctx.invalidate_execution();

  return create(input_descs, jsettings, ctx);
}

} // namespace holotask::syncs
