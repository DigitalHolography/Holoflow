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
#include "holotask/syncs/flatfield.hh"
#include "holoflow/runtime/detail/runtime_assets.hh"

#include <algorithm>
#include <array>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "curaii/cuda.hh"
#include "curaii/cufft.hh"
#include "holoflow/runtime/detail/cached_lto.hh"
#include "logger.hh"

template <typename T> using DevPtr = curaii::unique_device_ptr<T>;

namespace holotask::syncs {

// -------------------------------------------------------------------------------------------------
// JSON serialization
// -------------------------------------------------------------------------------------------------

void to_json(nlohmann::json &j, const FlatfieldSettings &s) {
  j = nlohmann::json{{"sigma_y", s.sigma_y}, {"sigma_x", s.sigma_x}};
}

void from_json(const nlohmann::json &j, FlatfieldSettings &s) {
  j.at("sigma_y").get_to(s.sigma_y);
  j.at("sigma_x").get_to(s.sigma_x);
}

namespace {

constexpr size_t kMinFftKernelSize = 65;

struct SpatialFilterInfo {
  const float *kernel_y;
  const float *kernel_x;
  int          radius_y;
  int          radius_x;
};

struct FftCallerInfo {
  float sigma_y_squared;
  float sigma_x_squared;
};

void check(bool condition, const std::string &msg) {
  if (!condition) {
    logger()->error("[FlatfieldFactory::infer] error: {}", msg);
    throw std::invalid_argument("FlatfieldFactory inference error: " + msg);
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

int gaussian_radius(float sigma) {
  const int radius = static_cast<int>(std::ceil(3.0f * sigma));
  check(radius > 0, "sigma is too small to form a Gaussian kernel");
  return radius;
}

size_t gaussian_kernel_size(float sigma) {
  return static_cast<size_t>(2 * gaussian_radius(sigma) + 1);
}

std::vector<float> make_gaussian_kernel(float sigma) {
  const int radius = gaussian_radius(sigma);

  std::vector<float> kernel(static_cast<size_t>(2 * radius + 1));
  const float        inv_two_sigma2 = 1.0f / (2.0f * sigma * sigma);
  float              sum            = 0.0f;

  for (int i = -radius; i <= radius; ++i) {
    const float value                       = std::exp(-static_cast<float>(i * i) * inv_two_sigma2);
    kernel[static_cast<size_t>(i + radius)] = value;
    sum += value;
  }

  for (auto &value : kernel) {
    value /= sum;
  }

  return kernel;
}

SpatialFilterInfo make_spatial_filter_info(const float *kernel_y, const float *kernel_x,
                                           int radius_y, int radius_x) {
  return SpatialFilterInfo{
      .kernel_y = kernel_y,
      .kernel_x = kernel_x,
      .radius_y = radius_y,
      .radius_x = radius_x,
  };
}

FftCallerInfo make_fft_caller_info(const FlatfieldSettings &settings) {
  return FftCallerInfo{
      .sigma_y_squared = settings.sigma_y * settings.sigma_y,
      .sigma_x_squared = settings.sigma_x * settings.sigma_x,
  };
}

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
  return CachedLto(source, name, get_nvrtc_args(), true);
}

CachedLto highpass_callback_lto(int width, int height) {
  const int   filter_width = width / 2 + 1;
  std::string src = "#define WIDTH " + std::to_string(width) + "ull\n" + "#define HEIGHT " +
                    std::to_string(height) + "ull\n" + "#define FILTER_WIDTH " +
                    std::to_string(filter_width) + "ull\n" +
                    "#define SCALE (1.0f / static_cast<float>(WIDTH * HEIGHT))\n";

  src += R"(
#include <cuComplex.h>

struct FftCallerInfo {
  float sigma_y_squared;
  float sigma_x_squared;
};

__device__ cuFloatComplex flatfield_highpass_callback(
    void *data, unsigned long long offset, void *callerInfo, void *sharedPtr) {
  const auto *info = reinterpret_cast<const FftCallerInfo *>(callerInfo);

  const size_t local = offset % (HEIGHT * FILTER_WIDTH);
  const size_t y     = local / FILTER_WIDTH;
  const size_t x     = local - y * FILTER_WIDTH;

  const float fx = static_cast<float>(x) / static_cast<float>(WIDTH);
  const float fy_idx =
      y <= HEIGHT / 2 ? static_cast<float>(y)
                      : static_cast<float>(static_cast<long long>(y) -
                                           static_cast<long long>(HEIGHT));
  const float fy = fy_idx / static_cast<float>(HEIGHT);

  constexpr float two_pi_squared = 19.739208802178716f;
  const float lowpass =
      expf(-two_pi_squared *
           (info->sigma_x_squared * fx * fx + info->sigma_y_squared * fy * fy));
  const float gain = (1.0f - lowpass) * SCALE;
  const auto  val  = reinterpret_cast<cuFloatComplex *>(data)[offset];

  return make_cuFloatComplex(val.x * gain, val.y * gain);
}
)";

  return compile_source_to_lto(src, "flatfield_highpass_callback.cu");
}

bool should_use_fft_flatfield(int height, int width, size_t kernel_y_size, size_t kernel_x_size) {
  // The spatial path preserves the exact clamp-at-edge behavior for small kernels. Large kernels
  // use the analytic Fourier-domain Gaussian high-pass to avoid O(pixels * kernel radius) work.
  return height > 1 && width > 1 && std::max(kernel_y_size, kernel_x_size) >= kMinFftKernelSize;
}

// Both the full frame and each Shack-Hartmann window have their own physical extent.
struct FocusGeometry {
  float wavelength;
  float extent_y;
  float extent_x;
  float sigma_m;

  FlatfieldSettings at(float z) const {
    const auto scale = wavelength * std::abs(z);
    return {sigma_m / (scale / extent_y), sigma_m / (scale / extent_x)};
  }
};

FocusGeometry focus_geometry(const nlohmann::json &settings) {
  const auto &geometry = settings.at("focus_geometry");
  return {geometry.at("wavelength").get<float>(), geometry.at("extent_y").get<float>(),
          geometry.at("extent_x").get<float>(), geometry.at("sigma_m").get<float>()};
}

constexpr int kSpatialThreads = 256;
constexpr int kTileColumns    = 32;
constexpr int kTileRows       = kSpatialThreads / kTileColumns;
// All 2D kernels reaching the spatial path fit in this halo. The actual radii can change
// between graph replays, so the launch geometry must depend only on the image shape.
constexpr int kMaxSpatialRadius = (kMinFftKernelSize - 1) / 2;

__host__ __device__ bool use_spatial_tiles(size_t total, int height, int width) {
  // 1D inputs may require arbitrarily long filters. Also retain a linear launch for
  // images or batches exceeding the CUDA grid limits in y or z.
  constexpr int max_grid_yz = 65535;
  return height > 1 && width > 1 && height <= max_grid_yz &&
         total <= size_t(height) * width * max_grid_yz;
}

dim3 spatial_grid(bool vertical, size_t total, int height, int width) {
  if (!use_spatial_tiles(total, height, width))
    return dim3(static_cast<unsigned>((total - 1) / kSpatialThreads + 1));
  const int columns = vertical ? kTileColumns : kSpatialThreads;
  const int rows    = vertical ? kTileRows : 1;
  return dim3((width - 1) / columns + 1, (height - 1) / rows + 1,
              static_cast<unsigned>(total / (size_t(height) * width)));
}

// Clamp the offset before addition so right-hand halos near INT_MAX cannot overflow.
__device__ int spatial_index(int origin, int offset, int length) {
  return origin + min(max(offset, -origin), length - 1 - origin);
}

template <bool Vertical>
__global__ void gaussian_spatial_kernel(const float *__restrict__ image, float *__restrict__ temp,
                                        float *__restrict__ output,
                                        const SpatialFilterInfo *__restrict__ filter, size_t total,
                                        int height, int width) {
  const float *input   = Vertical ? temp : image;
  const float *weights = Vertical ? filter->kernel_y : filter->kernel_x;
  const int    radius  = Vertical ? filter->radius_y : filter->radius_x;
  const int    t       = threadIdx.x;
  if (!use_spatial_tiles(total, height, width)) {
    const size_t i = size_t(blockIdx.x) * kSpatialThreads + t;
    if (i >= total)
      return;
    const int    length = Vertical ? height : width;
    const size_t stride = Vertical ? width : 1;
    const int    pos    = int(i / stride % length);
    const size_t base   = i - pos * stride;
    float        sum    = 0.f;
    for (int k = -radius; k <= radius; ++k)
      sum += input[base + spatial_index(pos, k, length) * stride] * weights[k + radius];
    if constexpr (Vertical)
      output[i] = image[i] - sum;
    else
      temp[i] = sum;
    return;
  }

  constexpr int    stride = Vertical ? kTileColumns : 1;
  __shared__ float tile[kSpatialThreads + 2 * kMaxSpatialRadius * stride];
  const size_t     base = size_t(blockIdx.z) * height * width;
  const int        x    = blockIdx.x * (Vertical ? kTileColumns : kSpatialThreads);
  const int        y    = blockIdx.y * (Vertical ? kTileRows : 1);
  // Halve before pairing symmetric taps to avoid overflow on large finite inputs.
  for (int j = t; j < kSpatialThreads + 2 * radius * stride; j += kSpatialThreads) {
    const int ix = spatial_index(x, Vertical ? j % stride : j - radius, width);
    const int iy = Vertical ? spatial_index(y, j / stride - radius, height) : y;
    tile[j]      = 0.5f * input[base + size_t(iy) * width + ix];
  }
  __syncthreads();
  const int col = x + (Vertical ? t % stride : t);
  const int row = y + (Vertical ? t / stride : 0);
  if (col >= width || row >= height)
    return;

  const int center = t + radius * stride;
  float     sum    = tile[center] * weights[radius];
  for (int k = 1; k <= radius; ++k)
    sum = fmaf(tile[center - k * stride] + tile[center + k * stride], weights[radius + k], sum);
  // A normalized blur of finite samples is bounded by FLT_MAX. Weight rounding can
  // push the scaled sum just beyond half that bound. Preserve nonfinite inputs.
  const float blurred =
      isfinite(sum) && fabsf(sum) > 0.5f * FLT_MAX ? copysignf(FLT_MAX, sum) : 2.f * sum;
  const size_t i = base + size_t(row) * width + col;
  if constexpr (Vertical)
    output[i] = image[i] - blurred;
  else
    temp[i] = blurred;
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

class SpatialCudaGraph {
public:
  SpatialCudaGraph() = default;
  ~SpatialCudaGraph() noexcept { reset(); }

  SpatialCudaGraph(const SpatialCudaGraph &)            = delete;
  SpatialCudaGraph &operator=(const SpatialCudaGraph &) = delete;

  [[nodiscard]] bool ready() const noexcept { return executable_ != nullptr; }
  [[nodiscard]] bool matches(const GraphAddresses &addresses) const noexcept {
    return ready() && addresses_ == addresses;
  }

  void launch(cudaStream_t stream) const { CUDA_CHECK(cudaGraphLaunch(executable_, stream)); }

  void update(const cudaKernelNodeParams &horizontal_params,
              const cudaKernelNodeParams &vertical_params, const GraphAddresses &addresses) {
    CUDA_CHECK(cudaGraphExecKernelNodeSetParams(executable_, horizontal_node_, &horizontal_params));
    CUDA_CHECK(cudaGraphExecKernelNodeSetParams(executable_, vertical_node_, &vertical_params));
    addresses_ = addresses;
  }

  template <typename Enqueue>
  void capture(cudaStream_t stream, const GraphAddresses &addresses, Enqueue &&enqueue) {
    cudaGraph_t     graph      = capture_graph(stream, std::forward<Enqueue>(enqueue));
    cudaGraphExec_t executable = nullptr;
    try {
      const auto nodes = find_kernel_nodes(graph);
      CUDA_CHECK(cudaGraphInstantiateWithFlags(&executable, graph, 0));
      reset();
      graph_           = graph;
      executable_      = executable;
      horizontal_node_ = nodes[0];
      vertical_node_   = nodes[1];
      addresses_       = addresses;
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
    horizontal_node_ = nullptr;
    vertical_node_   = nullptr;
    addresses_       = {};
  }

private:
  static std::array<cudaGraphNode_t, 2> find_kernel_nodes(cudaGraph_t graph) {
    size_t node_count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
    std::vector<cudaGraphNode_t> nodes(node_count);
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));

    cudaGraphNode_t horizontal = nullptr;
    cudaGraphNode_t vertical   = nullptr;
    for (const auto node : nodes) {
      cudaGraphNodeType type{};
      CUDA_CHECK(cudaGraphNodeGetType(node, &type));
      if (type != cudaGraphNodeTypeKernel) {
        continue;
      }
      cudaKernelNodeParams params{};
      CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));
      if (params.func == reinterpret_cast<void *>(gaussian_spatial_kernel<false>)) {
        horizontal = node;
      } else if (params.func == reinterpret_cast<void *>(gaussian_spatial_kernel<true>)) {
        vertical = node;
      }
    }
    if (horizontal == nullptr || vertical == nullptr) {
      throw std::runtime_error("Flatfield spatial graph is missing a kernel node");
    }
    return {horizontal, vertical};
  }

  cudaGraph_t     graph_           = nullptr;
  cudaGraphExec_t executable_      = nullptr;
  cudaGraphNode_t horizontal_node_ = nullptr;
  cudaGraphNode_t vertical_node_   = nullptr;
  GraphAddresses  addresses_       = {};
};

class FftCudaGraph {
public:
  explicit FftCudaGraph(GraphAddresses addresses) : addresses_(addresses) {}
  ~FftCudaGraph() noexcept {
    if (executable_ != nullptr) {
      CUDA_CHECK_NT(cudaGraphExecDestroy(executable_));
    }
  }

  FftCudaGraph(const FftCudaGraph &)            = delete;
  FftCudaGraph &operator=(const FftCudaGraph &) = delete;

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

class Flatfield : public holoflow::core::ISyncTask {
public:
  Flatfield(FlatfieldSettings settings, holoflow::core::TDesc idesc, size_t total, int height,
            int width, bool use_fft, cudaStream_t stream)
      : settings_(std::move(settings)), idesc_(std::move(idesc)), total_(total), height_(height),
        width_(width), use_fft_(use_fft), stream_(stream) {}

  bool supports_cuda_graph() const noexcept override { return true; }

  bool live() const noexcept { return geometry_.has_value(); }

  size_t cuda_graph_mode_count() const noexcept override {
    return live() && height_ > 1 && width_ > 1 ? 2 : 1;
  }
  size_t cuda_graph_mode() const noexcept override {
    return cuda_graph_mode_count() == 2 && use_fft_ ? 1 : 0;
  }

  void record_cuda_graph(holoflow::core::CudaGraphCtx &ctx) override {
    std::atomic<bool>       cancelled{false};
    holoflow::core::SyncCtx execution{ctx.inputs, ctx.outputs, &cancelled, nullptr, nullptr};
    // Capture each topology without changing the mode selected for ordinary execution.
    (void)enqueue(execution, cuda_graph_mode_count() == 2 ? ctx.mode == 1 : use_fft_);
  }

  holoflow::core::OpResult execute(holoflow::core::SyncCtx &ctx) override {
    // A live fallback must not build a second, task-local graph cache on a slider move.
    if (live() || stream_ == nullptr)
      return enqueue(ctx);
    const GraphAddresses addresses{ctx.inputs[0].data(), ctx.outputs[0].data()};

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream_, &capture_status));
    if (capture_status != cudaStreamCaptureStatusNone) {
      return enqueue(ctx);
    }

    return use_fft_ ? execute_fft(ctx, addresses) : execute_spatial(ctx, addresses);
  }

  void update_stream(cudaStream_t stream) {
    if (stream_ == stream) {
      return;
    }
    graph_capture_enabled_ = true;
    stream_                = stream;
    if (fwd_plan_) {
      CUFFT_CHECK(cufftSetStream(fwd_plan_->get(), stream_));
      CUFFT_CHECK(cufftSetStream(inv_plan_->get(), stream_));
    }
  }

  void set_spatial_data(DevPtr<SpatialFilterInfo> &&d_filter_info, DevPtr<float> &&d_kernel_y,
                        size_t kernel_y_capacity, DevPtr<float> &&d_kernel_x,
                        size_t kernel_x_capacity, DevPtr<float> &&d_temp) {
    d_spatial_filter_info_ = std::move(d_filter_info);
    d_kernel_y_            = std::move(d_kernel_y);
    d_kernel_x_            = std::move(d_kernel_x);
    kernel_y_capacity_     = kernel_y_capacity;
    kernel_x_capacity_     = kernel_x_capacity;
    d_temp_                = std::move(d_temp);
  }

  void set_fft_data(curaii::CufftHandle &&fwd_plan, curaii::CufftHandle &&inv_plan,
                    DevPtr<cuFloatComplex> &&d_spectrum, DevPtr<FftCallerInfo> &&d_caller_info,
                    std::vector<char> &&highpass_lto) {
    fwd_plan_.emplace(std::move(fwd_plan));
    inv_plan_.emplace(std::move(inv_plan));
    d_spectrum_        = std::move(d_spectrum);
    d_fft_caller_info_ = std::move(d_caller_info);
    highpass_lto_      = std::move(highpass_lto);
  }

  void set_geometry(FocusGeometry geometry) { geometry_ = geometry; }

  void prepare_parameters(holoflow::core::SyncCtx &ctx) override {
    const auto next = geometry_->at(detail::distance(ctx.inputs[1]));
    if (next == settings_)
      return;
    use_fft_ = should_use_fft_flatfield(height_, width_, gaussian_kernel_size(next.sigma_y),
                                        gaussian_kernel_size(next.sigma_x));
    update_settings(next, stream_);
  }

  void update_settings(const FlatfieldSettings &settings, cudaStream_t stream) {
    update_stream(stream);

    if (use_fft_) {
      const auto info = make_fft_caller_info(settings);
      CUDA_CHECK(cudaMemcpyAsync(d_fft_caller_info_.get(), &info, sizeof(info),
                                 cudaMemcpyHostToDevice, stream_));
    } else {
      update_spatial_settings(settings);
    }

    settings_ = settings;
  }

  const FlatfieldSettings     &settings() const { return settings_; }
  const holoflow::core::TDesc &idesc() const { return idesc_; }
  bool                         uses_fft() const { return use_fft_; }

private:
  // The FFT graph's opaque cuFFT nodes embed buffer addresses, so cache the finite set of rotating
  // pipeline buffers instead of attempting node-parameter updates.
  std::optional<FocusGeometry> geometry_;
  static constexpr size_t      fft_graph_cache_capacity = 128;

  void update_spatial_settings(const FlatfieldSettings &settings) {
    const auto kernel_y = make_gaussian_kernel(settings.sigma_y);
    const auto kernel_x = make_gaussian_kernel(settings.sigma_x);

    if (kernel_y.size() > kernel_y_capacity_) {
      const size_t new_capacity = std::max(kernel_y.size(), kernel_y_capacity_ * 2);
      d_kernel_y_               = curaii::make_unique_device_ptr<float>(new_capacity);
      kernel_y_capacity_        = new_capacity;
    }
    if (kernel_x.size() > kernel_x_capacity_) {
      const size_t new_capacity = std::max(kernel_x.size(), kernel_x_capacity_ * 2);
      d_kernel_x_               = curaii::make_unique_device_ptr<float>(new_capacity);
      kernel_x_capacity_        = new_capacity;
    }

    CUDA_CHECK(cudaMemcpyAsync(d_kernel_y_.get(), kernel_y.data(), kernel_y.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_kernel_x_.get(), kernel_x.data(), kernel_x.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream_));

    const auto info = make_spatial_filter_info(d_kernel_y_.get(), d_kernel_x_.get(),
                                               static_cast<int>(kernel_y.size() / 2),
                                               static_cast<int>(kernel_x.size() / 2));
    CUDA_CHECK(cudaMemcpyAsync(d_spatial_filter_info_.get(), &info, sizeof(info),
                               cudaMemcpyHostToDevice, stream_));
  }

  holoflow::core::OpResult enqueue(holoflow::core::SyncCtx &ctx) { return enqueue(ctx, use_fft_); }

  holoflow::core::OpResult enqueue(holoflow::core::SyncCtx &ctx, bool fft) {
    auto *idata = reinterpret_cast<float *>(ctx.inputs[0].data());
    auto *odata = reinterpret_cast<float *>(ctx.outputs[0].data());

    if (fft) {
      CUFFT_CHECK(cufftXtExec(fwd_plan_->get(), idata, d_spectrum_.get(), CUFFT_FORWARD));
      CUFFT_CHECK(cufftXtExec(inv_plan_->get(), d_spectrum_.get(), odata, CUFFT_INVERSE));
      return holoflow::core::OpResult::Ok;
    }

    const auto horizontal = spatial_grid(false, total_, height_, width_);
    const auto vertical   = spatial_grid(true, total_, height_, width_);
    gaussian_spatial_kernel<false><<<horizontal, kSpatialThreads, 0, stream_>>>(
        idata, d_temp_.get(), odata, d_spatial_filter_info_.get(), total_, height_, width_);
    gaussian_spatial_kernel<true><<<vertical, kSpatialThreads, 0, stream_>>>(
        idata, d_temp_.get(), odata, d_spatial_filter_info_.get(), total_, height_, width_);

    CUDA_CHECK(cudaGetLastError());
    return holoflow::core::OpResult::Ok;
  }

  holoflow::core::OpResult execute_spatial(holoflow::core::SyncCtx &ctx,
                                           const GraphAddresses    &addresses) {
    if (spatial_graph_.ready()) {
      if (!spatial_graph_.matches(addresses)) {
        try {
          update_spatial_graph(ctx, addresses);
        } catch (const std::exception &error) {
          logger()->warn("[Flatfield] CUDA Graph parameter update failed; recapturing: {}",
                         error.what());
          spatial_graph_.reset();
        }
      }
      if (spatial_graph_.ready()) {
        spatial_graph_.launch(stream_);
        return holoflow::core::OpResult::Ok;
      }
    }

    const auto result = enqueue(ctx);
    if (result == holoflow::core::OpResult::Ok && graph_capture_enabled_) {
      try {
        spatial_graph_.capture(stream_, addresses, [&]() { (void)enqueue(ctx); });
      } catch (const std::exception &error) {
        graph_capture_enabled_ = false;
        logger()->warn("[Flatfield] CUDA Graph capture disabled: {}", error.what());
      }
    }
    return result;
  }

  holoflow::core::OpResult execute_fft(holoflow::core::SyncCtx &ctx,
                                       const GraphAddresses    &addresses) {
    const auto graph = std::find_if(
        fft_graphs_.begin(), fft_graphs_.end(),
        [&addresses](const FftCudaGraph &candidate) { return candidate.matches(addresses); });
    if (graph != fft_graphs_.end()) {
      graph->launch(stream_);
      fft_graphs_.splice(fft_graphs_.begin(), fft_graphs_, graph);
      return holoflow::core::OpResult::Ok;
    }

    const auto result = enqueue(ctx);
    if (result != holoflow::core::OpResult::Ok || !graph_capture_enabled_) {
      return result;
    }

    fft_graphs_.emplace_front(addresses);
    try {
      fft_graphs_.front().capture(stream_, [&]() { (void)enqueue(ctx); });
      if (fft_graphs_.size() > fft_graph_cache_capacity) {
        fft_graphs_.pop_back();
      }
    } catch (const std::exception &error) {
      fft_graphs_.pop_front();
      graph_capture_enabled_ = false;
      logger()->warn("[Flatfield] CUDA Graph capture disabled: {}", error.what());
    }
    return result;
  }

  void update_spatial_graph(holoflow::core::SyncCtx &ctx, const GraphAddresses &addresses) {
    auto *idata       = reinterpret_cast<const float *>(ctx.inputs[0].data());
    auto *odata       = reinterpret_cast<float *>(ctx.outputs[0].data());
    auto *temp        = d_temp_.get();
    auto *filter_info = d_spatial_filter_info_.get();

    void *args[] = {&idata, &temp, &odata, &filter_info, &total_, &height_, &width_};
    const cudaKernelNodeParams horizontal_params{
        .func           = reinterpret_cast<void *>(gaussian_spatial_kernel<false>),
        .gridDim        = spatial_grid(false, total_, height_, width_),
        .blockDim       = {kSpatialThreads, 1, 1},
        .sharedMemBytes = 0,
        .kernelParams   = args,
        .extra          = nullptr,
    };
    auto vertical_params    = horizontal_params;
    vertical_params.func    = reinterpret_cast<void *>(gaussian_spatial_kernel<true>);
    vertical_params.gridDim = spatial_grid(true, total_, height_, width_);
    spatial_graph_.update(horizontal_params, vertical_params, addresses);
  }
  FlatfieldSettings                  settings_;
  holoflow::core::TDesc              idesc_;
  size_t                             total_;
  int                                height_;
  int                                width_;
  bool                               use_fft_;
  DevPtr<SpatialFilterInfo>          d_spatial_filter_info_;
  DevPtr<float>                      d_kernel_y_;
  DevPtr<float>                      d_kernel_x_;
  size_t                             kernel_y_capacity_ = 0;
  size_t                             kernel_x_capacity_ = 0;
  DevPtr<float>                      d_temp_;
  std::optional<curaii::CufftHandle> fwd_plan_;
  std::optional<curaii::CufftHandle> inv_plan_;
  DevPtr<cuFloatComplex>             d_spectrum_;
  DevPtr<FftCallerInfo>              d_fft_caller_info_;
  std::vector<char>                  highpass_lto_;
  cudaStream_t                       stream_;
  bool                               graph_capture_enabled_ = true;
  SpatialCudaGraph                   spatial_graph_;
  std::list<FftCudaGraph>            fft_graphs_;
};

} // namespace

// -------------------------------------------------------------------------------------------------
// FlatfieldFactory
// -------------------------------------------------------------------------------------------------

holoflow::core::InferResult
FlatfieldFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                        const nlohmann::json                  &jsettings) const {
  if (input_descs.size() == 2) {
    auto result = infer(input_descs.first(1), jsettings);
    detail::bind_distance(result, input_descs[1]);
    const auto  geometry        = focus_geometry(jsettings);
    const auto &shape           = input_descs.front().shape;
    const bool  one_dimensional = shape[shape.size() - 2] == 1 || shape.back() == 1;
    result.validate_parameter   = [geometry, one_dimensional](float z) {
      auto            next      = geometry.at(z);
      constexpr float max_sigma = static_cast<float>(INT_MAX / 8);
      for (float sigma : {next.sigma_y, next.sigma_x})
        if (!(sigma > 0 && sigma < max_sigma))
          throw std::invalid_argument("Invalid distance for flatfield");
      if (one_dimensional &&
          gaussian_kernel_size(std::max(next.sigma_y, next.sigma_x)) > kMinFftKernelSize)
        throw std::out_of_range("Focus change exceeds the 1D spatial filter capacity");
    };
    return result;
  }
  const auto settings = jsettings.get<FlatfieldSettings>();

  check(input_descs.size() == 1, "expected exactly one input");
  const auto &idesc = input_descs[0];
  check(idesc.rank() >= 2, "input must be a tensor of rank 2 or higher");
  check(idesc.dtype == holoflow::core::DType::F32, "input must be float32");
  check(idesc.mem_loc == holoflow::core::MemLoc::Device, "input must be in device memory");
  check(is_c_contiguous(idesc), "input must be C-contiguous");
  check(idesc.num_elements() > 0, "input must not be empty");
  check(settings.sigma_y > 0.0f, "sigma_y must be positive");
  check(settings.sigma_x > 0.0f, "sigma_x must be positive");

  return holoflow::core::InferResult{
      .input_descs   = {idesc},
      .output_descs  = {idesc},
      .in_place      = {},
      .owned_inputs  = {false},
      .owned_outputs = {false},
      .kind          = holoflow::core::TaskKind::Sync,
  };
}

std::unique_ptr<holoflow::core::ISyncTask>
FlatfieldFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                         const nlohmann::json                  &jsettings,
                         const holoflow::core::SyncCreateCtx   &ctx) const {
  (void)this->infer(input_descs, jsettings);
  const auto  settings = jsettings.get<FlatfieldSettings>();
  const auto &idesc    = input_descs[0];
  const auto  rank     = idesc.rank();

  const int    height        = static_cast<int>(idesc.shape[rank - 2]);
  const int    width         = static_cast<int>(idesc.shape[rank - 1]);
  const size_t kernel_y_size = gaussian_kernel_size(settings.sigma_y);
  const size_t kernel_x_size = gaussian_kernel_size(settings.sigma_x);

  int batch = 1;
  for (size_t i = 0; i + 2 < rank; ++i) {
    batch *= static_cast<int>(idesc.shape[i]);
  }

  const bool use_fft = should_use_fft_flatfield(height, width, kernel_y_size, kernel_x_size);
  auto task = std::make_unique<Flatfield>(settings, idesc, idesc.num_elements(), height, width,
                                          use_fft, ctx.stream);

  if (input_descs.size() == 2)
    task->set_geometry(focus_geometry(jsettings));
  const bool dual_mode = task->cuda_graph_mode_count() == 2;
  if (use_fft || dual_mode) {
    const int filter_width = width / 2 + 1;
    auto      highpass_lto = highpass_callback_lto(width, height);
    auto      d_spectrum   = curaii::make_unique_device_ptr<cuFloatComplex>(
        static_cast<size_t>(batch) * static_cast<size_t>(height) *
        static_cast<size_t>(filter_width));

    constexpr int rank_2d           = 2;
    long long int n[2]              = {height, width};
    long long int inembed[2]        = {height, width};
    long long int spectrum_embed[2] = {height, filter_width};
    constexpr int istride           = 1;
    const int     idist             = height * width;
    constexpr int ostride           = 1;
    const int     spectrum_dist     = height * filter_width;
    const int     batch_count       = batch;
    size_t        work_size         = 0;

    auto caller_info   = make_fft_caller_info(settings);
    auto d_caller_info = curaii::make_unique_device_ptr<FftCallerInfo>(1);
    CUDA_CHECK(cudaMemcpyAsync(d_caller_info.get(), &caller_info, sizeof(caller_info),
                               cudaMemcpyHostToDevice, ctx.stream));

    curaii::CufftHandle fwd_plan;
    curaii::CufftHandle inv_plan;
    CUFFT_CHECK(cufftSetStream(fwd_plan.get(), ctx.stream));
    CUFFT_CHECK(cufftXtMakePlanMany(fwd_plan.get(), rank_2d, n, inembed, istride, idist, CUDA_R_32F,
                                    spectrum_embed, ostride, spectrum_dist, CUDA_C_32F, batch_count,
                                    &work_size, CUDA_C_32F));
    configure_callback_plan(inv_plan, ctx.stream, {&highpass_lto}, [&] {
      auto *d_caller_info_ptr = reinterpret_cast<void *>(d_caller_info.get());
      CUFFT_CHECK(cufftXtSetJITCallback(inv_plan.get(), "flatfield_highpass_callback",
                                        highpass_lto.data(), highpass_lto.size(),
                                        CUFFT_CB_LD_COMPLEX, &d_caller_info_ptr));
      CUFFT_CHECK(cufftXtMakePlanMany(inv_plan.get(), rank_2d, n, spectrum_embed, istride,
                                      spectrum_dist, CUDA_C_32F, inembed, ostride, idist,
                                      CUDA_R_32F, batch_count, &work_size, CUDA_C_32F));
    });

    task->set_fft_data(std::move(fwd_plan), std::move(inv_plan), std::move(d_spectrum),
                       std::move(d_caller_info), highpass_lto.take());
    if (!dual_mode)
      return task;
  }

  // An initially inactive spatial branch needs valid bindings for capture. Its first
  // selection uploads the real coefficients before launch, regardless of the initial FFT sigma.
  const auto kernel_y = use_fft ? std::vector<float>{1.F} : make_gaussian_kernel(settings.sigma_y);
  const auto kernel_x = use_fft ? std::vector<float>{1.F} : make_gaussian_kernel(settings.sigma_x);

  // Reserve enough room for every normal 2-D spatial kernel so sigma changes do not usually
  // require a device allocation. Degenerate 1-D inputs can grow beyond this and are handled by
  // update_spatial_settings().
  const size_t kernel_y_capacity = std::max(kernel_y.size(), kMinFftKernelSize);
  const size_t kernel_x_capacity = std::max(kernel_x.size(), kMinFftKernelSize);
  auto         d_kernel_y        = curaii::make_unique_device_ptr<float>(kernel_y_capacity);
  auto         d_kernel_x        = curaii::make_unique_device_ptr<float>(kernel_x_capacity);
  CUDA_CHECK(cudaMemcpyAsync(d_kernel_y.get(), kernel_y.data(), kernel_y.size() * sizeof(float),
                             cudaMemcpyHostToDevice, ctx.stream));
  CUDA_CHECK(cudaMemcpyAsync(d_kernel_x.get(), kernel_x.data(), kernel_x.size() * sizeof(float),
                             cudaMemcpyHostToDevice, ctx.stream));

  const auto spatial_info   = make_spatial_filter_info(d_kernel_y.get(), d_kernel_x.get(),
                                                       static_cast<int>(kernel_y.size() / 2),
                                                       static_cast<int>(kernel_x.size() / 2));
  auto       d_spatial_info = curaii::make_unique_device_ptr<SpatialFilterInfo>(1);
  CUDA_CHECK(cudaMemcpyAsync(d_spatial_info.get(), &spatial_info, sizeof(spatial_info),
                             cudaMemcpyHostToDevice, ctx.stream));
  auto d_temp = curaii::make_unique_device_ptr<float>(idesc.num_elements());

  task->set_spatial_data(std::move(d_spatial_info), std::move(d_kernel_y), kernel_y_capacity,
                         std::move(d_kernel_x), kernel_x_capacity, std::move(d_temp));
  return task;
}

std::unique_ptr<holoflow::core::ISyncTask>
FlatfieldFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
                         std::span<const holoflow::core::TDesc>     input_descs,
                         const nlohmann::json                      &jsettings,
                         const holoflow::core::SyncCreateCtx       &ctx) const {
  holoflow::core::ExecutionUpdateGuard update_guard(ctx.execution_invalidation);
  (void)this->infer(input_descs, jsettings);

  auto *old_flatfield = dynamic_cast<Flatfield *>(old_task.get());
  if (!old_flatfield || old_flatfield->live() || input_descs.size() == 2) {
    // Switching between fixed and live configurations changes the capture domain.
    ctx.invalidate_execution();
    return create(input_descs, jsettings, ctx);
  }

  const auto &new_idesc = input_descs[0];
  const auto &old_idesc = old_flatfield->idesc();
  const auto  settings  = jsettings.get<FlatfieldSettings>();
  const bool  same_desc =
      new_idesc.shape == old_idesc.shape && new_idesc.strides == old_idesc.strides &&
      new_idesc.dtype == old_idesc.dtype && new_idesc.mem_loc == old_idesc.mem_loc;

  if (!same_desc) {
    logger()->debug(
        "[FlatfieldFactory::update] tensor descriptor changed; creating new Flatfield task");
    ctx.invalidate_execution();
    return create(input_descs, jsettings, ctx);
  }

  if (settings == old_flatfield->settings()) {
    logger()->debug("[FlatfieldFactory::update] reusing existing Flatfield task");
    old_flatfield->update_stream(ctx.stream);
    return old_task;
  }

  const auto rank   = new_idesc.rank();
  const int  height = static_cast<int>(new_idesc.shape[rank - 2]);
  const int  width  = static_cast<int>(new_idesc.shape[rank - 1]);
  const bool new_use_fft =
      should_use_fft_flatfield(height, width, gaussian_kernel_size(settings.sigma_y),
                               gaussian_kernel_size(settings.sigma_x));

  if (new_use_fft != old_flatfield->uses_fft()) {
    logger()->debug(
        "[FlatfieldFactory::update] sigma change switches spatial/FFT implementation; creating new "
        "Flatfield task");
    ctx.invalidate_execution();
    return create(input_descs, jsettings, ctx);
  }

  logger()->debug("[FlatfieldFactory::update] updating sigma without rebuilding Flatfield task");
  old_flatfield->update_settings(settings, ctx.stream);
  return old_task;
}

// -------------------------------------------------------------------------------------------------
// Fused spatial flat-field correction
// -------------------------------------------------------------------------------------------------

namespace {
using namespace holoflow::core;

template <bool Vertical>
__global__ void fused_spatial_pass(const float *image, const float *input, const float *weights,
                                   float *output, size_t count, size_t height, size_t width,
                                   int64_t radius) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count)
    return;

  const size_t stride = Vertical ? width : 1;
  const auto   length = static_cast<int64_t>(Vertical ? height : width);
  const auto   coord  = static_cast<int64_t>(
      (static_cast<unsigned>(idx) / static_cast<unsigned>(stride)) % static_cast<unsigned>(length));
  const size_t base = idx - static_cast<size_t>(coord) * stride;
  float        sum  = 0.0f;
  for (int64_t tap = -radius; tap <= radius; ++tap) {
    const int64_t sample  = coord + tap;
    const auto    clamped = sample < 0 ? 0 : sample >= length ? length - 1 : sample;
    // The decomposed Multiply rounds before Sum reads each product.
    const float product =
        __fmul_rn(input[base + static_cast<size_t>(clamped) * stride], weights[tap + radius]);
    sum = __fadd_rn(sum, product);
  }
  output[idx] = Vertical ? __fsub_rn(image[idx], sum) : sum;
}

class FusedSpatialFlatfield final : public ISyncTask {
public:
  FusedSpatialFlatfield(const TDesc &image, cudaStream_t stream)
      : temporary_(curaii::make_unique_device_ptr<float>(image.num_elements())), stream_(stream) {}

  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(CudaGraphCtx &ctx) override {
    SyncCtx call{ctx.inputs, ctx.outputs, nullptr, nullptr, nullptr};
    (void)execute(call);
  }

  OpResult execute(SyncCtx &ctx) override {
    const auto        &desc   = ctx.inputs[0].desc;
    const size_t       height = desc.shape[desc.rank() - 2], width = desc.shape.back();
    const size_t       count = desc.num_elements();
    constexpr unsigned block = 256;
    const auto         grid  = static_cast<unsigned>((count - 1) / block + 1);
    const auto        *image = reinterpret_cast<const float *>(ctx.inputs[0].data());
    const auto        *wx    = reinterpret_cast<const float *>(ctx.inputs[1].data());
    const auto        *wy    = reinterpret_cast<const float *>(ctx.inputs[2].data());
    auto              *out   = reinterpret_cast<float *>(ctx.outputs[0].data());
    fused_spatial_pass<false><<<grid, block, 0, stream_>>>(
        image, image, wx, temporary_.get(), count, height, width, ctx.inputs[1].desc.shape[0] / 2);
    fused_spatial_pass<true><<<grid, block, 0, stream_>>>(
        image, temporary_.get(), wy, out, count, height, width, ctx.inputs[2].desc.shape[0] / 2);
    CUDA_CHECK(cudaGetLastError());
    return OpResult::Ok;
  }

private:
  DevPtr<float> temporary_;
  cudaStream_t  stream_;
};
} // namespace

holoflow::core::InferResult FusedSpatialFlatfieldFactory::infer(std::span<const TDesc> inputs,
                                                                const nlohmann::json &) const {
  check(inputs.size() == 3, "spatial fusion requires an image and two weight vectors");
  for (const auto &input : inputs)
    check(input.dtype == DType::F32 && input.mem_loc == MemLoc::Device &&
              input.num_elements() > 0 && is_c_contiguous(input),
          "spatial fusion requires nonempty compact device FP32 inputs");
  const auto &image = inputs[0];
  check(image.rank() >= 2 && image.num_elements() <= INT_MAX, "invalid spatial image dimensions");
  for (const auto &weights : inputs.subspan(1))
    check(weights.rank() == 1 && weights.shape[0] % 2 == 1, "expected an odd-length weight vector");
  return {{inputs.begin(), inputs.end()},
          {TDesc(image.shape, image.dtype, image.mem_loc)},
          {},
          {false, false, false},
          {false},
          TaskKind::Sync};
}

std::unique_ptr<holoflow::core::ISyncTask>
FusedSpatialFlatfieldFactory::create(std::span<const TDesc> inputs, const nlohmann::json &settings,
                                     const SyncCreateCtx &ctx) const {
  (void)infer(inputs, settings);
  return std::make_unique<FusedSpatialFlatfield>(inputs[0], ctx.stream);
}

} // namespace holotask::syncs
