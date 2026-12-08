// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "holonp/window_ops.hh"

#include <array>
#include <climits>
#include <cuComplex.h>
#include <limits>
#include <math_constants.h>
#include <stdexcept>

#include "curaii/cuda.hh"

namespace holonp {
namespace {
using namespace holoflow::core;
constexpr size_t max_rank = 16;
using Width               = std::array<int64_t, 2>;

void check(bool valid, const char *message) {
  if (!valid)
    throw std::invalid_argument(message);
}

struct PadLayout {
  size_t rank;
  size_t shape[max_rank];
  size_t strides[max_rank];
  size_t padded[max_rank];
  size_t before[max_rank];
};

enum class PadMode { Edge, Constant, Reflect, Symmetric, Wrap };

PadMode pad_mode(const nlohmann::json &settings) {
  const auto mode = settings.at("mode").get<std::string>();
  if (mode == "edge")
    return PadMode::Edge;
  if (mode == "constant")
    return PadMode::Constant;
  if (mode == "reflect")
    return PadMode::Reflect;
  if (mode == "symmetric")
    return PadMode::Symmetric;
  if (mode == "wrap")
    return PadMode::Wrap;
  throw std::invalid_argument("Unsupported Pad mode");
}

__device__ int64_t boundary_index(int64_t index, int64_t size, PadMode mode) {
  if (index >= 0 && index < size)
    return index;
  if (mode == PadMode::Constant)
    return -1;
  if (mode == PadMode::Edge || size == 1)
    return index < 0 ? 0 : size - 1;
  const auto period = mode == PadMode::Wrap      ? size
                      : mode == PadMode::Reflect ? 2 * (size - 1)
                                                 : 2 * size;
  index %= period;
  if (index < 0)
    index += period;
  return index < size ? index : period - index - (mode == PadMode::Symmetric ? 1 : 0);
}

template <typename T>
__global__ void pad(const T *input, T *output, size_t count, PadLayout layout, PadMode mode,
                    T fill) {
  const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  size_t remaining = index;
  size_t source    = 0;
  for (size_t i = layout.rank; i-- > 0;) {
    const size_t coord = remaining % layout.padded[i];
    remaining /= layout.padded[i];
    const auto shifted =
        boundary_index(static_cast<int64_t>(coord) - static_cast<int64_t>(layout.before[i]),
                       layout.shape[i], mode);
    if (shifted < 0) {
      output[index] = fill;
      return;
    }
    source += static_cast<size_t>(shifted) * layout.strides[i];
  }
  output[index] = input[source];
}

class Pad final : public ISyncTask {
public:
  Pad(PadLayout layout, PadMode mode, float fill, cudaStream_t stream)
      : layout_(layout), mode_(mode), fill_(fill), stream_(stream) {}
  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(CudaGraphCtx &ctx) override {
    SyncCtx call{ctx.inputs, ctx.outputs, nullptr, nullptr, nullptr};
    (void)execute(call);
  }
  OpResult execute(SyncCtx &ctx) override {
    const size_t count = ctx.outputs[0].desc.num_elements();
    if (ctx.inputs[0].desc.dtype == DType::CF32)
      launch(ctx, count, make_cuComplex(fill_, 0));
    else
      launch(ctx, count, fill_);
    CUDA_CHECK(cudaGetLastError());
    return OpResult::Ok;
  }

private:
  template <typename T> void launch(SyncCtx &ctx, size_t count, T fill) {
    pad<<<static_cast<unsigned>((count - 1) / 256 + 1), 256, 0, stream_>>>(
        reinterpret_cast<const T *>(ctx.inputs[0].data()),
        reinterpret_cast<T *>(ctx.outputs[0].data()), count, layout_, mode_, fill);
  }
  PadLayout    layout_;
  PadMode      mode_;
  float        fill_;
  cudaStream_t stream_;
};

class WindowView final : public ISyncTask {
public:
  bool     supports_cuda_graph() const noexcept override { return true; }
  void     record_cuda_graph(CudaGraphCtx &) override {}
  OpResult execute(SyncCtx &) override { return OpResult::Ok; }
};

struct CorrelationLayout {
  size_t  axis;
  size_t  axis_size;
  size_t  inner;
  int64_t start;
  int     count;
  PadMode mode;
  float   cval;
};

template <bool Normalize>
__global__ void correlate(const float *input, float *output, size_t count, const float *weights,
                          CorrelationLayout layout, const float *numerator) {
  const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  const auto coord  = static_cast<int64_t>(index / layout.inner % layout.axis_size);
  const auto base   = index - coord * layout.inner;
  float      result = 0;
  const auto start  = coord + layout.start;
  if (start >= 0 && start + layout.count <= static_cast<int64_t>(layout.axis_size)) {
    for (int i = 0; i < layout.count; ++i)
      result = fmaf(weights[i], input[base + (start + i) * layout.inner], result);
  } else {
    for (int i = 0; i < layout.count; ++i) {
      const auto pos = boundary_index(start + i, layout.axis_size, layout.mode);
      result = fmaf(weights[i], pos < 0 ? layout.cval : input[base + pos * layout.inner], result);
    }
  }
  if constexpr (Normalize)
    output[index] = result > 0.0f ? numerator[index] / result : 0.0f;
  else
    output[index] = result;
}

class Correlate1d final : public ISyncTask {
public:
  Correlate1d(CorrelationLayout layout, const std::vector<float> &weights, cudaStream_t stream)
      : layout_(layout), stream_(stream) {
    if (!weights.empty()) {
      weights_ = curaii::make_unique_device_ptr<float>(weights.size());
      CUDA_CHECK(cudaMemcpy(weights_.get(), weights.data(), weights.size() * sizeof(float),
                            cudaMemcpyHostToDevice));
    }
  }
  bool     supports_cuda_graph() const noexcept override { return true; }
  void     record_cuda_graph(CudaGraphCtx &ctx) override { launch(ctx.inputs, ctx.outputs[0]); }
  OpResult execute(SyncCtx &ctx) override {
    launch(ctx.inputs, ctx.outputs[0]);
    return OpResult::Ok;
  }

private:
  void launch(std::span<TView> inputs, TView &output) {
    const auto  count = output.desc.num_elements();
    const auto *weights =
        weights_ ? weights_.get() : reinterpret_cast<const float *>(inputs[1].data());
    const auto *input  = reinterpret_cast<const float *>(inputs[0].data());
    auto       *result = reinterpret_cast<float *>(output.data());
    const auto  grid   = static_cast<unsigned>((count - 1) / 256 + 1);
    if (inputs.size() == 3)
      correlate<true><<<grid, 256, 0, stream_>>>(input, result, count, weights, layout_,
                                                 reinterpret_cast<const float *>(inputs[2].data()));
    else
      correlate<false><<<grid, 256, 0, stream_>>>(input, result, count, weights, layout_, nullptr);
    CUDA_CHECK(cudaGetLastError());
  }
  CorrelationLayout                layout_;
  curaii::unique_device_ptr<float> weights_;
  cudaStream_t                     stream_;
};

CorrelationLayout correlation_layout(std::span<const TDesc> inputs,
                                     const nlohmann::json  &settings) {
  const auto &x    = inputs[0];
  const auto  rank = static_cast<int64_t>(x.rank());
  auto        axis = settings.at("axis").get<int64_t>();
  if (axis < 0)
    axis += rank;
  size_t weight_count;
  if (inputs.size() >= 2) {
    const auto &weights = inputs[1];
    check(!settings.contains("weights"),
          "Specify correlation weights as one tensor or a settings array");
    const TDesc compact(weights.shape, DType::F32, MemLoc::Device);
    check(weights.rank() == 1 && weights.dtype == compact.dtype &&
              weights.mem_loc == compact.mem_loc && weights.strides == compact.strides,
          "Correlate1d requires a contiguous 1-D device float32 weight tensor");
    weight_count = weights.shape[0];
  } else {
    const auto &weights = settings.at("weights");
    check(weights.is_array(), "Correlate1d requires a weight array");
    weight_count = weights.size();
  }
  check(weight_count && weight_count <= std::numeric_limits<int>::max(),
        "Correlate1d weight count is out of range");
  const auto origin = settings.value("origin", int64_t{0});
  const auto count  = static_cast<int>(weight_count);
  check(axis >= 0 && axis < rank && origin >= -(count / 2) && origin <= (count - 1) / 2,
        "Correlate1d axis or origin out of range");
  return {static_cast<size_t>(axis),   x.shape[axis], x.strides[axis] / sizeof(float),
          -count / 2 - origin,         count,         pad_mode(settings),
          settings.value("cval", 0.0f)};
}

__global__ void hold_first(const uint32_t *input, uint32_t *output, uint32_t *state,
                           const int *ready, size_t count) {
  size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  if (!*ready)
    state[index] = input[index];
  output[index] = state[index];
}

class HoldFirst final : public ISyncTask {
public:
  HoldFirst(const TDesc &x, cudaStream_t stream)
      : words_(x.num_bytes() / sizeof(uint32_t)), stream_(stream),
        state_(curaii::make_unique_device_ptr<uint32_t>(words_)),
        ready_(curaii::make_unique_device_ptr<int>(1)) {
    CUDA_CHECK(cudaMemsetAsync(ready_.get(), 0, sizeof(int), stream_));
  }
  bool     supports_cuda_graph() const noexcept override { return true; }
  void     record_cuda_graph(CudaGraphCtx &ctx) override { launch(ctx.inputs[0], ctx.outputs[0]); }
  OpResult execute(SyncCtx &ctx) override {
    launch(ctx.inputs[0], ctx.outputs[0]);
    return OpResult::Ok;
  }

private:
  void launch(TView &input, TView &output) {
    hold_first<<<static_cast<unsigned>((words_ - 1) / 256 + 1), 256, 0, stream_>>>(
        reinterpret_cast<const uint32_t *>(input.data()),
        reinterpret_cast<uint32_t *>(output.data()), state_.get(), ready_.get(), words_);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemsetAsync(ready_.get(), 1, sizeof(int), stream_));
  }
  size_t                              words_;
  cudaStream_t                        stream_;
  curaii::unique_device_ptr<uint32_t> state_;
  curaii::unique_device_ptr<int>      ready_;
};

constexpr int peak_block_size = 256;
struct Peak {
  float value;
  int   index;
};

__device__ Peak best_peak(Peak a, Peak b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ Peak reduce_peaks(Peak peak) {
  __shared__ Peak peaks[peak_block_size];
  const auto      lane = threadIdx.x;
  peaks[lane]          = peak;
  __syncthreads();
  for (int offset = peak_block_size / 2; offset; offset /= 2) {
    if (lane < static_cast<unsigned>(offset))
      peaks[lane] = best_peak(peaks[lane], peaks[lane + offset]);
    __syncthreads();
  }
  return peaks[0];
}

__global__ void block_peaks(const float *input, int count, Peak *output) {
  const auto index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const Peak empty{-CUDART_INF_F, INT_MAX};
  const auto peak = index < count && !isnan(input[index]) ? Peak{input[index], index} : empty;
  const auto best = reduce_peaks(peak);
  if (!threadIdx.x)
    output[blockIdx.x] = best;
}

__device__ float parabola_shift(float left, float center, float right) {
  const auto curvature = left + right - 2 * center;
  return fabsf(curvature) < 1e-12f ? 0.0f : 0.5f * (left - right) / curvature;
}

__global__ void finish_peak(const float *input, int height, int width, const Peak *blocks,
                            int count, bool subpixel, float *output) {
  Peak winner{-CUDART_INF_F, INT_MAX};
  for (int i = static_cast<int>(threadIdx.x); i < count; i += peak_block_size)
    winner = best_peak(winner, blocks[i]);
  winner = reduce_peaks(winner);
  if (threadIdx.x)
    return;
  if (winner.index == INT_MAX) {
    output[0] = output[1] = 0;
    return;
  }
  const int y  = winner.index / width;
  const int x  = winner.index % width;
  float     dy = static_cast<float>(y > height / 2 ? y - height : y);
  float     dx = static_cast<float>(x > width / 2 ? x - width : x);
  if (subpixel) {
    const int up    = y ? y - 1 : height - 1;
    const int down  = y + 1 == height ? 0 : y + 1;
    const int left  = x ? x - 1 : width - 1;
    const int right = x + 1 == width ? 0 : x + 1;
    dy += parabola_shift(input[up * width + x], winner.value, input[down * width + x]);
    dx += parabola_shift(input[y * width + left], winner.value, input[y * width + right]);
  }
  output[0] = dy;
  output[1] = dx;
}

class CorrelationPeak final : public ISyncTask {
public:
  CorrelationPeak(const TDesc &x, bool subpixel, cudaStream_t stream)
      : height_(static_cast<int>(x.shape[0])), width_(static_cast<int>(x.shape[1])),
        blocks_((height_ * width_ - 1) / peak_block_size + 1), subpixel_(subpixel), stream_(stream),
        peaks_(curaii::make_unique_device_ptr<Peak>(blocks_)) {}
  bool     supports_cuda_graph() const noexcept override { return true; }
  void     record_cuda_graph(CudaGraphCtx &ctx) override { launch(ctx.inputs[0], ctx.outputs[0]); }
  OpResult execute(SyncCtx &ctx) override {
    launch(ctx.inputs[0], ctx.outputs[0]);
    return OpResult::Ok;
  }

private:
  void launch(TView &input, TView &output) {
    const auto *image = reinterpret_cast<const float *>(input.data());
    block_peaks<<<blocks_, peak_block_size, 0, stream_>>>(image, height_ * width_, peaks_.get());
    CUDA_CHECK(cudaGetLastError());
    finish_peak<<<1, peak_block_size, 0, stream_>>>(image, height_, width_, peaks_.get(), blocks_,
                                                    subpixel_,
                                                    reinterpret_cast<float *>(output.data()));
    CUDA_CHECK(cudaGetLastError());
  }
  int                             height_, width_, blocks_;
  bool                            subpixel_;
  cudaStream_t                    stream_;
  curaii::unique_device_ptr<Peak> peaks_;
};

__global__ void registration_phase_ramp(const float *shift, const float *fy, const float *fx,
                                        cuFloatComplex *out, size_t width, size_t count) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count)
    return;
  const float y     = __fmul_rn(shift[0], fy[idx / width]);
  const float x     = __fmul_rn(shift[1], fx[idx % width]);
  const float angle = (2.0f * CUDART_PI_F) * __fadd_rn(y, x);
  float       re, im;
  sincosf(angle, &im, &re);
  out[idx] = make_cuFloatComplex(re, im);
}

class RegistrationPhaseRamp final : public ISyncTask {
public:
  RegistrationPhaseRamp(size_t width, size_t count, cudaStream_t stream)
      : width_(width), count_(count), stream_(stream) {}

  OpResult execute(SyncCtx &ctx) override {
    enqueue(ctx.inputs, ctx.outputs[0]);
    return OpResult::Ok;
  }
  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(CudaGraphCtx &ctx) override { enqueue(ctx.inputs, ctx.outputs[0]); }

private:
  void enqueue(std::span<TView> inputs, TView &output) {
    constexpr size_t block = 256;
    const auto       grid  = static_cast<unsigned int>((count_ + block - 1) / block);
    registration_phase_ramp<<<grid, block, 0, stream_>>>(
        reinterpret_cast<const float *>(inputs[0].data()),
        reinterpret_cast<const float *>(inputs[1].data()),
        reinterpret_cast<const float *>(inputs[2].data()),
        reinterpret_cast<cuFloatComplex *>(output.data()), width_, count_);
    CUDA_CHECK(cudaGetLastError());
  }

  size_t       width_, count_;
  cudaStream_t stream_;
};
} // namespace

holoflow::core::InferResult PadFactory::infer(std::span<const TDesc> inputs,
                                              const nlohmann::json  &settings) const {
  check(inputs.size() == 1, "Pad requires one input");
  const auto &x      = inputs[0];
  const auto  widths = settings.at("pad_width").get<std::vector<Width>>();
  (void)pad_mode(settings);
  check(widths.size() == x.rank() && x.rank() <= max_rank && x.rank() > 0 && x.num_elements() &&
            (x.dtype == DType::F32 || x.dtype == DType::CF32) && x.mem_loc == MemLoc::Device,
        "Pad requires nonempty device float32 or complex64 input and widths for every axis");
  auto shape = x.shape;
  for (size_t i = 0; i < shape.size(); ++i) {
    for (const auto width : widths[i]) {
      check(width >= 0 &&
                static_cast<uint64_t>(width) <= std::numeric_limits<size_t>::max() - shape[i],
            "invalid padding width");
      shape[i] += static_cast<size_t>(width);
    }
    check(shape[i] <= static_cast<size_t>(std::numeric_limits<int64_t>::max() / 2) &&
              x.strides[i] % size_of(x.dtype) == 0,
          "Pad requires element-aligned strides and representable axis sizes");
  }
  TDesc out(shape, x.dtype, x.mem_loc);
  check((out.num_elements() - 1) / 256 < std::numeric_limits<int>::max(),
        "padded output exceeds CUDA grid limits");
  return {{x}, {out}, {}, {false}, {false}, TaskKind::Sync};
}

std::unique_ptr<holoflow::core::ISyncTask> PadFactory::create(std::span<const TDesc> inputs,
                                                              const nlohmann::json  &settings,
                                                              const SyncCreateCtx   &ctx) const {
  const auto  out    = infer(inputs, settings).output_descs[0];
  const auto  widths = settings.at("pad_width").get<std::vector<Width>>();
  const auto &x      = inputs[0];
  PadLayout   layout{};
  layout.rank = x.rank();
  for (size_t i = 0; i < x.rank(); ++i) {
    layout.shape[i]   = x.shape[i];
    layout.strides[i] = x.strides[i] / size_of(x.dtype);
    layout.padded[i]  = out.shape[i];
    layout.before[i]  = static_cast<size_t>(widths[i][0]);
  }
  return std::make_unique<Pad>(layout, pad_mode(settings), settings.value("constant_values", 0.0f),
                               ctx.stream);
}

holoflow::core::InferResult SlidingWindowViewFactory::infer(std::span<const TDesc> inputs,
                                                            const nlohmann::json  &settings) const {
  check(inputs.size() == 1, "SlidingWindowView requires one input");
  const auto &x    = inputs[0];
  auto        axis = settings.at("axis").get<int64_t>();
  const auto  size = settings.at("window_shape").get<int64_t>();
  if (axis < 0)
    axis += static_cast<int64_t>(x.rank());
  check(axis >= 0 && static_cast<size_t>(axis) < x.rank(), "window axis out of range");
  check(size > 0 && static_cast<size_t>(size) <= x.shape[axis], "invalid window size");
  auto out = x;
  out.shape[axis] -= static_cast<size_t>(size) - 1;
  out.shape.push_back(static_cast<size_t>(size));
  out.strides.push_back(x.strides[axis]);
  return {{x}, {out}, {{0, 0, true}}, {false}, {false}, TaskKind::Sync};
}

std::unique_ptr<holoflow::core::ISyncTask>
SlidingWindowViewFactory::create(std::span<const TDesc> inputs, const nlohmann::json &settings,
                                 const SyncCreateCtx &) const {
  (void)infer(inputs, settings);
  return std::make_unique<WindowView>();
}

std::optional<holoflow::core::fusion::BoxFootprint>
Correlate1dFactory::footprint(std::span<const TDesc> inputs, const nlohmann::json &settings) const {
  if (inputs.size() != 1 || inputs[0].rank() != 2 || settings.value("positive_divide", false))
    return {};
  const auto layout = correlation_layout(inputs, settings);
  if ((layout.count != 3 && layout.count != 5) || layout.start != -(layout.count / 2) ||
      (layout.mode != PadMode::Symmetric && (layout.mode != PadMode::Constant || layout.cval != 0)))
    return {};
  const auto weights = settings.at("weights").get<std::vector<float>>();
  if (!std::ranges::all_of(weights,
                           [&](float w) { return w == weights.front() && std::isfinite(w); }))
    return {};
  return holoflow::core::fusion::BoxFootprint{static_cast<int>(layout.axis), layout.count / 2,
                                              weights.front(), layout.mode == PadMode::Symmetric};
}

InferResult Correlate1dFactory::infer(std::span<const TDesc> inputs,
                                      const nlohmann::json  &settings) const {
  const bool normalize = settings.value("positive_divide", false);
  check(normalize ? inputs.size() == 3 : (inputs.size() == 1 || inputs.size() == 2),
        "Correlate1d requires an input, optional weight tensor, and numerator for normalization");
  const auto &x = inputs[0];
  const TDesc compact(x.shape, DType::F32, MemLoc::Device);
  check(x.dtype == compact.dtype && x.mem_loc == compact.mem_loc && x.strides == compact.strides &&
            x.num_elements() && (x.num_elements() - 1) / 256 < std::numeric_limits<int>::max(),
        "Correlate1d requires a nonempty contiguous device float32 array");
  (void)correlation_layout(inputs, settings);
  if (normalize) {
    const auto &numerator = inputs[2];
    check(numerator.shape == compact.shape && numerator.dtype == compact.dtype &&
              numerator.mem_loc == compact.mem_loc && numerator.strides == compact.strides,
          "Correlate1d numerator must match the contiguous float32 output");
  }
  return {{inputs.begin(), inputs.end()},          {compact}, {},
          std::vector<bool>(inputs.size(), false), {false},   TaskKind::Sync};
}

std::unique_ptr<ISyncTask> Correlate1dFactory::create(std::span<const TDesc> inputs,
                                                      const nlohmann::json  &settings,
                                                      const SyncCreateCtx   &ctx) const {
  (void)infer(inputs, settings);
  auto weights =
      inputs.size() == 1 ? settings.at("weights").get<std::vector<float>>() : std::vector<float>{};
  return std::make_unique<Correlate1d>(correlation_layout(inputs, settings), weights, ctx.stream);
}

InferResult HoldFirstFactory::infer(std::span<const TDesc> inputs, const nlohmann::json &) const {
  check(inputs.size() == 1, "HoldFirst requires one input");
  const auto &x = inputs[0];
  const TDesc compact(x.shape, x.dtype, MemLoc::Device);
  check((x.dtype == DType::F32 || x.dtype == DType::CF32) && x.mem_loc == compact.mem_loc &&
            x.strides == compact.strides && x.num_elements() &&
            (x.num_bytes() / sizeof(uint32_t) - 1) / 256 < std::numeric_limits<int>::max(),
        "HoldFirst requires nonempty contiguous device float32 or complex64 input");
  return {{x}, {compact}, {}, {false}, {false}, TaskKind::Sync};
}

std::unique_ptr<ISyncTask> HoldFirstFactory::create(std::span<const TDesc> inputs,
                                                    const nlohmann::json  &settings,
                                                    const SyncCreateCtx   &ctx) const {
  (void)infer(inputs, settings);
  return std::make_unique<HoldFirst>(inputs[0], ctx.stream);
}

InferResult CorrelationPeakFactory::infer(std::span<const TDesc> inputs,
                                          const nlohmann::json &) const {
  check(inputs.size() == 1, "CorrelationPeak requires one input");
  const auto &x = inputs[0];
  const TDesc compact(x.shape, DType::F32, MemLoc::Device);
  check(x.rank() == 2 && x.dtype == compact.dtype && x.mem_loc == compact.mem_loc &&
            x.strides == compact.strides && x.num_elements() &&
            x.num_elements() <= std::numeric_limits<int>::max(),
        "CorrelationPeak requires a contiguous 2-D device float32 surface");
  return {{x}, {TDesc({2}, DType::F32, MemLoc::Device)}, {}, {false}, {false}, TaskKind::Sync};
}

std::unique_ptr<ISyncTask> CorrelationPeakFactory::create(std::span<const TDesc> inputs,
                                                          const nlohmann::json  &settings,
                                                          const SyncCreateCtx   &ctx) const {
  (void)infer(inputs, settings);
  return std::make_unique<CorrelationPeak>(inputs[0], settings.value("subpixel", true), ctx.stream);
}

InferResult RegistrationPhaseRampFactory::infer(std::span<const TDesc> inputs,
                                                const nlohmann::json &) const {
  check(inputs.size() == 3, "RegistrationPhaseRamp requires a shift and two frequency axes");
  for (const auto &desc : inputs)
    check(desc.rank() == 1 && desc.dtype == DType::F32 && desc.mem_loc == MemLoc::Device &&
              desc.strides[0] == sizeof(float) && desc.num_elements(),
          "RegistrationPhaseRamp requires nonempty contiguous device float32 vectors");
  check(inputs[0].shape[0] == 2, "RegistrationPhaseRamp requires a [dy, dx] shift");
  const auto height = inputs[1].shape[0], width = inputs[2].shape[0];
  check(height <= std::numeric_limits<size_t>::max() / width / sizeof(cuFloatComplex) &&
            (height * width - 1) / 256 < std::numeric_limits<int>::max(),
        "RegistrationPhaseRamp output exceeds CUDA grid or allocation limits");
  return {{inputs.begin(), inputs.end()},
          {TDesc({height, width}, DType::CF32, MemLoc::Device)},
          {},
          {false, false, false},
          {false},
          TaskKind::Sync};
}

std::unique_ptr<ISyncTask> RegistrationPhaseRampFactory::create(std::span<const TDesc> inputs,
                                                                const nlohmann::json  &settings,
                                                                const SyncCreateCtx   &ctx) const {
  const auto out = infer(inputs, settings).output_descs[0];
  return std::make_unique<RegistrationPhaseRamp>(out.shape[1], out.num_elements(), ctx.stream);
}
} // namespace holonp
