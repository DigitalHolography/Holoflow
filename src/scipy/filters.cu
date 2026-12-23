// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "detail.cuh"
#include "scipy/nodes.hh"

namespace scipy {
namespace {
using namespace numpy;
enum class Boundary { symmetric, reflect, edge, wrap, constant };

Boundary boundary_mode(const std::string &name) {
  if (name == "symmetric")
    return Boundary::symmetric;
  if (name == "reflect")
    return Boundary::reflect;
  if (name == "edge")
    return Boundary::edge;
  if (name == "wrap")
    return Boundary::wrap;
  if (name == "constant")
    return Boundary::constant;
  throw std::invalid_argument("unsupported correlation boundary");
}

__device__ int64_t boundary_index(int64_t index, int64_t length, Boundary mode) {
  if (index >= 0 && index < length)
    return index;
  if (mode == Boundary::constant)
    return -1;
  if (length == 1)
    return 0;
  if (mode == Boundary::edge)
    return index < 0 ? 0 : length - 1;
  const auto period = mode == Boundary::wrap
                          ? length
                          : (mode == Boundary::symmetric ? 2 * length : 2 * (length - 1));
  // Most halos cross only one edge. Keep the general remainder for
  // kernels wider than the image and for extreme origins.
  if (index < 0)
    index += period;
  if (index >= period)
    index -= period;
  if (index < 0 || index >= period) {
    index %= period;
    if (index < 0)
      index += period;
  }
  if (index < length)
    return index;
  return period - index - (mode == Boundary::symmetric ? 1 : 0);
}

struct CorrelationKernel {
  const float *image, *weights;
  float       *output;
  size_t       stride, weight_stride;
  int          length, taps, left;
  Boundary     boundary;
  float        fill;

  __device__ void operator()(size_t i) const {
    const int64_t center = (i / stride) % length;
    const auto    base   = i - center * stride;
    float         sum    = 0;
    for (int k = 0; k < taps; ++k) {
      auto j = boundary_index(center - left + k, length, boundary);
      sum    = fmaf(j < 0 ? fill : image[base + j * stride], weights[k * weight_stride], sum);
    }
    output[i] = sum;
  }
};

// Treat compact tensors as [outer, length, stride]. Along contiguous
// lines adjacent threads compute consecutive centers. Across lines each
// group of eight lanes loads a 32-byte sector from the same row.
constexpr int block_threads = 256;
constexpr int sector_width  = 32 / sizeof(float);

template <int columns, int outputs> __global__ void correlate_tile(CorrelationKernel op) {
  constexpr int pitch = block_threads / columns;
  constexpr int rows  = pitch * outputs;
  const int     t     = threadIdx.x;
  const int     start = blockIdx.y * rows;
  const size_t  col   = size_t(blockIdx.x) * columns + t % columns;
  const size_t  base  = size_t(blockIdx.z) * op.length * op.stride + col;
  const int     span  = (rows + op.taps - 1) * columns;

  extern __shared__ float tile[];
  auto                   *weights = tile + span;
  for (int k = t; k < op.taps; k += block_threads)
    weights[k] = op.weights[k * op.weight_stride];
  if (col < op.stride)
    for (int i = t; i < span; i += block_threads) {
      auto j = boundary_index(start + i / columns - op.left, op.length, op.boundary);
      tile[i] = j < 0 ? op.fill : op.image[base + j * op.stride];
    }
  __syncthreads();

  const int center = start + t / columns;
  if (col >= op.stride || center >= op.length)
    return;
  // Independent accumulators share each weight and retain the original
  // tap order. Each output row still has contiguous warp stores.
  float sum[outputs] = {};
#pragma unroll 8
  for (int k = 0; k < op.taps; ++k) {
    float coefficient = weights[k];
#pragma unroll
    for (int j = 0; j < outputs; ++j)
      sum[j] = fmaf(tile[t + j * block_threads + k * columns], coefficient, sum[j]);
  }
#pragma unroll
  for (int j = 0; j < outputs; ++j)
    if (center + j * pitch < op.length)
      op.output[base + (center + j * pitch) * op.stride] = sum[j];
}

template <int columns, int outputs = 1>
bool launch_tile(CorrelationKernel op, size_t count, cudaStream_t stream) {
  constexpr size_t rows = outputs * block_threads / columns;
  // Use only the default per-block shared memory allowance. Larger
  // filters and grids retain the grid-striding scalar implementation.
  constexpr size_t shared_limit = 48 * 1024;
  constexpr size_t min_taps     = 16;
  const auto shared = ((rows + op.taps - 1) * columns + op.taps) * sizeof(float);
  const auto x      = (op.stride + columns - 1) / columns;
  const auto y      = (op.length + rows - 1) / rows;
  const auto outer  = count / op.stride / op.length;
  if (op.taps < min_taps || op.length < rows / 8 || shared > shared_limit ||
      x > INT_MAX || y > 65535 || outer > 65535)
    return false;
  const dim3 grid(static_cast<unsigned>(x), static_cast<unsigned>(y), static_cast<unsigned>(outer));
  correlate_tile<columns, outputs><<<grid, block_threads, shared, stream>>>(op);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

struct Correlate1d {
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 2 && in[0].dtype == D::F32 && compact(in[0]) && in[1].dtype == D::F32 &&
                in[1].shape.size() == 1,
            "correlate1d requires a contiguous float32 image and a float32 weight vector");
    const int d = axis(j.at("axis"), in[0].rank());
    narrow(in[0].shape[d]);
    const int taps   = narrow(in[1].shape[0]);
    const int origin = j.value("origin", 0);
    require(origin >= -(taps / 2) && origin < taps - taps / 2, "invalid correlation origin");
    boundary_mode(j.at("mode"));
    return result(in, {dense(in[0].shape, D::F32)});
  }

  static Launch prepare(const Result &r, const Json &j, cudaStream_t stream) {
    const auto &image = r.input_descs[0], &weights = r.input_descs[1];
    const int   d = axis(j.at("axis"), image.rank()), length = narrow(image.shape[d]);
    const int   taps = narrow(weights.shape[0]), left = taps / 2 + j.value("origin", 0);
    const auto  stride        = image.strides[d] / sizeof(float);
    const auto  weight_stride = weights.strides[0] / sizeof(float);
    const auto  mode          = boundary_mode(j.at("mode"));
    const float fill          = j.value("cval", 0.f);
    const auto  count         = image.num_elements();
    return [=](Context &c) {
      CorrelationKernel op{ptr<float>(c.inputs[0]), ptr<float>(c.inputs[1]),
                           ptr<float>(c.outputs[0]), stride, weight_stride, length, taps, left,
                           mode, fill};
      const bool tiled = stride != 1 ? launch_tile<sector_width>(op, count, stream)
                                     : ((length >= 2 * block_threads &&
                                         launch_tile<1, 2>(op, count, stream)) ||
                                        launch_tile<1>(op, count, stream));
      if (!tiled)
        map(count, stream, op);
    };
  }
};
} // namespace

void register_nodes(holoflow::core::Registry &r) {
  numpy::bind<Correlate1d>(r, "scipy.ndimage.correlate1d");
}
} // namespace scipy
