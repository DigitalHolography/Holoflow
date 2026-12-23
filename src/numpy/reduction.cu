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

#include "detail.cuh"
#include "global_sum.hh"
#include "metadata.hh"
#include <limits>
#include <math_constants.h>
namespace numpy {
// Reduction policies supply an associative combine operation and its identity.
struct FloatSum {
  using Value = float;
  __device__ static float identity() { return 0.f; }
  __device__ static float combine(float a, float b) { return a + b; }
};
struct Reduction {
  Layout kept, reduced;
  size_t rows = 1, terms = 1;
  Shape  shape;
  Reduction(const hc::TDesc &a, const Json &j) {
    auto              axes = j.value("axis", std::vector<int>{});
    std::vector<bool> mask(a.shape.size(), axes.empty());
    for (int d : axes) {
      d = axis(d, a.shape.size());
      require(!mask[d], "duplicate reduction axis");
      mask[d] = true;
    }
    for (size_t d = 0; d < a.shape.size(); ++d) {
      auto &l            = mask[d] ? reduced : kept;
      l.shape[l.rank]    = a.shape[d];
      l.stride[l.rank++] = a.strides[d] / 4;
      if (mask[d]) {
        terms *= a.shape[d];
        if (j.value("keepdims", false))
          shape.push_back(1);
      } else {
        rows *= a.shape[d];
        shape.push_back(a.shape[d]);
      }
    }
  }
};
// A warp reads neighboring pixels in one plane; eight warps split the depth.
template <class Op>
__global__ void reduce_planes(const typename Op::Value *x, typename Op::Value *y, size_t pixels,
                              size_t planes) {
  __shared__ typename Op::Value part[8][32];
  unsigned                      lane = threadIdx.x, warp = threadIdx.y;
  for (size_t base = size_t(blockIdx.x) * 32; base < pixels; base += size_t(gridDim.x) * 32) {
    size_t p   = base + lane;
    auto   sum = Op::identity();
    if (p < pixels)
      for (size_t z = warp; z < planes; z += 8)
        sum = Op::combine(sum, x[z * pixels + p]);
    part[warp][lane] = sum;
    __syncthreads();
    if (warp == 0 && p < pixels) {
      for (int w = 1; w < 8; ++w)
        sum = Op::combine(sum, part[w][lane]);
      y[p] = sum;
    }
    __syncthreads();
  }
}
template <class Op, bool linear>
__global__ void reduce_rows(const typename Op::Value *x, typename Op::Value *y, Layout kept,
                            Layout reduced, size_t rows, size_t terms) {
  unsigned lane = threadIdx.x % 32;
  for (size_t row = size_t(blockIdx.x) * 8 + threadIdx.x / 32; row < rows;
       row += size_t(gridDim.x) * 8) {
    size_t base = linear ? row * terms : kept.offset(row);
    auto   sum  = Op::identity();
    for (size_t t = lane; t < terms; t += 32)
      sum = Op::combine(sum, x[base + (linear ? t : reduced.offset(t))]);
    for (int delta = 16; delta; delta /= 2)
      sum = Op::combine(sum, __shfl_down_sync(0xffffffff, sum, delta));
    if (lane == 0)
      y[row] = sum;
  }
}
template <class Op>
__global__ void partial_reduce(const typename Op::Value *x, typename Op::Value *y, size_t n) {
  constexpr auto                threads = opt::GlobalSum::threads;
  __shared__ typename Op::Value values[threads];
  unsigned                      t = threadIdx.x;
  auto                          v = Op::identity();
  for (size_t i = size_t(blockIdx.x) * threads + t; i < n; i += size_t(gridDim.x) * threads)
    v = Op::combine(v, x[i]);
  values[t] = v;
  __syncthreads();
  for (unsigned k = threads / 2; k; k /= 2) {
    if (t < k)
      values[t] = Op::combine(values[t], values[t + k]);
    __syncthreads();
  }
  if (!t)
    y[blockIdx.x] = values[0];
}
template <bool minimum> struct ExtremumOp {
  using Value = float;
  __device__ static float identity() { return minimum ? CUDART_INF_F : -CUDART_INF_F; }
  __device__ static float combine(float a, float b) {
    if (isnan(a) || isnan(b))
      return CUDART_NAN_F;
    return minimum ? fminf(a, b) : fmaxf(a, b);
  }
};

// Split a global reduction across blocks. For axis reductions one block owns
// each row, with the mask indexed using its own broadcast strides.
template <class Op>
__global__ void extrema_rows(const float *x, const uint8_t *mask, float *out, Reduction data,
                             Reduction predicate, float initial, bool linear) {
  __shared__ float warps[8];
  unsigned         t     = threadIdx.x;
  bool             split = data.rows == 1;
  for (size_t row = split ? 0 : blockIdx.x; row < data.rows; row += gridDim.x) {
    float      acc  = initial;
    const auto base = data.kept.offset(row), mbase = predicate.kept.offset(row);
    for (size_t k = (split ? blockIdx.x : 0) * blockDim.x + t; k < data.terms;
         k += blockDim.x * (split ? gridDim.x : 1)) {
      if (!mask || mask[linear ? k : mbase + predicate.reduced.offset(k)])
        acc = Op::combine(acc, x[linear ? k : base + data.reduced.offset(k)]);
    }
    for (int d = 16; d; d /= 2)
      acc = Op::combine(acc, __shfl_down_sync(0xffffffff, acc, d));
    if (t % 32 == 0)
      warps[t / 32] = acc;
    __syncthreads();
    if (t < 32) {
      acc = t < 8 ? warps[t] : Op::identity();
      for (int d = 16; d; d /= 2)
        acc = Op::combine(acc, __shfl_down_sync(0xffffffff, acc, d));
      if (!t)
        out[split ? blockIdx.x : row] = acc;
    }
    __syncthreads();
  }
}

template <bool minimum> struct Extremum {
  static Result infer(Inputs in, const Json &j) {
    require((in.size() == 1 || in.size() == 2) && in[0].dtype == D::F32, "min/max expects float32");
    if (in.size() == 2) {
      require(in[1].dtype == D::U8 && j.contains("initial"),
              "masked min/max requires a mask and initial");
      (void)layout(in[1], in[0].shape);
    }
    if (j.contains("initial"))
      (void)j.at("initial").get<float>();
    return pure_result(in, {dense(Reduction(in[0], j).shape, D::F32)});
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t stream) {
    using Op      = ExtremumOp<minimum>;
    const auto &a = r.input_descs[0];
    Reduction   plan(a, j);
    bool        masked   = r.input_descs.size() == 2;
    auto        expanded = a;
    if (masked) {
      auto strides = layout(r.input_descs[1], a.shape);
      for (size_t i = 0; i < a.rank(); ++i)
        expanded.strides[i] = 4 * strides.stride[i];
    }
    Reduction predicate(expanded, j);
    bool      linear  = plan.rows == 1 && compact(a) && compact(expanded);
    unsigned  grid    = plan.rows == 1 ? std::min(blocks(plan.terms), 1024u)
                                       : static_cast<unsigned>(std::min<size_t>(plan.rows, 65535));
    auto      initial = j.value("initial", minimum ? std::numeric_limits<float>::infinity()
                                                   : -std::numeric_limits<float>::infinity());
    std::shared_ptr<curaii::unique_device_ptr<float>> temp;
    if (plan.rows == 1 && grid > 1)
      temp = std::make_shared<curaii::unique_device_ptr<float>>(
          curaii::make_unique_device_ptr<float>(grid, stream));
    return [=](Context &c) {
      auto *out = ptr<float>(c.outputs[0]);
      extrema_rows<Op><<<grid, 256, 0, stream>>>(
          ptr<float>(c.inputs[0]), masked ? ptr<uint8_t>(c.inputs[1]) : nullptr,
          temp ? temp->get() : out, plan, predicate, initial, linear);
      CUDA_CHECK(cudaGetLastError());
      if (temp) {
        partial_reduce<Op><<<1, 256, 0, stream>>>(temp->get(), out, grid);
        CUDA_CHECK(cudaGetLastError());
      }
    };
  }
};
struct Sum {
  static constexpr auto primitive = opt::Primitive::sum;
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 1 && in[0].dtype == D::F32, "sum requires float32");
    return pure_result(in, {dense(Reduction(in[0], j).shape, D::F32)});
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t s) {
    auto      a = r.input_descs[0];
    Reduction plan(a, j);
    if (compact(a) && plan.rows == 1) {
      unsigned grid = opt::GlobalSum::blocks(plan.terms);
      auto     temp = std::make_shared<curaii::unique_device_ptr<float>>(
          curaii::make_unique_device_ptr<float>(grid, s));
      return [=](Context &c) {
        constexpr auto threads = opt::GlobalSum::threads;
        partial_reduce<FloatSum>
            <<<grid, threads, 0, s>>>(ptr<float>(c.inputs[0]), temp->get(), plan.terms);
        partial_reduce<FloatSum><<<1, threads, 0, s>>>(temp->get(), ptr<float>(c.outputs[0]), grid);
        CUDA_CHECK(cudaGetLastError());
      };
    }
    bool planes =
        compact(a) && plan.reduced.rank == 1 && size_t(plan.reduced.stride[0]) == plan.rows;
    bool rows = compact(a) && plan.reduced.rank == 1 && plan.reduced.stride[0] == 1;
    return [=](Context &c) {
      auto    *x    = ptr<float>(c.inputs[0]);
      auto    *y    = ptr<float>(c.outputs[0]);
      unsigned grid = static_cast<unsigned>(std::min<size_t>(65535, (plan.rows + 7) / 8));
      if (planes)
        reduce_planes<FloatSum>
            <<<static_cast<unsigned>(std::min<size_t>(65535, (plan.rows + 31) / 32)), dim3(32, 8),
               0, s>>>(x, y, plan.rows, plan.terms);
      else if (rows)
        reduce_rows<FloatSum, true>
            <<<grid, 256, 0, s>>>(x, y, plan.kept, plan.reduced, plan.rows, plan.terms);
      else
        reduce_rows<FloatSum, false>
            <<<grid, 256, 0, s>>>(x, y, plan.kept, plan.reduced, plan.rows, plan.terms);
      CUDA_CHECK(cudaGetLastError());
    };
  }
};
struct SumFactory final : Factory<Sum>, opt::GlobalSum {};
struct SumHost final : Hosted<Sum>, hc::fusion::Reduction, opt::GlobalSum {
  using Hosted<Sum>::Hosted;
  hc::fusion::AdditiveReduction reduction(const Json &j) const override {
    return {j.value("axis", std::vector<int>{}), false, j.value("keepdims", false)};
  }
};
// One warp per row. Equal maxima and NaNs retain the first index, including
// across lane boundaries and for correlation maps larger than 65536 pixels.
__device__ bool earlier_peak(float x, uint32_t i, float y, uint32_t j) {
  if (isnan(x) != isnan(y))
    return isnan(x);
  return x > y || ((x == y || isnan(x)) && i < j);
}

__global__ void row_argmax(const float *input, uint32_t *output, size_t rows, size_t width) {
  unsigned lane = threadIdx.x % 32;
  for (size_t row = blockIdx.x * 8 + threadIdx.x / 32; row < rows; row += gridDim.x * 8) {
    float    best = input[row * width];
    uint32_t peak = 0;
    for (size_t col = lane; col < width; col += 32) {
      float x = input[row * width + col];
      if (earlier_peak(x, uint32_t(col), best, peak)) {
        best = x;
        peak = uint32_t(col);
      }
    }
    for (int step = 16; step; step /= 2) {
      auto x = __shfl_down_sync(0xffffffff, best, step);
      auto i = __shfl_down_sync(0xffffffff, peak, step);
      if (earlier_peak(x, i, best, peak)) {
        best = x;
        peak = i;
      }
    }
    if (!lane)
      output[row] = peak;
  }
}

struct RowArgmax {
  static constexpr auto primitive = opt::Primitive::decision;
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 1 && in[0].rank() == 2 && in[0].dtype == D::F32 && compact(in[0]) &&
                in[0].shape[1] - 1 <= UINT32_MAX && axis(j.at("axis").get<int>(), 2) == 1,
            "row argmax expects a compact float32 matrix and axis 1");
    Shape shape{in[0].shape[0]};
    if (j.value("keepdims", false))
      shape.push_back(1);
    return pure_result(in, {dense(std::move(shape), D::U32)});
  }
  static Launch prepare(const Result &r, const Json &, cudaStream_t s) {
    const auto rows = r.input_descs[0].shape[0], width = r.input_descs[0].shape[1];
    unsigned   grid = static_cast<unsigned>(std::min<size_t>(65535, (rows + 7) / 8));
    return [=](Context &c) {
      row_argmax<<<grid, 256, 0, s>>>(ptr<float>(c.inputs[0]), ptr<uint32_t>(c.outputs[0]), rows,
                                      width);
      CUDA_CHECK(cudaGetLastError());
    };
  }
};

void register_reduction(hc::Registry &r, HostPtr host) {
  bind<RowArgmax>(r, "numpy.argmax");
  r.register_sync("numpy.min",
                  std::make_unique<opt::Declared<Factory<Extremum<true>>, opt::Law::minimum>>());
  r.register_sync("numpy.max",
                  std::make_unique<opt::Declared<Factory<Extremum<false>>, opt::Law::maximum>>());
  if (host)
    r.register_sync("numpy.sum", std::make_unique<SumHost>(std::move(host)));
  else
    r.register_sync("numpy.sum", std::make_unique<SumFactory>());
}
} // namespace numpy
