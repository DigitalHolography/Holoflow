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
  __shared__ typename Op::Value values[256];
  unsigned                      t = threadIdx.x;
  auto                          v = Op::identity();
  for (size_t i = size_t(blockIdx.x) * 256 + t; i < n; i += size_t(gridDim.x) * 256)
    v = Op::combine(v, x[i]);
  values[t] = v;
  __syncthreads();
  for (unsigned k = 128; k; k /= 2) {
    if (t < k)
      values[t] = Op::combine(values[t], values[t + k]);
    __syncthreads();
  }
  if (!t)
    y[blockIdx.x] = values[0];
}
struct Sum {
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 1 && in[0].dtype == D::F32, "sum requires float32");
    return result(in, {dense(Reduction(in[0], j).shape, D::F32)});
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t s) {
    auto      a = r.input_descs[0];
    Reduction plan(a, j);
    if (compact(a) && plan.rows == 1) {
      unsigned grid = std::min(blocks(plan.terms), 1024u);
      auto     temp = std::make_shared<curaii::unique_device_ptr<float>>(
          curaii::make_unique_device_ptr<float>(grid, s));
      return [=](Context &c) {
        partial_reduce<FloatSum>
            <<<grid, 256, 0, s>>>(ptr<float>(c.inputs[0]), temp->get(), plan.terms);
        partial_reduce<FloatSum><<<1, 256, 0, s>>>(temp->get(), ptr<float>(c.outputs[0]), grid);
        CUDA_CHECK(cudaGetLastError());
      };
    }
    bool planes = compact(a) && plan.reduced.rank == 1 && plan.reduced.stride[0] == plan.rows;
    bool rows   = compact(a) && plan.reduced.rank == 1 && plan.reduced.stride[0] == 1;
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
struct SumHost final : Hosted<Sum>, hc::fusion::Reduction {
  using Hosted<Sum>::Hosted;
  hc::fusion::AdditiveReduction reduction(const Json &j) const override {
    return {j.value("axis", std::vector<int>{}), false, j.value("keepdims", false)};
  }
};
void register_reduction(hc::Registry &r, HostPtr host) {
  if (host)
    r.register_sync("numpy.sum", std::make_unique<SumHost>(std::move(host)));
  else
    bind<Sum>(r, "numpy.sum");
}
} // namespace numpy
