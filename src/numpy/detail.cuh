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

#pragma once
#include "curaii/cuda.hh"
#include "primitive.hh"
#include "registry.hh"
#include <algorithm>
#include <climits>
#include <cuComplex.h>
#include <functional>
#include <numeric>
#include <optional>
namespace numpy {
namespace hc  = holoflow::core;
using Inputs  = std::span<const hc::TDesc>;
using Json    = nlohmann::json;
using D       = hc::DType;
using Shape   = std::vector<size_t>;
using Result  = hc::InferResult;
using Context = hc::SyncCtx;
using Launch  = std::function<void(Context &)>;
inline void require(bool ok, const char *why) {
  if (!ok)
    throw std::invalid_argument(why);
}
inline int narrow(size_t n) {
  require(n <= INT_MAX, "dimension too large");
  return static_cast<int>(n);
}
inline int axis(int d, size_t rank) {
  int n = narrow(rank);
  if (d < 0)
    d += n;
  require(d >= 0 && d < n, "invalid axis");
  return d;
}
inline hc::TDesc dense(Shape shape,
                       D t) { // Holoflow represents a scalar value in a one-element device buffer.
  if (shape.empty())
    shape.push_back(1);
  return {std::move(shape), t, hc::MemLoc::Device};
}
inline bool   compact(const hc::TDesc &a) { return a.strides == dense(a.shape, a.dtype).strides; }
inline Result result(Inputs in, std::vector<hc::TDesc> out, bool alias = false) {
  Result r{};
  r.kind = hc::TaskKind::Sync;
  r.input_descs.assign(in.begin(), in.end());
  r.owned_inputs.resize(in.size());
  r.owned_outputs.resize(out.size());
  r.output_descs = std::move(out);
  if (alias)
    r.in_place.push_back({0, 0, true});
  if (in.empty())
    r.constness = hc::ConstInferenceState::Constant;
  return r;
}
// Only deterministic primitives that run with plain tensor views opt into compiler execution.
inline Result pure_result(Inputs in, std::vector<hc::TDesc> out, bool alias = false) {
  auto r                         = result(in, std::move(out), alias);
  r.supports_constant_evaluation = true;
  r.supports_on_change           = true;
  return r;
}
template <class T> T *ptr(hc::TView &v) { return reinterpret_cast<T *>(v.data()); }
struct Task : hc::ISyncTask {
  explicit Task(Launch f) : launch(std::move(f)) {}
  hc::OpResult execute(Context &c) override {
    launch(c);
    return hc::OpResult::Ok;
  }
  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(hc::CudaGraphCtx &c) override {
    Context bindings{c.inputs, c.outputs};
    launch(bindings);
  }
  Launch launch;
};
template <class Op> struct Factory : hc::ISyncTaskFactory, opt::PrimitiveInfo {
  opt::Primitive primitive() const noexcept final {
    if constexpr (requires { Op::primitive; })
      return Op::primitive;
    return opt::Primitive::opaque;
  }
  bool supports_negative_strides() const noexcept override {
    if constexpr (requires { Op::signed_strides; })
      return Op::signed_strides;
    return false;
  }
  Pointwise pointwise(Inputs in, const Json &j) const override {
    if constexpr (requires { Op::pointwise(in, j); })
      return Op::pointwise(in, j);
    return std::nullopt;
  }
  Result infer(Inputs in, const Json &j) const override {
    validate_strides("NumPy operation", in);
    for (const auto &a : in) {
      require(a.mem_loc == hc::MemLoc::Device && a.shape.size() <= 12 && a.num_elements() > 0,
              "expected nonempty device array, rank <=12");
      // Validate before reading individual strides or computing a new logical origin.
      (void)a.storage_end();
      if (a.has_negative_strides()) {
        const auto item = std::ptrdiff_t(hc::size_of(a.dtype));
        require(a.offset % size_t(item) == 0, "unaligned view origin");
        for (size_t d = 0; d < a.rank(); ++d)
          require(a.shape[d] == 1 || a.strides[d] % item == 0, "unaligned view stride");
      }
    }
    return Op::infer(in, j);
  }
  std::unique_ptr<hc::ISyncTask> create(Inputs in, const Json &j,
                                        const hc::SyncCreateCtx &c) const override {
    return std::make_unique<Task>(Op::prepare(infer(in, j), j, c.stream));
  }
};
// Keep inference and unfused execution with the NumPy primitive.
template <class Op> struct Hosted : Factory<Op>, hc::fusion::Host {
  explicit Hosted(HostPtr h) : host(std::move(h)) {}
  Position position() const override { return host->position(); }
  bool supports_reduction_epilogue() const override { return host->supports_reduction_epilogue(); }
  std::string decline(const hc::fusion::ScalarChain &chain, const hc::TDesc &input,
                      const Json &settings, std::span<const int> exports) const override {
    return host->decline(chain, input, settings, exports);
  }
  std::unique_ptr<hc::ISyncTask> build(const hc::fusion::ScalarChain &chain, const Json &settings,
                                       std::span<const int>     exports,
                                       const hc::SyncCreateCtx &ctx) const override {
    return host->build(chain, settings, exports, ctx);
  }
  HostPtr host;
};
template <class Op> void bind(hc::Registry &r, const char *n) {
  r.register_sync(n, std::make_unique<Factory<Op>>());
}
struct Layout {
  int            rank = 0;
  size_t         shape[12]{};
  std::ptrdiff_t stride[12]{};
  __device__ std::ptrdiff_t offset(size_t i) const {
    std::ptrdiff_t off = 0;
    for (int d = rank - 1; d >= 0; --d) {
      off += std::ptrdiff_t(i % shape[d]) * stride[d];
      i /= shape[d];
    }
    return off;
  }
};
inline Layout layout(const hc::TDesc &a, const Shape &out) {
  require(out.size() <= 12 && out.size() >= a.shape.size(), "unsupported layout");
  Layout l;
  l.rank = narrow(out.size());
  for (int d = 0; d < l.rank; ++d) {
    l.shape[d] = out[d];
    int k      = d + narrow(a.shape.size()) - l.rank;
    if (k >= 0) {
      require(a.shape[k] == out[d] || a.shape[k] == 1, "incompatible broadcast");
      if (a.shape[k] != 1)
        l.stride[d] = a.strides[k] / std::ptrdiff_t(hc::size_of(a.dtype));
    }
  }
  return l;
}
inline Layout   layout(const hc::TDesc &a) { return layout(a, a.shape); }
inline unsigned blocks(size_t n) {
  return static_cast<unsigned>(std::min<size_t>((n + 255) / 256, 65535));
}
template <class F> __global__ void each(size_t n, F op) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x)
    op(i);
}
template <class F> void map(size_t n, cudaStream_t stream, F op) {
  each<<<blocks(n), 256, 0, stream>>>(n, op);
  CUDA_CHECK(cudaGetLastError());
}
} // namespace numpy
