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

#include "curaii/cufft.hh"
#include "detail.cuh"
namespace numpy::fft {
struct Pack {
  const void     *input;
  cuFloatComplex *output;
  Layout          source;
  size_t          length, inner;
  D               type;
  __device__ void operator()(size_t i) const {
    auto batch    = i / length;
    auto original = (batch / inner * length + i % length) * inner + batch % inner;
    auto k        = source.offset(original);
    output[i]     = type == D::CF32 ? static_cast<const cuFloatComplex *>(input)[k]
                                    : make_cuFloatComplex(static_cast<const float *>(input)[k], 0);
  }
};
struct Scale {
  cuFloatComplex *data;
  float           factor;
  __device__ void operator()(size_t i) const {
    auto z  = data[i];
    data[i] = {z.x * factor, z.y * factor};
  }
};
struct Unpack {
  const cuFloatComplex *input;
  cuFloatComplex       *output;
  size_t                length, inner;
  float                 scale;
  __device__ void       operator()(size_t i) const {
    size_t batch = i / length;
    auto   k     = (batch / inner * length + i % length) * inner + batch % inner;
    auto   v     = input[i];
    output[k]    = {v.x * scale, v.y * scale};
  }
};
template <bool spatial> struct Transform {
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 1 && (in[0].dtype == D::F32 || in[0].dtype == D::CF32),
            "fft expects float32 or complex64");
    auto &a = in[0];
    if constexpr (spatial) {
      require(a.shape.size() >= 2, "fft2 rank");
      auto axes = j.at("axes").get<std::vector<int>>();
      require(axes.size() == 2 && axis(axes[0], a.shape.size()) == int(a.shape.size()) - 2 &&
                  axis(axes[1], a.shape.size()) == int(a.shape.size()) - 1,
              "fft2 trailing axes");
    } else
      (void)axis(j.at("axis"), a.shape.size());
    auto norm = j.value("norm", std::string("backward"));
    require(norm == "backward" || norm == "forward" || norm == "ortho", "invalid fft norm");
    return result(in, {dense(a.shape, D::CF32)});
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t s) {
    auto       a       = r.input_descs[0];
    size_t     rank    = a.shape.size();
    int        d       = spatial ? narrow(rank) - 2 : axis(j.at("axis"), rank);
    int        dims[2] = {narrow(a.shape[d]), spatial ? narrow(a.shape[d + 1]) : 1};
    size_t     len = size_t(dims[0]) * dims[1], n = a.num_elements(),
               inner  = spatial ? 1
                                : std::accumulate(a.shape.begin() + d + 1, a.shape.end(), size_t(1),
                                                  std::multiplies<>());
    auto       handle = std::make_shared<curaii::CufftHandle>();
    size_t     workspace = 0;
    const bool direct    = compact(a) && a.dtype == D::CF32;
    const int  stride    = direct ? narrow(inner) : 1;
    const int  distance  = stride == 1 ? narrow(len) : 1;
    const int  batches   = stride == 1 ? narrow(n / len) : stride;
    CUFFT_CHECK(cufftMakePlanMany(handle->get(), spatial ? 2 : 1, dims, dims, stride, distance,
                                  dims, stride, distance, CUFFT_C2C, batches, &workspace));
    CUFFT_CHECK(cufftSetStream(handle->get(), s));
    auto tmp = std::make_shared<curaii::unique_device_ptr<cuFloatComplex>>();
    if (!direct)
      *tmp = curaii::make_unique_device_ptr<cuFloatComplex>(n, s);
    bool  inverse = j.value("inverse", false);
    auto  norm    = j.value("norm", std::string("backward"));
    float scale =
        norm == "ortho"
            ? 1.f / sqrtf(float(len))
            : ((inverse && norm == "backward") || (!inverse && norm == "forward") ? 1.f / float(len)
                                                                                  : 1.f);
    return [=](Context &c) {
      if (direct) {
        const size_t group  = len * size_t(batches);
        auto        *input  = ptr<cuFloatComplex>(c.inputs[0]);
        auto        *output = ptr<cuFloatComplex>(c.outputs[0]);
        for (size_t i = 0; i < n; i += group)
          CUFFT_CHECK(cufftExecC2C(handle->get(), input + i, output + i,
                                   inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
        if (scale != 1.f)
          map(n, s, Scale{output, scale});
        return;
      }
      auto *x = tmp->get();
      map(n, s, Pack{c.inputs[0].data(), x, layout(a), len, inner, a.dtype});
      CUFFT_CHECK(cufftExecC2C(handle->get(), x, x, inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
      map(n, s, Unpack{x, ptr<cuFloatComplex>(c.outputs[0]), len, inner, scale});
    };
  }
};
struct ShiftKernel {
  const uint8_t  *x;
  uint8_t        *y;
  Layout          l;
  unsigned        mask;
  bool            inverse;
  size_t          bytes;
  __device__ void operator()(size_t i) const {
    size_t rem = i, off = 0;
    for (int d = l.rank - 1; d >= 0; --d) {
      auto n = l.shape[d], v = rem % n;
      rem /= n;
      if (mask & (1u << d))
        v = (v + (inverse ? n / 2 : n - n / 2)) % n;
      off += v * l.stride[d];
    }
    for (size_t b = 0; b < bytes; ++b)
      y[i * bytes + b] = x[off * bytes + b];
  }
};
struct Shift {
  static unsigned mask(const hc::TDesc &a, const Json &j) {
    auto     axes = j.at("axes").get<std::vector<int>>();
    unsigned bits = 0;
    for (int d : axes) {
      auto b = 1u << axis(d, a.shape.size());
      require(!(bits & b), "duplicate shift axis");
      bits |= b;
    }
    return axes.empty() ? ~0u : bits;
  }
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 1, "fftshift operand count");
    (void)mask(in[0], j);
    return result(in, {dense(in[0].shape, in[0].dtype)});
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t s) {
    auto a    = r.input_descs[0];
    auto bits = mask(a, j);
    return [=](Context &c) {
      map(a.num_elements(), s,
          ShiftKernel{ptr<uint8_t>(c.inputs[0]), ptr<uint8_t>(c.outputs[0]), layout(a), bits,
                      j.value("inverse", false), hc::size_of(a.dtype)});
    };
  }
};
void register_nodes(hc::Registry &r, HostPtr fft2) {
  bind<Transform<false>>(r, "numpy.fft.fft");
  if (fft2)
    r.register_sync("numpy.fft.fft2", std::make_unique<Hosted<Transform<true>>>(std::move(fft2)));
  else
    bind<Transform<true>>(r, "numpy.fft.fft2");
  bind<Shift>(r, "numpy.fft.fftshift");
}
} // namespace numpy::fft
