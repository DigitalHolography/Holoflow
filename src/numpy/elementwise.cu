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
#include "scale_scalars.hh"
namespace numpy {
enum class Element { abs, square, conj, exp, add, multiply, divide, divide_or_zero, cast };
__device__ cuFloatComplex load(const void *p, D t, size_t i) {
  switch (t) {
  case D::CF32:
    return static_cast<const cuFloatComplex *>(p)[i];
  case D::F32:
    return {static_cast<const float *>(p)[i], 0};
  case D::U8:
    return {float(static_cast<const uint8_t *>(p)[i]), 0};
  case D::U16:
    return {float(static_cast<const uint16_t *>(p)[i]), 0};
  default:
    return {float(static_cast<const uint32_t *>(p)[i]), 0};
  }
}
template <Element op, bool linear> struct ElementKernel {
  const void     *a, *b;
  void           *out;
  D               at, bt, ot;
  Layout          left, right;
  __device__ void operator()(size_t i) const {
    auto x = load(a, at, linear ? i : left.offset(i));
    auto v = x;
    if constexpr (op == Element::abs)
      v = {at == D::CF32 ? hypotf(x.x, x.y) : fabsf(x.x), 0};
    if constexpr (op == Element::exp) {
      float magnitude = expf(x.x);
      if (at == D::CF32 && x.y != 0.f) {
        float sine, cosine;
        sincosf(x.y, &sine, &cosine);
        v = {magnitude * cosine, magnitude * sine};
      } else {
        v = {magnitude, x.y};
      }
    }
    if constexpr (op == Element::square)
      v = at == D::CF32 ? cuCmulf(x, x) : make_cuFloatComplex(x.x * x.x, 0);
    if constexpr (op == Element::conj)
      v = cuConjf(x);
    if constexpr (op == Element::divide || op == Element::divide_or_zero) {
      float denominator = load(b, bt, linear ? i : right.offset(i)).x;
      if (op == Element::divide_or_zero && denominator == 0.f)
        v = {0, 0};
      else
        v = {x.x / denominator, x.y / denominator};
    }
    if constexpr (op == Element::multiply || op == Element::add) {
      auto y = load(b, bt, linear ? i : right.offset(i));
      if constexpr (op == Element::add)
        v = cuCaddf(x, y);
      else if (at == D::CF32 && bt == D::CF32)
        v = cuCmulf(x, y);
      else if (at == D::CF32)
        v = {x.x * y.x, x.y * y.x};
      else if (bt == D::CF32)
        v = {x.x * y.x, x.x * y.y};
      else
        v = {x.x * y.x, 0};
    }
    if constexpr (op == Element::cast) {
      if (ot == D::U8) {
        static_cast<uint8_t *>(out)[i] =
            isfinite(v.x) ? static_cast<uint8_t>(int(fmodf(v.x, 256.f))) : 0;
        return;
      }
    }
    if (ot == D::CF32)
      static_cast<cuFloatComplex *>(out)[i] = v;
    else
      static_cast<float *>(out)[i] = v.x;
  }
};
template <Element op> struct Elementwise {
  static constexpr bool binary = op == Element::add || op == Element::multiply ||
                                 op == Element::divide || op == Element::divide_or_zero;
  static hc::ISyncTaskFactory::Pointwise pointwise(Inputs in, const Json &j) {
    using Scalar = hc::ISyncTaskFactory::ScalarFunction;
    if constexpr (op == Element::divide_or_zero) {
      if (in.size() == 2 && j.empty() && in[0].dtype == D::F32 && in[1].dtype == D::F32)
        return divide_zero_scalar;
    }
    if constexpr (op == Element::multiply) {
      if (in.size() == 2 && j.empty() && in[0].dtype == D::F32 && in[1].dtype == D::CF32)
        return Scalar{D::CF32, "eval",
                      "__device__ cuFloatComplex eval(float x, cuFloatComplex y) { return "
                      "make_cuFloatComplex(x*y.x, x*y.y); }"};
    }
    if constexpr (op == Element::cast) {
      if (in.size() == 1 && in[0].dtype == D::F32 && j.value("target", "") == "U8" &&
          j.value("strategy", "Real") == "Real")
        return byte_scalar;
      if (in.size() == 1 && j.value("target", "") == "F32" &&
          j.value("strategy", "Real") == "Real") {
        if (in[0].dtype == D::U8)
          return Scalar{D::F32, "eval",
                        "__device__ float eval(unsigned char x) { return float(x); }"};
        if (in[0].dtype == D::U16)
          return Scalar{D::F32, "eval",
                        "__device__ float eval(unsigned short x) { return float(x); }"};
      }
    }
    if (in.size() != 1 || !j.empty())
      return std::nullopt;
    if constexpr (op == Element::conj) {
      if (in[0].dtype == D::CF32)
        return Scalar{
            D::CF32, "numpy_conj",
            "__device__ cuFloatComplex numpy_conj(cuFloatComplex x) { return cuConjf(x); }"};
    }
    if constexpr (op == Element::abs) {
      // Match ElementKernel's scaled magnitude for large and subnormal complex inputs.
      if (in[0].dtype == D::CF32)
        return Scalar{D::F32, "numpy_abs",
                      "__device__ float numpy_abs(cuFloatComplex x) { return hypotf(x.x, x.y); }"};
      if (in[0].dtype == D::F32)
        return Scalar{D::F32, "eval", "__device__ float eval(float x) { return fabsf(x); }"};
    }
    if constexpr (op == Element::square) {
      if (in[0].dtype == D::F32)
        return Scalar{D::F32, "eval", "__device__ float eval(float x) { return x * x; }"};
    }
    return std::nullopt;
  }
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == (binary ? 2 : 1), "wrong operand count");
    auto shape = in[0].shape;
    D    t     = in[0].dtype;
    for (auto &a : in)
      require(
          a.dtype == D::CF32 || a.dtype == D::F32 ||
              (op == Element::cast && (a.dtype == D::U8 || a.dtype == D::U16 || a.dtype == D::U32)),
          "unsupported operand dtype");
    if constexpr (binary) {
      auto &b = in[1];
      if constexpr (op == Element::divide || op == Element::divide_or_zero)
        require(b.dtype == D::F32, "division requires a float32 denominator");
      if (b.shape.size() > shape.size())
        shape.insert(shape.begin(), b.shape.size() - shape.size(), 1);
      for (size_t i = 1; i <= b.shape.size(); ++i) {
        auto &n = shape[shape.size() - i];
        auto  m = b.shape[b.shape.size() - i];
        require(n == m || n == 1 || m == 1, "incompatible broadcast");
        n = std::max(n, m);
      }
      if (b.dtype == D::CF32)
        t = D::CF32;
    }
    if constexpr (op == Element::abs)
      t = D::F32;
    if constexpr (op == Element::cast) {
      t = j.at("target").get<D>();
      require((t == D::F32 || t == D::CF32 || (t == D::U8 && in[0].dtype == D::F32)) &&
                  j.value("strategy", std::string("Real")) == "Real",
              "unsupported cast");
    }
    return result(in, {dense(shape, t)});
  }
  static Launch prepare(const Result &r, const Json &, cudaStream_t s) {
    auto a = r.input_descs[0], b = binary ? r.input_descs[1] : a, o = r.output_descs[0];
    auto l = layout(a, o.shape), k = layout(b, o.shape);
    bool linear = compact(a) && compact(b) && a.shape == o.shape && b.shape == o.shape;
    return [=](Context &c) {
      auto x = c.inputs[0].data(), y = binary ? c.inputs[1].data() : x;
      auto z = c.outputs[0].data();
      if (linear)
        map(o.num_elements(), s, ElementKernel<op, true>{x, y, z, a.dtype, b.dtype, o.dtype, l, k});
      else
        map(o.num_elements(), s,
            ElementKernel<op, false>{x, y, z, a.dtype, b.dtype, o.dtype, l, k});
    };
  }
};
void register_elementwise(hc::Registry &r) {
  bind<Elementwise<Element::abs>>(r, "numpy.abs");
  bind<Elementwise<Element::exp>>(r, "numpy.exp");
  bind<Elementwise<Element::conj>>(r, "numpy.conj");
  bind<Elementwise<Element::square>>(r, "numpy.square");
  bind<Elementwise<Element::add>>(r, "numpy.add");
  bind<Elementwise<Element::multiply>>(r, "numpy.multiply");
  bind<Elementwise<Element::divide>>(r, "numpy.divide");
  bind<Elementwise<Element::divide_or_zero>>(r, "numpy.divide_or_zero");
  bind<Elementwise<Element::cast>>(r, "numpy.astype");
}
} // namespace numpy
