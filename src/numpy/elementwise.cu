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

#include "complex_product.cuh"
#include "detail.cuh"
#include "metadata.hh"
#include <math_constants.h>
namespace numpy {
enum class Element {
  abs,
  square,
  conj,
  exp,
  add,
  multiply,
  divide,
  subtract,
  greater,
  finite,
  floor,
  cast
};

__device__ cuFloatComplex load(const void *p, D t, std::ptrdiff_t i) {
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
struct Contiguous {
  bool scalar;
  __device__ std::ptrdiff_t offset(size_t i) const { return scalar ? 0 : std::ptrdiff_t(i); }
};

template <Element op, class Index> struct ElementKernel {
  const void     *a, *b;
  void           *out;
  D               at, bt, ot;
  Index           left, right;
  __device__ void operator()(size_t i) const {
    auto x = load(a, at, left.offset(i));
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
      v = at == D::CF32 ? complex_square(x) : make_cuFloatComplex(x.x * x.x, 0);
    if constexpr (op == Element::conj)
      v = cuConjf(x);
    if constexpr (op == Element::divide) {
      float denominator = load(b, bt, right.offset(i)).x;
      v                 = {x.x / denominator, x.y / denominator};
    }
    if constexpr (op == Element::subtract)
      v = {x.x - load(b, bt, right.offset(i)).x, 0};
    if constexpr (op == Element::greater) {
      auto y                         = load(b, bt, right.offset(i));
      static_cast<uint8_t *>(out)[i] = x.x > y.x;
      return;
    }
    if constexpr (op == Element::finite) {
      static_cast<uint8_t *>(out)[i] = isfinite(x.x) && isfinite(x.y);
      return;
    }
    if constexpr (op == Element::floor)
      v = {floorf(x.x), 0};
    if constexpr (op == Element::multiply || op == Element::add) {
      auto y = load(b, bt, right.offset(i));
      if constexpr (op == Element::add)
        v = cuCaddf(x, y);
      else if (at == D::CF32 && bt == D::CF32)
        v = complex_product(x, y);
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
  static constexpr auto primitive = [] {
    using P = opt::Primitive;
    switch (op) {
    case Element::abs:      return P::magnitude;
    case Element::square:   return P::square;
    case Element::exp:      return P::exponential;
    case Element::conj:     return P::conjugate;
    case Element::add:      return P::add;
    case Element::multiply: return P::multiply;
    case Element::divide:   return P::divide;
    case Element::subtract: return P::subtract;
    case Element::cast:     return P::convert;
    case Element::floor:
    case Element::greater:
    case Element::finite:   return P::decision;
    default:                return P::opaque;
    }
  }();
  static constexpr bool signed_strides = true;
  static constexpr bool binary         = op == Element::add || op == Element::multiply ||
                                         op == Element::divide || op == Element::subtract ||
                                         op == Element::greater;
  static hc::ISyncTaskFactory::Pointwise pointwise(Inputs in, const Json &j) {
    using Scalar = hc::ISyncTaskFactory::ScalarFunction;
    if constexpr (op == Element::divide) {
      if (in.size() == 2 && j.empty() && in[0].dtype == D::CF32 && in[1].dtype == D::F32)
        return Scalar{D::CF32, "eval",
                      "__device__ cuFloatComplex eval(cuFloatComplex x,float y){return "
                      "make_cuFloatComplex(x.x/y,x.y/y);}"};
    }
    if constexpr (op == Element::greater) {
      if (in.size() == 2 && j.empty() && in[0].dtype == D::F32 && in[1].dtype == D::F32)
        return Scalar{D::U8, "eval", "__device__ unsigned char eval(float x,float y){return x>y;}"};
    }
    if (in.size() == 1 && j.empty() && in[0].dtype == D::F32) {
      if constexpr (op == Element::finite)
        return Scalar{D::U8, "eval", "__device__ unsigned char eval(float x){return isfinite(x);}"};
      if constexpr (op == Element::floor)
        return Scalar{D::F32, "eval", "__device__ float eval(float x){return floorf(x);}"};
    }
    if constexpr (op == Element::add || op == Element::multiply || op == Element::divide ||
                  op == Element::subtract) {
      const bool guard_hint = op == Element::divide && j.size() == 1 &&
                              j.contains("_allow_product_fft_rounding") &&
                              j.at("_allow_product_fft_rounding") == true;
      if (in.size() == 2 && (j.empty() || guard_hint) &&
          in[0].dtype == D::F32 && in[1].dtype == D::F32) {
        if constexpr (op == Element::subtract)
          return Scalar{D::F32, "eval", "__device__ float eval(float x,float y){return x-y;}"};
        if constexpr (op == Element::add)
          return Scalar{D::F32, "eval", "__device__ float eval(float x,float y){return x+y;}"};
        if constexpr (op == Element::divide)
          return Scalar{D::F32, "eval", "__device__ float eval(float x,float y){return x/y;}"};
        return Scalar{D::F32, "eval", "__device__ float eval(float x,float y){return x*y;}"};
      }
    }
    if constexpr (op == Element::multiply) {
      if (in.size() == 2 && j.empty() && in[0].dtype == D::CF32 && in[1].dtype == D::CF32)
        return Scalar{D::CF32, "complex_product", complex_product_source()};
      if (in.size() == 2 && j.empty() && in[0].dtype == D::F32 && in[1].dtype == D::CF32)
        return Scalar{D::CF32, "eval",
                      "__device__ cuFloatComplex eval(float x, cuFloatComplex y) { return "
                      "make_cuFloatComplex(x*y.x, x*y.y); }"};
    }
    if constexpr (op == Element::cast) {
      if (in.size() == 1 && in[0].dtype == D::F32 && j.value("target", "") == "U8" &&
          j.value("strategy", "Real") == "Real")
        // All finite float32 values of magnitude >= 2^31 are multiples of 256.
        // Below that threshold, integer narrowing gives the required wrapping.
        return Scalar{D::U8, "to_byte",
                      "__device__ unsigned char to_byte(float x) { return fabsf(x) < 0x1p31f ? "
                      "static_cast<unsigned char>(int(x)) : 0; }"};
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
    if constexpr (op == Element::exp) {
      if (in[0].dtype == D::CF32)
        return Scalar{D::CF32, "eval",
                      "__device__ cuFloatComplex eval(cuFloatComplex x){float m=expf(x.x);"
                      "if(x.y==0.f)return make_cuFloatComplex(m,x.y);"
                      "float s,c;sincosf(x.y,&s,&c);return make_cuFloatComplex(m*c,m*s);}"};
    }
    if constexpr (op == Element::conj) {
      if (in[0].dtype == D::CF32)
        return Scalar{
            D::CF32, "numpy_conj",
            "__device__ cuFloatComplex numpy_conj(cuFloatComplex x) { return cuConjf(x); }"
            "__device__ double2 numpy_conj(double2 x) { return make_double2(x.x, -x.y); }"};
    }
    if constexpr (op == Element::abs) {
      // Match ElementKernel's scaled magnitude for large and subnormal complex inputs.
      if (in[0].dtype == D::CF32)
        return Scalar{D::F32, "numpy_abs",
                      "__device__ float numpy_abs(cuFloatComplex x) { return hypotf(x.x, x.y); }"
                      "__device__ double numpy_abs(double2 x) { return hypot(x.x, x.y); }"};
      if (in[0].dtype == D::F32)
        return Scalar{D::F32, "eval", "__device__ float eval(float x) { return fabsf(x); }"
                                     "__device__ double eval(double x) { return fabs(x); }"};
    }
    if constexpr (op == Element::square) {
      if (in[0].dtype == D::CF32)
        return Scalar{D::CF32, "complex_square", complex_square_source()};
      if (in[0].dtype == D::F32)
        return Scalar{D::F32, "eval", "__device__ float eval(float x) { return x * x; }"
                                     "__device__ double eval(double x) { return x * x; }"};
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
    if constexpr (op == Element::floor || op == Element::subtract || op == Element::greater)
      for (auto &a : in)
        require(a.dtype == D::F32, "expected float32 operands");
    if constexpr (op == Element::finite || op == Element::greater)
      t = D::U8;
    if constexpr (binary) {
      auto &b = in[1];
      if constexpr (op == Element::divide)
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
    return pure_result(in, {dense(shape, t)});
  }
  static Launch prepare(const Result &r, const Json &, cudaStream_t s) {
    auto a = r.input_descs[0], b = binary ? r.input_descs[1] : a, o = r.output_descs[0];
    auto l = layout(a, o.shape), k = layout(b, o.shape);
    Contiguous left{a.num_elements() == 1}, right{b.num_elements() == 1};
    bool linear = (left.scalar || (compact(a) && a.shape == o.shape)) &&
                  (right.scalar || (compact(b) && b.shape == o.shape));
    return [=](Context &c) {
      auto x = c.inputs[0].data(), y = binary ? c.inputs[1].data() : x;
      auto z = c.outputs[0].data();
      if (linear)
        map(o.num_elements(), s,
            ElementKernel<op, Contiguous>{x, y, z, a.dtype, b.dtype, o.dtype, left, right});
      else
        map(o.num_elements(), s,
            ElementKernel<op, Layout>{x, y, z, a.dtype, b.dtype, o.dtype, l, k});
    };
  }
};
template <bool select> struct TernaryKernel {
  const void     *a, *b, *c;
  void           *out;
  D               at, bt, ct, ot;
  Layout          first, second, third;
  __device__ void operator()(size_t i) const {
    float x = load(a, at, first.offset(i)).x;
    if constexpr (select) {
      auto v = x != 0.f ? load(b, bt, second.offset(i)) : load(c, ct, third.offset(i));
      if (ot == D::CF32)
        static_cast<cuFloatComplex *>(out)[i] = v;
      else
        static_cast<float *>(out)[i] = v.x;
    } else {
      float low = load(b, bt, second.offset(i)).x, high = load(c, ct, third.offset(i)).x;
      static_cast<float *>(out)[i] =
          isnan(x) || isnan(low) || isnan(high) ? CUDART_NAN_F : fminf(high, fmaxf(low, x));
    }
  }
};
template <bool select> struct Ternary {
  static constexpr auto primitive = select ? opt::Primitive::select : opt::Primitive::clip;
  static constexpr bool              signed_strides = true;
  static hc::ITaskFactory::Pointwise pointwise(Inputs in, const Json &) {
    using Scalar = hc::ITaskFactory::ScalarFunction;
    if constexpr (select) {
      if (in.size() == 3 && in[1].dtype == D::CF32 && in[2].dtype == D::F32)
        return Scalar{D::CF32, "eval",
                      "__device__ cuFloatComplex eval(float cond,cuFloatComplex x,float y){"
                      "return cond!=0.f?x:make_cuFloatComplex(y,0.f);}"};
    }
    if (in.size() != 3 || in[1].dtype != D::F32 || in[2].dtype != D::F32)
      return std::nullopt;
    if constexpr (select)
      return Scalar{D::F32, "eval",
                    "__device__ float eval(float cond,float x,float y){return cond!=0.f?x:y;}"};
    return Scalar{D::F32, "eval",
                  "__device__ float eval(float x,float low,float high){return "
                  "isnan(x)||isnan(low)||isnan(high)?CUDART_NAN_F:fminf(high,fmaxf(low,x));}"};
  }
  static Result infer(Inputs in, const Json &) {
    require(in.size() == 3, "expected three operands");
    D t = D::F32;
    if constexpr (select) {
      require(in[0].dtype == D::U8 || in[0].dtype == D::F32,
              "expected a mask or float32 condition");
      for (auto &a : in.subspan(1)) {
        require(a.dtype == D::F32 || a.dtype == D::CF32, "expected floating values");
        if (a.dtype == D::CF32)
          t = D::CF32;
      }
    } else {
      for (auto &a : in)
        require(a.dtype == D::F32, "clip expects float32");
    }
    Shape shape;
    for (auto &a : in) {
      if (shape.size() < a.rank())
        shape.insert(shape.begin(), a.rank() - shape.size(), 1);
      for (size_t i = 1; i <= a.rank(); ++i) {
        auto &n = shape[shape.size() - i];
        auto  m = a.shape[a.rank() - i];
        require(n == m || n == 1 || m == 1, "incompatible broadcast");
        n = std::max(n, m);
      }
    }
    return pure_result(in, {dense(shape, t)});
  }
  static Launch prepare(const Result &r, const Json &, cudaStream_t s) {
    auto a = r.input_descs[0], b = r.input_descs[1], c = r.input_descs[2], out = r.output_descs[0];
    auto first = layout(a, out.shape), second = layout(b, out.shape), third = layout(c, out.shape);
    return [=](Context &ctx) {
      map(out.num_elements(), s,
          TernaryKernel<select>{ctx.inputs[0].data(), ctx.inputs[1].data(), ctx.inputs[2].data(),
                                ctx.outputs[0].data(), a.dtype, b.dtype, c.dtype, out.dtype, first,
                                second, third});
    };
  }
};
void register_elementwise(hc::Registry &r) {
  r.register_sync(
      "numpy.greater",
      std::make_unique<opt::Declared<Factory<Elementwise<Element::greater>>, opt::Law::unknown>>());
  r.register_sync(
      "numpy.abs",
      std::make_unique<opt::Declared<Factory<Elementwise<Element::abs>>, opt::Law::invariant>>());
  r.register_sync(
      "numpy.exp",
      std::make_unique<opt::Declared<Factory<Elementwise<Element::exp>>, opt::Law::unknown>>());
  r.register_sync(
      "numpy.conj",
      std::make_unique<opt::Declared<Factory<Elementwise<Element::conj>>, opt::Law::conjugate>>());
  r.register_sync(
      "numpy.square",
      std::make_unique<
          opt::Declared<Factory<Elementwise<Element::square>>, opt::Law::equivariant>>());
  r.register_sync(
      "numpy.add",
      std::make_unique<opt::Declared<Factory<Elementwise<Element::add>>, opt::Law::unknown>>());
  r.register_sync(
      "numpy.multiply",
      std::make_unique<
          opt::Declared<Factory<Elementwise<Element::multiply>>, opt::Law::equivariant>>());
  r.register_sync(
      "numpy.divide",
      std::make_unique<opt::Declared<Factory<Elementwise<Element::divide>>, opt::Law::unknown>>());
  r.register_sync("numpy.subtract",
                  std::make_unique<
                      opt::Declared<Factory<Elementwise<Element::subtract>>, opt::Law::unknown>>());
  r.register_sync(
      "numpy.floor",
      std::make_unique<opt::Declared<Factory<Elementwise<Element::floor>>, opt::Law::unknown>>());
  r.register_sync("numpy.isfinite",
                  std::make_unique<
                      opt::Declared<Factory<Elementwise<Element::finite>>, opt::Law::invariant>>());
  r.register_sync("numpy.where",
                  std::make_unique<opt::Declared<Factory<Ternary<true>>, opt::Law::unknown>>());
  r.register_sync("numpy.clip",
                  std::make_unique<opt::Declared<Factory<Ternary<false>>, opt::Law::unknown>>());
  r.register_sync(
      "numpy.astype",
      std::make_unique<opt::Declared<Factory<Elementwise<Element::cast>>, opt::Law::unknown>>());
}
} // namespace numpy
