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
#include "holoflow/core/tensor_transport.hh"
#include "metadata.hh"
#include <cmath>
#include <limits>
#include <utility>
namespace numpy {
struct RangeKernel {
  float          *output;
  double          start, step;
  __device__ void operator()(size_t i) const {
    output[i] = static_cast<float>(start + static_cast<double>(i) * step);
  }
};

struct Arange {
  static constexpr auto primitive = opt::Primitive::range;
  static Result infer(Inputs inputs, const Json &settings) {
    require(inputs.empty() && settings.at("dtype") == "F32" && settings.at("device") == "Device",
            "numpy.arange requires float32 device output");
    const double start = settings.at("start"), stop = settings.at("stop"),
                 step = settings.at("step");
    require(std::isfinite(start) && std::isfinite(stop) && std::isfinite(step) && step != 0,
            "numpy.arange requires finite bounds and a nonzero step");
    const double count = std::ceil((stop - start) / step);
    require(count >= 1 && count <= INT_MAX, "numpy.arange requires a nonempty supported range");
    return pure_result(inputs, {dense({static_cast<size_t>(count)}, D::F32)});
  }

  static Launch prepare(const Result &r, const Json &settings, cudaStream_t stream) {
    const size_t count = r.output_descs.front().num_elements();
    const double start = settings.at("start"), step = settings.at("step");
    return
        [=](Context &c) { map(count, stream, RangeKernel{ptr<float>(c.outputs[0]), start, step}); };
  }
};

template <bool scalar> struct Constant {
  static constexpr auto primitive = scalar ? opt::Primitive::scalar : opt::Primitive::literal;
  static Result infer(Inputs in, const Json &j) {
    require(in.empty(), "constant accepts no inputs");
    auto t = j.at("dtype").get<D>();
    auto o = dense(scalar ? Shape{} : j.at("shape").get<Shape>(), t);
    require(
        o.shape.size() <= 12 && o.num_elements() &&
            (t == D::F32 || (scalar && t == D::CF32) || (!scalar && (t == D::U8 || t == D::U32))),
        "invalid constant descriptor");
    if (!scalar)
      require(j.at("values").size() == o.num_elements(), "constant value count");
    return pure_result(in, {o});
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t stream) {
    const auto  &o     = r.output_descs[0];
    const size_t count = o.num_bytes();
    auto         bytes = std::make_shared<curaii::unique_host_ptr<uint8_t>>(
        curaii::make_unique_host_ptr<uint8_t>(count));
    for (size_t i = 0; i < o.num_elements(); ++i) {
      auto &v = scalar ? j.at("value") : j.at("values").at(i);
      if (o.dtype == D::CF32) {
        cuFloatComplex x{v.get<float>(), j.value("imag", 0.f)};
        memcpy(bytes->get(), &x, sizeof(x));
      } else if (o.dtype == D::F32) {
        auto x = v.get<float>();
        memcpy(bytes->get() + 4 * i, &x, 4);
      } else if (o.dtype == D::U32) {
        auto x = v.get<uint32_t>();
        memcpy(bytes->get() + 4 * i, &x, 4);
      } else
        bytes->get()[i] = v.get<uint8_t>();
    }
    return [=](Context &c) {
      CUDA_CHECK(cudaMemcpyAsync(c.outputs[0].data(), bytes->get(), count, cudaMemcpyHostToDevice,
                                 stream));
    };
  }
};
// Check byte strides before converting them to element strides. A singleton
// dimension never advances an address and can have any stride.
static bool contiguous(const hc::TDesc &a) {
  // Scalar descriptors may carry one storage stride despite having no axes.
  if (a.rank() == 0)
    return true;
  require(a.rank() <= 12 && a.strides.size() == a.rank(), "invalid transfer layout");
  size_t stride = hc::size_of(a.dtype);
  for (size_t d = a.rank(); d-- > 0;) {
    if (a.shape[d] > 1 && !std::cmp_equal(a.strides[d], stride))
      return false;
    stride *= a.shape[d];
  }
  return true;
}
struct Transfer {
  const uint8_t  *src;
  uint8_t        *dst;
  Layout          from, to;
  size_t          bytes;
  __device__ void operator()(size_t i) const {
    const auto a = from.offset(i) * std::ptrdiff_t(bytes);
    const auto b = to.offset(i) * std::ptrdiff_t(bytes);
    for (size_t k = 0; k < bytes; ++k)
      dst[b + std::ptrdiff_t(k)] = src[a + std::ptrdiff_t(k)];
  }
};
static std::ptrdiff_t index_value(const Json &v) {
  require(v.is_number_integer() && (!v.is_number_unsigned() || v.get<uint64_t>() <= PTRDIFF_MAX),
          "invalid or out-of-range slice index");
  return v.get<std::ptrdiff_t>();
}

static std::ptrdiff_t scale_stride(std::ptrdiff_t stride, std::ptrdiff_t step) {
  const auto   magnitude = [](auto x) { return x < 0 ? 0 - size_t(x) : size_t(x); };
  const size_t limit     = size_t(PTRDIFF_MAX) + ((stride < 0) != (step < 0));
  require(!stride || magnitude(step) <= limit / magnitude(stride), "stride overflow");
  return stride * step;
}

// A view can repartition each contiguous run, but cannot span a stride discontinuity.
std::optional<hc::TDesc::Strides> reshape_strides(const hc::TDesc &a, const Shape &shape) {
  hc::TDesc::Strides strides(shape.size());
  size_t             end = shape.size(), run = 1;
  std::ptrdiff_t     step = hc::size_of(a.dtype);
  for (size_t d = a.rank(); d-- > 0;) {
    if (a.shape[d] == 1)
      continue;
    if (run == 1)
      step = a.strides[d];
    run *= a.shape[d];
    size_t before = d;
    while (before && a.shape[before - 1] == 1)
      --before;
    if (before && a.strides[before - 1] == scale_stride(step, std::ptrdiff_t(run)))
      continue;
    size_t covered = 1;
    while (end && (covered < run || shape[end - 1] == 1)) {
      --end;
      strides[end] = scale_stride(step, std::ptrdiff_t(covered));
      covered *= shape[end];
    }
    if (covered != run)
      return std::nullopt;
    run = 1;
  }
  while (end) {
    --end;
    if (shape[end] != 1)
      return std::nullopt;
    strides[end] = step;
  }
  return strides;
}
enum class ArrayOp { reshape, transpose, slice, copy, concatenate };
template <ArrayOp op> struct Array {
  static constexpr auto primitive = [] {
    using P = opt::Primitive;
    switch (op) {
    case ArrayOp::reshape:     return P::reshape;
    case ArrayOp::transpose:   return P::permute;
    case ArrayOp::slice:       return P::slice;
    case ArrayOp::copy:        return P::copy;
    case ArrayOp::concatenate: return P::concatenate;
    }
    return P::opaque;
  }();
  static constexpr bool signed_strides = true;
  static Result         infer(Inputs in, const Json &j) {
    require(!in.empty() && (op == ArrayOp::concatenate || in.size() == 1), "array operand count");
    auto a = in[0], o = a;
    bool alias = true;
    if constexpr (op == ArrayOp::reshape) {
      auto   shape = j.at("shape").get<std::vector<int64_t>>();
      Shape  dims;
      int    unknown = -1;
      size_t product = 1;
      for (auto n : shape) {
        if (n == -1) {
          require(unknown < 0, "multiple inferred dimensions");
          unknown = narrow(dims.size());
          n       = 1;
        }
        require(n > 0 && size_t(n) <= a.num_elements() / product, "invalid reshape dimension");
        product *= size_t(n);
        dims.push_back(size_t(n));
      }
      if (unknown >= 0)
        dims[unknown] = a.num_elements() / product;
      o = dense(dims, a.dtype);
      require(o.num_elements() == a.num_elements(), "reshape size mismatch");
      auto strides = reshape_strides(a, dims);
      alias        = strides.has_value();
      if (j.contains("copy") && !j["copy"].is_null()) {
        if (j["copy"].get<bool>())
          alias = false;
        else
          require(alias, "reshape requires a copy");
      }
      if (alias) {
        o.strides = dims.empty() ? hc::TDesc::Strides{std::ptrdiff_t(hc::size_of(a.dtype))}
                                 : std::move(*strides);
        o.offset  = a.offset;
      }
    }
    if constexpr (op == ArrayOp::transpose) {
      auto axes = j.at("axes").get<std::vector<int>>();
      require(axes.size() == a.shape.size(), "transpose axes");
      std::vector<bool> seen(axes.size());
      for (size_t i = 0; i < axes.size(); ++i) {
        int k = axis(axes[i], axes.size());
        require(!seen[k], "duplicate axis");
        seen[k]      = true;
        o.shape[i]   = a.shape[k];
        o.strides[i] = a.strides[k];
      }
    }
    if constexpr (op == ArrayOp::slice) {
      const auto &items = j.at("slices");
      require(items.size() <= a.shape.size(), "too many slice indices");
      o.shape.clear();
      o.strides.clear();
      // The input range bounds every normalized start, including chained reversals.
      auto origin = std::ptrdiff_t(a.offset);
      for (size_t d = 0; d < a.rank(); ++d) {
        const std::ptrdiff_t n     = narrow(a.shape[d]);
        std::ptrdiff_t       start = 0, step = 1, count = n;
        bool                 drop = false;
        if (d < items.size()) {
          const auto &v = items[d];
          if (v.is_number_integer()) {
            start = index_value(v);
            if (start < 0)
              start += n;
            require(start >= 0 && start < n, "index out of range");
            drop = true;
          } else {
            if (v.contains("step") && !v["step"].is_null())
              step = index_value(v["step"]);
            require(step != 0, "slice step cannot be zero");
            const bool reverse = step < 0;
            auto       bound   = [&](const char *key, std::ptrdiff_t fallback) {
              // An omitted negative stop precedes element zero. An explicit -1 is the last element.
              if (!v.contains(key) || v[key].is_null())
                return fallback;
              auto value = index_value(v[key]);
              if (value < 0)
                value += n;
              return std::clamp(value, std::ptrdiff_t(reverse ? -1 : 0), n - reverse);
            };
            start           = bound("start", reverse ? n - 1 : 0);
            const auto stop = bound("stop", reverse ? -1 : n);
            require(reverse ? start > stop : start < stop, "expected nonempty slice");
            count = 1 + (stop - start + (reverse ? 1 : -1)) / step;
          }
        }
        origin += start * a.strides[d];
        if (!drop) {
          o.shape.push_back(size_t(count));
          o.strides.push_back(scale_stride(a.strides[d], step));
        }
      }
      o.offset = size_t(origin);
    }
    if (o.shape.empty()) {
      o.shape   = {1};
      o.strides = {std::ptrdiff_t(hc::size_of(o.dtype))};
    }
    if constexpr (op == ArrayOp::copy) {
      o     = dense(a.shape, a.dtype);
      alias = false;
    }
    if constexpr (op == ArrayOp::concatenate) {
      auto shape = a.shape;
      int  d     = axis(j.value("axis", 0), shape.size());
      shape[d]   = 0;
      for (auto &b : in) {
        require(a.dtype == b.dtype && a.shape.size() == b.shape.size(),
                "concatenate rank or dtype");
        for (size_t k = 0; k < shape.size(); ++k)
          if (k != size_t(d))
            require(a.shape[k] == b.shape[k], "concatenate shape");
        require(b.shape[d] <= std::numeric_limits<size_t>::max() - shape[d],
                "concatenate axis overflow");
        shape[d] += b.shape[d];
      }
      o     = dense(shape, a.dtype);
      alias = false;
    }
    if (!alias)
      require(o.num_elements() <= std::numeric_limits<size_t>::max() / hc::size_of(o.dtype),
              "array byte count overflow");
    return pure_result(in, {o}, alias);
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t s) {
    if (!r.in_place.empty())
      return [](Context &) {};
    struct Segment {
      size_t offset, count;
      bool   linear;
      Layout from, to;
    };
    auto       o     = r.output_descs[0];
    const auto bytes = hc::size_of(o.dtype);
    size_t     d = 0, offset = 0;
    if constexpr (op == ArrayOp::concatenate)
      d = static_cast<size_t>(axis(j.value("axis", 0), o.shape.size()));
    std::vector<Segment> segments;
    segments.reserve(r.input_descs.size());
    for (const auto &a : r.input_descs) {
      // Narrow only the destination shape, keeping the full output strides.
      if constexpr (op == ArrayOp::concatenate)
        o.shape[d] = a.shape[d];
      auto &part = segments.emplace_back(
          Segment{offset, a.num_elements(), contiguous(a) && contiguous(o), {}, {}});
      if (!part.linear) {
        part.from = layout(a);
        part.to   = layout(o);
      }
      if constexpr (op == ArrayOp::concatenate)
        offset += a.shape[d] * o.strides[d];
    }
    return [segments = std::move(segments), bytes, s](Context &c) {
      for (size_t i = 0; i < segments.size(); ++i) {
        const auto &part = segments[i];
        auto       *src  = ptr<uint8_t>(c.inputs[i]);
        auto       *dst  = ptr<uint8_t>(c.outputs[0]) + part.offset;
        if (part.linear)
          CUDA_CHECK(cudaMemcpyAsync(dst, src, part.count * bytes, cudaMemcpyDeviceToDevice, s));
        else
          map(part.count, s, Transfer{src, dst, part.from, part.to, bytes});
      }
    };
  }
};

// -------------------------------------------------------------------------------------------------
// Padding
// -------------------------------------------------------------------------------------------------

enum class Boundary { constant, edge, reflect, symmetric, wrap };

struct Padding {
  Layout   source;
  size_t   extent[12]{};
  int64_t  before[12]{};
  Boundary mode;

  __device__ int64_t index(int64_t x, int64_t n) const {
    if (0 <= x && x < n)
      return x;
    if (mode == Boundary::constant)
      return -1;
    if (n == 1 || mode == Boundary::edge)
      return x < 0 ? 0 : n - 1;

    // Reflect excludes each endpoint, symmetric includes it on both sides of the fold.
    const int64_t period = mode == Boundary::wrap ? n : 2 * (n - (mode == Boundary::reflect));
    x %= period;
    if (x < 0)
      x += period;
    return x < n ? x : period - x - (mode == Boundary::symmetric);
  }
};

template <class T> struct PadKernel {
  Padding  pad;
  const T *input;
  T       *output;
  T        fill;

  __device__ void operator()(size_t i) const {
    size_t remaining = i, offset = 0;
    for (int d = pad.source.rank - 1; d >= 0; --d) {
      auto x = pad.index(int64_t(remaining % pad.extent[d]) - pad.before[d], pad.source.shape[d]);
      if (x < 0) {
        output[i] = fill;
        return;
      }
      remaining /= pad.extent[d];
      offset += size_t(x) * pad.source.stride[d];
    }
    output[i] = input[offset];
  }
};

struct Pad {
  static Boundary boundary(const Json &j) {
    const auto &mode = j.at("mode");
    if (mode == "constant")
      return Boundary::constant;
    if (mode == "edge")
      return Boundary::edge;
    if (mode == "reflect")
      return Boundary::reflect;
    if (mode == "symmetric")
      return Boundary::symmetric;
    if (mode == "wrap")
      return Boundary::wrap;
    throw std::invalid_argument("unsupported numpy.pad mode");
  }

  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 1 && (in[0].dtype == D::F32 || in[0].dtype == D::CF32),
            "numpy.pad expects float32 or complex64");
    const auto &a      = in[0];
    const auto &widths = j.at("pad_width");
    (void)boundary(j);
    require(a.strides.size() == a.rank() && a.offset % hc::size_of(a.dtype) == 0,
            "invalid numpy.pad layout");
    require(a.rank() && widths.is_array() && widths.size() == a.rank(),
            "numpy.pad expects a pair of widths per axis");
    auto shape = a.shape;
    for (size_t d = 0; d < a.rank(); ++d) {
      require(widths[d].is_array() && widths[d].size() == 2, "invalid numpy.pad width pair");
      require(a.strides[d] % hc::size_of(a.dtype) == 0, "unaligned numpy.pad stride");
      for (const auto &width : widths[d]) {
        constexpr size_t limit = INT64_MAX / 2;
        require(width.is_number_integer() && shape[d] <= limit &&
                    width.get<size_t>() <= limit - shape[d],
                "invalid numpy.pad width");
        shape[d] += width.get<size_t>();
      }
    }
    auto out = dense(std::move(shape), a.dtype);
    require(out.num_elements() <= SIZE_MAX / hc::size_of(a.dtype), "numpy.pad size overflow");
    return pure_result(in, {out});
  }

  static Launch prepare(const Result &r, const Json &j, cudaStream_t s) {
    const auto &out = r.output_descs[0];
    Padding     pad{};
    pad.source = layout(r.input_descs[0]);
    pad.mode   = boundary(j);
    for (size_t d = 0; d < out.rank(); ++d) {
      pad.extent[d] = out.shape[d];
      pad.before[d] = j.at("pad_width")[d][0].get<int64_t>();
    }
    const auto count   = out.num_elements();
    const auto fill    = j.value("constant_values", 0.f);
    const bool complex = out.dtype == D::CF32;
    return [=](Context &c) {
      if (complex)
        map(count, s,
            PadKernel<cuFloatComplex>{pad, ptr<cuFloatComplex>(c.inputs[0]),
                                      ptr<cuFloatComplex>(c.outputs[0]),
                                      make_cuFloatComplex(fill, 0.f)});
      else
        map(count, s,
            PadKernel<float>{pad, ptr<float>(c.inputs[0]), ptr<float>(c.outputs[0]), fill});
    };
  }
};

// -------------------------------------------------------------------------------------------------
// Indexed selection
// -------------------------------------------------------------------------------------------------

template <class T, bool along> struct GatherKernel {
  const T        *source;
  const uint32_t *indices;
  T              *dest;
  Layout          input, index;
  size_t          extent, width;

  __device__ void operator()(size_t i) const {
    const auto selected = indices[index.offset(along ? i : i / width)];
    const auto pos      = along ? (i / width) * extent + selected : selected * width + i % width;
    dest[i]             = selected < extent ? source[input.offset(pos)] : T{};
  }
};

template <bool along> struct Gather {
  static constexpr auto primitive = along ? opt::Primitive::opaque : opt::Primitive::gather;
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 2 && in[1].dtype == D::U32 && in[0].rank() > 0 &&
                (in[0].dtype == D::F32 || in[0].dtype == D::CF32 || in[0].dtype == D::U32),
            "expected float32, complex64 or uint32 array and uint32 indices");
    auto shape = in[1].shape;
    if constexpr (along) {
      require(in[0].rank() == 2 && in[1].rank() == 2 && in[0].shape[0] == shape[0] &&
                  axis(j.at("axis").get<int>(), 2) == 1,
              "take_along_axis expects matrices with matching row counts and axis 1");
    } else if (!j.at("axis").is_null()) {
      require(j.at("axis") == 0, "take supports axis 0 or None");
      shape.insert(shape.end(), in[0].shape.begin() + 1, in[0].shape.end());
    }
    require(shape.size() <= 12, "take result rank exceeds 12");
    return pure_result(in, {dense(std::move(shape), in[0].dtype)});
  }

  static Launch prepare(const Result &r, const Json &j, cudaStream_t s) {
    const auto &a = r.input_descs[0], &b = r.input_descs[1];
    auto        input = layout(a), index = layout(b);
    auto        count = r.output_descs[0].num_elements();
    auto extent       = along ? a.shape[1] : j.at("axis").is_null() ? a.num_elements() : a.shape[0];
    auto width        = along ? b.shape[1] : a.num_elements() / extent;
    auto build        = [=]<class T>() -> Launch {
      return [=](Context &c) {
        map(count, s,
            GatherKernel<T, along>{ptr<T>(c.inputs[0]), ptr<uint32_t>(c.inputs[1]),
                                   ptr<T>(c.outputs[0]), input, index, extent, width});
      };
    };
    if (a.dtype == D::CF32)
      return build.template operator()<cuFloatComplex>();
    if (a.dtype == D::U32)
      return build.template operator()<uint32_t>();
    return build.template operator()<float>();
  }
};

void register_arrays(hc::Registry &r) {
  bind<Gather<false>>(r, "numpy.take");
  bind<Gather<true>>(r, "numpy.take_along_axis");
  bind<Arange>(r, "numpy.arange");
  bind<Constant<true>>(r, "numpy.scalar");
  bind<Constant<false>>(r, "numpy.array");
  bind<Array<ArrayOp::reshape>>(r, "numpy.reshape");
  r.register_sync(
      "numpy.transpose",
      std::make_unique<opt::Declared<Factory<Array<ArrayOp::transpose>>, opt::Law::permutation>>());
  bind<Array<ArrayOp::slice>>(r, "numpy.slice");
  r.register_sync("numpy.copy", hc::detail::transport_factory<Factory<Array<ArrayOp::copy>>>());
  bind<Array<ArrayOp::concatenate>>(r, "numpy.concatenate");
  bind<Pad>(r, "numpy.pad");
}
} // namespace numpy
