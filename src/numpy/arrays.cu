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

#include "autoscale.cuh"
#include "detail.cuh"
#include "scale_scalars.hh"
#include <cmath>
namespace numpy {
struct RangeKernel {
  float          *output;
  double          start, step;
  __device__ void operator()(size_t i) const {
    output[i] = static_cast<float>(start + static_cast<double>(i) * step);
  }
};

struct Arange {
  static Result infer(Inputs inputs, const Json &settings) {
    require(inputs.empty() && settings.at("dtype") == "F32" && settings.at("device") == "Device",
            "numpy.arange requires float32 device output");
    const double start = settings.at("start"), stop = settings.at("stop"),
                 step = settings.at("step");
    require(std::isfinite(start) && std::isfinite(stop) && std::isfinite(step) && step != 0,
            "numpy.arange requires finite bounds and a nonzero step");
    const double count = std::ceil((stop - start) / step);
    require(count >= 1 && count <= INT_MAX, "numpy.arange requires a nonempty supported range");
    return result(inputs, {dense({static_cast<size_t>(count)}, D::F32)});
  }

  static Launch prepare(const Result &r, const Json &settings, cudaStream_t stream) {
    const size_t count = r.output_descs.front().num_elements();
    const double start = settings.at("start"), step = settings.at("step");
    return
        [=](Context &c) { map(count, stream, RangeKernel{ptr<float>(c.outputs[0]), start, step}); };
  }
};

template <bool scalar> struct Constant {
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
    return result(in, {o});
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
struct Transfer {
  const uint8_t  *src;
  uint8_t        *dst;
  Layout          from, to;
  size_t          bytes;
  __device__ void operator()(size_t i) const {
    auto a = from.offset(i) * bytes, b = to.offset(i) * bytes;
    for (size_t k = 0; k < bytes; ++k)
      dst[b + k] = src[a + k];
  }
};
// A view can repartition each contiguous run, but cannot span a stride discontinuity.
std::optional<Shape> reshape_strides(const hc::TDesc &a, const Shape &shape) {
  Shape  strides(shape.size());
  size_t end = shape.size();
  size_t run = 1, step = hc::size_of(a.dtype);
  for (size_t d = a.rank(); d-- > 0;) {
    if (a.shape[d] == 1)
      continue;
    if (run == 1)
      step = a.strides[d];
    run *= a.shape[d];
    size_t before = d;
    while (before && a.shape[before - 1] == 1)
      --before;
    if (before && a.strides[before - 1] == run * step)
      continue;
    size_t covered = 1;
    while (end && (covered < run || shape[end - 1] == 1)) {
      --end;
      strides[end] = covered * step;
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
  static Result infer(Inputs in, const Json &j) {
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
        o.strides = dims.empty() ? Shape{hc::size_of(a.dtype)} : std::move(*strides);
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
      for (size_t d = 0; d < a.shape.size(); ++d) {
        int  n     = narrow(a.shape[d]);
        int  start = 0, end = n, step = 1;
        bool drop = false;
        if (d < items.size()) {
          auto &v = items[d];
          if (v.is_number_integer()) {
            start = v.get<int>();
            if (start < 0)
              start += n;
            require(start >= 0 && start < n, "index out of range");
            drop = true;
          } else {
            auto bound = [&](const char *k, int fallback) {
              if (!v.contains(k) || v[k].is_null())
                return fallback;
              int k0 = v[k].get<int>();
              return std::clamp(k0 < 0 ? k0 + n : k0, 0, n);
            };
            start = bound("start", 0);
            end   = bound("stop", n);
            step  = v.value("step", 1);
            require(step > 0 && end > start, "expected nonempty positive-step slice");
          }
        }
        o.offset += size_t(start) * a.strides[d];
        if (!drop) {
          o.shape.push_back(1 + (end - start - 1) / step);
          o.strides.push_back(a.strides[d] * step);
        }
      }
    }
    if (o.shape.empty()) {
      o.shape   = {1};
      o.strides = {hc::size_of(o.dtype)};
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
        shape[d] += b.shape[d];
      }
      o     = dense(shape, a.dtype);
      alias = false;
    }
    return result(in, {o}, alias);
  }
  static Launch prepare(const Result &r, const Json &j, cudaStream_t s) {
    if (!r.in_place.empty())
      return [](Context &) {};
    auto o = r.output_descs[0];
    return [=](Context &c) {
      size_t offset = 0;
      for (size_t i = 0; i < c.inputs.size(); ++i) {
        auto a  = r.input_descs[i];
        auto to = layout(o);
        if constexpr (op == ArrayOp::concatenate) {
          int d       = axis(j.value("axis", 0), o.shape.size());
          to.shape[d] = a.shape[d];
        }
        map(a.num_elements(), s,
            Transfer{ptr<uint8_t>(c.inputs[i]), ptr<uint8_t>(c.outputs[0]) + offset, layout(a), to,
                     hc::size_of(a.dtype)});
        if constexpr (op == ArrayOp::concatenate) {
          int d = axis(j.value("axis", 0), o.shape.size());
          offset += a.shape[d] * o.strides[d];
        }
      }
    };
  }
};
// Scale one image to float32 intensity levels. A standalone scale always writes floats.
struct Scale {
  static float2 bounds(const Json &j) {
    if (!j.contains("range"))
      return {};
    const auto &range = j.at("range");
    require(range.is_array() && range.size() == 2, "expected [low, high]");
    const float low = range[0], high = range[1];
    require(std::isfinite(low) && std::isfinite(high) && low < high,
            "scale requires increasing finite float32 bounds");
    return {low, high};
  }

  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 1 && in[0].dtype == D::F32 && compact(in[0]),
            "scale expects a contiguous float32 image");
    (void)bounds(j);
    return result(in, {dense(in[0].shape, D::F32)});
  }

  template <class T>
  static Launch launch(size_t pixels, const Json &j, cudaStream_t stream, bool single = false) {
    const auto range = bounds(j);
    std::shared_ptr<curaii::unique_device_ptr<float2>> partial;
    if (!j.contains("range"))
      partial = std::make_shared<curaii::unique_device_ptr<float2>>(
          curaii::make_unique_device_ptr<float2>(autoscale::tiles, stream));
    return [=](Context &c) {
      autoscale::Planes planes;
      planes.data[0] = ptr<float>(c.inputs[0]);
      if (c.inputs.size() == 2)
        planes.divisors[0] = ptr<float>(c.inputs[1]);
      auto *out = ptr<T>(c.outputs[0]);
      auto *table = partial ? partial->get() : nullptr;
      if constexpr (std::is_same_v<T, uint8_t>) {
        if (table) {
          autoscale::launch(planes, 1, pixels, table, out, stream, autoscale::tiles, single);
          return;
        }
      } else if (table) {
        autoscale::extrema<<<autoscale::tiles, 256, 0, stream>>>(planes, pixels, table);
        CUDA_CHECK(cudaGetLastError());
      }
      autoscale::scale<<<autoscale::tiles, 256, 0, stream>>>(planes, pixels, table, out, range);
      CUDA_CHECK(cudaGetLastError());
    };
  }

  static Launch prepare(const Result &r, const Json &j, cudaStream_t stream) {
    return launch<float>(r.input_descs[0].num_elements(), j, stream);
  }
};

struct ScaleHost final : Factory<Scale>, hc::fusion::Host {
  using Chain = hc::fusion::ScalarChain;
  Position position() const override { return Position::Both; }

  std::string decline(const Chain &chain, const hc::TDesc &input, const Json &,
                      std::span<const int> exports) const override {
    if (exports.size() != 1 || exports.front() != int(chain.load.size() + 1) ||
        chain.stages.size() != 1 || chain.stages.front().device_source != byte_scalar.device_source)
      return "Scale requires one uint8 cast and no intermediate exports";
    if (!chain.load.empty() &&
        (chain.load.size() != 1 || !chain.load.front().side_operand ||
         chain.load.front().scalar.device_source != divide_zero_scalar.device_source ||
         !chain.side || chain.side->shape != input.shape || !chain.field ||
         chain.field->shape != input.shape))
      return "Scale only accepts an equal-shape divide_or_zero load";
    return {};
  }

  struct Fused final : Task, hc::fusion::ExecutionPath {
    Fused(Launch fn, const char *path) : Task(std::move(fn)), path(path) {}
    std::string_view execution_path() const override { return path; }
    const char *path;
  };

  std::unique_ptr<hc::ISyncTask> build(const Chain &chain, const Json &j, std::span<const int>,
                                       const hc::SyncCreateCtx &ctx) const override {
    const auto pixels = chain.input.num_elements();
    const bool fixed = j.contains("range");
    const bool single = !fixed && autoscale::fits(1, pixels);
    return std::make_unique<Fused>(
        Scale::launch<uint8_t>(pixels, j, ctx.stream, single),
        fixed ? "scale-cast" : single ? "autoscale-cast-grid" : "autoscale-cast-two-pass");
  }
};

void register_arrays(hc::Registry &r) {
  r.register_sync("numpy.scale", std::make_unique<ScaleHost>());
  bind<Arange>(r, "numpy.arange");
  bind<Constant<true>>(r, "numpy.scalar");
  bind<Constant<false>>(r, "numpy.array");
  bind<Array<ArrayOp::reshape>>(r, "numpy.reshape");
  bind<Array<ArrayOp::transpose>>(r, "numpy.transpose");
  bind<Array<ArrayOp::slice>>(r, "numpy.slice");
  bind<Array<ArrayOp::copy>>(r, "numpy.copy");
  bind<Array<ArrayOp::concatenate>>(r, "numpy.concatenate");
}
} // namespace numpy
