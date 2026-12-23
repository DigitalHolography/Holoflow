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
#include "holoflow/core/scaled_transform.hh"
#include <cmath>
#include <type_traits>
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

// A compact leading-axis transform packs a [length, pixels] matrix for
// the same contiguous, in-place C2C plan. Transpose back while scaling.
constexpr unsigned tile_width = 32, tile_rows = 8;
constexpr size_t   max_tile_rows = 65535;

template <class T>
__global__ void transpose_fft(const T *input, cuFloatComplex *output, size_t length, size_t pixels,
                              float scale) {
  constexpr bool pack = std::is_same_v<T, float>;
  __shared__ T   tile[tile_width][tile_width + 1];
  // Keep the pixel dimension in grid.x in both directions.
  const size_t rows = pack ? length : pixels, columns = pack ? pixels : length;
  const size_t row = size_t(pack ? blockIdx.y : blockIdx.x) * tile_width;
  const size_t col = size_t(pack ? blockIdx.x : blockIdx.y) * tile_width;
  const auto   x   = threadIdx.x;
#pragma unroll
  for (unsigned y = threadIdx.y; y < tile_width; y += tile_rows)
    if (row + y < rows && col + x < columns)
      tile[y][x] = input[(row + y) * columns + col + x];
  __syncthreads();
#pragma unroll
  for (unsigned y = threadIdx.y; y < tile_width; y += tile_rows) {
    if (col + y < columns && row + x < rows) {
      auto z = tile[x][y];
      auto i = (col + y) * rows + row + x;
      if constexpr (pack)
        output[i] = {z, 0.f};
      else
        output[i] = {z.x * scale, z.y * scale};
    }
  }
}

template <class T>
void transpose(const T *input, cuFloatComplex *output, size_t length, size_t pixels, float scale,
               cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((pixels + tile_width - 1) / tile_width),
                  static_cast<unsigned>((length + tile_width - 1) / tile_width));
  transpose_fft<<<grid, dim3(tile_width, tile_rows), 0, stream>>>(input, output, length, pixels, scale);
  CUDA_CHECK(cudaGetLastError());
}

static float normalization(const Json &j, size_t length) {
  bool inverse = j.value("inverse", false);
  auto norm = j.value("norm", std::string("backward"));
  if (norm == "ortho")
    return 1.f / sqrtf(float(length));
  return norm == (inverse ? "backward" : "forward") ? 1.f / float(length) : 1.f;
}

template <bool spatial> struct Transform {
  static constexpr auto primitive = spatial ? opt::Primitive::fourier2 : opt::Primitive::fourier;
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
    // Narrow matrices leave most lanes idle on one side of the transpose.
    const bool tiled = !spatial && d == 0 && a.dtype == D::F32 && compact(a) &&
                       len >= tile_width / 2 && inner >= tile_width / 2 &&
                       len <= max_tile_rows * tile_width;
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
    float scale   = normalization(j, len);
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
      if (tiled)
        transpose(ptr<float>(c.inputs[0]), x, len, inner, scale, s);
      else
        map(n, s, Pack{c.inputs[0].data(), x, layout(a), len, inner, a.dtype});
      CUFFT_CHECK(cufftExecC2C(handle->get(), x, x, inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
      if (tiled)
        transpose(x, ptr<cuFloatComplex>(c.outputs[0]), len, inner, scale, s);
      else
        map(n, s, Unpack{x, ptr<cuFloatComplex>(c.outputs[0]), len, inner, scale});
    };
  }
};

// -------------------------------------------------------------------------------------------------
// Real 2-D transforms
// -------------------------------------------------------------------------------------------------

template <class T> struct Gather {
  const T        *input;
  T              *output;
  Layout          source;
  __device__ void operator()(size_t i) const { output[i] = input[source.offset(i)]; }
};

struct ScaleReal {
  const float    *input;
  float          *output;
  float           factor;
  __device__ void operator()(size_t i) const { output[i] = input[i] * factor; }
};

template <bool inverse> struct RealTransform {
  static constexpr auto primitive =
      inverse ? opt::Primitive::inverse_real_fourier2 : opt::Primitive::real_fourier2;
  static Result infer(Inputs in, const Json &j) {
    require(in.size() == 1 && in[0].dtype == (inverse ? D::CF32 : D::F32),
            inverse ? "irfft2 expects complex64" : "rfft2 expects float32");
    const auto &a     = in[0];
    auto        shape = a.shape;
    const int   rank  = narrow(a.rank());
    const auto  axes  = j.value("axes", std::vector<int>{-2, -1});
    require(rank >= 2 && axes.size() == 2 && axis(axes[0], rank) == rank - 2 &&
                axis(axes[1], rank) == rank - 1,
            "real 2-D FFT requires trailing axes");
    const auto norm = j.value("norm", std::string("backward"));
    require(norm == "backward" || norm == "forward" || norm == "ortho", "invalid fft norm");
    require(a.strides.size() == a.rank() && a.offset % hc::size_of(a.dtype) == 0,
            "invalid real FFT layout");
    for (auto stride : a.strides)
      require(stride % hc::size_of(a.dtype) == 0, "unaligned real FFT stride");
    require(a.num_elements() <= SIZE_MAX / hc::size_of(a.dtype), "real FFT input size overflow");
    if constexpr (inverse) {
      // The even and odd spatial widths 2k and 2k+1 both have k+1 frequency bins.
      const auto s = j.value("s", Shape{});
      require(s.empty() ||
                  (s.size() == 2 && s[0] == shape[rank - 2] && s[1] / 2 + 1 == shape.back()),
              "irfft2 shape must match the packed spectrum");
      shape.back() = s.empty() ? 2 * (shape.back() - 1) : s[1];
      require(shape.back() > 0, "irfft2 output width must be positive");
    } else {
      shape.back() = shape.back() / 2 + 1;
    }
    auto out = dense(std::move(shape), inverse ? D::F32 : D::CF32);
    require(out.num_elements() <= SIZE_MAX / hc::size_of(out.dtype),
            "real FFT output size overflow");
    return result(in, {out});
  }

  static Launch prepare(const Result &r, const Json &j, cudaStream_t stream) {
    const auto  &a = r.input_descs[0], &out = r.output_descs[0];
    const auto  &spatial = inverse ? out : a;
    const size_t h = spatial.shape[spatial.rank() - 2], w = spatial.shape.back();
    const auto   batches = spatial.num_elements() / (h * w);
    const auto   norm    = j.value("norm", std::string("backward"));
    const double n       = static_cast<double>(h * w);
    const float  scale   = static_cast<float>(norm == "ortho" ? 1.0 / std::sqrt(n)
                                              : norm == (inverse ? "backward" : "forward") ? 1.0 / n
                                                                                           : 1.0);
    auto         plan    = std::make_shared<curaii::CufftHandle>();
    long long    dims[]  = {static_cast<long long>(h), static_cast<long long>(w)};
    size_t       workspace = 0;
    // Default embeddings use the packed last axis on the complex side.
    CUFFT_CHECK(cufftMakePlanMany64(plan->get(), 2, dims, nullptr, 1, 0, nullptr, 1, 0,
                                    inverse ? CUFFT_C2R : CUFFT_R2C, batches, &workspace));
    CUFFT_CHECK(cufftSetStream(plan->get(), stream));

    using Input            = std::conditional_t<inverse, cuFloatComplex, float>;
    const auto input_count = a.num_elements(), output_count = out.num_elements();
    const auto source  = layout(a);
    const bool linear  = compact(a);
    auto       scratch = std::make_shared<curaii::unique_device_ptr<Input>>(
        curaii::make_unique_device_ptr<Input>(input_count, stream));
    auto real_output = std::make_shared<curaii::unique_device_ptr<float>>();
    if constexpr (inverse) {
      if (output_count % 2)
        *real_output = curaii::make_unique_device_ptr<float>(output_count, stream);
    }
    return [=](Context &c) {
      auto *input = ptr<Input>(c.inputs[0]);
      // C2R may destroy its spectrum. R2C can read dense frames directly when this
      // queue slot is complex-aligned. Each captured variant binds its own addresses.
      if (inverse || !linear || reinterpret_cast<uintptr_t>(input) % alignof(cuFloatComplex)) {
        if (linear)
          CUDA_CHECK(cudaMemcpyAsync(scratch->get(), input, input_count * sizeof(Input),
                                     cudaMemcpyDeviceToDevice, stream));
        else
          map(input_count, stream, Gather<Input>{input, scratch->get(), source});
        input = scratch->get();
      }
      if constexpr (inverse) {
        auto *output = ptr<float>(c.outputs[0]);
        auto *dst =
            real_output->get() && reinterpret_cast<uintptr_t>(output) % alignof(cuFloatComplex)
                ? real_output->get()
                : output;
        CUFFT_CHECK(cufftExecC2R(plan->get(), input, dst));
        if (scale != 1.f || dst != output)
          map(output_count, stream, ScaleReal{dst, output, scale});
      } else {
        auto *output = ptr<cuFloatComplex>(c.outputs[0]);
        CUFFT_CHECK(cufftExecR2C(plan->get(), input, output));
        if (scale != 1.f)
          map(output_count, stream, Scale{output, scale});
      }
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
  static constexpr auto primitive = opt::Primitive::shift;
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
    auto r               = result(in, {dense(in[0].shape, in[0].dtype)});
    r.supports_on_change = true;
    return r;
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
// A host may also implement other FFT primitives that normalize in double.
// Supply the actual single-precision multiplier when creating this task.
struct ArrayFFT2 final : Hosted<Transform<true>> {
  using Hosted<Transform<true>>::Hosted;
  using Scaled = hc::fusion::detail::ScaledTransform;
  std::string decline(const hc::fusion::ScalarChain &chain, const hc::TDesc &input,
                      const Json &settings, std::span<const int> exports) const override {
    const auto &s = input.shape;
    if (!dynamic_cast<const Scaled *>(host.get()) && s.size() >= 2 &&
        normalization(settings, s.back() * s[s.size() - 2]) != 1.f)
      return "Backend cannot preserve FFT normalization";
    return host->decline(chain, input, settings, exports);
  }
  std::unique_ptr<hc::ISyncTask> build(const hc::fusion::ScalarChain &chain, const Json &settings,
                                       std::span<const int> exports,
                                       const hc::SyncCreateCtx &ctx) const override {
    if (auto *scaled = dynamic_cast<const Scaled *>(host.get())) {
      const auto &s = chain.input.shape;
      return scaled->build_scaled(chain, settings, exports, ctx,
                                  normalization(settings, s.back() * s[s.size() - 2]));
    }
    return host->build(chain, settings, exports, ctx);
  }
};

void register_nodes(hc::Registry &r, HostPtr fft2) {
  bind<Transform<false>>(r, "numpy.fft.fft");
  if (fft2)
    r.register_sync("numpy.fft.fft2", std::make_unique<ArrayFFT2>(std::move(fft2)));
  else
    bind<Transform<true>>(r, "numpy.fft.fft2");
  bind<RealTransform<false>>(r, "numpy.fft.rfft2");
  bind<RealTransform<true>>(r, "numpy.fft.irfft2");
  bind<Shift>(r, "numpy.fft.fftshift");
}
} // namespace numpy::fft
