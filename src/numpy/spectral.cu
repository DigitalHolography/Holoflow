// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "../logging/console_sink.hh"
#include "detail.cuh"
#include "holoflow/runtime/detail/cached_lto.hh"
#include "holoflow/runtime/detail/runtime_assets.hh"
#include "region.hh"
#include "sensor_layout.hh"
#include <cmath>
#include <cstdlib>

namespace numpy::opt::spectral {
namespace {
using holoflow::runtime::detail::CachedLto;
using holoflow::runtime::detail::configure_callback_plan;

// ---- Shared leading-axis sums ------------------------------------------------------------------

template <int N, bool Plain> struct WeightedSums {
  const float *input, *weights[N];
  float       *sums[N];
  size_t       count, pixels;

  // Match reduce_planes: first add every eighth plane, then combine the eight
  // partial sums in order. Preserve the rounding of the float32 multiplies.
  __device__ void operator()(size_t p) const {
    float total[N]{};
    for (size_t warp = 0; warp < 8; ++warp) {
      float partial[N]{};
      for (size_t z = warp; z < count; z += 8) {
        float value = input[z * pixels + p];
#pragma unroll
        for (int i = 0; i < N; ++i)
          partial[i] += Plain && i == 0 ? value : __fmul_rn(value, weights[i][z]);
      }
#pragma unroll
      for (int i = 0; i < N; ++i)
        total[i] += partial[i];
    }
#pragma unroll
    for (int i = 0; i < N; ++i)
      sums[i][p] = total[i];
  }
};

struct Joint final : Task, hc::fusion::ExecutionPath {
  using Task::Task;
  std::string_view execution_path() const override { return "cuda-weighted-sums"; }
};

template <int N, bool Plain> TaskPtr joint(size_t count, size_t pixels, cudaStream_t stream) {
  return std::make_unique<Joint>([=](Context &c) {
    WeightedSums<N, Plain> op{ptr<float>(c.inputs[0]), {}, {}, count, pixels};
    for (int i = 0; i < N; ++i) {
      if (!Plain || i)
        op.weights[i] = ptr<float>(c.inputs[i + 1 - int(Plain)]);
      op.sums[i] = ptr<float>(c.outputs[i]);
    }
    map(pixels, stream, op);
  });
}

// ---- Real sensor input to a complex temporal FFT -----------------------------------------------

CachedLto compile(std::string source, const char *name) {
  int device{};
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  return {std::move(source),
          name,
          {"-I" + holoflow::runtime::detail::cuda_include_directory().string(),
           "-arch=compute_" + std::to_string(prop.major) + std::to_string(prop.minor),
           "--std=c++20", "--relocatable-device-code=true", "-default-device", "-dlto"}};
}

CachedLto sensor_load(D type) {
  std::string source = type == D::U8    ? "using Sample = unsigned char;\n"
                       : type == D::U16 ? "using Sample = unsigned short;\n"
                                        : "using Sample = float;\n";
  source += R"(
#include <cuComplex.h>
__device__ cuFloatComplex load_sample(void *input, unsigned long long i, void *, void *) {
  return make_cuFloatComplex(static_cast<const Sample *>(input)[i], 0.f);
}
)";
  return compile(std::move(source), "numpy_sensor_load.cu");
}

CachedLto normalized_store() {
  // cuFFT links the two callback modules into the same plan. Each module
  // must define only its own entry point.
  return compile(R"(
#include <cuComplex.h>
__device__ void store_normalized(void *output, unsigned long long i, cuFloatComplex z,
                                 void *data, void *) {
  float scale = *static_cast<const float *>(data);
  static_cast<cuFloatComplex *>(output)[i] = make_cuFloatComplex(z.x * scale, z.y * scale);
}
)", "numpy_normalized_store.cu");
}

struct Convert {
  const void     *input;
  cuFloatComplex *output;
  D               type;
  __device__ void operator()(size_t i) const {
    float x   = type == D::U8    ? static_cast<const uint8_t *>(input)[i]
                : type == D::U16 ? static_cast<const uint16_t *>(input)[i]
                                 : static_cast<const float *>(input)[i];
    output[i] = make_cuFloatComplex(x, 0.f);
  }
};

struct Normalize {
  cuFloatComplex *output;
  float           scale;
  __device__ void operator()(size_t i) const {
    const auto z = output[i];
    output[i] = make_cuFloatComplex(z.x * scale, z.y * scale);
  }
};

struct SensorFFT final : hc::ISyncTask, hc::fusion::ExecutionPath {
  cudaStream_t                              stream;
  D                                         type;
  size_t                                    count;
  curaii::unique_device_ptr<cuFloatComplex> prepared;
  curaii::unique_device_ptr<uint8_t>        aligned;
  curaii::unique_device_ptr<float>          factor;
  float                                    scale = 1.f;
  CachedLto                                 load, store;
  curaii::CufftHandle                       plan;

  SensorFFT(const hc::TDesc &x, const Json &j, cudaStream_t s)
      : stream(s), type(x.dtype), count(x.num_elements()) {
    const auto settings = j.value("plan", Json::object());
    scale = settings.value("output_scale", 1.f);
    // One strided transform per pixel. Consecutive transforms start one sample apart.
    long long length    = static_cast<long long>(x.shape[x.rank() - 3]);
    long long pixels    = static_cast<long long>(count / length);
    auto      make_plan = [&] {
      size_t workspace{};
      CUFFT_CHECK(cufftXtMakePlanMany(plan.get(), 1, &length, &length, pixels, 1, CUDA_C_32F,
                                           &length, pixels, 1, CUDA_C_32F, pixels, &workspace,
                                           CUDA_C_32F));
    };

    if (sensor_callback_eligible(x, j.value("callbacks", true))) {
      try {
        load = sensor_load(type);
        if (scale != 1.f && settings.value("store_callback", true)) {
          // The scale is immutable across captures and rotating input slots.
          store = normalized_store();
          factor = curaii::make_unique_device_ptr<float>(1, s);
          CUDA_CHECK(cudaMemcpyAsync(factor.get(), &scale, sizeof(scale), cudaMemcpyHostToDevice, s));
        }
        configure_callback_plan(plan, s, {&load, &store}, [&] {
          CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), "load_sample", load.data(), load.size(),
                                            CUFFT_CB_LD_COMPLEX, nullptr));
          if (factor) {
            void *info = factor.get();
            CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), "store_normalized", store.data(), store.size(),
                                              CUFFT_CB_ST_COMPLEX, &info));
          }
          make_plan();
        });
        aligned = curaii::make_unique_device_ptr<uint8_t>(x.num_bytes(), s);
        return;
      } catch (const std::exception &error) {
        holoflow::logging::sink_diagnostics()->warn("NumPy FFT callback unavailable: {}", error.what());
        plan = curaii::CufftHandle{};
      }
    }
    prepared = curaii::make_unique_device_ptr<cuFloatComplex>(count, s);
    CUFFT_CHECK(cufftSetStream(plan.get(), s));
    make_plan();
  }

  template <class Ctx> void enqueue(Ctx &c) {
    void *input = c.inputs[0].data();
    if (prepared) {
      map(count, stream, Convert{input, prepared.get(), type});
      input = prepared.get();
    } else if (reinterpret_cast<uintptr_t>(input) % alignof(cuFloatComplex)) {
      // A compact view can still originate from a larger, differently pitched queue slot.
      CUDA_CHECK(cudaMemcpyAsync(aligned.get(), input, count * hc::size_of(type),
                                 cudaMemcpyDeviceToDevice, stream));
      input = aligned.get();
    }
    CUFFT_CHECK(cufftXtExec(plan.get(), input, c.outputs[0].data(), CUFFT_FORWARD));
    if (scale != 1.f && (prepared || !factor))
      map(count, stream, Normalize{ptr<cuFloatComplex>(c.outputs[0]), scale});
  }

  hc::OpResult execute(Context &c) override {
    enqueue(c);
    return hc::OpResult::Ok;
  }
  bool             supports_cuda_graph() const noexcept override { return true; }
  void             record_cuda_graph(hc::CudaGraphCtx &c) override { enqueue(c); }
  std::string_view execution_path() const override {
    if (factor && !prepared)
      return type == D::F32 ? "cufft-f32-load-store" : "cufft-sensor-load-store";
    if (type == D::F32)
      return prepared ? "fft-f32-convert" : "cufft-f32-load";
    return prepared ? "fft-sensor-convert" : "cufft-sensor-load";
  }
};

// ---- Weighted packed spatial transforms --------------------------------------------------------

struct PackedWeights {
  const float *data;
};

__global__ void bind_weights(PackedWeights *slot, const float *weights) { slot->data = weights; }

CachedLto packed_load(size_t bins) {
  return compile("#define BINS " + std::to_string(bins) + R"(
#include <cuComplex.h>
struct PackedWeights { const float *data; };
__device__ cuFloatComplex weighted_bin(void *input, unsigned long long i, void *info, void *) {
  auto v = static_cast<const cuFloatComplex *>(input)[i];
  auto w = static_cast<const PackedWeights *>(info)->data[i % BINS];
  return make_cuFloatComplex(v.x * w, v.y * w);
}
)", "numpy_weighted_bin.cu");
}

struct WeightSpectrum {
  cuFloatComplex *spectrum;
  const float    *weight;
  size_t          bins;
  __device__ void operator()(size_t i) const {
    auto v = spectrum[i];
    auto w = weight[i % bins];
    spectrum[i] = make_cuFloatComplex(v.x * w, v.y * w);
  }
};

struct ScaleImage {
  const float *input;
  float       *output;
  float        scale;
  __device__ void operator()(size_t i) const { output[i] = input[i] * scale; }
};

struct PackedPair final : hc::ISyncTask, hc::fusion::ExecutionPath {
  cudaStream_t                              stream;
  size_t                                    count, bins, batches;
  float                                     scale;
  curaii::unique_device_ptr<cuFloatComplex> spectrum;
  curaii::unique_device_ptr<float>          aligned;
  curaii::unique_device_ptr<PackedWeights>  slot;
  CachedLto                                 load;
  curaii::CufftHandle                       forward, inverse;

  PackedPair(Inputs inputs, const Json &j, cudaStream_t s)
      : stream(s), count(inputs[0].num_elements()), bins(inputs[1].num_elements()) {
    const auto &shape = inputs[0].shape;
    const size_t h = shape[shape.size() - 2], w = shape.back();
    batches = count / (h * w);
    const auto &norm = j.at("plan").at("inverse_norm");
    const double n = static_cast<double>(h * w);
    scale = static_cast<float>(norm == "ortho" ? 1.0 / std::sqrt(n) : norm == "backward" ? 1.0 / n : 1.0);
    spectrum = curaii::make_unique_device_ptr<cuFloatComplex>(batches * bins, s);
    // Queue slots can be only float-aligned. The forward and inverse never
    // need the alignment buffer simultaneously.
    aligned = curaii::make_unique_device_ptr<float>(count, s);
    long long dims[] = {static_cast<long long>(h), static_cast<long long>(w)};
    auto make_plan = [&](curaii::CufftHandle &plan, cufftType type) {
      size_t workspace{};
      CUFFT_CHECK(cufftMakePlanMany64(plan.get(), 2, dims, nullptr, 1, 0,
                                      nullptr, 1, 0, type, batches, &workspace));
    };
    CUFFT_CHECK(cufftSetStream(forward.get(), s));
    make_plan(forward, CUFFT_R2C);
    if (j.at("callbacks").get<bool>()) {
      try {
        load = packed_load(bins);
        slot = curaii::make_unique_device_ptr<PackedWeights>(1, s);
        configure_callback_plan(inverse, s, {&load}, [&] {
          void *info = slot.get();
          CUFFT_CHECK(cufftXtSetJITCallback(inverse.get(), "weighted_bin", load.data(), load.size(),
                                            CUFFT_CB_LD_COMPLEX, &info));
          make_plan(inverse, CUFFT_C2R);
        });
        return;
      } catch (const std::exception &error) {
        holoflow::logging::sink_diagnostics()->warn("NumPy IRFFT2 callback unavailable: {}", error.what());
        inverse = curaii::CufftHandle{};
        slot.reset();
      }
    }
    CUFFT_CHECK(cufftSetStream(inverse.get(), s));
    make_plan(inverse, CUFFT_C2R);
  }

  template <class Ctx> void enqueue(Ctx &c) {
    auto *input = ptr<float>(c.inputs[0]);
    auto *weight = ptr<float>(c.inputs[1]);
    auto *output = ptr<float>(c.outputs[0]);
    if (reinterpret_cast<uintptr_t>(input) % alignof(cuFloatComplex)) {
      CUDA_CHECK(cudaMemcpyAsync(aligned.get(), input, count * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
      input = aligned.get();
    }
    CUFFT_CHECK(cufftExecR2C(forward.get(), input, spectrum.get()));
    if (slot) {
      bind_weights<<<1, 1, 0, stream>>>(slot.get(), weight);
      CUDA_CHECK(cudaGetLastError());
    } else {
      map(batches * bins, stream, WeightSpectrum{spectrum.get(), weight, bins});
    }
    auto *dst = reinterpret_cast<uintptr_t>(output) % alignof(cuFloatComplex) ? aligned.get() : output;
    CUFFT_CHECK(cufftExecC2R(inverse.get(), spectrum.get(), dst));
    if (scale != 1.f || dst != output)
      map(count, stream, ScaleImage{dst, output, scale});
  }
  hc::OpResult execute(Context &c) override {
    enqueue(c);
    return hc::OpResult::Ok;
  }
  bool supports_cuda_graph() const noexcept override { return true; }
  void record_cuda_graph(hc::CudaGraphCtx &c) override { enqueue(c); }
  std::string_view execution_path() const override {
    return slot ? "cufft-rfft2-irfft2-load" : "fft-rfft2-irfft2-separate";
  }
};
} // namespace

hc::InferResult infer(Inputs in, const Json &j) {
  const bool pair = j.at("schedule") == "packed_pair";
  require(!in.empty() && ((pair && in.front().rank() >= 2 && in.front().rank() <= 12) ||
                          in.front().rank() == 3 ||
                          (in.front().rank() == 4 &&
                           (j.at("schedule") == "hermitian" ||
                            (j.at("schedule") == "sensor" && in.front().shape.front() == 1)))),
          "Expected spectral planes");
  for (const auto &d : in)
    require(d.mem_loc == hc::MemLoc::Device && compact(d) && d.offset % hc::size_of(d.dtype) == 0 &&
                d.num_elements() > 0 && d.num_elements() <= INT_MAX,
            "Expected compact device operands");
  const auto &x = in.front();
  if (pair) {
    const auto &norm = j.at("plan").at("inverse_norm");
    require(in.size() == 2 && x.dtype == D::F32 && in[1].dtype == D::F32 &&
                in[1].shape == Shape{x.shape[x.rank() - 2], x.shape.back() / 2 + 1} &&
                j.at("exports") == Json::array({2}) && j.at("callbacks").is_boolean() &&
                (norm == "forward" || norm == "backward" || norm == "ortho"),
            "Expected real planes and one packed two-dimensional weight");
    return result(in, {dense(x.shape, D::F32)});
  }
  if (j.at("schedule") == "hermitian")
    return infer_hermitian(in, j.at("plan"));
  if (j.at("schedule") == "sensor") {
    require(in.size() == 1 && (x.dtype == D::U8 || x.dtype == D::U16 || x.dtype == D::F32),
            "Expected real samples");
    return result(in, {dense(x.shape, D::CF32)});
  }
  Shape image{x.shape[1], x.shape[2]};
  // Single-pixel reductions have a different summation order (partial_reduce).
  require(image[0] * image[1] > 1, "Expected a multi-pixel reduction");
  require(j.at("schedule") == "weighted" && x.dtype == D::F32, "Expected a shared float32 input");
  auto outputs = in.size() - 1 + j.at("plan").at("plain").get<bool>();
  require(outputs >= 2 && outputs <= 4 && outputs == j.at("exports").size(),
          "Expected two to four plane sums");
  for (const auto &d : in.subspan(1))
    require(d.dtype == D::F32 && d.shape == Shape{x.shape[0], 1, 1}, "Expected per-plane weights");
  auto keep = j.at("plan").value("keepdims", std::vector<bool>(outputs, false));
  require(keep.size() == outputs, "Expected one output layout per plane sum");
  std::vector<hc::TDesc> descriptions;
  for (bool retained : keep)
    descriptions.push_back(dense(retained ? Shape{1, image[0], image[1]} : image, D::F32));
  return result(in, std::move(descriptions));
}

TaskPtr create(Inputs in, const Json &j, const hc::SyncCreateCtx &ctx) {
  auto descriptors = infer(in, j);
  if (j.at("schedule") == "packed_pair")
    return std::make_unique<PackedPair>(in, j, ctx.stream);
  if (j.at("schedule") == "hermitian")
    return make_hermitian(in, j.at("plan"), j.value("callbacks", true), ctx.stream);
  if (j.at("schedule") == "sensor")
    return std::make_unique<SensorFFT>(in.front(), j, ctx.stream);

  auto count = in.front().shape[0], pixels = in.front().num_elements() / count;
  bool plain  = j.at("plan").at("plain");
  auto select = [=]<int N>() {
    return plain ? joint<N, true>(count, pixels, ctx.stream)
                 : joint<N, false>(count, pixels, ctx.stream);
  };
  switch (descriptors.output_descs.size()) {
  case 2:
    return select.template operator()<2>();
  case 3:
    return select.template operator()<3>();
  default:
    return select.template operator()<4>();
  }
}
} // namespace numpy::opt::spectral
