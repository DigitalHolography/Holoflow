// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "detail.cuh"
#include "holoflow/runtime/detail/cached_lto.hh"
#include "region.hh"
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
  const auto *cuda = std::getenv("CUDA_PATH");
  require(cuda, "CUDA_PATH required to compile FFT callbacks");
  int device{};
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  return {std::move(source),
          name,
          {"-I" + std::string(cuda) + "/include",
           "-arch=compute_" + std::to_string(prop.major) + std::to_string(prop.minor),
           "--std=c++20", "--relocatable-device-code=true", "-default-device", "-dlto"}};
}

CachedLto sensor_load(D type) {
  std::string source =
      type == D::U8 ? "using Sample = unsigned char;\n" : "using Sample = unsigned short;\n";
  source += R"(
#include <cuComplex.h>
__device__ cuFloatComplex load_sample(void *input, unsigned long long i, void *, void *) {
  return make_cuFloatComplex(static_cast<const Sample *>(input)[i], 0.f);
}
)";
  return compile(std::move(source), "numpy_sensor_load.cu");
}

struct Convert {
  const void     *input;
  cuFloatComplex *output;
  D               type;
  __device__ void operator()(size_t i) const {
    float x   = type == D::U8 ? static_cast<const uint8_t *>(input)[i]
                              : static_cast<const uint16_t *>(input)[i];
    output[i] = make_cuFloatComplex(x, 0.f);
  }
};

struct SensorFFT final : hc::ISyncTask, hc::fusion::ExecutionPath {
  cudaStream_t                              stream;
  D                                         type;
  size_t                                    count;
  curaii::unique_device_ptr<cuFloatComplex> prepared;
  curaii::unique_device_ptr<uint8_t>        aligned;
  CachedLto                                 load;
  curaii::CufftHandle                       plan;

  SensorFFT(const hc::TDesc &x, bool callbacks, cudaStream_t s)
      : stream(s), type(x.dtype), count(x.num_elements()) {
    // One strided transform per pixel. Consecutive transforms start one sample apart.
    long long length    = static_cast<long long>(x.shape[0]);
    long long pixels    = static_cast<long long>(count / x.shape[0]);
    auto      make_plan = [&] {
      size_t workspace{};
      CUFFT_CHECK(cufftXtMakePlanMany(plan.get(), 1, &length, &length, pixels, 1, CUDA_C_32F,
                                           &length, pixels, 1, CUDA_C_32F, pixels, &workspace,
                                           CUDA_C_32F));
    };

    // cuFFT requires complex alignment even when the loader reads smaller samples.
    // An odd packet stride can move alternate queue slots off alignment.
    if (callbacks && x.offset % alignof(cuFloatComplex) == 0 &&
        x.num_bytes() % alignof(cuFloatComplex) == 0) {
      try {
        load = sensor_load(type);
        configure_callback_plan(plan, s, {&load}, [&] {
          CUFFT_CHECK(cufftXtSetJITCallback(plan.get(), "load_sample", load.data(), load.size(),
                                            CUFFT_CB_LD_COMPLEX, nullptr));
          make_plan();
        });
        aligned = curaii::make_unique_device_ptr<uint8_t>(x.num_bytes(), s);
        return;
      } catch (const std::exception &error) {
        spdlog::warn("NumPy FFT callback unavailable: {}", error.what());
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
  }

  hc::OpResult execute(Context &c) override {
    enqueue(c);
    return hc::OpResult::Ok;
  }
  bool             supports_cuda_graph() const noexcept override { return true; }
  void             record_cuda_graph(hc::CudaGraphCtx &c) override { enqueue(c); }
  std::string_view execution_path() const override {
    return prepared ? "fft-sensor-convert" : "cufft-sensor-load";
  }
};
} // namespace

hc::InferResult infer(Inputs in, const Json &j) {
  require(!in.empty() && in.front().rank() == 3, "Expected a rank-three batch");
  for (const auto &d : in)
    require(d.mem_loc == hc::MemLoc::Device && compact(d) && d.offset % hc::size_of(d.dtype) == 0 &&
                d.num_elements() > 0 && d.num_elements() <= INT_MAX,
            "Expected compact device operands");
  const auto &x = in.front();
  if (j.at("schedule") == "hermitian")
    return infer_hermitian(in, j.at("plan"));
  if (j.at("schedule") == "sensor") {
    require(in.size() == 1 && (x.dtype == D::U8 || x.dtype == D::U16), "Expected sensor samples");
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
  return result(in, std::vector<hc::TDesc>(outputs, dense(image, D::F32)));
}

TaskPtr create(Inputs in, const Json &j, const hc::SyncCreateCtx &ctx) {
  auto descriptors = infer(in, j);
  if (j.at("schedule") == "hermitian")
    return make_hermitian(in, j.at("plan"), j.value("callbacks", true), ctx.stream);
  if (j.at("schedule") == "sensor")
    return std::make_unique<SensorFFT>(in.front(), j.value("callbacks", true), ctx.stream);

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
