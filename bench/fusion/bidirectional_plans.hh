// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "bidirectional.hh"
#include "curaii/cufft.hh"
#include "holoflow/runtime/detail/cached_lto.hh"

// Included by the resident benchmark after the tensor and allocation helpers.
namespace fusion_study::doppler {
using holoflow::runtime::detail::CachedLto;
using holoflow::runtime::detail::configure_callback_plan;
using Launch = std::function<void(void *, void *)>;

inline CachedLto compile(std::string source) {
  int            device{};
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  return {source,
          "doppler_callbacks.cu",
          {"--std=c++17", "--relocatable-device-code=true", "-dlto",
           "-arch=compute_" + std::to_string(10 * prop.major + prop.minor)},
          true};
}

inline Launch temporal(const std::string &method, cudaStream_t stream, Json &info) {
  const bool full          = method == "c2c";
  const bool explicit_cast = method == "cast";
  if (!full && !explicit_cast && method != "r2c")
    throw std::invalid_argument("Unknown temporal method");

  auto   plan   = std::make_shared<curaii::CufftHandle>();
  int    length = 32, depth = full ? 32 : 17;
  size_t workspace{};
  auto   setup = [&] {
    CUFFT_CHECK(cufftMakePlanMany(plan->get(), 1, &length, &length, P, 1, &depth, P, 1,
                                  full ? CUFFT_C2C : CUFFT_R2C, P, &workspace));
  };
  Buffer real;
  if (explicit_cast) {
    CUFFT_CHECK(cufftSetStream(plan->get(), stream));
    setup();
    real = allocate({32, H, W}, "F32");
  } else {
    auto lto = compile(R"(
__device__ float2 sensor_complex(void *data, unsigned long long i, void *, void *) {
  return make_float2(static_cast<unsigned char *>(data)[i], 0.f);
}
__device__ float sensor_real(void *data, unsigned long long i, void *, void *) {
  return static_cast<unsigned char *>(data)[i];
}
)");
    configure_callback_plan(*plan, stream, {&lto}, [&] {
      CUFFT_CHECK(cufftXtSetJITCallback(plan->get(), full ? "sensor_complex" : "sensor_real",
                                        lto.data(), lto.size(),
                                        full ? CUFFT_CB_LD_COMPLEX : CUFFT_CB_LD_REAL, nullptr));
      setup();
    });
  }
  info["temporal"]           = method;
  info["temporal_workspace"] = workspace;
  return [=](void *in, void *out) {
    if (real) {
      convert(in, real->data(), stream);
      in = real->data();
    }
    CUFFT_CHECK(cufftXtExec(plan->get(), in, out, CUFFT_FORWARD));
  };
}

// A single spectral input shape per method (32 or 17 planes) leaves enough
// address space for the nominal 14-plane C2C transform in every load callback.
inline Launch spatial(const Buffer &lens, int method, int maps, cudaStream_t stream, Json &info) {
  if (method < 0 || method > 5)
    throw std::invalid_argument("Unknown spatial method");

  auto   plan  = std::make_shared<curaii::CufftHandle>();
  int    n[]   = {H, W};
  int    batch = method == 1 ? 7 : 14;
  size_t workspace{};
  auto   setup = [&] {
    CUFFT_CHECK(cufftMakePlanMany(plan->get(), 2, n, nullptr, 1, P, nullptr, 1, P, CUFFT_C2C, batch,
                                    &workspace));
  };
  Buffer weighted, sums;
  auto   fields = allocate({14, H, W}, "CF32");
  if (method == 1 || method == 2) {
    weighted = allocate({14, H, W}, "CF32");
    CUFFT_CHECK(cufftSetStream(plan->get(), stream));
    setup();
  } else {
    auto source = "#define FULL " + std::to_string(method == 0) + "\n#define MAPS " +
                  std::to_string(maps) + R"(
constexpr int P = 320 * 512;
__device__ float2 branch(void *in, unsigned long long i, void *info, void *) {
  int z = i / P, p = i % P;
  int k = z < 7 ? 7 + z : (FULL ? z + 12 : 20 - z);
  float2 a = static_cast<float2 *>(in)[k * P + p];
  float2 q = static_cast<float2 *>(info)[p];
  if (!FULL && z >= 7) a.y = -a.y;
  return make_float2(a.x * q.x - a.y * q.y, a.x * q.y + a.y * q.x);
}
__device__ void compact(void *out, unsigned long long i, float2 v, void *, void *) {
  static_cast<float *>(out)[i] = v.x * v.x + v.y * v.y;
}
__device__ void accumulate(void *, unsigned long long i, float2 v, void *info, void *) {
  int z = i / P;
  double *s = static_cast<double *>(info) + (i % P);
  float p = v.x * v.x + v.y * v.y;
  float f = float(z < 7 ? z + 7 : z - 20) * (37000.f / 32);
  atomicAdd(s, double(p));
  if (MAPS == 4) {
    atomicAdd(s + P, double(z < 7 ? p : -p));
    atomicAdd(s + 2 * P, double(p * fabsf(f)));
    atomicAdd(s + 3 * P, double(p * f));
  } else {
    atomicAdd(s + P, double(p * f));
    atomicAdd(s + 2 * P, double(p * (f * f)));
  }
}
)";
    auto lto = compile(source);
    if (method == 5)
      sums = allocate({size_t(maps), H, W, 2}, "F32"); // storage for FP64 atomic accumulators
    void *lens_ptr = lens->data(), *sum_ptr = sums ? sums->data() : nullptr;
    configure_callback_plan(*plan, stream, {&lto}, [&] {
      CUFFT_CHECK(cufftXtSetJITCallback(plan->get(), "branch", lto.data(), lto.size(),
                                        CUFFT_CB_LD_COMPLEX, &lens_ptr));
      if (method != 3)
        CUFFT_CHECK(cufftXtSetJITCallback(plan->get(), sums ? "accumulate" : "compact", lto.data(),
                                          lto.size(), CUFFT_CB_ST_COMPLEX,
                                          sums ? &sum_ptr : nullptr));
      setup();
    });
  }
  info["spatial"]           = "B" + std::to_string(method);
  info["spatial_workspace"] = workspace;
  return [=](void *input, void *out) {
    auto *dst = reinterpret_cast<cufftComplex *>(fields->data());
    if (weighted) {
      chirp(input, lens->data(), weighted->data(), method == 2, stream);
      input = weighted->data();
    }
    if (sums)
      CUDA_CHECK(cudaMemsetAsync(sums->data(), 0, maps * P * sizeof(double), stream));
    auto *src = static_cast<cufftComplex *>(input);
    for (int i = 0; i < 14 * P; i += batch * P)
      CUFFT_CHECK(cufftExecC2C(plan->get(), src + i, dst + i, CUFFT_FORWARD));
    if (sums)
      cast(sums->data(), out, maps, stream);
    else
      reduce(dst, out, method == 0 || method == 4, maps, stream);
  };
}

inline Launch specialized(const Buffer &lens, int schedule, int maps, cudaStream_t stream,
                          Json &info) {
  if (schedule < 0 || schedule >= 12)
    throw std::invalid_argument("Unknown cuFFTDx schedule");
  int  group     = schedule < 4 ? 0 : schedule < 8 ? 1 : 4;
  auto dx        = prepare_dx(schedule & 1, schedule & 2, group, maps, stream);
  auto rows      = allocate({14, W, H}, "CF32");
  auto fields    = group ? Buffer{} : allocate({14, H, W}, "CF32");
  auto resources = [](Resources r) {
    return Json{{"threads", r.threads},
                {"registers", r.registers},
                {"local_bytes", r.local},
                {"shared_bytes", r.shared}};
  };
  info["row"]           = resources(dx.row);
  info["column"]        = resources(dx.column);
  info["paired"]        = bool(schedule & 1);
  info["parallel_rows"] = bool(schedule & 2);
  info["fused_group"]   = group;
  return [=](void *input, void *output) {
    dx.launch(input, lens->data(), rows->data(), fields ? fields->data() : output);
    if (fields)
      reduce(fields->data(), output, false, maps, stream);
  };
}
} // namespace fusion_study::doppler
