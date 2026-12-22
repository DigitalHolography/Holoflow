// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "curaii/cuda.hh"
#include "holoflow/runtime/detail/cached_lto.hh"

namespace fusion_study {
inline auto atomic_fresnel_plan(int depth, int height, int width, bool real_field, void *lens,
                                void *sums, cudaStream_t stream) {
  int            device{};
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  const int         pixels = height * width;
  const std::string source = "#define PIXELS " + std::to_string(pixels) + "\n#define REAL_FIELD " +
                             std::to_string(real_field) + R"(
__device__ float2 weight(void *input, unsigned long long i, void *info, void *) {
  float2 b = static_cast<float2 *>(info)[i % PIXELS];
#if REAL_FIELD
  float a = static_cast<float *>(input)[i];
  return make_float2(a*b.x, a*b.y);
#else
  float2 a = static_cast<float2 *>(input)[i];
  return make_float2(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
#endif
}
__device__ void accumulate(void *, unsigned long long i, float2 v, void *info, void *) {
  atomicAdd(static_cast<float *>(info) + i % PIXELS, hypotf(v.x, v.y));
}
)";
  using namespace holoflow::runtime::detail;
  CachedLto lto(source, "fresnel_mean_atomic.cu",
                {"--std=c++17", "--relocatable-device-code=true", "-dlto",
                 "-arch=compute_" + std::to_string(10 * prop.major + prop.minor)});
  auto      plan = std::make_shared<curaii::CufftHandle>();
  configure_callback_plan(*plan, stream, {&lto}, [&] {
    CUFFT_CHECK(cufftXtSetJITCallback(plan->get(), "weight", lto.data(), lto.size(),
                                      CUFFT_CB_LD_COMPLEX, &lens));
    CUFFT_CHECK(cufftXtSetJITCallback(plan->get(), "accumulate", lto.data(), lto.size(),
                                      CUFFT_CB_ST_COMPLEX, &sums));
    int    n[] = {height, width};
    size_t work{};
    CUFFT_CHECK(cufftMakePlanMany(plan->get(), 2, n, nullptr, 1, pixels, nullptr, 1, pixels,
                                  CUFFT_C2C, depth, &work));
  });
  return plan;
}
} // namespace fusion_study
