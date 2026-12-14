// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "curaii/cuda.hh"
#include "curaii/cufft.hh"
#include "holoflow/runtime/detail/cached_lto.hh"

namespace fusion_study {
// The response is the real spectrum of the centered, finite Gaussian, including
// cuFFT normalization. The store callback crops the halo and divides in one pass.
inline auto flatfield_inverse_plan(int height, int width, int rows, int cols, void *response,
                                   void *bindings, cudaStream_t stream) {
  int            device{};
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  const std::string source =
      "#define H " + std::to_string(height) + "\n#define W " + std::to_string(width) +
      "\n#define ROWS " + std::to_string(rows) + "\n#define COLS " + std::to_string(cols) + R"(
__device__ float2 lowpass(void *data, unsigned long long i, void *info, void *) {
  float2 v = static_cast<float2 *>(data)[i];
  float gain = static_cast<float *>(info)[i];
  return make_float2(v.x * gain, v.y * gain);
}
__device__ void correct(void *, unsigned long long i, float bg, void *info, void *) {
  int y = int(i) / COLS - (ROWS - H) / 2, x = int(i) % COLS - (COLS - W) / 2;
  if (unsigned(y) < H && unsigned(x) < W) {
    float **io = static_cast<float **>(info);
    int j = y * W + x;
    io[1][j] = bg == 0.f ? 0.f : io[0][j] / bg;
  }
}
)";
  using namespace holoflow::runtime::detail;
  CachedLto lto(source, "flatfield_inverse.cu",
                {"--std=c++17", "--relocatable-device-code=true", "-dlto",
                 "-arch=compute_" + std::to_string(10 * prop.major + prop.minor)});
  auto plan = std::make_shared<curaii::CufftHandle>();
  configure_callback_plan(*plan, stream, {&lto}, [&] {
    CUFFT_CHECK(cufftXtSetJITCallback(plan->get(), "lowpass", lto.data(), lto.size(),
                                      CUFFT_CB_LD_COMPLEX, &response));
    CUFFT_CHECK(cufftXtSetJITCallback(plan->get(), "correct", lto.data(), lto.size(),
                                      CUFFT_CB_ST_REAL, &bindings));
    size_t work{};
    CUFFT_CHECK(cufftMakePlan2d(plan->get(), rows, cols, CUFFT_C2R, &work));
  });
  return plan;
}
} // namespace fusion_study
