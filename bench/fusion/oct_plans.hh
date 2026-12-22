// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "bidirectional_plans.hh"

namespace fusion_study::oct {
constexpr int N = 512, K = N / 2 + 1, P = N * N;
void bind_buffers(void *buffers, void *raw, void *temporal, void *magnitude, cudaStream_t stream);

// Use a single out-of-place plan per stage. The scratch allocation covers the
// nominal real sensor input, B's expanded input and the complex inverse output
// in succession. Only the load/store callbacks touch the compact arrays.
inline doppler::Launch prepare(const Buffer &lens, bool raw, bool temporal_only, bool paired,
                               cudaStream_t stream, Json &info) {
  using doppler::configure_callback_plan;
  using Plan = std::shared_ptr<curaii::CufftHandle>;
  Plan sensor, forward, inverse;
  auto buffers = allocate({3 * sizeof(void *)}, "U8");
  auto scratch = allocate({size_t(temporal_only ? N / 2 : N), N, N}, "CF32");
  auto compact = raw && !temporal_only ? allocate({K, N, N}, "CF32") : Buffer{};
  // The paired path produces only K planes here, but the inverse plan
  // addresses a full batch. Its load callback redirects bins above Nyquist.
  auto spatial          = temporal_only ? Buffer{} : allocate({N, N, N}, "CF32");
  info["scratch_bytes"] = scratch->desc().num_bytes() + buffers->desc().num_bytes() +
                          (compact ? compact->desc().num_bytes() : 0) +
                          (spatial ? spatial->desc().num_bytes() : 0);
  void  *bindings       = buffers->data();
  size_t workspace{};
  if (raw) {
    sensor   = std::make_shared<curaii::CufftHandle>();
    auto lto = doppler::compile(R"(
__device__ float sensor_real(void *, unsigned long long i, void *info, void *) {
  return static_cast<unsigned char *>(static_cast<void **>(info)[0])[i];
}
)");
    configure_callback_plan(*sensor, stream, {&lto}, [&] {
      CUFFT_CHECK(cufftXtSetJITCallback(sensor->get(), "sensor_real", lto.data(), lto.size(),
                                        CUFFT_CB_LD_REAL, &bindings));
      int n = N, k = K;
      CUFFT_CHECK(
          cufftMakePlanMany(sensor->get(), 1, &n, &n, P, 1, &k, P, 1, CUFFT_R2C, P, &workspace));
    });
    info["temporal_workspace"] = workspace;
  }
  if (!temporal_only) {
    forward    = std::make_shared<curaii::CufftHandle>();
    inverse    = std::make_shared<curaii::CufftHandle>();
    int  n[]   = {N, N};
    auto setup = [&](const Plan &plan, int count) {
      CUFFT_CHECK(cufftMakePlanMany(plan->get(), 2, n, nullptr, 1, P, nullptr, 1, P, CUFFT_C2C,
                                    count, &workspace));
    };
    if (paired) {
      CUFFT_CHECK(cufftSetStream(forward->get(), stream));
      setup(forward, K);
    } else {
      auto lto = doppler::compile(R"(
__device__ float2 expand(void *, unsigned long long i, void *info, void *) {
  constexpr int P = 512 * 512;
  int z = i / P, k = z <= 256 ? z : 512 - z;
  float2 v = static_cast<float2 *>(static_cast<void **>(info)[1])[k * P + i % P];
  if (z > 256) v.y = -v.y;
  return v;
}
)");
      configure_callback_plan(*forward, stream, {&lto}, [&] {
        CUFFT_CHECK(cufftXtSetJITCallback(forward->get(), "expand", lto.data(), lto.size(),
                                          CUFFT_CB_LD_COMPLEX, &bindings));
        setup(forward, N);
      });
    }
    info["forward_workspace"] = workspace;
    info["forward_planes"]    = paired ? K : N;
    // U[-k] = conj(U[k]). For an even transfer H, the propagated negative
    // magnitude equals abs(ifft2(fft2(U[k]) * conj(H))) at the same pixel.
    auto  lto      = doppler::compile("#define PAIRED " + std::to_string(paired) + R"(
constexpr int P = 512 * 512;
__device__ float2 propagate(void *in, unsigned long long i, void *info, void *) {
  int z = i / P, p = i % P;
  bool negative = PAIRED && z > 256;
  float2 v = static_cast<float2 *>(in)[(negative ? 512 - z : z) * P + p];
  float2 h = static_cast<float2 *>(info)[p];
  if (negative) h.y = -h.y;
  return make_float2(v.x * h.x - v.y * h.y, v.x * h.y + v.y * h.x);
}
__device__ void magnitude(void *, unsigned long long i, float2 v, void *info, void *) {
  static_cast<float *>(static_cast<void **>(info)[2])[i] = hypotf(v.x / P, v.y / P);
}
)");
    void *transfer = lens->data();
    configure_callback_plan(*inverse, stream, {&lto}, [&] {
      CUFFT_CHECK(cufftXtSetJITCallback(inverse->get(), "propagate", lto.data(), lto.size(),
                                        CUFFT_CB_LD_COMPLEX, &transfer));
      CUFFT_CHECK(cufftXtSetJITCallback(inverse->get(), "magnitude", lto.data(), lto.size(),
                                        CUFFT_CB_ST_COMPLEX, &bindings));
      setup(inverse, N);
    });
    info["inverse_workspace"] = workspace;
  }
  return [=](void *in, void *out) {
    void *spectrum = !raw ? in : temporal_only ? out : compact->data();
    bind_buffers(buffers->data(), raw ? in : nullptr, spectrum, temporal_only ? nullptr : out,
                 stream);
    if (raw)
      CUFFT_CHECK(cufftXtExec(sensor->get(), scratch->data(), spectrum, CUFFT_FORWARD));
    if (temporal_only)
      return;
    CUFFT_CHECK(cufftXtExec(forward->get(), paired ? spectrum : scratch->data(), spatial->data(),
                            CUFFT_FORWARD));
    CUFFT_CHECK(cufftXtExec(inverse->get(), spatial->data(), scratch->data(), CUFFT_INVERSE));
  };
}
} // namespace fusion_study::oct
