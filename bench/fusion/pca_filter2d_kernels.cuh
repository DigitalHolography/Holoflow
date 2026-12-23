// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
// Compiled by pca_filter2d.py with the geometry and one stage selected.
// Each axis uses D real Fourier vectors. Forward rows read either projected
// float planes or individual camera frames before the temporal projection.

__device__ float warp_sum(float value) {
  for (int step = 16; step; step /= 2)
    value += __shfl_down_sync(0xffffffff, value, step);
  return value;
}

#if defined(ANALYZE_ROWS)
extern "C" __global__ void map_kernel(const Sample *__restrict__ x, const float *__restrict__ ax,
                                      float *out) {
  constexpr int lanes = W / 8;
  static_assert(lanes % 32 == 0 && 256 % lanes == 0 && D <= lanes && H * lanes % 256 == 0);
  int lane = threadIdx.x % lanes;
  int row = (blockIdx.x * 256 + threadIdx.x) / lanes;
  float v[D]{};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int i = lane + j * lanes;
    float z = x[row * W + i];
#pragma unroll
    for (int k = 0; k < D; ++k)
      v[k] = fmaf(z, ax[k * W + i], v[k]);
  }
  __shared__ float partial[D][8];
#pragma unroll
  for (int k = 0; k < D; ++k) {
    float val = warp_sum(v[k]);
    if (!(lane % 32))
      partial[k][threadIdx.x / 32] = val;
  }
  __syncthreads();
  if (lane < D) {
    float total = 0;
#pragma unroll
    for (int j = 0; j < lanes / 32; ++j)
      total += partial[lane][threadIdx.x / lanes * (lanes / 32) + j];
    out[row * D + lane] = total;
  }
}
#elif defined(ANALYZE_COLUMNS)
extern "C" __global__ void map_kernel(const float *__restrict__ rows, const float *__restrict__ ay,
                                      const float *mask, float *out) {
  int q = blockIdx.x * 8 + threadIdx.x / 32;
  if (q >= N * D * D)
    return;
  int n = q / (D * D), j = q % D, k = (q / D) % D;
  float v = 0;
  for (int y = threadIdx.x % 32; y < H; y += 32)
    v = fmaf(rows[(n * H + y) * D + j], ay[k * H + y], v);
  v = warp_sum(v);
  if (!(threadIdx.x % 32))
    out[q] = mask[k * D + j] * v;
}
#elif defined(PROJECT_BINS)
extern "C" __global__ void map_kernel(const float *__restrict__ bins, const float *__restrict__ u,
                                      float *out) {
  int q = blockIdx.x * 256 + threadIdx.x;
  if (q >= B * K * D * D)
    return;
  int b = q / (K * D * D), mode = q / (D * D) % K, pos = q % (D * D);
  float v = 0;
#pragma unroll 4
  for (int t = 0; t < 32; ++t)
    v = fmaf(bins[(b * 32 + t) * D * D + pos], u[(b * 32 + t) * 32 + first + mode], v);
  out[q] = v;
}
#elif defined(SYNTHESIZE_COLUMNS)
extern "C" __global__ void map_kernel(const float *__restrict__ bins, const float *__restrict__ ay,
                                      float *out) {
  int q = blockIdx.x * 256 + threadIdx.x;
  if (q >= B * K * H * D)
    return;
  int plane = q / (H * D), y = q % H, j = q / H % D;
  float v = 0;
#pragma unroll
  for (int k = 0; k < D; ++k)
    v = fmaf(bins[(plane * D + k) * D + j], ay[k * H + y], v);
  out[(plane * H + y) * D + j] = v;
}
#elif defined(SUBTRACT_LOW)
extern "C" __global__ void map_kernel(const float *__restrict__ x, const float *__restrict__ rows,
                                      const float *__restrict__ ax, float *out) {
  static_assert(H * W % 256 == 0);
  int q = blockIdx.x * 256 + threadIdx.x;
  int row = q / W, i = q % W;
  float low = 0;
#pragma unroll
  for (int k = 0; k < D; ++k)
    low = fmaf(rows[row * D + k], ax[k * W + i], low);
  out[q] = (x[q] - low) * (H * W);
}
#elif defined(PROJECT_AND_SUBTRACT)
extern "C" __global__ void map_kernel(const unsigned char *__restrict__ x,
                                      const float *__restrict__ u, const float *__restrict__ rows,
                                      const float *__restrict__ ax, float *out) {
  static_assert(H * W % 256 == 0);
  int q = blockIdx.x * 256 + threadIdx.x;
  int b = q / (H * W), j = q % (H * W), i = j % W, row = j / W;
  __shared__ float coeff[32][K];
  for (int l = threadIdx.x; l < 32 * K; l += 256)
    coeff[l / K][l % K] = u[(b * 32 + l / K) * 32 + first + l % K];
  __syncthreads();
  float v[K]{};
#pragma unroll 4
  for (int t = 0; t < 32; ++t) {
    float val = x[(b * 32 + t) * H * W + j];
#pragma unroll
    for (int k = 0; k < K; ++k)
      v[k] = fmaf(val, coeff[t][k], v[k]);
  }
#pragma unroll 2
  for (int k = 0; k < K; ++k) {
    float low = 0;
#pragma unroll
    for (int l = 0; l < D; ++l)
      low = fmaf(rows[((b * K + k) * H + row) * D + l], ax[l * W + i], low);
    out[(b * K + k) * H * W + j] = (v[k] - low) * (H * W);
  }
}
#endif
