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

#include "curaii/cuda.hh"

namespace fusion_study {
// Each lane owns one output row. Stage the strided coefficient tile once per block
// and keep all 16 complex products in registers until the inner dimension is complete.
__global__ void matmul_abs_sum(const float2 *__restrict__ a, const float2 *__restrict__ b,
                               float *out, int rows) {
  __shared__ float2 basis[32][16];
  const int         t = threadIdx.x, row = blockIdx.x * blockDim.x + t;
  for (int k = t / 16; k < 32; k += 16)
    basis[k][t % 16] = b[k * 32 + t % 16];
  __syncthreads();
  if (row >= rows)
    return;
  float2 acc[16] = {};
#pragma unroll 4
  for (int k = 0; k < 32; ++k) {
    float2 x = a[k * rows + row];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float2 v = basis[k][j];
      acc[j].x = fmaf(x.x, v.x, acc[j].x);
      acc[j].y = fmaf(x.y, v.x, acc[j].y);
      acc[j].x = fmaf(-x.y, v.y, acc[j].x);
      acc[j].y = fmaf(x.x, v.y, acc[j].y);
    }
  }
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j)
    sum += hypotf(acc[j].x, acc[j].y);
  out[row] = sum;
}

void projection_reference(const void *field, const void *basis, void *output, int rows,
                          cudaStream_t stream) {
  matmul_abs_sum<<<(rows + 255) / 256, 256, 0, stream>>>(
      static_cast<const float2 *>(field), static_cast<const float2 *>(basis),
      static_cast<float *>(output), rows);
  CUDA_CHECK(cudaGetLastError());
}
} // namespace fusion_study
