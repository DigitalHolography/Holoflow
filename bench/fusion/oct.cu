// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "curaii/cuda.hh"

namespace fusion_study::oct {
// Callback callerInfo stays fixed at plan creation. Capture the actual resident
// addresses as kernel arguments so replay follows the current input/output slot.
__global__ void set_buffers(void **buffers, void *raw, void *temporal, void *magnitude) {
  buffers[0] = raw;
  buffers[1] = temporal;
  buffers[2] = magnitude;
}

void bind_buffers(void *buffers, void *raw, void *temporal, void *magnitude, cudaStream_t stream) {
  set_buffers<<<1, 1, 0, stream>>>(static_cast<void **>(buffers), raw, temporal, magnitude);
  CUDA_CHECK(cudaGetLastError());
}
} // namespace fusion_study::oct
