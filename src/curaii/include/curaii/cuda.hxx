// Copyright 2025 Digital Holography Foundation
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
#pragma once

#ifndef CURAII_CUDA_HXX_INCLUDED
#include "curaii/cuda.hh"
#endif

namespace curaii {

template <typename T> [[nodiscard]] unique_host_ptr<T> make_unique_host_ptr(size_t count) {
  T *p = nullptr;
  CUDA_CHECK(cudaMallocHost(&p, count * sizeof(T)));
  return unique_host_ptr<T>(p);
}

template <typename T>
[[nodiscard]] unique_device_ptr<T> make_unique_device_ptr(size_t count, cudaStream_t stream) {
  T *p = nullptr;
  // CUDA_CHECK(cudaMallocAsync(&p, count * sizeof(T), stream));
  (void)stream; // Currently unused, but will be needed for async allocations
  CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
  return unique_device_ptr<T>(p);
}

} // namespace curaii