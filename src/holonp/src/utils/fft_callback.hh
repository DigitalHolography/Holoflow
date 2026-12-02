// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "curaii/cuda.hh"
#include "holoflow/runtime/detail/cached_lto.hh"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace holonp::utils {

inline holoflow::runtime::detail::CachedLto compile_fft_callback(const std::string &source,
                                                                 const std::string &name) {
  const auto *cuda_path = std::getenv("CUDA_PATH");
  if (!cuda_path)
    throw std::invalid_argument("CUDA_PATH environment variable not set");
  int device{};
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  return {source,
          name,
          {"-I" + std::string(cuda_path) + "/include",
           "-arch=compute_" + std::to_string(prop.major) + std::to_string(prop.minor),
           "--std=c++20", "--relocatable-device-code=true", "-default-device", "-dlto"}};
}

} // namespace holonp::utils
