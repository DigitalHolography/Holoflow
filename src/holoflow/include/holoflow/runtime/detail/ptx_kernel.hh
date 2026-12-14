// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "curaii/cuda.hh"
#include "curaii/nvrtc.hh"
#include "holoflow/runtime/detail/nvrtc_cache.hh"
#include <cuda.h>
#include <map>
#include <mutex>
#include <tuple>

namespace holoflow::runtime::detail {
inline void check_driver(CUresult status) {
  if (status != CUDA_SUCCESS) {
    const char *reason = nullptr;
    cuGetErrorString(status, &reason);
    throw std::runtime_error(reason ? reason : "CUDA driver failure");
  }
}

struct PtxKernel {
  CUmodule   handle{};
  CUfunction kernel{};
  ~PtxKernel() {
    if (handle)
      cuModuleUnload(handle);
  }
};

inline std::shared_ptr<PtxKernel> compile_map(const std::string &source,
                                              const char        *entry = "map_kernel") {
  CUcontext context{};
  check_driver(cuCtxGetCurrent(&context));
  static std::mutex mutex;
  using Key = std::tuple<CUcontext, std::string, std::string>;
  static std::map<Key, std::weak_ptr<PtxKernel>> cache;
  std::lock_guard                                lock(mutex);
  std::erase_if(cache, [](const auto &item) { return item.second.expired(); });
  auto &slot = cache[{context, source, entry}];
  if (auto kernel = slot.lock())
    return kernel;

  int            device{};
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  const char *root = std::getenv("CUDA_PATH");
  if (!root)
    throw std::runtime_error("Set CUDA_PATH to the CUDA toolkit directory");
  const std::vector<std::string> options = {
      std::string("-I") + root + "/include",
      "-arch=compute_" + std::to_string(prop.major) + std::to_string(prop.minor), "--fmad=false"};
  NvrtcCache disk("fusion-ptx", source, options, entry);
  auto       code     = disk.read();
  auto       compiled = std::make_shared<PtxKernel>();
  if (code.empty() || cuModuleLoadData(&compiled->handle, code.data()) != CUDA_SUCCESS) {
    curaii::NvrtcProgram program(source.c_str(), "fusion_map.cu", 0, nullptr, nullptr);
    const char          *args[] = {options[0].c_str(), options[1].c_str(), options[2].c_str()};
    if (nvrtcCompileProgram(program.get(), 3, args) != NVRTC_SUCCESS) {
      size_t size{};
      NVRTC_CHECK(nvrtcGetProgramLogSize(program.get(), &size));
      std::string log(size, '\0');
      NVRTC_CHECK(nvrtcGetProgramLog(program.get(), log.data()));
      throw std::runtime_error(log);
    }
    size_t size{};
    NVRTC_CHECK(nvrtcGetPTXSize(program.get(), &size));
    code.resize(size);
    NVRTC_CHECK(nvrtcGetPTX(program.get(), code.data()));
    check_driver(cuModuleLoadData(&compiled->handle, code.data()));
    disk.write(code);
  }
  check_driver(cuModuleGetFunction(&compiled->kernel, compiled->handle, entry));
  slot = compiled;
  return compiled;
}
} // namespace holoflow::runtime::detail
