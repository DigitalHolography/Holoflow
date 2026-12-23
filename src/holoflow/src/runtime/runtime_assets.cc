// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "holoflow/runtime/detail/runtime_assets.hh"
#include <cstdlib>
#include <stdexcept>
#include <vector>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace holoflow::runtime::detail {
std::filesystem::path containing_module_directory() {
  // The static library is linked into the Python extension or the executable.
  // In particular, the Python interpreter's own location is irrelevant.
  static const char anchor = 0;
  HMODULE           module = nullptr;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCWSTR>(&anchor), &module))
    throw std::runtime_error("Cannot locate Holoflow runtime module");
  std::vector<wchar_t> buffer(MAX_PATH);
  for (;;) {
    const auto length =
        GetModuleFileNameW(module, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (!length)
      throw std::runtime_error("Cannot locate Holoflow runtime module path");
    if (length < buffer.size() - 1)
      return std::filesystem::path(std::wstring(buffer.data(), length)).parent_path();
    buffer.resize(buffer.size() * 2);
  }
}

const std::filesystem::path &cuda_include_directory() {
  static const auto include = [] {
    const auto module = containing_module_directory();
    std::vector<std::filesystem::path> paths{module / "_assets/nvrtc/cuda/include",
                                             module / "../share/holovibes/nvrtc/cuda/include"};
    if (const auto *root = _wgetenv(L"CUDA_PATH"); root && *root)
      paths.emplace_back(std::filesystem::path(root) / "include");
#ifdef HOLOFLOW_CUDA_INCLUDE_DIR
    paths.emplace_back(HOLOFLOW_CUDA_INCLUDE_DIR);
#endif
    for (const auto &path : paths) {
      std::error_code ec;
      if (path.is_absolute() && std::filesystem::is_regular_file(path / "cuda_runtime.h", ec) &&
          std::filesystem::is_regular_file(path / "cuComplex.h", ec) &&
          std::filesystem::is_regular_file(path / "math_constants.h", ec) &&
          std::filesystem::is_regular_file(path / "cuda_fp16.h", ec))
        return path.lexically_normal();
    }
    throw std::runtime_error("CUDA runtime-compilation headers missing from package and toolkit");
  }();
  return include;
}
} // namespace holoflow::runtime::detail
