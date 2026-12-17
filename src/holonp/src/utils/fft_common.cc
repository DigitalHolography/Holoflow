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

#include "utils/fft_common.hh"

#include <cstdlib>
#include <stdexcept>
#include <string>

#include "curaii/cuda.hh"
#include "curaii/nvrtc.hh"

namespace holonp {

// -------------------------------------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------------------------------------

std::string_view fft_norm_to_string(FftNorm norm) noexcept {
  switch (norm) {
  case FftNorm::Backward:
    return "backward";
  case FftNorm::Forward:
    return "forward";
  case FftNorm::Ortho:
    return "ortho";
  default:
    return "backward";
  }
}

// ---- Real input loaded by a cuFFT callback ------------------------------------------------------

bool is_real_fft_input(holoflow::core::DType dtype) noexcept {
  using holoflow::core::DType;
  return dtype == DType::F32 || dtype == DType::U8 || dtype == DType::U16;
}

std::string_view real_sample_type(holoflow::core::DType dtype) {
  using holoflow::core::DType;
  switch (dtype) {
  case DType::F32:
    return "float";
  case DType::U8:
    return "unsigned char";
  case DType::U16:
    return "unsigned short";
  default:
    throw std::invalid_argument("FFT: no real sample type for this dtype");
  }
}

namespace {

std::string get_compute_arch() {
  int device{};
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  return "compute_" + std::to_string(prop.major) + std::to_string(prop.minor);
}

std::vector<std::string> get_nvrtc_args() {
  auto cuda_path = std::getenv("CUDA_PATH");
  if (cuda_path == nullptr) {
    throw std::runtime_error("FFT: CUDA_PATH environment variable not set");
  }

  return {
      "-I" + std::string{cuda_path} + "/include",
      "-arch=" + get_compute_arch(),
      "--std=c++20",
      "--relocatable-device-code=true",
      "-default-device",
      "-dlto",
  };
}

} // namespace

std::vector<char> compile_fft_callback_lto(const std::string &source, const std::string &name) {
  const auto           args_string = get_nvrtc_args();
  curaii::NvrtcProgram prog(source.c_str(), name.c_str(), 0, nullptr, nullptr);

  std::vector<char *> args;
  args.reserve(args_string.size());
  for (const auto &arg : args_string) {
    args.push_back(const_cast<char *>(arg.c_str()));
  }

  try {
    NVRTC_CHECK(nvrtcCompileProgram(prog.get(), static_cast<int>(args.size()), args.data()));
    size_t code_size = 0;
    NVRTC_CHECK(nvrtcGetLTOIRSize(prog.get(), &code_size));
    std::vector<char> lto(code_size);
    NVRTC_CHECK(nvrtcGetLTOIR(prog.get(), lto.data()));
    return lto;
  } catch (const curaii::NvrtcError &e) {
    size_t log_size = 0;
    NVRTC_CHECK(nvrtcGetProgramLogSize(prog.get(), &log_size));
    std::string log(log_size, '\0');
    NVRTC_CHECK(nvrtcGetProgramLog(prog.get(), log.data()));
    throw std::runtime_error(std::string(e.what()) + "\n" + log);
  }
}

// -------------------------------------------------------------------------------------------------
// JSON
// -------------------------------------------------------------------------------------------------

void to_json(nlohmann::json &j, FftNorm norm) { j = std::string(fft_norm_to_string(norm)); }

void from_json(const nlohmann::json &j, FftNorm &norm) {
  if (j.is_null()) {
    norm = FftNorm::Backward;
    return;
  }

  auto s = j.get<std::string>();
  if (s == "backward" || s == "none") {
    norm = FftNorm::Backward;
  } else if (s == "forward") {
    norm = FftNorm::Forward;
  } else if (s == "ortho") {
    norm = FftNorm::Ortho;
  } else {
    throw std::invalid_argument("FftNorm: unsupported norm '" + s + "'");
  }
}

} // namespace holonp
