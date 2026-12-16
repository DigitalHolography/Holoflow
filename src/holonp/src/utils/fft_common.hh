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

#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "holoflow/core/tensor.hh"
#include "holonp/fft.hh"

namespace holonp {

// -------------------------------------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------------------------------------

std::string_view fft_norm_to_string(FftNorm norm) noexcept;

// ---- Real input loaded by a cuFFT callback ------------------------------------------------------

/// True for the real dtypes a forward FFT reads through a load callback: F32, U8 and U16. Camera
/// integers then need no separate conversion pass before the FFT.
bool is_real_fft_input(holoflow::core::DType dtype) noexcept;
/// C type of one sample of a real FFT input dtype, for callback sources.
std::string_view real_sample_type(holoflow::core::DType dtype);
/// Compiles a cuFFT callback source to LTO-IR for the current device.
std::vector<char> compile_fft_callback_lto(const std::string &source, const std::string &name);

} // namespace holonp
