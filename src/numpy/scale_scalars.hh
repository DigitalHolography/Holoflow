// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "holoflow/core/tasks.hh"

namespace numpy {
// The scale host accepts only the scalar programs its precompiled kernels implement.
inline constexpr holoflow::core::ITaskFactory::ScalarFunction divide_zero_scalar{
    holoflow::core::DType::F32, "divide_zero",
    "__device__ float divide_zero(float x, float d) { return d == 0.f ? 0.f : x / d; }"};
inline constexpr holoflow::core::ITaskFactory::ScalarFunction byte_scalar{
    holoflow::core::DType::U8, "to_byte",
    "__device__ unsigned char to_byte(float x) { return isfinite(x) ? "
    "static_cast<unsigned char>(int(fmodf(x, 256.f))) : 0; }"};
} // namespace numpy
