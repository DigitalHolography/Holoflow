// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>
#include <string>

namespace numpy {
// A cuFFT callback may not have the CUDA headers on its NVRTC include path.
// float2 is also the underlying type of cuFloatComplex.
#define NUMPY_CUDA_FUNCTION(qualifier, type, name, parameters, ...)                                \
  static __device__ qualifier type name parameters { __VA_ARGS__ }                               \
  inline constexpr char name##_definition[] =                                                     \
      "__device__ " #qualifier " " #type " " #name #parameters "{" #__VA_ARGS__ "}"

// Correct the rounding of c*d before cancellation can feed another operation
// (e.g. exp). Skip a zero correction to preserve the sign of a zero result.
// Near overflow or underflow a rounded intermediate can lose the correction.
// Double represents every finite product of two float32 operands exactly.
// The rounded product p may be normal and still lose bits of the correction.
// At |p| >= 2^-101 the exact product is >= 2^-102 in magnitude, so all 48
// product bits fall on the float32 lattice (2^(-102 - 47) = 2^-149).
// A zero operand also guarantees no correction for finite inputs.
NUMPY_CUDA_FUNCTION(__noinline__, float, wide_difference, (float a, float b, float c, float d),
                    return float(double(a) * double(b) - double(c) * double(d)););
NUMPY_CUDA_FUNCTION(__forceinline__, float, product_difference, (float a, float b, float c, float d),
                    float p          = __fmul_rn(c, d);
                    float value      = __fmaf_rn(a, b, -p);
                    float correction = __fmaf_rn(-c, d, p);
                    float result     = correction == 0.f ? value : __fadd_rn(value, correction);
                    if (fabsf(result) < 0x1.fffffep+127f &&
                        (fabsf(p) >= 0x1p-101f || c == 0.f || d == 0.f))
                      return result;
                    return wide_difference(a, b, c, d););

// Put the larger cross term in the FMA. This also keeps swapping the
// operands from changing which product is rounded before the addition.
NUMPY_CUDA_FUNCTION(__forceinline__, float2, complex_product, (float2 x, float2 y),
                    float re = product_difference(x.x, y.x, x.y, y.y);
                    bool swap = fabsf(__fmul_rn(x.x, y.y)) < fabsf(__fmul_rn(x.y, y.x));
                    float im  = product_difference(swap ? x.y : x.x, swap ? y.x : y.y,
                                                   swap ? -x.x : -x.y, swap ? y.y : y.x);
                    return make_float2(re, im););
NUMPY_CUDA_FUNCTION(__forceinline__, float2, complex_square, (float2 x), return complex_product(x, x););
#undef NUMPY_CUDA_FUNCTION

// ScalarFunction stores a string_view. Both definitions must outlive the
// factory call, candidate selection and deferred NVRTC compilation.
inline const std::string &complex_product_source() {
  static const std::string source = std::string(wide_difference_definition) +
                                    product_difference_definition + complex_product_definition;
  return source;
}

inline const std::string &complex_square_source() {
  static const std::string source = complex_product_source() + complex_square_definition +
      "__device__ double2 complex_square(double2 x) {"
      "return make_double2(x.x*x.x-x.y*x.y, 2.*x.x*x.y); }";
  return source;
}
} // namespace numpy
