// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace numpy::opt {
// A factory declares the mathematical action of one primitive. Graph passes
// consume these declarations independently of registration names. Unknown
// factories remain legal boundaries and cannot inherit an array operation's law.
enum class Primitive {
  opaque,
  convert,
  add,
  subtract,
  multiply,
  divide,
  conjugate,
  magnitude,
  square,
  exponential,
  clip,
  select,
  range,
  scalar,
  literal,
  copy,
  reshape,
  permute,
  slice,
  concatenate,
  gather,
  shift,
  fourier,
  real_fourier,
  signed_planes,
  fourier2,
  real_fourier2,
  inverse_real_fourier2,
  sum,
  matrix_product,
  eigenbasis,
  decision
};
struct PrimitiveInfo {
  virtual ~PrimitiveInfo()                   = default;
  virtual Primitive primitive() const noexcept = 0;
};
} // namespace numpy::opt
