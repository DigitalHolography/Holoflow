// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <vector>

namespace holovibes::pipeline::processing {
// A small typed vocabulary over the same NumPy factories used by Python.
// The caller supplies node creation so tracing, ownership and diagnostics
// stay with the graph builder.
template <class Tensor, class Append> struct Arrays {
  Append append;

  Tensor arange(double start, double stop, double step) const {
    return append("arange", {}, {{"start", start}, {"stop", stop}, {"step", step},
                                 {"dtype", "F32"}, {"device", "Device"}});
  }
  Tensor scalar(double value) const {
    return append("scalar", {}, {{"value", value}, {"dtype", "F32"}});
  }
  Tensor imaginary_unit() const {
    return append("scalar", {}, {{"value", 0}, {"imag", 1}, {"dtype", "CF32"}});
  }
  Tensor reshape(const Tensor &x, std::vector<size_t> shape) const {
    return append("reshape", {x}, {{"shape", shape}, {"copy", false}});
  }
  Tensor square(const Tensor &x) const { return append("square", {x}); }
  Tensor exp(const Tensor &x) const { return append("exp", {x}); }
  Tensor abs(const Tensor &x) const { return append("abs", {x}); }
  Tensor to_float(const Tensor &x) const {
    return append("astype", {x}, {{"target", "F32"}, {"strategy", "Real"}});
  }
  Tensor transpose_batch(const Tensor &x) const {
    return append("transpose", {x}, {{"axes", {0, 2, 1}}});
  }
  Tensor matmul(const Tensor &a, const Tensor &b, bool allow_u8_rounding) const {
    return append("matmul", {a, b}, {{"allow_u8_rounding", allow_u8_rounding}});
  }
  Tensor add(const Tensor &x, const Tensor &y) const { return append("add", {x, y}); }
  Tensor multiply(const Tensor &x, const Tensor &y) const { return append("multiply", {x, y}); }
  Tensor divide(const Tensor &x, const Tensor &y) const { return append("divide", {x, y}); }
  Tensor sum(const Tensor &x, std::vector<int> axes, bool keep_dimensions) const {
    return append("sum", {x}, {{"axis", axes}, {"keepdims", keep_dimensions}});
  }
  Tensor fft2(const Tensor &x) const {
    return append("fft.fft2", {x},
                  {{"axes", {-2, -1}}, {"norm", "backward"}, {"inverse", false}});
  }
  Tensor temporal_fft(const Tensor &x, bool real) const {
    if (real)
      return append("_r2c", {x}, {{"axis", -3}, {"norm", "backward"}});
    return append("fft.fft", {x}, {{"axis", -3}, {"norm", "backward"}, {"inverse", false},
                                   {"allow_hermitian", false}});
  }
  Tensor planes(const Tensor &x, const std::vector<int> &indices, bool expand) const {
    return append(expand ? "_expand" : "_representatives", {x},
                  {{"lookup", indices}, {"spatial", false}});
  }
};
} // namespace holovibes::pipeline::processing
