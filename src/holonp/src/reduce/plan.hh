// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "utils/tensor_common.hh"

namespace holonp::reduce {
namespace core = holoflow::core;

inline size_t multiply(size_t a, size_t b) {
  if (b && a > std::numeric_limits<size_t>::max() / b)
    throw std::overflow_error("reduction size overflow");
  return a * b;
}

struct Dimension {
  size_t extent, stride;
};

struct Plan {
  std::vector<Dimension> kept, reduced;
  std::vector<size_t>    shape;
  size_t                 outputs = 1, length = 1;
  bool                   dense = true;
};

inline Plan plan(const core::TDesc &desc, std::span<const int> requested, bool keepdims) {
  Plan       p;
  const auto axes    = utils::normalize_axes(requested, static_cast<int>(desc.rank()));
  auto       strides = utils::get_elem_strides(desc);
  if (!desc.shape.empty() && strides.size() != desc.rank())
    throw std::invalid_argument("reduction stride rank mismatch");
  std::vector<std::pair<size_t, size_t>> physical;
  for (size_t d = desc.rank(); d-- > 0;) {
    bool   reduced = std::binary_search(axes.begin(), axes.end(), static_cast<int>(d));
    size_t n = desc.shape[d], stride = strides[d];
    if (!reduced || keepdims)
      p.shape.push_back(reduced ? 1 : n);
    auto &count = reduced ? p.length : p.outputs;
    count       = multiply(count, n);
    if (n <= 1)
      continue;
    physical.emplace_back(stride, n);
    auto &dims = reduced ? p.reduced : p.kept;
    if (!dims.empty() && multiply(dims.back().stride, dims.back().extent) == stride)
      dims.back().extent = multiply(dims.back().extent, n);
    else
      dims.push_back({n, stride});
  }
  std::reverse(p.shape.begin(), p.shape.end());
  std::sort(physical.begin(), physical.end());
  size_t expected = 1, last = 0;
  for (auto [stride, n] : physical) {
    p.dense &= expected == stride;
    expected  = multiply(expected, n);
    auto span = multiply(stride, n - 1);
    if (span > SIZE_MAX - last)
      throw std::overflow_error("reduction address overflow");
    last += span;
  }
  if (multiply(last, core::size_of(desc.dtype)) > SIZE_MAX - desc.offset)
    throw std::overflow_error("reduction byte offset overflow");
  return p;
}
} // namespace holonp::reduce
