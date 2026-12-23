// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "arrays.hh"
#include "holoflow/core/tensor.hh"
#include "pipeline/settings.hh"
#include <stdexcept>

namespace holovibes::pipeline::processing {
// XY integrates [packets, frequencies, height, width]. The graph builder
// supplies the same ordered frequency bins as the native path, including
// the negative band when the full temporal FFT is used.
template <class Tensor, class Append>
Tensor moment(const Arrays<Tensor, Append> &np, const Tensor &field, const Tensor &frequencies,
              MomentType order) {
  const auto depth = field.shape.at(1);
  if (!depth || (order != MomentType::M1 && order != MomentType::M2))
    throw std::invalid_argument("Expected non-empty first or second frequency moment");
  auto weights = np.reshape(frequencies, {1, depth, 1, 1});
  if (order == MomentType::M2)
    weights = np.square(weights);
  const auto magnitude = field.dtype == holoflow::core::DType::CF32 ? np.abs(field) : field;
  const auto weighted  = np.multiply(weights, magnitude);
  return np.divide(np.sum(weighted, {-3}, true), np.scalar(static_cast<double>(depth)));
}
} // namespace holovibes::pipeline::processing
