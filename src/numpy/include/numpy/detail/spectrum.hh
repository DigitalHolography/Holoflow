// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <span>
#include <stdexcept>
#include <vector>

namespace numpy::detail {
// Representation across a materialization boundary. Gather one copy of
// each requested real-FFT representative. A signed, one-based index then
// restores each original bin in order, even for overlapping selections.
struct PlaneSelection {
  std::vector<int> representatives;
  std::vector<int> lookup;
};

inline PlaneSelection real_spectrum(int length, std::span<const int> bins) {
  if (length <= 0)
    throw std::invalid_argument("Invalid temporal length");
  PlaneSelection result;
  std::vector<int> slots(length / 2 + 1);
  for (int k : bins) {
    if (k < 0 || k >= length)
      throw std::invalid_argument("Invalid frequency");
    int bin = (std::min)(k, length - k);
    if (!slots[bin]) {
      result.representatives.push_back(bin + 1);
      slots[bin] = int(result.representatives.size());
    }
    result.lookup.push_back(k == bin ? slots[bin] : -slots[bin]);
  }
  return result;
}
} // namespace numpy::detail
