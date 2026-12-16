// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "algebra.hh"
#include <string_view>
#include <vector>

namespace numpy::opt {
inline std::string_view hermitian_path(bool callbacks, bool product, bool paired,
                                       bool expand_inverse) {
  if (!callbacks)
    return "fft-hermitian-separate";
  if (product)
    return paired ? "cufft-hermitian-paired" : "cufft-hermitian-load";
  return expand_inverse ? "cufft-hermitian-inverse" : "cufft-hermitian-compact";
}

// Logical full values have partners under modular reflection on these axes.
// Storage keeps only one member of a pair until an operation breaks the law.
struct Symmetry {
  unsigned axes;
  bool     conjugate;
  Symmetry fourier(unsigned transformed) const;
  Symmetry transpose(unsigned a, unsigned b) const;
  Symmetry magnitude() const;
};

struct Representative {
  int bin;
  int positive = -1;
  int negative = -1;
};
struct Expansion {
  std::vector<Representative> unique;
  // Logical plane -> signed one-based index in unique. Negative means conjugate.
  std::vector<int> lookup;
};
Expansion expansion(int length, const std::vector<int> &bins);

// Estimate payload of the differing stages only. Charge a read + write
// for each spatial FFT pass and each materialized pointwise transform.
struct SpectralCost {
  Cost full, compact;
  bool improves() const { return compact < full; }
};
struct SpectrumWork {
  bool selection{}, scale{}, spatial{}, inverse{}, preserved{}, product{}, paired{};
  bool magnitude{}, transpose{}, conjugate{}, callbacks = true;
  bool real_factor{};
};
SpectralCost spectral_cost(int length, int pixels, const Expansion &, SpectrumWork);
} // namespace numpy::opt
