// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "hermitian.hh"
#include <algorithm>
#include <stdexcept>

namespace numpy::opt {
Symmetry Symmetry::fourier(unsigned transformed) const {
  // Conjugation changes the sign of the Fourier exponent.
  return {conjugate ? axes ^ transformed : axes, conjugate};
}
Symmetry Symmetry::transpose(unsigned a, unsigned b) const {
  const auto swapped = ((axes >> a) ^ (axes >> b)) & 1u;
  return {axes ^ (swapped << a) ^ (swapped << b), conjugate};
}
Symmetry Symmetry::magnitude() const { return {axes, false}; }

Expansion expansion(int length, const std::vector<int> &bins) {
  if (length <= 0 || bins.size() > size_t(length))
    throw std::invalid_argument("Invalid spectrum length");
  Expansion        plan;
  std::vector<int> indices(length / 2 + 1, -1);
  int              count = bins.empty() ? length : int(bins.size());
  for (int i = 0; i < count; ++i) {
    int k = bins.empty() ? i : bins[i];
    if (k < 0 || k >= length)
      throw std::invalid_argument("Invalid frequency");
    int  bin = std::min(k, length - k);
    int &id  = indices[bin];
    if (id < 0) {
      id = int(plan.unique.size());
      plan.unique.push_back({bin});
    }
    auto &entry       = plan.unique[id];
    int  &destination = k == bin ? entry.positive : entry.negative;
    if (destination >= 0)
      throw std::invalid_argument("Repeated frequency");
    destination = i;
    plan.lookup.push_back(k == bin ? id + 1 : -id - 1);
  }
  return plan;
}

SpectralCost spectral_cost(int length, int pixels, const Expansion &e, SpectrumWork w) {
  SpectralCost cost{};
  uint64_t     plane = uint64_t(pixels) * 8, logical = e.lookup.size() * plane;
  uint64_t     unique     = e.unique.size() * plane;
  const auto   output     = w.magnitude ? logical / 2 : logical;
  const bool   pair_store = w.product && w.paired && w.callbacks;
  cost.full.pass(0, length * plane);
  cost.compact.pass(0, pair_store && !w.spatial ? logical : (length / 2 + 1) * plane);
  if (w.selection)
    cost.full.pass(logical, logical);
  if (w.spatial && (w.selection || w.scale))
    cost.compact.pass(unique, unique);
  if (w.spatial) {
    cost.full.pass(logical, !w.inverse && w.callbacks ? output : logical);
    cost.compact.pass(unique, unique);
  }
  if (w.inverse) {
    auto batch = w.preserved ? unique : logical;
    if (!w.callbacks) {
      cost.full.pass(logical, logical);
      cost.compact.pass(batch, batch);
    }
    cost.full.pass(logical, w.product ? logical : output);
    cost.compact.pass(batch, pair_store                                 ? logical
                             : w.product || w.transpose || !w.callbacks ? batch
                                                                        : output);
  }
  if (w.product) {
    if (!w.callbacks) {
      cost.compact.pass(unique, logical);
      cost.full.pass(logical, logical);
    }
    auto coefficient = w.real_factor ? logical / 2 : logical;
    auto shared      = w.real_factor ? unique / 2 : unique;
    cost.full.pass(logical + coefficient, output);
    cost.compact.pass(logical + (pair_store || !w.callbacks ? shared : coefficient),
                      w.callbacks ? output : logical);
  }
  // A standalone FFT2 may be able to project magnitude on store. Charge
  // a separate pass only for temporal pointwise work and explicit copies.
  if (!w.spatial && !w.product && (w.magnitude || w.conjugate))
    cost.full.pass(logical, output);
  if (w.transpose)
    cost.full.pass(output, output);
  if ((!w.product && !w.inverse) || w.transpose || !w.callbacks)
    cost.compact.pass(logical, output);
  return cost;
}
} // namespace numpy::opt
