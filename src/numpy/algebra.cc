// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "algebra.hh"
#include <limits>

namespace numpy::opt {
void Cost::pass(std::uint64_t read, std::uint64_t write) {
  constexpr auto max = std::numeric_limits<std::uint64_t>::max();
  for (auto amount : {read, write})
    bytes = amount > max - bytes ? max : bytes + amount;
  ++launches;
}

Placement choose(const Product &p) {
  Placement best{p.conjugations, p.baseline, false};
  // Applying conjugation simultaneously to all ports preserves the relation.
  // Common GEMM traffic cancels. Charge every remaining materialized transform.
  for (unsigned mask : {p.conjugations, p.conjugations ^ 7u}) {
    // Cancelling products can have an exactly zero imaginary component.
    // Flipping the output conjugation also flips this zero's sign.
    if (p.preserve_imaginary_sign && mask != p.conjugations)
      continue;
    Cost cost{};
    for (unsigned i = 0; i < 3; ++i)
      if ((mask & ~p.absorbable) & (1u << i))
        cost.pass(p.bytes[i], p.bytes[i]);
    if (cost < best.cost)
      best = {mask, cost, true};
  }
  return best;
}

Transform propagate(Law law, unsigned complex_inputs, unsigned pending) {
  if (law == Law::conjugate)
    return {0, !pending};
  if (law == Law::invariant)
    return {0, false};
  if ((law == Law::permutation || law == Law::equivariant) && complex_inputs &&
      pending == complex_inputs)
    return {0, true};
  return {pending, false};
}
} // namespace numpy::opt
