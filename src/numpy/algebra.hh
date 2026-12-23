// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <compare>
#include <cstdint>

namespace numpy::opt {
// Only declared laws permit a transform to cross an operation.
enum class Law {
  unknown,
  conjugate,
  equivariant,
  invariant,
  permutation,
  product,
  minimum,
  maximum
};
struct Cost {
  std::uint64_t bytes{};
  unsigned      launches{};
  auto          operator<=>(const Cost &) const = default;
  void          pass(std::uint64_t read, std::uint64_t write);
};

// For a complex product, bits 0, 1 and 2 represent the two inputs and output.
struct Product {
  std::array<std::uint64_t, 3> bytes;
  unsigned                     conjugations;
  unsigned                     absorbable;
  Cost                         baseline;
  bool                         preserve_imaginary_sign{};
};
struct Placement {
  unsigned transforms;
  Cost     cost;
  bool     improves;
};
Placement choose(const Product &);

// Return the outstanding conjugation after applying a scalar function.
// Real operands do not participate in the conjugation symmetry.
struct Transform {
  unsigned apply;
  bool     pending;
};
Transform propagate(Law law, unsigned complex_inputs, unsigned pending);
} // namespace numpy::opt
