// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "algebra.hh"
#include "hermitian.hh"
#include <gtest/gtest.h>
#include <stdexcept>

namespace {
using namespace numpy::opt;

TEST(NumPyOptimizer, FourierReflectionAndMagnitude) {
  const Symmetry temporal{1, true};
  auto           spatial = temporal.fourier(6);
  EXPECT_EQ(spatial.axes, 7u);
  EXPECT_TRUE(spatial.conjugate);
  EXPECT_EQ(spatial.fourier(6).axes, 1u);
  EXPECT_EQ(temporal.transpose(0, 2).axes, 4u);
  EXPECT_EQ(spatial.transpose(1, 2).axes, 7u);
  EXPECT_FALSE(spatial.magnitude().conjugate);
  EXPECT_EQ(spatial.magnitude().axes, 7u);
}
TEST(NumPyOptimizer, DeferredExpansionHandlesFixedPointsAndOrderedSelections) {
  auto even = expansion(8, {});
  EXPECT_EQ(even.lookup, (std::vector<int>{1, 2, 3, 4, 5, -4, -3, -2}));
  EXPECT_EQ(even.unique.front().negative, -1);
  EXPECT_EQ(even.unique.back().negative, -1);
  auto odd = expansion(7, {4, 0, 3, 6});
  EXPECT_EQ(odd.lookup, (std::vector<int>{-1, 2, 1, -3}));
  EXPECT_EQ(odd.unique[0].bin, 3);
  EXPECT_EQ(odd.unique[0].positive, 2);
  EXPECT_EQ(odd.unique[0].negative, 0);
  EXPECT_EQ(odd.unique[2].positive, -1);
  EXPECT_THROW(expansion(7, {1, 1}), std::invalid_argument);
  EXPECT_THROW(expansion(7, {7}), std::invalid_argument);
  EXPECT_THROW(expansion(7, {-1}), std::invalid_argument);
}
TEST(NumPyOptimizer, ChargesExpansionAndRetainedSpectrum) {
  auto full   = expansion(512, {});
  auto shared = spectral_cost(512, 512 * 512, full, {.spatial = true, .inverse = true});
  auto preserved =
      spectral_cost(512, 512 * 512, full, {.spatial = true, .inverse = true, .preserved = true});
  EXPECT_TRUE(shared.improves());
  EXPECT_LT(preserved.compact.bytes, shared.compact.bytes);
  auto fused = spectral_cost(512, 512 * 512, full, {.product = true, .paired = true});
  EXPECT_TRUE(fused.improves());
  EXPECT_EQ(fused.compact.launches, 2u);
  auto terminal = spectral_cost(4, 1, expansion(4, {}), {.spatial = true});
  EXPECT_EQ(terminal.full.bytes, 12 * 8);
  EXPECT_EQ(terminal.compact.bytes, 17 * 8);
  EXPECT_FALSE(terminal.improves());
  auto projected = spectral_cost(4, 1, expansion(4, {}),
                                 {.spatial = true, .magnitude = true, .transpose = true});
  EXPECT_EQ(projected.full.bytes, 14 * 8);
  EXPECT_EQ(projected.compact.bytes, 15 * 8);
  EXPECT_FALSE(projected.improves());
  auto scaled = spectral_cost(4, 1, expansion(4, {}), {.scale = true, .spatial = true});
  EXPECT_EQ(scaled.compact.bytes, 23 * 8);
  EXPECT_TRUE(spectral_cost(4, 1, expansion(4, {}), {.magnitude = true}).improves());
}

TEST(NumPyOptimizer, MovesConjugationToSmallOutput) {
  constexpr auto field = 32ull * 320 * 512 * 8;
  auto           plan  = choose({{field, field, 8192}, 1, 2, {2 * field, 1}});
  EXPECT_TRUE(plan.improves);
  EXPECT_EQ(plan.transforms, 6u);
  EXPECT_EQ(plan.cost.bytes, 16384u);
  EXPECT_EQ(plan.cost.launches, 1u);
}
TEST(NumPyOptimizer, SymmetricPortsAndCancellation) {
  EXPECT_EQ(choose({{128, 256, 32}, 2, 1, {512, 1}}).transforms, 5u);
  EXPECT_EQ(choose({{128, 256, 32}, 7, 0, {832, 3}}).transforms, 0u);
  EXPECT_EQ(choose({{128, 256, 32}, 4, 3, {64, 1}}).transforms, 3u);
  EXPECT_EQ(choose({{128, 256, 32}, 3, 3, {768, 2}}).cost.launches, 0u);
}
TEST(NumPyOptimizer, ObservableImaginaryZeroAllowsAbsorptionWithoutToggling) {
  EXPECT_FALSE(choose({{128, 256, 32}, 7, 0, {832, 3}, true}).improves);
  EXPECT_FALSE(choose({{128, 256, 32}, 3, 0, {768, 2}, true}).improves);
  auto same_sign = choose({{128, 256, 32}, 7, 1, {832, 3}, true});
  EXPECT_TRUE(same_sign.improves);
  EXPECT_EQ(same_sign.transforms, 7u);
  EXPECT_EQ(same_sign.cost.bytes, 576u);
}
TEST(NumPyOptimizer, PreservesTiesAndRejectsExpensivePlans) {
  EXPECT_FALSE(choose({{128, 128, 128}, 1, 2, {256, 1}}).improves);
  EXPECT_FALSE(choose({{128, 128, 256}, 1, 2, {256, 1}}).improves);
  EXPECT_FALSE(choose({{128, 128, 64}, 1, 0, {256, 1}}).improves);
  EXPECT_TRUE(choose({{128, 128, 128}, 1, 2, {256, 3}}).improves);
}
TEST(NumPyOptimizer, OnlyCrossesDeclaredSymmetries) {
  EXPECT_FALSE(propagate(Law::conjugate, 1, 1).pending);
  EXPECT_TRUE(propagate(Law::permutation, 1, 1).pending);
  EXPECT_TRUE(propagate(Law::equivariant, 3, 3).pending);
  EXPECT_EQ(propagate(Law::equivariant, 3, 2).apply, 2u);
  EXPECT_EQ(propagate(Law::unknown, 1, 1).apply, 1u);
  EXPECT_EQ(propagate(Law::invariant, 1, 1).apply, 0u);
}
} // namespace
