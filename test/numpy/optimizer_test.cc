// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "algebra.hh"
#include <gtest/gtest.h>

namespace {
using namespace numpy::opt;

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
