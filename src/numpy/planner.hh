// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "hermitian.hh"
#include "holoflow/runtime/cooperative_fusion.hh"

namespace numpy::opt::planning {
namespace coop = holoflow::runtime::cooperative;

// Facts describe logical values independently of their physical allocation.
// Each known bound implies spectral norm <= 1. A column mask may zero
// some orthonormal columns, leaving the others unchanged.
enum class MatrixBound { unknown, nonexpansive, contraction, orthonormal_or_zero };

struct Facts {
  bool                    real{}, nonnegative{}, even{}, signed_grid{};
  bool                    centered{}, binary{};
  MatrixBound             bound{};
  std::optional<Symmetry> reflection;
  std::vector<int>        permutation;
};
using Values = std::map<coop::Port, Facts>;
bool packet_queue(const coop::Graph &, coop::Vertex, size_t);
void alternatives(const coop::Graph &, const holoflow::core::Registry &,
                  std::span<const coop::Vertex>, const Values &, std::vector<coop::Offer> &);
void recover(const coop::Graph &, std::vector<coop::Offer> &);
} // namespace numpy::opt::planning
