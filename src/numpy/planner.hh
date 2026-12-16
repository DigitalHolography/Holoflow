// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "hermitian.hh"
#include "holoflow/runtime/cooperative_fusion.hh"

namespace numpy::opt::planning {
namespace coop = holoflow::runtime::cooperative;

// Facts describe logical values independently of their physical allocation.
struct Facts {
  bool                    real{}, nonnegative{}, even{};
  std::optional<Symmetry> reflection;
  std::vector<int>        permutation;
};
using Values = std::map<coop::Port, Facts>;
void alternatives(const coop::Graph &, const holoflow::core::Registry &,
                  std::span<const coop::Vertex>, const Values &, std::vector<coop::Offer> &);
void recover(const coop::Graph &, std::vector<coop::Offer> &);
} // namespace numpy::opt::planning
