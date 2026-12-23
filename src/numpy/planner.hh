// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "hermitian.hh"
#include "primitive.hh"
#include "holoflow/runtime/cooperative_fusion.hh"

namespace numpy::opt::planning {
namespace coop = holoflow::runtime::cooperative;

inline Primitive primitive(const holoflow::core::ITaskFactory &factory) {
  if (auto *info = dynamic_cast<const PrimitiveInfo *>(&factory))
    return info->primitive();
  return Primitive::opaque;
}

inline Primitive primitive(const holoflow::core::Registry &registry,
                           const holoflow::core::NodeSpec &spec) {
  return registry.is_sync_registered(spec.kind) ? primitive(registry.get_sync(spec.kind))
                                                : Primitive::opaque;
}

inline bool default_product_math(const nlohmann::json &settings) {
  return settings.is_object() &&
         (!settings.contains("math_mode") || settings.at("math_mode") == "default");
}

// Backend hints are optional for the primitive. Reject the corresponding
// optimization when the source carries an unknown representation of a hint.
inline bool valid_fft_controls(const nlohmann::json &settings) {
  for (auto key : {"allow_hermitian", "allow_load_callback", "allow_store_callback",
                   "allow_atomic_sum", "prefer_fp16", "pair_products"})
    if (settings.contains(key) && !settings.at(key).is_boolean())
      return false;
  return settings.is_object();
}

// Facts describe logical values independently of their physical allocation.
// Each known bound implies spectral norm <= 1. A column mask may zero
// some orthonormal columns, leaving the others unchanged.
enum class MatrixBound { unknown, nonexpansive, coordinates, averaging, contraction, orthonormal_or_zero };

struct LinearMap {
  coop::Port                samples;
  std::vector<coop::Port>   factors;
  std::vector<coop::Vertex> members;
  bool                      contraction{}, projector{}, residual{};
};

struct Facts {
  Primitive               op{};
  bool                    real{}, nonnegative{}, even{}, signed_grid{};
  bool                    integer_samples{}, centered{}, binary{}, decision_reader{}, projection_blocked{};
  MatrixBound             bound{};
  std::optional<Symmetry> reflection;
  std::optional<LinearMap> linear;
  std::vector<int>        permutation;
};
using Values = std::map<coop::Port, Facts>;
std::vector<bool> decision_inputs(const coop::Graph &, const holoflow::core::Registry &,
                                  bool product_fft = false);
bool packet_queue(const coop::Graph &, coop::Vertex, size_t);
void alternatives(const coop::Graph &, const holoflow::core::Registry &,
                  std::span<const coop::Vertex>, Values &, std::vector<coop::Offer> &);
void recover(const coop::Graph &, std::vector<coop::Offer> &);
std::vector<const coop::Offer *> select_cover(const coop::Graph &,
                                              const std::vector<coop::Offer> &);
} // namespace numpy::opt::planning
