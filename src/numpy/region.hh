// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "holoflow/core/cooperative_fusion.hh"
#include "metadata.hh"

namespace numpy::opt {
using Inputs  = std::span<const hc::TDesc>;
using Json    = nlohmann::json;
using TaskPtr = std::unique_ptr<hc::ISyncTask>;

// Negative references denote external inputs (-1 - port). Other references are
// previous stages. Multiple consumers can reuse a value inside the region.
struct Stage {
  Law                         law;
  std::vector<int>            args;
  hc::TDesc                   output;
  hc::ITaskFactory::Pointwise scalar;
  Json                        settings;
};

struct Region {
  std::vector<hc::TDesc> inputs;
  std::vector<Stage>     stages;
  int                    reduction = -1; // First of the compatible global extrema.
  int                    plane_sum = -1; // Compact plane reduction with optional scalar stages.
  const hc::TDesc       &desc(int ref) const {
    return ref < 0 ? inputs.at(-1 - ref) : stages.at(ref).output;
  }
};

inline bool is_extremum(Law law) { return law == Law::minimum || law == Law::maximum; }

TaskPtr make_map(const Region &, const hc::SyncCreateCtx &);
TaskPtr make_broadcast(const Region &, int reduction, bool mean, const hc::SyncCreateCtx &);
Cost    u8_product_cost(const hc::TDesc &samples, const hc::TDesc *basis);
TaskPtr make_u8_product(Inputs, std::array<int, 2> ports, const hc::SyncCreateCtx &);

namespace spectral {
hc::InferResult infer_hermitian(Inputs, const Json &);
TaskPtr         make_hermitian(Inputs, const Json &, bool callbacks, cudaStream_t);
hc::InferResult infer(Inputs, const Json &);
TaskPtr         create(Inputs, const Json &, const hc::SyncCreateCtx &);
} // namespace spectral
} // namespace numpy::opt
