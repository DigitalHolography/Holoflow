// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "algebra.hh"
#include "holoflow/core/tasks.hh"

namespace numpy::opt {
namespace hc = holoflow::core;

struct Metadata {
  virtual ~Metadata()     = default;
  virtual Law law() const = 0;
};

template <class Factory, Law Property> struct Declared final : Factory, Metadata {
  Law law() const override { return Property; }
};

// cuBLAS exposes conjugation only in combination with transposition.
struct ProductBackend : Metadata {
  Law                                    law() const final { return Law::product; }
  virtual bool                           absorbs(const hc::TDesc &) const         = 0;
  virtual std::unique_ptr<hc::ISyncTask> product(std::span<const hc::TDesc>, unsigned,
                                                 const hc::SyncCreateCtx &) const = 0;
};
} // namespace numpy::opt
