// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <memory>

namespace holoflow::core {
// A transport forwards or exports samples without using their values in
// arithmetic or control flow. Every branch of a transport must be checked.
struct TensorTransport {
  virtual ~TensorTransport() = default;
};

namespace detail {
// Annotate a specific registration. Existing factories and any user-defined
// subclasses keep their layout, and unknown registrations remain conservative.
template <class Factory> std::unique_ptr<Factory> transport_factory() {
  struct Transport final : Factory, TensorTransport {};
  return std::make_unique<Transport>();
}
} // namespace detail
} // namespace holoflow::core
