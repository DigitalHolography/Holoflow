// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "holoflow/core/tensor.hh"
#include <cuComplex.h>

namespace numpy::opt {
// Real samples may have weaker alignment requirements than the C2C plan.
// A rotating slot also needs a complex-aligned address.
inline bool sensor_callback_eligible(const holoflow::core::TDesc &x, bool callbacks) {
  return callbacks && x.offset % alignof(cuFloatComplex) == 0 &&
         x.num_bytes() % alignof(cuFloatComplex) == 0;
}
} // namespace numpy::opt
