// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "holoflow/core/tensor.hh"
#include <algorithm>

namespace numpy::opt {
// The registered sum uses a fixed two-pass FP32 tree for compact fields
// with one output element. A cooperative implementation must keep that
// exact partition, including the final block for short inputs.
struct GlobalSum {
  virtual ~GlobalSum() = default;
  static constexpr unsigned threads = 256, max_blocks = 1024, max_lanes = 4;

  static unsigned blocks(size_t n) {
    return static_cast<unsigned>(std::min<size_t>(1 + (n - 1) / threads, max_blocks));
  }
  static bool supports(const holoflow::core::TDesc &in, const holoflow::core::TDesc &out) {
    using namespace holoflow::core;
    return in.dtype == DType::F32 && in.mem_loc == MemLoc::Device && in.num_elements() &&
           in.strides == TDesc(in.shape, in.dtype, in.mem_loc).strides &&
           out.dtype == DType::F32 && out.num_elements() == 1;
  }
};
} // namespace numpy::opt
