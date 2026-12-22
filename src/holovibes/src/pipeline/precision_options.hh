// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "settings.hh"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace holovibes::pipeline {
inline constexpr bool enable_f16_filter2d = true;
inline constexpr bool enable_f16_pca     = true;
inline constexpr bool enable_f16_fresnel = true;
inline constexpr bool enable_cf16_correction = true;
inline constexpr bool fuse_fresnel_mean  = true;

struct BatchedPcaQueues {
  static constexpr int packets    = 4;
  static constexpr int max_window = (std::numeric_limits<int>::max)() / (4 * packets);
  int stride;
  int input_capacity;
  int matrix_capacity;
  bool fused;
};

inline bool use_batched_pca(const Settings &s) {
  // Strided windows and live cuts need the ordinary window queue.
  return s.time_method == TimeMethod::PRINCIPAL_COMPONENT_ANALYSIS && s.time_window > 0 &&
         s.time_stride == s.time_window && !s.view_3d_cuts;
}

inline BatchedPcaQueues batched_pca_queues(const Settings &s, bool u8, size_t height,
                                           size_t width) {
  constexpr int packets = BatchedPcaQueues::packets;
  if (s.time_window > BatchedPcaQueues::max_window)
    throw std::invalid_argument("PCA window exceeds queue capacity");
  const auto capacity = [&](ManualQueueIndex index, int minimum) {
    return (std::max)(minimum, s.manual_queue_depths[static_cast<size_t>(index)]);
  };
  // Retain input for the projection reader while the Gram and eigenvector queues fill.
  const int stride = packets * s.time_window;
  const bool fused = enable_f16_pca && !s.fresnel_use_numpy &&
                     s.spacial_method == SpacialMethod::FRESNEL_DIFFRACTION &&
                     s.moment_type == MomentType::M0 && (!s.filter_2d || enable_f16_filter2d) &&
                     u8 && s.time_window == 32 && height == 320 && width == 512 &&
                     s.time_z_end - s.time_z_begin <= 16;
  return {stride, capacity(ManualQueueIndex::GpuInput, 4 * stride),
          capacity(ManualQueueIndex::TimeFrequencyInput, 2 * packets), fused};
}
} // namespace holovibes::pipeline
