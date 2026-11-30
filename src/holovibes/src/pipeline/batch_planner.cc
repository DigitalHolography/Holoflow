// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "pipeline/batch_planner.hh"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace holovibes::pipeline {

BatchPlanner::BatchPlanner(BatchFrameSpec frame, int target_frames_per_batch, double expected_fps,
                           int max_vram_percent, int max_ram_percent,
                           const BatchPlannerMemory &memory, bool automatic)
    : frame_(frame), expected_fps_(std::isfinite(expected_fps) && expected_fps > 0.0
                                       ? std::min(expected_fps, kUnlimitedPlanningFps)
                                       : kUnlimitedPlanningFps),
      target_frames_(
          target_frames_per_batch > 0
              ? static_cast<std::size_t>(target_frames_per_batch)
              : std::clamp<std::size_t>(
                    frame.bytes == 0 ? 1 : (kTargetBatchBytes + frame.bytes / 2) / frame.bytes, 1,
                    kMaximumQueueDepth)),
      max_vram_percent_(max_vram_percent), max_ram_percent_(max_ram_percent), memory_(memory),
      automatic_(automatic) {
  if (max_vram_percent_ < 0 || max_vram_percent_ > 100 || max_ram_percent_ < 0 ||
      max_ram_percent_ > 100)
    throw std::invalid_argument("memory limits must be between 0 and 100 percent");
}

std::size_t BatchPlanner::source_batch_frames(bool independent_pca_windows,
                                             std::size_t maximum_frames,
                                             std::size_t temporal_window,
                                             std::size_t temporal_stride) const noexcept {
  if (!automatic_ || independent_pca_windows || frame_.bytes == 0)
    return 1;
  // A 100 ms target gives ordinary capped playback multiple frames per read; the byte cap keeps
  // large frames bounded to the existing 64 MiB transfer chunk. Never batch beyond the selected
  // range or temporal window. Align to stride when a complete stride fits, without forcing a
  // partial stride into a larger source read.
  const auto cadence = static_cast<std::size_t>(
      std::max(1.0, std::ceil(expected_fps_ * static_cast<double>(kSourceBatchPeriodMicroseconds) /
                              1'000'000.0)));
  const auto byte_bound = std::max<std::size_t>(1, kTargetBatchBytes / frame_.bytes);
  const auto limit = std::max<std::size_t>(1, std::min({maximum_frames, temporal_window,
                                                        kMaximumQueueDepth}));
  std::size_t frames = std::max<std::size_t>(1, std::min({cadence, byte_bound, limit}));
  temporal_stride = std::max<std::size_t>(1, temporal_stride);
  if (frames >= temporal_stride)
    frames -= frames % temporal_stride;
  return std::max<std::size_t>(1, frames);
}

std::size_t BatchPlanner::budget(bool device) const noexcept {
  const std::size_t total     = device ? memory_.total_vram : memory_.total_ram;
  const std::size_t used      = device ? memory_.used_vram : memory_.used_ram;
  const int         percent   = device ? max_vram_percent_ : max_ram_percent_;
  const std::size_t allowed   = total / 100 * static_cast<std::size_t>(percent) +
                                total % 100 * static_cast<std::size_t>(percent) / 100;
  const std::size_t reserve   = device ? 0 : kRamMinimumHeadroom;
  const std::size_t remaining = allowed > used ? allowed - used : 0;
  return remaining > reserve ? remaining - reserve : 0;
}

std::size_t BatchPlanner::queue_budget(bool device, std::size_t share_index) const {
  if (share_index >= shares_.size())
    throw std::out_of_range("memory share index is invalid");
  return budget(device) / 100 * static_cast<std::size_t>(shares_[share_index]) +
         budget(device) % 100 * static_cast<std::size_t>(shares_[share_index]) / 100;
}

std::size_t BatchPlanner::depth_for(const BatchQueueRequest &request) const {
  if (request.share_index >= shares_.size())
    throw std::out_of_range("memory share index is invalid for queue " + request.name);
  if (!automatic_)
    return request.requested_depth;
  const auto share_bytes = queue_budget(request.device, request.share_index);
  const auto slot_cost   = request.slot_bytes * std::max<std::size_t>(1, request.slots_per_depth);
  const auto raw         = slot_cost ? (share_bytes > request.fixed_extra_bytes
                                            ? (share_bytes - request.fixed_extra_bytes) / slot_cost
                                            : 0)
                                     : request.maximum_depth;
  return std::clamp(raw, request.minimum_depth, request.maximum_depth);
}

void BatchPlanner::record(const BatchQueueRequest &request, std::size_t depth,
                          std::size_t allocated_bytes) {
  plans_.push_back({request.name, request.device, depth, allocated_bytes,
                    static_cast<std::size_t>(shares_.at(request.share_index)), 0});
}

std::vector<BatchQueuePlan>
BatchPlanner::plan(const std::vector<BatchQueueRequest> &requests) const {
  std::vector<BatchQueuePlan> result;
  result.reserve(requests.size());
  for (const auto &request : requests) {
    std::size_t depth = depth_for(request);
    if (!automatic_ || !request.adjustable)
      depth = request.requested_depth;
    const std::size_t batch     = std::max<std::size_t>(1, request.input_batch);
    const std::size_t stride    = std::max<std::size_t>(1, request.stride);
    const std::size_t alignment = std::lcm(batch, stride);
    if (alignment == 0)
      throw std::overflow_error("queue slot alignment overflow for " + request.name);
    const std::size_t slots =
        request.fixed_slots ? request.fixed_slots
        : request.sliding_average
            ? depth + request.extra_slots
            : ((std::max(depth, stride) + batch + alignment - 1) / alignment) * alignment;
    const std::size_t allocated = slots * request.slot_bytes + request.fixed_extra_bytes +
                                  (request.sliding_average ? request.slot_bytes : 0);
    result.push_back({request.name, request.device, depth, allocated,
                      static_cast<std::size_t>(shares_.at(request.share_index)), slots});
  }

  auto totals = [&]() {
    std::pair<std::size_t, std::size_t> used{};
    for (const auto &entry : result)
      (entry.device ? used.first : used.second) += entry.allocated_bytes;
    return used;
  };
  auto used = totals();
  while (automatic_ && (used.first > budget(true) || used.second > budget(false))) {
    std::size_t largest = result.size();
    for (std::size_t i = 0; i < requests.size(); ++i) {
      if (!requests[i].adjustable || result[i].depth <= requests[i].minimum_depth ||
          (result[i].device ? used.first <= budget(true) : used.second <= budget(false)))
        continue;
      if (largest == result.size() || result[i].allocated_bytes > result[largest].allocated_bytes)
        largest = i;
    }
    if (largest == result.size())
      break;
    auto       &entry   = result[largest];
    const auto &request = requests[largest];
    --entry.depth;
    const std::size_t batch     = std::max<std::size_t>(1, request.input_batch);
    const std::size_t stride    = std::max<std::size_t>(1, request.stride);
    const std::size_t alignment = std::lcm(batch, stride);
    entry.slots =
        request.fixed_slots ? request.fixed_slots
        : request.sliding_average
            ? entry.depth + request.extra_slots
            : ((std::max(entry.depth, stride) + batch + alignment - 1) / alignment) * alignment;
    entry.allocated_bytes = entry.slots * request.slot_bytes + request.fixed_extra_bytes +
                            (request.sliding_average ? request.slot_bytes : 0);
    used                  = totals();
  }
  std::size_t used_vram = 0, used_ram = 0;
  for (const auto &entry : result)
    (entry.device ? used_vram : used_ram) += entry.allocated_bytes;
  if (used_vram > budget(true) || used_ram > budget(false)) {
    std::ostringstream error;
    error << "queue plan exceeds memory budget; VRAM requested=" << used_vram
          << " budget=" << budget(true) << ", RAM requested=" << used_ram
          << " budget=" << budget(false);
    throw std::runtime_error(error.str());
  }
  return result;
}

std::vector<BatchQueuePlan> BatchPlanner::finish() const {
  std::size_t used_vram = 0;
  std::size_t used_ram  = 0;
  for (const auto &entry : plans_)
    (entry.device ? used_vram : used_ram) += entry.allocated_bytes;
  if (used_vram > budget(true) || used_ram > budget(false)) {
    std::ostringstream error;
    error << (automatic_ ? "automatic" : "manual")
          << " queue plan exceeds memory budget; frame_bytes=" << frame_.bytes
          << ", target_frames_per_batch=" << target_frames_ << ", VRAM requested=" << used_vram
          << " budget=" << budget(true) << ", RAM requested=" << used_ram
          << " budget=" << budget(false) << "\nqueue | share | allocated bytes\n";
    for (const auto &entry : plans_)
      error << entry.name << " | " << entry.share_percent << "% | " << entry.allocated_bytes
            << '\n';
    if (!automatic_)
      throw std::runtime_error(error.str());
    throw std::runtime_error(error.str() +
                             "automatic reduction cannot satisfy the minimum queue depths");
  }
  return plans_;
}

} // namespace holovibes::pipeline
