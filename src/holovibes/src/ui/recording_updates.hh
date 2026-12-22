// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace holovibes::ui {

// Camera acquisition can finish and another can start while earlier files are flushing.
// Replacing the graph cancels all those writes, so keep the latest edits until the last close.
class RecordingUpdates {
public:
  void camera_started() { ++writers_; }
  void camera_finished() {
    if (writers_ > 0)
      --writers_;
  }

  bool defer_if_busy(bool acquiring) {
    pending_ = acquiring || writers_ > 0;
    return pending_;
  }

  bool pending() const { return pending_; }

private:
  std::size_t writers_ = 0;
  bool        pending_ = false;
};

} // namespace holovibes::ui
