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

  // Pausing joins the router that delivers the last writer completion.
  // It must keep running from the queued acquisition request through close.
  bool busy(bool acquiring) const { return acquiring || writers_ > 0; }

  bool defer_if_busy(bool acquiring) {
    pending_ = busy(acquiring);
    return pending_;
  }

  bool pending() const { return pending_; }

  enum class Resume { reuse, rebuild, wait };
  Resume request_resume(bool changed, bool acquiring) {
    // A settings change can precede the pause acknowledgement. A completed
    // write must still drain that edit before the old graph is resumed.
    if (!changed && !pending_)
      return Resume::reuse;
    waiting_ = defer_if_busy(acquiring);
    return waiting_ ? Resume::wait : Resume::rebuild;
  }
  bool resume_pending() const { return waiting_; }
  void cancel_resume() { waiting_ = false; }

private:
  std::size_t writers_ = 0;
  bool        pending_ = false;
  bool        waiting_ = false;
};

} // namespace holovibes::ui
