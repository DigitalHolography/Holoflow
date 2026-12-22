// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <vector>

#include "buffer_queue/buffer_queue.hh"

namespace {

TEST(CameraBufferQueue, PausedCheckpointRetainsFrameUntilRelease) {
  using Queue = holocam::CameraBufferQueue;
  std::array<std::byte, 3> frames{};
  std::vector<std::byte *> released;
  Queue queue(2, [&](const holocam::CameraFrame &frame) { released.push_back(frame.base); });
  ASSERT_EQ(queue.try_push({{}, &frames[0]}), Queue::PushResult::Accepted);
  ASSERT_EQ(queue.try_push({{}, &frames[1]}), Queue::PushResult::Accepted);
  const auto *held = queue.read_a();
  ASSERT_NE(held, nullptr);

  queue.close(false);
  EXPECT_EQ(queue.try_push({{}, &frames[2]}), Queue::PushResult::Closed);
  ASSERT_TRUE(released.empty());
  EXPECT_EQ(held->base, &frames[0]);
  queue.release_a();
  ASSERT_EQ(released.size(), 1U);
  EXPECT_EQ(released[0], &frames[0]);

  queue.open();
  ASSERT_EQ(released.size(), 2U);
  EXPECT_EQ(released[1], &frames[1]);
  EXPECT_TRUE(queue.empty());
  ASSERT_EQ(queue.try_push({{}, &frames[2]}), Queue::PushResult::Accepted);
  queue.close();
  ASSERT_EQ(released.size(), 3U);
  EXPECT_EQ(released[2], &frames[2]);
  EXPECT_TRUE(queue.empty());
}

} // namespace
