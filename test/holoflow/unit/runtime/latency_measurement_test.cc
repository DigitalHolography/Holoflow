// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "holoflow/runtime/latency.hh"
#include "holoflow/runtime/throughput.hh"
#include <gtest/gtest.h>

using holoflow::runtime::LatencyMeasurement;
using namespace std::chrono_literals;

TEST(LatencyMeasurementTest, CorrelatesOffsetAndOverlappingWindowsAcrossBatches) {
  LatencyMeasurement                          measurement("end", 4, 8, 2, 4, 2, 500);
  const LatencyMeasurement::Clock::time_point origin{};
  measurement.start(origin);
  measurement.input(origin + 10ms);
  measurement.input(origin + 20ms);
  measurement.output(origin + 25ms); // Frames 2–5.
  measurement.output(origin + 30ms); // Frames 4–7.
  const auto stats = measurement.sample(origin + 500ms);
  EXPECT_EQ(stats.at("matched_outputs"), 2);
  EXPECT_EQ(stats.at("oldest_ms").at("mean"), 12.5);
  EXPECT_EQ(stats.at("newest_ms").at("mean"), 7.5);
  EXPECT_EQ(stats.at("oldest_ms").at("max"), 15);
  EXPECT_EQ(stats.at("newest_ms").at("min"), 5);
  EXPECT_EQ(measurement.sample(origin + 1s).at("matched_outputs"), 0);
  EXPECT_EQ(measurement.snapshot().at("matched_outputs"), 2);
}

TEST(LatencyMeasurementTest, AccountsForDroppedWarmupWindowsAtDelivery) {
  // Three-packet averages at the sensor and output suppress two packets each.
  LatencyMeasurement                          measurement("preview", 4, 16, 0, 20, 4, 1000);
  const LatencyMeasurement::Clock::time_point origin{};
  for (int i = 0; i < 16; ++i)
    measurement.input(origin + i * 1ms);
  measurement.output(origin + 20ms); // Window 0–4.
  measurement.output(origin + 21ms); // Window 1–5, already queued before the edit.
  measurement.skip_outputs(4);
  measurement.output(origin + 22ms); // First complete window 6–10.
  const auto stats = measurement.snapshot();
  EXPECT_EQ(stats.at("matched_outputs"), 3);
  EXPECT_EQ(stats.at("oldest_ms").at("latest"), 16);
  EXPECT_EQ(stats.at("newest_ms").at("latest"), 12);
}

TEST(LatencyMeasurementTest, CountsExpiredAndUnavailableSourceTimestamps) {
  LatencyMeasurement                          measurement("end", 4, 1, 0, 4, 4, 500);
  const LatencyMeasurement::Clock::time_point origin{};
  measurement.input(origin + 1ms);
  measurement.input(origin + 2ms);
  measurement.output(origin + 3ms); // Frames 0–3 have expired.
  measurement.output(origin + 4ms); // Frames 4–7 are retained.
  measurement.output(origin + 5ms); // Frames 8–11 have not arrived.
  const auto stats = measurement.snapshot();
  EXPECT_EQ(stats.at("matched_outputs"), 1);
  EXPECT_EQ(stats.at("unmatched_outputs"), 2);
  EXPECT_EQ(stats.at("oldest_ms").at("mean"), 2);
  EXPECT_EQ(stats.at("oldest_ms"), stats.at("newest_ms"));
}

TEST(LatencyMeasurementTest, ResumeSkipsPendingWindowsAndRetainsSequence) {
  LatencyMeasurement                          measurement("end", 4, 8, 0, 8, 4, 1000);
  const LatencyMeasurement::Clock::time_point origin{};
  measurement.start(origin);
  measurement.input(origin + 1ms);
  measurement.input(origin + 2ms);
  measurement.output(origin + 3ms);
  measurement.input(origin + 4ms);
  measurement.resume(origin + 1s);
  measurement.output(origin + 1001ms); // Both packets were queued before the pause.
  measurement.input(origin + 1002ms);
  measurement.output(origin + 1003ms); // One packet crosses the pause.
  const auto pending = measurement.sample(origin + 1004ms);
  EXPECT_EQ(pending.at("unmatched_outputs"), 2);
  EXPECT_TRUE(pending.at("oldest_ms").is_null());
  measurement.input(origin + 1005ms);
  measurement.output(origin + 1006ms);
  const auto fresh = measurement.sample(origin + 2s);
  EXPECT_EQ(fresh.at("matched_outputs"), 1);
  EXPECT_EQ(fresh.at("oldest_ms").at("mean"), 4);
  EXPECT_EQ(fresh.at("newest_ms").at("mean"), 1);
}

TEST(ThroughputTaskTest, RestartsWithSchedulerCountersAfterPause) {
  holoflow::runtime::ThroughputTask           input(32, 1s);
  holoflow::runtime::ThroughputTask           output(1, 1s);
  const LatencyMeasurement::Clock::time_point origin{};
  input.start(origin);
  output.start(origin);
  EXPECT_EQ(input.sample(200, origin + 1s).at("fps"), 6400);
  EXPECT_EQ(output.sample(138, origin + 1s).at("fps"), 138);
  input.start(origin + 5s);
  output.start(origin + 5s);
  EXPECT_EQ(input.sample(100, origin + 5500ms).at("fps"), 6400);
  EXPECT_EQ(output.sample(100, origin + 5500ms).at("fps"), 200);
}
