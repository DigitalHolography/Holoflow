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

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "holoflow/core/tensor.hh"
#include "holotask/syncs/spectral_cuts.hh"
#include "sync_task_runner.hh"

namespace {

using holoflow::core::DType;
using holoflow::core::MemLoc;
using holoflow::core::TDesc;
using holotask::syncs::SpectralCutsFactory;
using holotask::syncs::SpectralCutsRanges;
using holotask::syncs::SpectralCutsSettings;

// [N, Z, Y, X] test volume whose value encodes its coordinates: 1000 n + 100 z + 10 y + x.
constexpr size_t kFrames = 2;
constexpr size_t kDepth  = 6;
constexpr size_t kHeight = 3;
constexpr size_t kWidth  = 4;

float encoded(size_t n, size_t z, size_t y, size_t x) {
  return 1000.0f * n + 100.0f * z + 10.0f * y + x;
}

std::vector<std::byte> volume_bytes() {
  std::vector<float> values;
  for (size_t n = 0; n < kFrames; ++n)
    for (size_t z = 0; z < kDepth; ++z)
      for (size_t y = 0; y < kHeight; ++y)
        for (size_t x = 0; x < kWidth; ++x)
          values.push_back(encoded(n, z, y, x));
  std::vector<std::byte> bytes(values.size() * sizeof(float));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

TDesc volume_desc() {
  return TDesc({kFrames, kDepth, kHeight, kWidth}, DType::F32, MemLoc::Device);
}

struct Views {
  std::array<std::vector<size_t>, 3> shapes;
  std::array<std::vector<float>, 3>  values;
};

Views run_cuts(const SpectralCutsSettings &settings) {
  const auto run = holonp_test::run_sync_factory(
      SpectralCutsFactory{}, std::array{volume_desc()},
      std::vector<std::vector<std::byte>>{volume_bytes()}, nlohmann::json(settings));
  Views views;
  for (size_t i = 0; i < 3; ++i) {
    views.shapes[i] = run.output_descs[i].shape;
    views.values[i].resize(run.output_bytes[i].size() / sizeof(float));
    std::memcpy(views.values[i].data(), run.output_bytes[i].data(), run.output_bytes[i].size());
  }
  return views;
}

// Bands: X [1, 3), Y [0, 2), Z [1, 3).
constexpr SpectralCutsRanges kRanges{1, 3, 0, 2, 1, 3};

} // namespace

TEST(SpectralCutsTest, OutputShapesDoNotDependOnTheBands) {
  const auto views = run_cuts({.ranges = kRanges});
  EXPECT_EQ(views.shapes[0], (std::vector<size_t>{kFrames, 1, kHeight, kWidth}));
  EXPECT_EQ(views.shapes[1], (std::vector<size_t>{1, kDepth, kWidth}));
  EXPECT_EQ(views.shapes[2], (std::vector<size_t>{1, kHeight, kDepth}));
}

TEST(SpectralCutsTest, AveragesTheZBandIntoXy) {
  const auto  views = run_cuts({.ranges = kRanges});
  const auto &xy    = views.values[0];
  for (size_t n = 0; n < kFrames; ++n)
    for (size_t y = 0; y < kHeight; ++y)
      for (size_t x = 0; x < kWidth; ++x)
        EXPECT_FLOAT_EQ(xy[(n * kHeight + y) * kWidth + x],
                        (encoded(n, 1, y, x) + encoded(n, 2, y, x)) / 2.0f);
}

TEST(SpectralCutsTest, WeightsTheMirroredBandLikeTheFrequencyMoments) {
  // Positive bins 1 and 2 at 1 * step and 2 * step; mirrored bins 3 and 4 at
  // (1 + j) * step - shift.
  constexpr float step  = 0.5f;
  constexpr float shift = 3.0f;
  const auto      views = run_cuts({.ranges         = kRanges,
                                    .mirror_z_band  = true,
                                    .weight_power   = 1,
                                    .frequency_step = step,
                                    .mirror_shift   = shift});
  const float     expected =
      (1 * step * encoded(0, 1, 0, 0) + 2 * step * encoded(0, 2, 0, 0) +
       (1 * step - shift) * encoded(0, 3, 0, 0) + (2 * step - shift) * encoded(0, 4, 0, 0)) /
      4.0f;
  EXPECT_FLOAT_EQ(views.values[0][0], expected);
}

TEST(SpectralCutsTest, AveragesTheLateralBandAndTheFramesIntoTheCuts) {
  const auto views = run_cuts({.ranges = kRanges});

  const auto &xz = views.values[1];
  for (size_t z = 0; z < kDepth; ++z)
    for (size_t x = 0; x < kWidth; ++x) {
      float sum = 0.0f;
      for (size_t n = 0; n < kFrames; ++n)
        for (size_t y = 0; y < 2; ++y)
          sum += encoded(n, z, y, x);
      EXPECT_FLOAT_EQ(xz[z * kWidth + x], sum / (kFrames * 2));
    }

  const auto &yz = views.values[2];
  for (size_t y = 0; y < kHeight; ++y)
    for (size_t z = 0; z < kDepth; ++z) {
      float sum = 0.0f;
      for (size_t n = 0; n < kFrames; ++n)
        for (size_t x = 1; x < 3; ++x)
          sum += encoded(n, z, y, x);
      EXPECT_FLOAT_EQ(yz[y * kDepth + z], sum / (kFrames * 2));
    }
}

TEST(SpectralCutsTest, ReadsAComplexVolumeAsItsMagnitude) {
  // Each complex sample is (3 v, 4 v), whose magnitude is 5 v.
  std::vector<float> values;
  for (size_t n = 0; n < kFrames; ++n)
    for (size_t z = 0; z < kDepth; ++z)
      for (size_t y = 0; y < kHeight; ++y)
        for (size_t x = 0; x < kWidth; ++x) {
          values.push_back(3.0f * encoded(n, z, y, x));
          values.push_back(4.0f * encoded(n, z, y, x));
        }
  std::vector<std::byte> bytes(values.size() * sizeof(float));
  std::memcpy(bytes.data(), values.data(), bytes.size());

  const auto run = holonp_test::run_sync_factory(
      SpectralCutsFactory{},
      std::array{TDesc({kFrames, kDepth, kHeight, kWidth}, DType::CF32, MemLoc::Device)},
      std::vector<std::vector<std::byte>>{bytes},
      nlohmann::json(SpectralCutsSettings{.ranges = kRanges}));
  std::vector<float> xy(run.output_bytes[0].size() / sizeof(float));
  std::memcpy(xy.data(), run.output_bytes[0].data(), run.output_bytes[0].size());
  EXPECT_FLOAT_EQ(xy[0], 5.0f * (encoded(0, 1, 0, 0) + encoded(0, 2, 0, 0)) / 2.0f);
}

TEST(SpectralCutsTest, FftShiftMovesYAndXLikeHolonp) {
  // Displayed index i reads source (i + n - n / 2) mod n: Y (3 rows) by 2, X (4 columns) by 2.
  const auto views = run_cuts({.ranges = {0, 1, 0, 1, 1, 2}, .fft_shift_xy = true});
  const auto &xy   = views.values[0];
  for (size_t y = 0; y < kHeight; ++y)
    for (size_t x = 0; x < kWidth; ++x)
      EXPECT_FLOAT_EQ(xy[y * kWidth + x], encoded(0, 1, (y + 2) % kHeight, (x + 2) % kWidth));

  // XZ averages displayed row 0 (source row 2); YZ averages displayed column 0 (source column 2).
  EXPECT_FLOAT_EQ(views.values[1][0 * kWidth + 1],
                  (encoded(0, 0, 2, 3) + encoded(1, 0, 2, 3)) / 2.0f);
  EXPECT_FLOAT_EQ(views.values[2][1 * kDepth + 0],
                  (encoded(0, 0, 0, 2) + encoded(1, 0, 0, 2)) / 2.0f);
}

TEST(SpectralCutsTest, RejectsNegativeAndPartialElementStrides) {
  SpectralCutsFactory factory;
  auto desc = volume_desc();
  for (const int stride : {-4, 1}) {
    desc.strides.back() = stride;
    EXPECT_THROW(factory.infer(std::array{desc}, SpectralCutsSettings{.ranges = kRanges}),
                 std::invalid_argument);
  }
}

TEST(SpectralCutsTest, RejectsBandsOutsideTheVolume) {
  const SpectralCutsFactory factory;
  const auto infer = [&](const TDesc &desc, const SpectralCutsSettings &settings) {
    return factory.infer(std::array{desc}, nlohmann::json(settings));
  };
  EXPECT_THROW(infer(volume_desc(), {.ranges = {0, static_cast<int>(kWidth) + 1, 0, 1, 0, 1}}),
               std::invalid_argument);
  EXPECT_THROW(infer(volume_desc(), {.ranges = {0, 1, 2, 2, 0, 1}}), std::invalid_argument);
  EXPECT_THROW(infer(volume_desc(), {.ranges = {0, 1, 0, 1, 0, static_cast<int>(kDepth) + 1}}),
               std::invalid_argument);
  EXPECT_THROW(infer(volume_desc(), {.ranges = kRanges, .weight_power = 3}),
               std::invalid_argument);
  EXPECT_THROW(infer(TDesc({kFrames, kDepth, kHeight, kWidth}, DType::U16, MemLoc::Device), {}),
               std::invalid_argument);
}

TEST(SpectralCutsTest, LiveRangesMustFitTheVolume) {
  EXPECT_TRUE(holotask::syncs::ranges_fit(kRanges, kDepth, kHeight, kWidth));
  EXPECT_FALSE(holotask::syncs::ranges_fit({0, 1, 0, 1, 3, 3}, kDepth, kHeight, kWidth));
  EXPECT_FALSE(holotask::syncs::ranges_fit({-1, 1, 0, 1, 0, 1}, kDepth, kHeight, kWidth));

  // The event payload is the ranges plus a type tag.
  auto payload    = nlohmann::json(kRanges);
  payload["type"] = "set_cut_ranges";
  EXPECT_EQ(payload.get<SpectralCutsRanges>(), kRanges);
}
