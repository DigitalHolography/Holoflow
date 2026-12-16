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
#include <span>
#include <stdexcept>
#include <vector>

#include "holoflow/core/tensor.hh"
#include "holotask/syncs/volume_slice.hh"
#include "sync_task_runner.hh"

namespace {

using holoflow::core::DType;
using holoflow::core::MemLoc;
using holoflow::core::TDesc;
using holotask::syncs::VolumeSliceFactory;
using holotask::syncs::VolumeSliceSettings;

// [Z, Y, X] test volume whose value encodes its coordinates: 100 z + 10 y + x.
constexpr size_t kDepth  = 2;
constexpr size_t kHeight = 3;
constexpr size_t kWidth  = 4;

float encoded(size_t z, size_t y, size_t x) { return 100.0f * z + 10.0f * y + x; }

std::vector<std::byte> volume_bytes() {
  std::vector<float> values;
  for (size_t z = 0; z < kDepth; ++z)
    for (size_t y = 0; y < kHeight; ++y)
      for (size_t x = 0; x < kWidth; ++x)
        values.push_back(encoded(z, y, x));
  std::vector<std::byte> bytes(values.size() * sizeof(float));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

TDesc volume_desc() { return TDesc({kDepth, kHeight, kWidth}, DType::F32, MemLoc::Device); }

struct Plane {
  std::vector<size_t> shape;
  std::vector<float>  values;
  float               at(size_t row, size_t col) const { return values[row * shape[1] + col]; }
};

Plane run_slice(const VolumeSliceSettings &settings) {
  const auto run = holonp_test::run_sync_factory(
      VolumeSliceFactory{}, std::array{volume_desc()},
      std::vector<std::vector<std::byte>>{volume_bytes()}, nlohmann::json(settings));
  Plane plane{.shape = run.output_descs[0].shape};
  plane.values.resize(run.output_bytes[0].size() / sizeof(float));
  std::memcpy(plane.values.data(), run.output_bytes[0].data(), run.output_bytes[0].size());
  return plane;
}

} // namespace

TEST(VolumeSliceTest, ExtractsEachAxis) {
  const auto xy = run_slice({.axis = 0, .index = 1});
  ASSERT_EQ(xy.shape, (std::vector<size_t>{kHeight, kWidth}));
  for (size_t y = 0; y < kHeight; ++y)
    for (size_t x = 0; x < kWidth; ++x)
      EXPECT_FLOAT_EQ(xy.at(y, x), encoded(1, y, x));

  const auto xz = run_slice({.axis = 1, .index = 2});
  ASSERT_EQ(xz.shape, (std::vector<size_t>{kDepth, kWidth}));
  for (size_t z = 0; z < kDepth; ++z)
    for (size_t x = 0; x < kWidth; ++x)
      EXPECT_FLOAT_EQ(xz.at(z, x), encoded(z, 2, x));

  const auto yz = run_slice({.axis = 2, .index = 3});
  ASSERT_EQ(yz.shape, (std::vector<size_t>{kDepth, kHeight}));
  for (size_t z = 0; z < kDepth; ++z)
    for (size_t y = 0; y < kHeight; ++y)
      EXPECT_FLOAT_EQ(yz.at(z, y), encoded(z, y, 3));
}

TEST(VolumeSliceTest, AveragesBand) {
  const auto xy = run_slice({.axis = 0, .index = 0, .count = 2});
  for (size_t y = 0; y < kHeight; ++y)
    for (size_t x = 0; x < kWidth; ++x)
      EXPECT_FLOAT_EQ(xy.at(y, x), (encoded(0, y, x) + encoded(1, y, x)) / 2.0f);
}

TEST(VolumeSliceTest, TransposesOutput) {
  const auto yz = run_slice({.axis = 2, .index = 0, .transpose_output = true});
  ASSERT_EQ(yz.shape, (std::vector<size_t>{kHeight, kDepth}));
  for (size_t y = 0; y < kHeight; ++y)
    for (size_t z = 0; z < kDepth; ++z)
      EXPECT_FLOAT_EQ(yz.at(y, z), encoded(z, y, 0));
}

TEST(VolumeSliceTest, RejectsOutOfRange) {
  const VolumeSliceFactory factory;
  const auto               infer = [&](const TDesc &desc, const VolumeSliceSettings &settings) {
    return factory.infer(std::array{desc}, nlohmann::json(settings));
  };
  EXPECT_THROW(infer(volume_desc(), {.axis = 0, .index = 2}), std::invalid_argument);
  EXPECT_THROW(infer(volume_desc(), {.axis = 0, .index = 1, .count = 2}), std::invalid_argument);
  EXPECT_THROW(infer(volume_desc(), {.axis = 3, .index = 0}), std::invalid_argument);
  EXPECT_THROW(infer(TDesc({kDepth, kHeight, kWidth}, DType::CF32, MemLoc::Device), {}),
               std::invalid_argument);
  EXPECT_THROW(infer(TDesc({kDepth, kHeight, kWidth}, DType::F32, MemLoc::Host), {}),
               std::invalid_argument);
}
