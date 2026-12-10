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

#include <vector>

#include "pipeline/oct_contrast.hh"
#include "pipeline/oct_geometry.hh"

namespace holovibes::pipeline {
namespace {

constexpr int kDepth  = 8;
constexpr int kHeight = 6;
constexpr int kWidth  = 4;

} // namespace

TEST(OctGeometryTest, CutsHaveTheDocumentedShapes) {
  const OctGeometry geometry(kDepth, kHeight, kWidth);

  const OctCut xy = geometry.xy({.begin = 2, .end = 5});
  EXPECT_EQ(xy.axis, 0);
  EXPECT_EQ(xy.index, 2);
  EXPECT_EQ(xy.count, 3);
  EXPECT_FALSE(xy.transpose);
  EXPECT_EQ(xy.width, kWidth);
  EXPECT_EQ(xy.height, kHeight);
  EXPECT_FALSE(xy.depth_in_rows || xy.depth_in_columns);

  const OctCut xz = geometry.xz({.begin = 1, .end = 2});
  EXPECT_EQ(xz.axis, 1);
  EXPECT_EQ(xz.index, 1);
  EXPECT_EQ(xz.count, 1);
  EXPECT_EQ(xz.width, kWidth);
  EXPECT_EQ(xz.height, kDepth);
  EXPECT_TRUE(xz.depth_in_rows);

  const OctCut yz = geometry.yz({.begin = 0, .end = 4});
  EXPECT_EQ(yz.axis, 2);
  EXPECT_EQ(yz.count, 4);
  EXPECT_TRUE(yz.transpose);
  EXPECT_EQ(yz.width, kDepth);
  EXPECT_EQ(yz.height, kHeight);
  EXPECT_TRUE(yz.depth_in_columns);
}

TEST(OctGeometryTest, ClampsBandsAtVolumeEdges) {
  const OctGeometry geometry(kDepth, kHeight, kWidth);
  EXPECT_EQ(geometry.clamp({.begin = 6, .end = 12}, kDepth), (Band{.begin = 6, .end = 8}));
  EXPECT_EQ(geometry.clamp({.begin = -3, .end = 2}, kDepth), (Band{.begin = 0, .end = 2}));
  EXPECT_EQ(geometry.centred(1.0, 4, kDepth), (Band{.begin = 4, .end = 8}));
  EXPECT_EQ(geometry.centred(0.0, 4, kDepth), (Band{.begin = 0, .end = 4}));
  EXPECT_EQ(geometry.centred(0.5, 1, kDepth), (Band{.begin = 4, .end = 5}));
}

TEST(OctGeometryTest, ContrastIgnoresDcBins) {
  const OctCut       xz  = OctGeometry(kDepth, kHeight, kWidth).xz({.begin = 0, .end = 1});
  constexpr float    kDc = 1000.0f;
  std::vector<float> plane;
  float              next = 0.0f;
  for (int row = 0; row < kDepth; ++row)
    for (int col = 0; col < kWidth; ++col)
      plane.push_back(row < 2 ? kDc : next++);

  const ContrastRange range = percentile_contrast(plane, xz);
  EXPECT_GE(range.minimum, 0.0f);
  EXPECT_LE(range.maximum, next - 1.0f);
  EXPECT_GT(range.maximum, range.minimum);
}

TEST(OctGeometryTest, ContrastHandlesFlatPlanes) {
  const OctCut             xy = OctGeometry(kDepth, kHeight, kWidth).xy({.begin = 0, .end = 1});
  const std::vector<float> plane(kHeight * kWidth, 5.0f);
  const ContrastRange      range = percentile_contrast(plane, xy);
  EXPECT_GT(range.maximum, range.minimum);
}

} // namespace holovibes::pipeline
