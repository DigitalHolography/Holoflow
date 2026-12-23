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

#include "pipeline/cut_geometry.hh"

namespace holovibes::pipeline {
namespace {

constexpr int kDepth  = 8;
constexpr int kHeight = 6;
constexpr int kWidth  = 4;

} // namespace

TEST(CutGeometryTest, ClampsBandsAtVolumeEdges) {
  const CutGeometry geometry(kDepth, kHeight, kWidth);
  EXPECT_EQ(geometry.clamp({.begin = 6, .end = 12}, kDepth), (Band{.begin = 6, .end = 8}));
  EXPECT_EQ(geometry.clamp({.begin = -3, .end = 2}, kDepth), (Band{.begin = 0, .end = 2}));
  EXPECT_EQ(geometry.centred(1.0, 4, kDepth), (Band{.begin = 4, .end = 8}));
  EXPECT_EQ(geometry.centred(0.0, 4, kDepth), (Band{.begin = 0, .end = 4}));
  EXPECT_EQ(geometry.centred(0.5, 1, kDepth), (Band{.begin = 4, .end = 5}));
}

TEST(CutGeometryTest, MirroredDepthMapsBothHalvesToTheSameSelectableBand) {
  for (int depth : {31, 32}) {
    const CutGeometry geometry(depth, kHeight, kWidth, true);
    EXPECT_EQ(geometry.depth(), depth);
    EXPECT_EQ(geometry.selectable_depth(), depth / 2);
    for (int i = 0; i < depth / 2; ++i) {
      const double centre = (i + 0.5) / depth;
      EXPECT_EQ(geometry.centred_z(centre, 1), (Band{i, i + 1}));
      EXPECT_EQ(geometry.centred_z(1.0 - centre, 1), (Band{i, i + 1}));
    }
    EXPECT_EQ(geometry.centred_z(1.0, 4), (Band{0, 4}));
    EXPECT_EQ(geometry.centred_z(.5, 4), (Band{depth / 2 - 4, depth / 2}));
    EXPECT_EQ(geometry.resized({1, 3}, depth, geometry.selectable_depth()), (Band{0, depth / 2}));
  }
  const CutGeometry one_sided(17, kHeight, kWidth);
  EXPECT_EQ(one_sided.centred_z(1., 1), (Band{16, 17}));
}

TEST(CutGeometryTest, ResizesBandsAroundTheirCentre) {
  const CutGeometry geometry(kDepth, kHeight, kWidth);
  EXPECT_EQ(geometry.resized({.begin = 3, .end = 4}, 2, kDepth), (Band{.begin = 2, .end = 5}));
  EXPECT_EQ(geometry.resized({.begin = 2, .end = 5}, -2, kDepth), (Band{.begin = 3, .end = 4}));
  EXPECT_EQ(geometry.resized({.begin = 3, .end = 4}, -5, kDepth), (Band{.begin = 3, .end = 4}));
  EXPECT_EQ(geometry.resized({.begin = 6, .end = 8}, 3, kDepth), (Band{.begin = 3, .end = 8}));
  EXPECT_EQ(geometry.resized({.begin = 0, .end = 2}, 20, kDepth), (Band{.begin = 0, .end = 8}));
}

} // namespace holovibes::pipeline
