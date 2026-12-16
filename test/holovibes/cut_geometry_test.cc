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

TEST(CutGeometryTest, ResizesBandsAroundTheirCentre) {
  const CutGeometry geometry(kDepth, kHeight, kWidth);
  EXPECT_EQ(geometry.resized({.begin = 3, .end = 4}, 2, kDepth), (Band{.begin = 2, .end = 5}));
  EXPECT_EQ(geometry.resized({.begin = 2, .end = 5}, -2, kDepth), (Band{.begin = 3, .end = 4}));
  EXPECT_EQ(geometry.resized({.begin = 3, .end = 4}, -5, kDepth), (Band{.begin = 3, .end = 4}));
  EXPECT_EQ(geometry.resized({.begin = 6, .end = 8}, 3, kDepth), (Band{.begin = 3, .end = 8}));
  EXPECT_EQ(geometry.resized({.begin = 0, .end = 2}, 20, kDepth), (Band{.begin = 0, .end = 8}));
}

} // namespace holovibes::pipeline
