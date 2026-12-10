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

#include "oct_geometry.hh"

#include <algorithm>
#include <cmath>

namespace holovibes::pipeline {

namespace {

// Axes of the [depth, height, width] OCT volume.
constexpr int kDepthAxis  = 0;
constexpr int kHeightAxis = 1;
constexpr int kWidthAxis  = 2;

} // namespace

OctGeometry::OctGeometry(int depth, int height, int width)
    : depth_(depth), height_(height), width_(width) {}

OctCut OctGeometry::xy(Band z) const {
  const Band band = clamp(z, depth_);
  return {.axis   = kDepthAxis,
          .index  = band.begin,
          .count  = band.count(),
          .width  = width_,
          .height = height_};
}

OctCut OctGeometry::xz(Band y) const {
  const Band band = clamp(y, height_);
  return {.axis          = kHeightAxis,
          .index         = band.begin,
          .count         = band.count(),
          .width         = width_,
          .height        = depth_,
          .depth_in_rows = true};
}

OctCut OctGeometry::yz(Band x) const {
  const Band band = clamp(x, width_);
  return {.axis             = kWidthAxis,
          .index            = band.begin,
          .count            = band.count(),
          .transpose        = true,
          .width            = depth_,
          .height           = height_,
          .depth_in_columns = true};
}

Band OctGeometry::clamp(Band band, int extent) const {
  const int begin = std::clamp(band.begin, 0, extent - 1);
  return {.begin = begin, .end = std::clamp(band.end, begin + 1, extent)};
}

Band OctGeometry::centred(double normalized, int width_cells, int extent) const {
  const int count  = std::clamp(width_cells, 1, extent);
  const int centre = static_cast<int>(std::floor(normalized * extent));
  const int begin  = std::clamp(centre - count / 2, 0, extent - count);
  return {.begin = begin, .end = begin + count};
}

} // namespace holovibes::pipeline
