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

#include "cut_geometry.hh"

#include <algorithm>
#include <cmath>

namespace holovibes::pipeline {

CutGeometry::CutGeometry(int depth, int height, int width, bool mirror_z)
    : depth_(depth), height_(height), width_(width), mirror_z_(mirror_z) {}

Band CutGeometry::clamp(Band band, int extent) const {
  const int begin = std::clamp(band.begin, 0, extent - 1);
  return {.begin = begin, .end = std::clamp(band.end, begin + 1, extent)};
}

Band CutGeometry::centred(double normalized, int width_cells, int extent) const {
  const int count  = std::clamp(width_cells, 1, extent);
  const int centre = static_cast<int>(std::floor(normalized * extent));
  const int begin  = std::clamp(centre - count / 2, 0, extent - count);
  return {.begin = begin, .end = begin + count};
}

Band CutGeometry::centred_z(double normalized, int width_cells) const {
  if (!mirror_z_)
    return centred(normalized, width_cells, depth_);
  // The second interval is [N-end, N-begin). Map its cells in reverse
  // order, including the final cell at the far edge of the volume.
  const int cell = std::clamp(int(std::floor(normalized * depth_)), 0, depth_ - 1);
  const int bin = std::min(cell, depth_ - 1 - cell);
  const auto extent = selectable_depth();
  return centred((bin + 0.5) / extent, width_cells, extent);
}

Band CutGeometry::resized(Band band, int delta, int extent) const {
  band            = clamp(band, extent);
  const int count = std::clamp(band.count() + delta, 1, extent);
  // Twice the centre, so odd and even widths keep the same middle plane.
  const int centre2 = band.begin + band.end - 1;
  const int begin   = std::clamp((centre2 - (count - 1)) / 2, 0, extent - count);
  return {.begin = begin, .end = begin + count};
}

} // namespace holovibes::pipeline
