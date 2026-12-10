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

#pragma once

namespace holovibes::pipeline {

/// Half-open range [begin, end) of planes along one volume axis.
struct Band {
  int begin = 0;
  int end   = 1;

  [[nodiscard]] int count() const { return end - begin; }
  bool              operator==(const Band &) const = default;
};

/// One displayed slice of the [depth, height, width] OCT volume, in VolumeSlice terms.
struct OctCut {
  int  axis             = 0;     ///< Volume axis averaged over the band.
  int  index            = 0;     ///< First averaged plane.
  int  count            = 1;     ///< Number of averaged planes.
  bool transpose        = false; ///< Swap the two remaining axes.
  int  width            = 0;     ///< Displayed columns.
  int  height           = 0;     ///< Displayed rows.
  bool depth_in_rows    = false; ///< Rows are temporal-frequency bins (XZ).
  bool depth_in_columns = false; ///< Columns are temporal-frequency bins (YZ).
};

/// Single source of the OCT view layout: which axis each view slices, how it is oriented, and how
/// bands and clicks map to volume indices. XZ keeps depth along rows and YZ along columns, so both
/// share their lateral axis with the XY view.
class OctGeometry {
public:
  OctGeometry(int depth, int height, int width);

  [[nodiscard]] OctCut xy(Band z) const;
  [[nodiscard]] OctCut xz(Band y) const;
  [[nodiscard]] OctCut yz(Band x) const;

  /// Restrict `band` to [0, extent), keeping at least one plane.
  [[nodiscard]] Band clamp(Band band, int extent) const;
  /// Band of `width_cells` planes centred on the normalized position in [0, 1].
  [[nodiscard]] Band centred(double normalized, int width_cells, int extent) const;

  [[nodiscard]] int depth() const { return depth_; }
  [[nodiscard]] int height() const { return height_; }
  [[nodiscard]] int width() const { return width_; }

private:
  int depth_;
  int height_;
  int width_;
};

} // namespace holovibes::pipeline
