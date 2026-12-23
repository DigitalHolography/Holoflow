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

/// Extents of the [depth, height, width] processed volume behind the 3D cuts, where depth is the
/// time transform output. Maps clicks in the XY, XZ and YZ views to View bands.
class CutGeometry {
public:
  CutGeometry(int depth, int height, int width, bool mirror_z = false);

  /// Restrict `band` to [0, extent), keeping at least one plane.
  [[nodiscard]] Band clamp(Band band, int extent) const;
  /// Band of `width_cells` planes centred on the normalized position in [0, 1].
  [[nodiscard]] Band centred(double normalized, int width_cells, int extent) const;
  [[nodiscard]] Band centred_z(double normalized, int width_cells) const;
  /// `band` grown (positive `delta`) or shrunk by `delta` planes around its centre, kept inside
  /// [0, extent) and at least one plane wide.
  [[nodiscard]] Band resized(Band band, int delta, int extent) const;

  [[nodiscard]] int depth() const { return depth_; }
  [[nodiscard]] int selectable_depth() const { return mirror_z_ ? depth_ / 2 : depth_; }
  [[nodiscard]] bool mirror_z() const { return mirror_z_; }
  [[nodiscard]] int height() const { return height_; }
  [[nodiscard]] int width() const { return width_; }

  bool operator==(const CutGeometry &) const = default;

private:
  int depth_;
  int height_;
  int width_;
  bool mirror_z_;
};

} // namespace holovibes::pipeline
