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

#include <span>

#include "oct_geometry.hh"

namespace holovibes::pipeline {

struct ContrastRange {
  float minimum = 0.0f;
  float maximum = 1.0f;
};

/// Display range of an OCT slice: low and high percentiles of a strided subsample, ignoring the
/// lowest temporal-frequency bins (DC), which outshine the structure. Never returns an empty range.
ContrastRange percentile_contrast(std::span<const float> plane, const OctCut &cut);

} // namespace holovibes::pipeline
