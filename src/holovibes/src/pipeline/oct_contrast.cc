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

#include "oct_contrast.hh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace holovibes::pipeline {

namespace {

constexpr double kContrastLowerPercentile = 0.5;
constexpr double kContrastUpperPercentile = 99.5;
constexpr double kPercentScale            = 100.0;
constexpr size_t kContrastMaxSamples      = 65536;
constexpr int    kDcBinsExcluded          = 2;

bool is_dc_bin(const OctCut &cut, size_t row, size_t col) {
  const auto excluded = static_cast<size_t>(kDcBinsExcluded);
  return (cut.depth_in_rows && row < excluded) || (cut.depth_in_columns && col < excluded);
}

float percentile(std::vector<float> &samples, double percent) {
  const auto rank = static_cast<size_t>(
      std::round(percent / kPercentScale * static_cast<double>(samples.size() - 1)));
  std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(rank),
                   samples.end());
  return samples[rank];
}

} // namespace

ContrastRange percentile_contrast(std::span<const float> plane, const OctCut &cut) {
  const auto cols   = static_cast<size_t>(cut.width);
  const auto stride = std::max<size_t>(1, plane.size() / kContrastMaxSamples);

  std::vector<float> samples;
  samples.reserve(std::min(plane.size(), kContrastMaxSamples + 1));
  for (size_t i = 0; i < plane.size(); i += stride) {
    if (std::isfinite(plane[i]) && !is_dc_bin(cut, i / cols, i % cols)) {
      samples.push_back(plane[i]);
    }
  }
  if (samples.empty()) {
    return {};
  }

  ContrastRange range{.minimum = percentile(samples, kContrastLowerPercentile),
                      .maximum = percentile(samples, kContrastUpperPercentile)};
  if (!(range.maximum > range.minimum)) {
    range.maximum = std::nextafter(range.minimum, std::numeric_limits<float>::infinity());
  }
  return range;
}

} // namespace holovibes::pipeline
