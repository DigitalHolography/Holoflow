// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "numpy/detail/spectrum.hh"
#include "pipeline/settings.hh"
#include <limits>

namespace holovibes::pipeline::processing {
// The temporal FFT reads one window of shape [1,T,H,W]. Preserve both
// original half-open intervals. In particular, the second interval starts
// at T-end, whereas the conjugate of the first interval ends at T-begin.
inline numpy::detail::PlaneSelection compact_band(const Settings &s, size_t pixels) {
  auto n = s.time_window;
  // Only private XY previews can opt into a different temporal rounding
  // order before compilation. Keep the original transform for registration,
  // phase decisions, processed writers and separately quantized cuts.
  if (!s.algebraic_simplification || !s.cooperative_fusion || s.time_method != TimeMethod::FFT ||
      n < 3 || n > 65536 || !pixels || s.autofocus_enabled || s.pp_registration ||
      s.recording_method == RecordingMethod::PROCESSED || s.view_3d_cuts ||
      (s.filter_2d && s.spacial_method != SpacialMethod::ANGULAR_SPECTRUM))
    return {};
  int first = s.time_z_begin, last = s.time_z_end;
  std::vector<int> bins;
  if (first < 0 || last <= first || last > n)
    return {};
  for (int k = first; k < last; ++k)
    bins.push_back(k);
  for (int k = n - last; k < n - first; ++k)
    bins.push_back(k);
  if (pixels > (std::numeric_limits<int>::max)() / (std::max)(bins.size(), size_t(n)))
    return {};
  return numpy::detail::real_spectrum(n, bins);
}
} // namespace holovibes::pipeline::processing
