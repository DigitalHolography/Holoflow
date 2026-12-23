// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "arrays.hh"
#include "pipeline/settings.hh"
#include <numbers>
#include <stdexcept>

namespace holovibes::pipeline::processing {
// The complex filter historically exchanges four equal quadrants. For odd
// dimensions the trailing row or column stays at its original position.
template <class Tensor, class Append>
Tensor swap_quadrants(const Arrays<Tensor, Append> &np, const Tensor &mask) {
  const size_t h = mask.shape[0], w = mask.shape[1];
  const size_t rows = h - h % 2, cols = w - w % 2;
  if (!rows || !cols)
    return mask;
  auto rect = [&](size_t y, size_t x, size_t end_y, size_t end_x) {
    auto slices = nlohmann::json::array({{{"start", y}, {"stop", end_y}},
                                         {{"start", x}, {"stop", end_x}}});
    return np.append("slice", {mask}, {{"slices", slices}});
  };
  auto block = h == rows && w == cols ? mask : rect(0, 0, rows, cols);
  block = np.append("fft.fftshift", {block}, {{"axes", {-2, -1}}});
  if (cols < w)
    block = np.append("concatenate", {block, rect(0, cols, rows, w)}, {{"axis", 1}});
  if (rows < h)
    block = np.append("concatenate", {block, rect(rows, 0, h, w)}, {{"axis", 0}});
  return block;
}

template <class Tensor, class Append>
Tensor bandpass(const Arrays<Tensor, Append> &np, const Settings &s, size_t h, size_t w,
                bool packed) {
  if (s.filter_r_inner < 0 || s.filter_r_outer < 0 ||
      s.filter_smooth_inner < 0 || s.filter_smooth_outer < 0)
    throw std::invalid_argument("Filter radii and transition widths must be nonnegative");

  // Packed RFFT bins use nonnegative x and signed y. Full complex bins
  // use the legacy half-pixel centre before exchanging quadrants.
  auto x = packed ? np.arange(0, double(w / 2 + 1), 1) : np.arange(-0.5 * w, 0.5 * w, 1);
  auto y = packed ? np.arange(0, double(h), 1) : np.arange(-0.5 * h, 0.5 * h, 1);
  if (packed) {
    auto negative = np.append("greater", {y, np.scalar(double(h / 2))});
    y = np.append("where", {negative, np.append("subtract", {y, np.scalar(double(h))}), y});
  }
  auto imaginary = np.imaginary_unit();
  auto radius = np.abs(np.add(x, np.multiply(np.reshape(y, {h, 1}), imaginary)));
  auto one = np.scalar(1);
  auto lowpass = [&](int cutoff, int transition) {
    auto edge = np.scalar(cutoff);
    auto inside = np.append("greater", {edge, radius});
    if (!transition)
      return np.to_float(inside);
    auto width = np.scalar(transition);
    auto taper = np.append("greater", {np.add(edge, width), radius});
    auto t = np.divide(np.append("subtract", {radius, edge}), width);
    auto angle = np.multiply(t, np.scalar(std::numbers::pi_v<float> / 2));
    auto cosine = np.to_float(np.exp(np.multiply(angle, imaginary)));
    auto skirt = np.append("where", {taper, cosine, np.scalar(0)});
    return np.append("where", {inside, one, skirt});
  };
  auto outer = lowpass(s.filter_r_outer, s.filter_smooth_outer);
  auto inner = lowpass(s.filter_r_inner, s.filter_smooth_inner);
  auto mask = np.multiply(outer, np.append("subtract", {one, inner}));
  if (packed)
    return mask;
  // Native complex filtering applies the same gain to both mask components.
  return np.multiply(swap_quadrants(np, mask), np.add(one, imaginary));
}

template <class Tensor, class Append>
Tensor filter2d(const Arrays<Tensor, Append> &np, const Tensor &field, const Settings &s,
                bool packed, bool normalize) {
  const size_t h = field.shape.at(field.rank() - 2), w = field.shape.back();
  auto mask = bandpass(np, s, h, w, packed);
  if (packed) {
    auto spectrum = np.append("fft.rfft2", {field}, {{"axes", {-2, -1}}, {"norm", "backward"}});
    return np.append("fft.irfft2", {np.multiply(spectrum, mask)},
                     {{"axes", {-2, -1}}, {"s", {h, w}}, {"norm", normalize ? "backward" : "forward"}});
  }
  return np.append("fft.fft2", {np.multiply(np.fft2(field), mask)},
                   {{"axes", {-2, -1}}, {"inverse", true}, {"norm", "forward"}});
}
} // namespace holovibes::pipeline::processing
