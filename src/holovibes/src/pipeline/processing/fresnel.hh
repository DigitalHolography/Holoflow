// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "arrays.hh"
#include "pipeline/settings.hh"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <stdexcept>

namespace holovibes::pipeline::processing {
// A live lens stores the numerator in F32 and divides by the current
// distance on device. A fixed lens rounds once, after division.
inline float phase_coefficient(const Settings &s, float z, bool live,
                               size_t height = 1, size_t width = 1) {
  if (!std::isfinite(s.spacial_lambda) || !(s.spacial_lambda > 0) || !std::isfinite(z) || !z ||
      !std::isfinite(s.pixel_pitch_x) || !(s.pixel_pitch_x > 0) ||
      !std::isfinite(s.pixel_pitch_y) || !(s.pixel_pitch_y > 0))
    throw std::invalid_argument("NumPy Fresnel diffraction requires finite optical parameters");
  auto scale = static_cast<float>(std::numbers::pi_v<float> /
                                  (static_cast<double>(s.spacial_lambda) * (live ? 1.f : z)));
  const float factor = live ? scale / z : scale;
  if (!std::isfinite(scale) || !std::isfinite(factor))
    throw std::invalid_argument("NumPy Fresnel phase scale exceeds the F32 range");
  // The first sample is the furthest from zero, also for an odd margin.
  // Round at the same boundaries as arange, square, add and multiply.
  const auto side = (std::max)(height, width);
  auto radius = [side](size_t extent, float pitch) {
    float first = float((double(side) / 2. - double((side - extent) / 2)) * pitch);
    return first * first;
  };
  float radius2 = radius(height, s.pixel_pitch_y) + radius(width, s.pixel_pitch_x);
  if (!std::isfinite(radius2) || !std::isfinite(radius2 * factor))
    throw std::invalid_argument("NumPy Fresnel phase exceeds the F32 range");
  return scale;
}

inline void validate_live_focus(const Settings &s, float z, size_t height = 1, size_t width = 1) {
  if (s.cooperative_fusion && s.spacial_method == SpacialMethod::FRESNEL_DIFFRACTION)
    phase_coefficient(s, z, true, height, width);
}

template <class Tensor, class Append>
Tensor fresnel(const Arrays<Tensor, Append> &np, const Tensor &field, const Settings &s,
               const std::optional<Tensor> &distance) {
  if (field.rank() < 2)
    throw std::invalid_argument("NumPy Fresnel diffraction requires at least two dimensions");
  const size_t height = field.shape[field.rank() - 2];
  const size_t width  = field.shape.back();
  const auto coefficient = phase_coefficient(s, s.spacial_z, distance.has_value(), height, width);
  const size_t side   = (std::max)(height, width);
  // Match the native centering for odd differences on rectangular sensors.
  // Broadcast the two squared axes without materializing either coordinate grid.
  const auto coordinate = [&](size_t extent, double pitch) {
    const double offset = static_cast<double>((side - extent) / 2);
    const double start  = (offset - static_cast<double>(side) / 2.) * pitch;
    return np.arange(start, start + (static_cast<double>(extent) - 0.5) * pitch, pitch);
  };
  const auto x2 = np.square(coordinate(width, s.pixel_pitch_x));
  const auto y2 = np.square(coordinate(height, s.pixel_pitch_y));
  const auto r2 = np.add(x2, np.reshape(y2, {height, 1}));

  auto scale = np.scalar(coefficient);
  if (distance)
    scale = np.divide(scale, *distance);
  const auto phase = np.multiply(r2, scale);
  const auto lens  = np.exp(np.multiply(phase, np.imaginary_unit()));
  return np.abs(np.fft2(np.multiply(field, lens)));
}
} // namespace holovibes::pipeline::processing
