// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "reduce/task.hh"
#include <cuda_fp16.h>

namespace holonp::reduce {
template <class T, bool Mean> struct Additive {
  using Input = T;
  using State =
      std::conditional_t<std::is_same_v<T, float2> || std::is_same_v<T, __half2>, float2, float>;
  using Output                   = State;
  static constexpr bool   native = false;
  __device__ static State identity() { return {}; }
  __device__ static State lift(T x, size_t) {
    if constexpr (std::is_same_v<T, __half2>)
      return __half22float2(x);
    else if constexpr (std::is_same_v<T, float2>)
      return x;
    else
      return static_cast<float>(x);
  }
  __device__ static State combine(State a, State b) {
    if constexpr (std::is_same_v<State, float2>)
      return {a.x + b.x, a.y + b.y};
    else
      return a + b;
  }
  __device__ static Output finish(State a, size_t n) {
    if constexpr (!Mean)
      return a;
    else if constexpr (std::is_same_v<State, float2>)
      return {a.x / n, a.y / n};
    else
      return a / static_cast<float>(n);
  }
};

template <bool Sqrt> struct Moments {
  using Input  = float;
  using Output = float;
  struct State {
    double sum, squares;
  };
  double                origin{}, inverse_length{};
  static constexpr bool native = false;
  void                  set_length(size_t n) { inverse_length = 1.0 / static_cast<double>(n); }
  // Every tile of an output uses the same finite origin. Partial sums then merge by addition.
  __device__ void         set_origin(float x) { origin = x; }
  __device__ static State identity() { return {}; }
  __device__ State        lift(float x, size_t) const {
    double d = static_cast<double>(x) - origin;
    return {d, d * d};
  }
  __device__ static State combine(State a, State b) {
    return {a.sum + b.sum, a.squares + b.squares};
  }
  __device__ float finish(State s, size_t) const {
    double mean     = s.sum * inverse_length;
    double variance = fma(-mean, mean, s.squares * inverse_length);
    if (variance < 0)
      variance = 0;
    return static_cast<float>(Sqrt ? sqrt(variance) : variance);
  }
};

template <class T> struct NormPolicy {
  using Input  = T;
  using Output = float;
  struct State {
    double scale, sum;
  };
  static constexpr bool native = false;
  double                order;
  __device__ State      identity() const { return {order == -INFINITY ? INFINITY : 0., 0.}; }
  __device__ State      lift(T x, size_t) const {
    double v;
    if constexpr (std::is_same_v<T, float2>)
      v = hypot(static_cast<double>(x.x), static_cast<double>(x.y));
    else
      v = fabs(static_cast<double>(x));
    if (order == 0)
      return {0, double(v != 0)};
    if (order == 1)
      return {0, v};
    // Double has enough exponent range to square every finite F32 input, even after summation.
    if (order == 2)
      return {0, v * v};
    return {v, 1};
  }
  __device__ State combine(State a, State b) const {
    if (order == -INFINITY)
      return {fmin(a.scale, b.scale), 0};
    if (order == INFINITY)
      return {fmax(a.scale, b.scale), 0};
    if (order == 0 || order == 1 || order == 2)
      return {0, a.sum + b.sum};
    if (a.scale < b.scale) {
      auto tmp = a;
      a        = b;
      b        = tmp;
    }
    if (b.scale == 0)
      return a;
    return {a.scale, a.sum + b.sum * pow(b.scale / a.scale, order)};
  }
  __device__ float finish(State s, size_t) const {
    if (isinf(order))
      return static_cast<float>(s.scale);
    if (order == 0 || order == 1)
      return static_cast<float>(s.sum);
    if (order == 2)
      return static_cast<float>(sqrt(s.sum));
    return static_cast<float>(s.scale * pow(s.sum, 1 / order));
  }
};
} // namespace holonp::reduce
