// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "reduce/task.hh"
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/std/bit>

namespace holonp::reduce {
// Numeric ties between +0 and -0 must reach the imaginary component or the index tiebreaker.
__host__ __device__ inline unsigned ordered(float x) {
  unsigned bits = cuda::std::bit_cast<unsigned>(x);
  if ((bits << 1) == 0)
    bits = 0;
  return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}
template <class T> __host__ __device__ bool less(T a, T b) { return a < b; }
template <> __host__ __device__ inline bool less(float a, float b) {
  return ordered(a) < ordered(b);
}
template <> __host__ __device__ inline bool less(float2 a, float2 b) {
  auto x = ordered(a.x), y = ordered(b.x);
  return x == y ? ordered(a.y) < ordered(b.y) : x < y;
}

template <class T, bool Minimum> struct Extreme {
  using Input                                   = T;
  using State                                   = T;
  using Output                                  = T;
  static constexpr bool        native           = true;
  static constexpr size_t      global_threshold = std::is_same_v<T, float> ? 256 : 4096;
  __host__ __device__ static T identity() {
    if constexpr (std::is_same_v<T, float2>) {
      float bound = cuda::std::bit_cast<float>(Minimum ? 0x7fffffffu : 0xffffffffu);
      return {bound, bound};
    } else if constexpr (std::is_same_v<T, float>)
      return Minimum ? INFINITY : -INFINITY;
    else
      return Minimum ? std::numeric_limits<T>::max() : T{};
  }
  __host__ __device__ static T combine(T a, T b) {
    if constexpr (std::is_same_v<T, float>)
      return Minimum ? fminf(a, b) : fmaxf(a, b);
    else
      return (Minimum ? less(b, a) : less(a, b)) ? b : a;
  }
  __host__ __device__ T operator()(T a, T b) const { return combine(a, b); }
  __device__ static T   lift(T v, size_t) { return v; }
  __device__ static T   finish(T v, size_t) { return v; }
  void                  cub(Schedule s, void *tmp, size_t &bytes, const T *in, T *out, Geometry g,
                            cudaStream_t stream) const {
    if (s == Schedule::device)
      CUDA_CHECK(
          cub::DeviceReduce::Reduce(tmp, bytes, in, out, g.length, *this, identity(), stream));
    else
      CUDA_CHECK(cub::DeviceSegmentedReduce::Reduce(
          tmp, bytes, in, out, g.outputs, static_cast<int>(g.length), *this, identity(), stream));
  }
};

template <class T, class Idx, bool Minimum> struct Arg {
  using Input  = T;
  using Output = Idx;
  struct State {
    T      value;
    size_t index;
  };
  static constexpr bool   native = false;
  __device__ static State identity() { return {T{}, SIZE_MAX}; }
  __device__ static State lift(T v, size_t i) { return {v, i}; }
  __device__ static State combine(State a, State b) {
    if (a.index == SIZE_MAX)
      return b;
    if (b.index == SIZE_MAX)
      return a;
    if (less(a.value, b.value))
      return Minimum ? a : b;
    if (less(b.value, a.value))
      return Minimum ? b : a;
    return a.index < b.index ? a : b;
  }
  __device__ static Idx finish(State s, size_t) { return static_cast<Idx>(s.index); }
};
} // namespace holonp::reduce
