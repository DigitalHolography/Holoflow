// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "curaii/cuda.hh"
#include "min_schedules.hh"
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/iterator>
#include <cuda/std/bit>
#include <limits>
#include <stdexcept>

namespace min_study {
namespace {
template <class T> struct Minimum {
  static T              identity() { return std::numeric_limits<T>::max(); }
  __host__ __device__ T operator()(T a, T b) const { return a < b ? a : b; }
};
template <> struct Minimum<float> {
  static float              identity() { return std::numeric_limits<float>::infinity(); }
  __host__ __device__ float operator()(float a, float b) const { return fminf(a, b); }
};
// A total order makes the CUB operator associative even for the compatibility probes.
// For ordinary finite CF32 this is lexicographic real, then imaginary.
template <> struct Minimum<float2> {
  static float2 identity() {
    float last = cuda::std::bit_cast<float>(0x7fffffffu);
    return {last, last};
  }
  __host__ __device__ static unsigned key(float x) {
    unsigned bits = cuda::std::bit_cast<unsigned>(x);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
  }
  __host__ __device__ float2 operator()(float2 a, float2 b) const {
    unsigned ar = key(a.x), br = key(b.x);
    return (ar < br || (ar == br && key(a.y) < key(b.y))) ? a : b;
  }
};
template <class T> struct Load {
  const T              *input;
  Geometry              g;
  __host__ __device__ T operator()(int i) const {
    return input[g.output(i / g.length) + g.reduced(i % g.length)];
  }
};
struct Offset {
  Index                   index;
  int                     delta;
  __host__ __device__ int operator()(int i) const { return index(i) + delta; }
};

template <class T> __global__ void adjacent(const T *input, T *out, Geometry g) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= g.outputs)
    return;
  input += g.output(i);
  T best = input[0];
  for (int r = 1; r < g.length; ++r)
    best = Minimum<T>{}(best, input[g.reduced(r)]);
  out[i] = best;
}

constexpr int                      tile = 4096;
template <class T> __global__ void partials(const T *input, T *out, Geometry g, int tiles, T init) {
  int i = blockIdx.x / tiles, first = (blockIdx.x % tiles) * tile;
  input += g.output(i);
  T best = init;
  for (int r = first + threadIdx.x; r < min(first + tile, g.length); r += blockDim.x)
    best = Minimum<T>{}(best, input[g.reduced(r)]);
  using Block = cub::BlockReduce<T, 256>;
  __shared__ typename Block::TempStorage storage;
  best = Block(storage).Reduce(best, Minimum<T>{});
  if (!threadIdx.x)
    out[blockIdx.x] = best;
}

template <class T>
size_t launch(Schedule s, Geometry g, const T *in, T *out, void *tmp, size_t bytes,
              cudaStream_t stream) {
  Minimum<T> op;
  T          init    = op.identity();
  auto       count   = cuda::counting_iterator<int>(0);
  auto       indexed = cuda::make_transform_iterator(count, Load<T>{in, g});
  if (s == Schedule::adjacent) {
    if (tmp)
      adjacent<<<(g.outputs + 255) / 256, 256, 0, stream>>>(in, out, g);
    return 0;
  }
  if (s == Schedule::split) {
    int    tiles         = (g.length + tile - 1) / tile;
    size_t partial_bytes = (size_t(tiles) * g.outputs * sizeof(T) + 255) / 256 * 256;
    auto  *partial       = static_cast<T *>(tmp);
    void  *cub_tmp       = nullptr;
    size_t cub_bytes     = 0;
    if (tmp) {
      partials<<<tiles * g.outputs, 256, 0, stream>>>(in, partial, g, tiles, init);
      CUDA_CHECK(cudaGetLastError());
      cub_tmp   = static_cast<char *>(tmp) + partial_bytes;
      cub_bytes = bytes - partial_bytes;
    }
    CUDA_CHECK(cub::DeviceSegmentedReduce::Reduce(cub_tmp, cub_bytes, partial, out, g.outputs,
                                                  tiles, op, init, stream));
    return partial_bytes + cub_bytes;
  }
  if (s == Schedule::device)
    CUDA_CHECK(cub::DeviceReduce::Reduce(tmp, bytes, in, out, g.length, op, init, stream));
  else if (s == Schedule::offsets) {
    auto begin = cuda::make_transform_iterator(count, Offset{g.output, 0});
    auto end   = cuda::make_transform_iterator(count, Offset{g.output, g.length});
    CUDA_CHECK(cub::DeviceSegmentedReduce::Reduce(tmp, bytes, in, out, g.outputs, begin, end, op,
                                                  init, stream));
  } else if (s == Schedule::segmented)
    CUDA_CHECK(cub::DeviceSegmentedReduce::Reduce(tmp, bytes, in, out, g.outputs, g.length, op,
                                                  init, stream));
  else if (g.outputs == 1)
    CUDA_CHECK(cub::DeviceReduce::Reduce(tmp, bytes, indexed, out, g.length, op, init, stream));
  else
    CUDA_CHECK(cub::DeviceSegmentedReduce::Reduce(tmp, bytes, indexed, out, g.outputs, g.length, op,
                                                  init, stream));
  return bytes;
}
} // namespace
size_t run(Schedule s, Type type, Geometry g, const void *in, void *out, void *tmp, size_t bytes,
           cudaStream_t stream) {
  auto typed = [&]<Type dtype, class T>() -> size_t {
#ifdef FUSION_MIN_DEV_DTYPE
    if constexpr (dtype != Type::FUSION_MIN_DEV_DTYPE)
      throw std::invalid_argument("Min dtype disabled in this focused study build");
    else
#endif
      return launch(s, g, static_cast<const T *>(in), static_cast<T *>(out), tmp, bytes, stream);
  };
  switch (type) {
  case Type::u8:
    return typed.template operator()<Type::u8, unsigned char>();
  case Type::u16:
    return typed.template operator()<Type::u16, unsigned short>();
  case Type::f32:
    return typed.template operator()<Type::f32, float>();
  case Type::cf32:
    return typed.template operator()<Type::cf32, float2>();
  }
  throw std::invalid_argument("Unknown Min study dtype");
}
} // namespace min_study
