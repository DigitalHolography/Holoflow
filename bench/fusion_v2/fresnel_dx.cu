// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "curaii/cuda.hh"
#include "fresnel_dx.hh"
#include <algorithm>
#include <cufftdx.hpp>
#include <stdexcept>
#include <type_traits>

namespace fusion_study {
namespace {
template <int Size, int Parallel = 1>
using FFT =
    decltype(cufftdx::Block() + cufftdx::Size<Size>() + cufftdx::Type<cufftdx::fft_type::c2c>() +
             cufftdx::Direction<cufftdx::fft_direction::forward>() + cufftdx::Precision<float>() +
             cufftdx::FFTsPerBlock<Parallel>() + cufftdx::SM<FUSION_DX_SM>());

template <int H, int W, class Input>
__global__ void weighted_rows(const Input *field, const float2 *lens, float2 *transposed,
                              typename FFT<W>::workspace_type workspace) {
  using F = FFT<W>;
  extern __shared__ __align__(16) unsigned char shared[];
  typename F::value_type                        data[F::storage_size]{};
  int                                           y = blockIdx.x % H, z = blockIdx.x / H;
  for (unsigned j = 0; j < F::elements_per_thread; ++j) {
    unsigned x = threadIdx.x + j * F::stride;
    if (x < W) {
      auto v = field[(z * H + y) * W + x];
      auto l = lens[y * W + x];
      if constexpr (std::is_same_v<Input, float>)
        data[j] = typename F::value_type(v * l.x, v * l.y);
      else
        data[j] = typename F::value_type(v.x * l.x - v.y * l.y, v.x * l.y + v.y * l.x);
    }
  }
  F().execute(data, shared, workspace);
  for (unsigned j = 0; j < F::elements_per_thread; ++j) {
    unsigned x = threadIdx.x + j * F::stride;
    if (x < W)
      transposed[(z * W + x) * H + y] = make_float2(data[j].x, data[j].y);
  }
}

template <int H, int W, int Parallel>
__global__ void column_magnitudes(const float2 *rows, float *result, int depth, int group_size,
                                  int groups, typename FFT<H, Parallel>::workspace_type workspace) {
  using F = FFT<H, Parallel>;
  extern __shared__ __align__(16) unsigned char shared[];
  const int                                     x = blockIdx.x % W, group = blockIdx.x / W;
  float                                         sum[F::elements_per_thread]{};
  for (int base = group * group_size; base < min(depth, (group + 1) * group_size);
       base += Parallel) {
    const int              z = base + threadIdx.y;
    typename F::value_type data[F::storage_size]{};
    for (unsigned j = 0; j < F::elements_per_thread; ++j) {
      unsigned y = threadIdx.x + j * F::stride;
      if (y < H && z < depth) {
        auto v  = rows[(z * W + x) * H + y];
        data[j] = typename F::value_type(v.x, v.y);
      }
    }
    F().execute(data, shared, workspace);
    for (unsigned j = 0; j < F::elements_per_thread; ++j)
      if (threadIdx.x + j * F::stride < H && z < depth)
        sum[j] += hypotf(data[j].x, data[j].y);
    __syncthreads();
  }
  auto *planes = reinterpret_cast<float *>(shared);
  if constexpr (Parallel > 1) {
    for (unsigned j = 0; j < F::elements_per_thread; ++j) {
      unsigned y = threadIdx.x + j * F::stride;
      if (y < H)
        planes[threadIdx.y * H + y] = sum[j];
    }
    __syncthreads();
  }
  if (threadIdx.y == 0) {
    for (unsigned j = 0; j < F::elements_per_thread; ++j) {
      unsigned y = threadIdx.x + j * F::stride;
      if (y < H) {
        for (int lane = 1; lane < Parallel; ++lane)
          sum[j] += planes[lane * H + y];
        result[(group * H + y) * W + x] = groups == 1 ? sum[j] / depth : sum[j];
      }
    }
  }
}

__global__ void finish_mean(const float *partials, float *output, int pixels, int depth,
                            int groups) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < pixels) {
    float sum = 0;
    for (int g = 0; g < groups; ++g)
      sum += partials[g * pixels + i];
    output[i] = sum / depth;
  }
}

template <int H, int W, int Parallel>
FresnelMeanLaunch prepare(int depth, int group_size, bool real_field, cudaStream_t stream) {
  using Row                    = FFT<W>;
  using Col                    = FFT<H, Parallel>;
  auto           row_workspace = cufftdx::make_workspace<Row>(stream);
  auto           col_workspace = cufftdx::make_workspace<Col>(stream);
  int            groups        = (depth - 1) / group_size + 1;
  constexpr auto col_shared =
      std::max<size_t>(Col::shared_memory_size, Parallel * H * sizeof(float));
  return [=](const void *field, const void *lens, void *rows, void *partials, void *out) {
    auto run_rows = [&](auto *input) {
      weighted_rows<H, W><<<depth * H, Row::block_dim, Row::shared_memory_size, stream>>>(
          input, static_cast<const float2 *>(lens), static_cast<float2 *>(rows), row_workspace);
    };
    if (real_field)
      run_rows(static_cast<const float *>(field));
    else
      run_rows(static_cast<const float2 *>(field));
    column_magnitudes<H, W, Parallel><<<groups * W, Col::block_dim, col_shared, stream>>>(
        static_cast<const float2 *>(rows), static_cast<float *>(groups == 1 ? out : partials),
        depth, group_size, groups, col_workspace);
    if (groups > 1)
      finish_mean<<<(H * W + 255) / 256, 256, 0, stream>>>(
          static_cast<const float *>(partials), static_cast<float *>(out), H * W, depth, groups);
    CUDA_CHECK(cudaGetLastError());
  };
}
template <int H, int W>
FresnelMeanLaunch schedule(int depth, int strategy, bool real_field, cudaStream_t stream) {
  if (strategy == 3)
    return prepare<H, W, 1>(depth, depth, real_field, stream);
  return prepare<H, W, 4>(depth, fresnel_group_size(depth, strategy), real_field, stream);
}
} // namespace

void normalize_fresnel_sum(const float *sum, float *out, int pixels, int depth,
                           cudaStream_t stream) {
  finish_mean<<<(pixels + 255) / 256, 256, 0, stream>>>(sum, out, pixels, depth, 1);
  CUDA_CHECK(cudaGetLastError());
}

FresnelMeanLaunch make_fresnel_mean_launch(int depth, int height, int width, int strategy,
                                           bool real_field, cudaStream_t stream) {
  int            device{};
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  if (100 * prop.major + 10 * prop.minor != FUSION_DX_SM)
    throw std::invalid_argument("Reconfigure FRESNEL_BENCH_CUDA_ARCH for the active GPU");
  if (height == 24 && width == 32)
    return schedule<24, 32>(depth, strategy, real_field, stream);
  if (height == 63 && width == 65)
    return schedule<63, 65>(depth, strategy, real_field, stream);
  if (height == 320 && width == 512)
    return schedule<320, 512>(depth, strategy, real_field, stream);
  throw std::invalid_argument("cuFFTDx Fresnel Mean supports 24x32, 63x65 and 320x512 planes");
}
} // namespace fusion_study
