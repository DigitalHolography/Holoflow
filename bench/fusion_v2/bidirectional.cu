// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "bidirectional.hh"
#include "curaii/cuda.hh"

#include <algorithm>
#include <cufftdx.hpp>
#include <stdexcept>

namespace fusion_study::doppler {
namespace {
constexpr int N = 7;

__global__ void convert_u8(const unsigned char *in, float *out) {
  int i  = blockDim.x * blockIdx.x + threadIdx.x;
  out[i] = in[i];
}

__device__ float4 product(float2 a, float2 q) {
  // Round each product once so both branches can reuse it, even with FMA enabled.
  float ac = __fmul_rn(a.x, q.x), bd = __fmul_rn(a.y, q.y);
  float ad = __fmul_rn(a.x, q.y), bc = __fmul_rn(a.y, q.x);
  return make_float4(ac - bd, ad + bc, ac + bd, ad - bc);
}

__global__ void weight(const float2 *in, const float2 *lens, float2 *out, int sign) {
  int  i = blockDim.x * blockIdx.x + threadIdx.x;
  auto a = in[7 * P + i], q = lens[i % P];
  if (!sign) {
    auto v                        = product(a, q);
    out[i]                        = make_float2(v.x, v.y);
    out[(13 - i / P) * P + i % P] = make_float2(v.z, v.w);
  } else {
    if (sign < 0)
      a.y = -a.y;
    out[sign < 0 ? (13 - i / P) * P + i % P : i] =
        make_float2(a.x * q.x - a.y * q.y, a.x * q.y + a.y * q.x);
  }
}

// Planes use native FFT order [7..13, 19..25]. Products round as float32.
// Accumulate in double to retain small signed residuals in either order.
template <int Maps> struct Moments {
  double          sums[Maps];
  __device__ void add(float power, int z) {
    float f = float(z < N ? z + 7 : z - 20) * (37000.f / 32);
    sums[0] += power;
    if constexpr (Maps == 4) {
      sums[1] += z < N ? power : -power;
      sums[2] += __fmul_rn(power, fabsf(f));
      sums[3] += __fmul_rn(power, f);
    } else {
      sums[1] += __fmul_rn(power, f);
      sums[2] += __fmul_rn(power, f * f);
    }
  }
};

template <int Maps, bool Power> __global__ void joint(const void *in, float *out) {
  int           p = blockDim.x * blockIdx.x + threadIdx.x;
  Moments<Maps> a{};
  for (int z = 0; z < 14; ++z) {
    int i = z * P + p;
    if constexpr (Power)
      a.add(static_cast<const float *>(in)[i], z);
    else {
      float2 v = static_cast<const float2 *>(in)[i];
      a.add(v.x * v.x + v.y * v.y, z);
    }
  }
  for (int m = 0; m < Maps; ++m)
    out[m * P + p] = float(a.sums[m]);
}

__global__ void finish(const double *sums, float *out) {
  int p  = blockDim.x * blockIdx.x + threadIdx.x;
  out[p] = float(sums[p]);
}

// ---- cuFFTDx rows and columns ------------------------------------------------------------------

template <int Size, int Parallel>
using FFT =
    decltype(cufftdx::Block() + cufftdx::Size<Size>() + cufftdx::Type<cufftdx::fft_type::c2c>() +
             cufftdx::Direction<cufftdx::fft_direction::forward>() + cufftdx::Precision<float>() +
             cufftdx::FFTsPerBlock<Parallel>() +
             cufftdx::ElementsPerThread<(Size == H ? 10 : 8)>() + cufftdx::SM<FUSION_DX_SM>());

template <bool Paired, int Parallel>
__global__ void rows(const float2 *in, const float2 *lens, float2 *temp,
                     typename FFT<W, Parallel>::workspace_type workspace) {
  using F     = FFT<W, Parallel>;
  using Value = typename F::value_type;
  extern __shared__ __align__(16) unsigned char shared[];
  auto                                         *exchange = reinterpret_cast<float2 *>(shared);
  Value                                         plus[F::storage_size]{}, minus[F::storage_size]{};
  int                                           k = blockIdx.x / H, y = blockIdx.x % H;

  // In the parallel schedule the first FFT hands its partner the conjugate branch.
  if (!threadIdx.y) {
    for (unsigned j = 0; j < F::elements_per_thread; ++j) {
      int x = threadIdx.x + j * F::stride;
      if (x < W) {
        auto v  = product(in[(7 + k) * P + y * W + x], lens[y * W + x]);
        plus[j] = Value(v.x, v.y);
        if constexpr (Parallel == 1)
          minus[j] = Value(v.z, v.w);
        else
          exchange[x] = make_float2(v.z, v.w);
      }
    }
  }
  if constexpr (Parallel == 2) {
    __syncthreads();
    if (threadIdx.y)
      for (unsigned j = 0; j < F::elements_per_thread; ++j) {
        int x = threadIdx.x + j * F::stride;
        if (x < W)
          plus[j] = Value(exchange[x].x, exchange[x].y);
      }
    __syncthreads();
  }
  F().execute(plus, shared, workspace);
  __syncthreads();
  if constexpr (Parallel == 1)
    F().execute(minus, shared, workspace);
  else if constexpr (Paired) {
    if (threadIdx.y)
      for (unsigned j = 0; j < F::elements_per_thread; ++j) {
        int x = threadIdx.x + j * F::stride;
        if (x < W)
          exchange[x] = make_float2(plus[j].x, plus[j].y);
      }
    __syncthreads();
  }
  for (unsigned j = 0; j < F::elements_per_thread; ++j) {
    int x = threadIdx.x + j * F::stride;
    if (x < W) {
      int p = x * H + y;
      if constexpr (Paired) {
        if (!threadIdx.y) {
          if constexpr (Parallel == 2)
            minus[j] = Value(exchange[x].x, exchange[x].y);
          reinterpret_cast<float4 *>(temp)[k * P + p] =
              make_float4(plus[j].x, plus[j].y, minus[j].x, minus[j].y);
        }
      } else {
        temp[(threadIdx.y ? 13 - k : k) * P + p] = make_float2(plus[j].x, plus[j].y);
        if constexpr (Parallel == 1)
          temp[(13 - k) * P + p] = make_float2(minus[j].x, minus[j].y);
      }
    }
  }
}

template <bool Paired, int Parallel, int Maps>
__global__ void columns(const float2 *temp, void *out,
                        typename FFT<H, Parallel>::workspace_type workspace) {
  using F = FFT<H, Parallel>;
  extern __shared__ __align__(16) unsigned char shared[];
  constexpr int                                 Count = Maps ? Maps : 1;
  Moments<Count>                                a[F::elements_per_thread]{};
  int                                           x = blockIdx.x % W;
  for (int base = Maps ? 0 : blockIdx.x / W; base < 14; base += Maps ? Parallel : 14) {
    int                    z = base + threadIdx.y;
    typename F::value_type data[F::storage_size]{};
    for (unsigned j = 0; j < F::elements_per_thread; ++j) {
      int y = threadIdx.x + j * F::stride;
      if (y < H && z < 14) {
        int  p  = x * H + y;
        auto v  = Paired ? temp[2 * ((z < N ? z : 13 - z) * P + p) + (z >= N)] : temp[z * P + p];
        data[j] = typename F::value_type(v.x, v.y);
      }
    }
    F().execute(data, shared, workspace);
    for (unsigned j = 0; j < F::elements_per_thread; ++j) {
      int y = threadIdx.x + j * F::stride;
      if (y < H && z < 14) {
        auto v = data[j];
        if constexpr (Maps)
          a[j].add(v.x * v.x + v.y * v.y, z);
        else
          static_cast<float2 *>(out)[z * P + y * W + x] = make_float2(v.x, v.y);
      }
    }
    __syncthreads();
  }

  auto *parts = reinterpret_cast<double *>(shared);
  for (int m = 0; m < Maps; ++m) {
    if constexpr (Parallel > 1) {
      for (unsigned j = 0; j < F::elements_per_thread; ++j) {
        int y = threadIdx.x + j * F::stride;
        if (y < H)
          parts[threadIdx.y * H + y] = a[j].sums[m];
      }
      __syncthreads();
    }
    if (!threadIdx.y)
      for (unsigned j = 0; j < F::elements_per_thread; ++j) {
        int y = threadIdx.x + j * F::stride;
        if (y < H) {
          double v = a[j].sums[m];
          for (int i = 1; i < Parallel; ++i)
            v += parts[i * H + y];
          static_cast<float *>(out)[m * P + y * W + x] = float(v);
        }
      }
    __syncthreads();
  }
}

template <class K> Resources resources(K kernel, dim3 threads, size_t shared) {
  cudaFuncAttributes a{};
  CUDA_CHECK(cudaFuncGetAttributes(&a, kernel));
  return {int(threads.x * threads.y * threads.z), a.numRegs, int(a.localSizeBytes),
          int(shared + a.sharedSizeBytes)};
}

template <bool Paired, int R, int C, int Maps> Dx make(cudaStream_t stream) {
  using Row           = FFT<W, R>;
  using Col           = FFT<H, C>;
  auto             rw = cufftdx::make_workspace<Row>(stream);
  auto             cw = cufftdx::make_workspace<Col>(stream);
  constexpr size_t rs = std::max<size_t>(Row::shared_memory_size, R == 2 ? W * sizeof(float2) : 0);
  constexpr size_t cs =
      std::max<size_t>(Col::shared_memory_size, C > 1 ? C * H * sizeof(double) : 0);
  return {resources(rows<Paired, R>, Row::block_dim, rs),
          resources(columns<Paired, C, Maps>, Col::block_dim, cs),
          [=](const void *input, const void *lens, void *temp, void *output) {
            rows<Paired, R><<<N * H, Row::block_dim, rs, stream>>>(
                static_cast<const float2 *>(input), static_cast<const float2 *>(lens),
                static_cast<float2 *>(temp), rw);
            columns<Paired, C, Maps><<<(Maps ? 1 : 14) * W, Col::block_dim, cs, stream>>>(
                static_cast<const float2 *>(temp), output, cw);
            CUDA_CHECK(cudaGetLastError());
          }};
}

template <bool Paired, int R> Dx schedule(int group, int maps, cudaStream_t stream) {
  if (!group)
    return make<Paired, R, 1, 0>(stream);
  if (group == 1)
    return maps == 3 ? make<Paired, R, 1, 3>(stream) : make<Paired, R, 1, 4>(stream);
  return maps == 3 ? make<Paired, R, 4, 3>(stream) : make<Paired, R, 4, 4>(stream);
}
} // namespace

Dx prepare_dx(bool paired, bool parallel, int group, int maps, cudaStream_t stream) {
  int            device{};
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  if (100 * prop.major + 10 * prop.minor != FUSION_DX_SM)
    throw std::invalid_argument("Reconfigure FRESNEL_BENCH_CUDA_ARCH for the active GPU");
  if (paired)
    return parallel ? schedule<true, 2>(group, maps, stream)
                    : schedule<true, 1>(group, maps, stream);
  return parallel ? schedule<false, 2>(group, maps, stream)
                  : schedule<false, 1>(group, maps, stream);
}

void convert(const void *in, void *out, cudaStream_t stream) {
  convert_u8<<<32 * P / 256, 256, 0, stream>>>(static_cast<const unsigned char *>(in),
                                               static_cast<float *>(out));
  CUDA_CHECK(cudaGetLastError());
}

void chirp(const void *in, const void *lens, void *out, bool dual, cudaStream_t stream) {
  for (int sign = dual ? 0 : 1; sign >= -1; sign -= 2)
    weight<<<N * P / 256, 256, 0, stream>>>(static_cast<const float2 *>(in),
                                            static_cast<const float2 *>(lens),
                                            static_cast<float2 *>(out), sign);
  CUDA_CHECK(cudaGetLastError());
}

void reduce(const void *in, void *out, bool power, int maps, cudaStream_t stream) {
  if (power && maps == 3)
    joint<3, true><<<P / 256, 256, 0, stream>>>(in, static_cast<float *>(out));
  else if (power)
    joint<4, true><<<P / 256, 256, 0, stream>>>(in, static_cast<float *>(out));
  else if (maps == 3)
    joint<3, false><<<P / 256, 256, 0, stream>>>(in, static_cast<float *>(out));
  else
    joint<4, false><<<P / 256, 256, 0, stream>>>(in, static_cast<float *>(out));
  CUDA_CHECK(cudaGetLastError());
}

void cast(const void *sums, void *out, int maps, cudaStream_t stream) {
  finish<<<maps * P / 256, 256, 0, stream>>>(static_cast<const double *>(sums),
                                             static_cast<float *>(out));
  CUDA_CHECK(cudaGetLastError());
}
} // namespace fusion_study::doppler
