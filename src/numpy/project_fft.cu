// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#include "curaii/cuda.hh"
#include "project_fft.hh"

#include <algorithm>
#include <climits>
#include <cmath>
#ifdef NUMPY_FFT_SM
#include <cufftdx.hpp>
#endif
#include <stdexcept>

namespace numpy::opt {
#ifdef NUMPY_FFT_SM
namespace {
constexpr int frames = 32;

template <int Size, int Elements, int Parallel>
using FFT =
    decltype(cufftdx::Block() + cufftdx::Size<Size>() + cufftdx::Type<cufftdx::fft_type::c2c>() +
             cufftdx::Direction<cufftdx::fft_direction::forward>() + cufftdx::Precision<float>() +
             cufftdx::FFTsPerBlock<Parallel>() + cufftdx::ElementsPerThread<Elements>() +
             cufftdx::SM<NUMPY_FFT_SM>());

template <int W> using Row = FFT<W, 8, 1>;

template <int H, int W, int Group, bool Project>
__global__ void project_rows(const void *__restrict__ x, const float *__restrict__ basis,
                             const float2 *__restrict__ qx, float2 *__restrict__ rows,
                             ProjectFFT plan, bool full, typename Row<W>::workspace_type workspace) {
  using F = Row<W>;
  extern __shared__ __align__(16) unsigned char shared[];
  constexpr int                                 pixels = H * W;
  const int                                     b      = blockIdx.z;
  const int                                     mode   = blockIdx.x * Group;
  const int                                     modes  = plan.modes;
  const int                                     row    = blockIdx.y * W + threadIdx.x;
  float                                         acc[Group][F::elements_per_thread]{};
  if constexpr (Project) {
    // Each camera byte feeds all Group components, with ascending temporal FMA order.
    auto *camera = static_cast<const unsigned char *>(x);
    basis += b * plan.batch_stride;
    // The last block can be short. Reuse its first coefficient for inactive
    // accumulators so that bounds handling stays outside the temporal loop.
    int column[Group];
#pragma unroll
    for (int k = 0; k < Group; ++k)
      column[k] = (mode + (mode + k < modes ? k : 0)) * plan.row_stride;
#pragma unroll 4
    for (int t = 0; t < frames; ++t) {
#pragma unroll
      for (int j = 0; j < F::elements_per_thread; ++j) {
        float sample = camera[(b * frames + t) * pixels + row + j * F::stride];
#pragma unroll
        for (int k = 0; k < Group; ++k)
          acc[k][j] = __fmaf_rn(sample, basis[t * plan.col_stride + column[k]], acc[k][j]);
      }
    }
  } else {
    static_assert(Group == 1);
    auto *plane = static_cast<const float *>(x) + (b * modes + mode) * pixels;
#pragma unroll
    for (int j = 0; j < F::elements_per_thread; ++j)
      acc[0][j] = plane[row + j * F::stride];
  }
#pragma unroll
  for (int k = 0; k < Group; ++k) {
    if (mode + k >= modes)
      return; // Uniform for all threads in this block.
    typename F::value_type data[F::storage_size]{};
#pragma unroll
    for (int j = 0; j < F::elements_per_thread; ++j) {
      float2 q = qx[(full ? row : threadIdx.x) + j * F::stride];
      data[j]  = typename F::value_type(acc[k][j] * q.x, acc[k][j] * q.y);
    }
    F().execute(data, shared, workspace);
#pragma unroll
    for (int j = 0; j < F::elements_per_thread; ++j)
      rows[(b * modes + mode + k) * pixels + row + j * F::stride] =
          make_float2(data[j].x, data[j].y);
    if constexpr (Group > 1)
      __syncthreads();
  }
}

// 800 has no native SM86 record. Even and odd rows each use a 400-point transform,
// followed by a radix-two butterfly before writing the output in natural order.
template <int H> struct Column {
  static constexpr int parts   = H == 800 ? 2 : 1;
  static constexpr int columns = H == 800 ? 4 : 8;
  static constexpr int length  = H / parts;
  static constexpr int pitch   = columns + 1;
  using F                      = FFT<length, H == 800 ? 20 : 10, columns * parts>;
  static constexpr size_t bytes =
      std::max<size_t>(H * pitch * sizeof(float2), F::shared_memory_size);
};

__device__ void store_spectrum(void *out, int index, float2 value, bool magnitude, float scale) {
  value.x *= scale;
  value.y *= scale;
  if (magnitude)
    static_cast<float *>(out)[index] = hypotf(value.x, value.y);
  else
    static_cast<float2 *>(out)[index] = value;
}

template <int H, int W>
__global__ void chirp_columns(const float2 *__restrict__ rows, const float2 *__restrict__ qy,
                              void *__restrict__ out, bool magnitude, float scale,
                              typename Column<H>::F::workspace_type workspace) {
  using C = Column<H>;
  using F = typename C::F;
  extern __shared__ __align__(16) unsigned char shared[];
  auto                                         *tile    = reinterpret_cast<float2 *>(shared);
  constexpr int                                 threads = F::stride * C::columns * C::parts;
  int                                           lane    = threadIdx.y * F::stride + threadIdx.x;
  int                                           x    = blockIdx.x % (W / C::columns) * C::columns;
  int                                           base = (blockIdx.x / (W / C::columns)) * H * W + x;
  // Read and write adjacent columns together. Reuse the padded tile as FFT scratch.
  for (int i = lane; i < H * C::columns; i += threads) {
    int  y = i / C::columns, c = i % C::columns;
    auto v = rows[base + y * W + c];
    if (qy) {
      auto q = qy[y];
      v = make_float2(v.x * q.x - v.y * q.y, v.y * q.x + v.x * q.y);
    }
    tile[y * C::pitch + c] = v;
  }
  __syncthreads();
  int                    column = threadIdx.y / C::parts, part = threadIdx.y % C::parts;
  typename F::value_type data[F::storage_size]{};
#pragma unroll
  for (int j = 0; j < F::elements_per_thread; ++j) {
    int  y  = threadIdx.x + j * F::stride;
    auto v  = tile[(y * C::parts + part) * C::pitch + column];
    data[j] = typename F::value_type(v.x, v.y);
  }
  __syncthreads();
  F().execute(data, shared, workspace);
  __syncthreads();
#pragma unroll
  for (int j = 0; j < F::elements_per_thread; ++j) {
    int y                                            = threadIdx.x + j * F::stride;
    tile[(part * C::length + y) * C::pitch + column] = make_float2(data[j].x, data[j].y);
  }
  __syncthreads();
  for (int i = lane; i < C::length * C::columns; i += threads) {
    int  y = i / C::columns, c = i % C::columns;
    auto a = tile[y * C::pitch + c];
    if constexpr (C::parts == 2) {
      auto  b = tile[(y + C::length) * C::pitch + c];
      float s, co;
      sincospif(-2.f * y / H, &s, &co);
      float2 v = make_float2(co * b.x - s * b.y, co * b.y + s * b.x);
      store_spectrum(out, base + y * W + c, make_float2(a.x + v.x, a.y + v.y), magnitude, scale);
      store_spectrum(out, base + (y + C::length) * W + c, make_float2(a.x - v.x, a.y - v.y),
                     magnitude, scale);
    } else {
      store_spectrum(out, base + y * W + c, a, magnitude, scale);
    }
  }
}

template <int H, int W, int Group, bool Project = true>
ProjectFFTLaunch prepare(ProjectFFT plan, cudaStream_t stream) {
  using R = Row<W>;
  using C = typename Column<H>::F;
  static_assert(R::stride * R::elements_per_thread == W);
  static_assert(C::stride * C::elements_per_thread == Column<H>::length);
  auto rw = cufftdx::make_workspace<R>(stream);
  auto cw = cufftdx::make_workspace<C>(stream);
  return [=](const void *x, const float *basis, const float2 *qx, const float2 *qy,
             float2 *tmp, void *out) {
    const dim3 grid((plan.modes + Group - 1) / Group, H, plan.batches);
    project_rows<H, W, Group, Project><<<grid, R::block_dim, R::shared_memory_size, stream>>>(
        x, basis, qx, tmp, plan, qy == nullptr, rw);
    const int blocks = plan.batches * plan.modes * (W / Column<H>::columns);
    chirp_columns<H, W><<<blocks, C::block_dim, Column<H>::bytes, stream>>>(
        tmp, qy, out, plan.magnitude, plan.scale, cw);
    CUDA_CHECK(cudaGetLastError());
  };
}

template <int H, int W>
ProjectFFTLaunch select_rows(ProjectFFT plan, cudaStream_t stream) {
  if (plan.group == 8)
    return prepare<H, W, 8>(plan, stream);
  if (!plan.group)
    return prepare<H, W, 1, false>(plan, stream);
  return plan.group == 4 ? prepare<H, W, 4>(plan, stream) : prepare<H, W, 1>(plan, stream);
}
} // namespace
#endif

static bool supported(const ProjectFFT &p) {
#ifdef NUMPY_FFT_SM
  if (!((p.height == 320 && p.width == 512) || (p.height == 800 && p.width == 1024)) ||
      p.batches < 1 || p.batches > INT_MAX / frames / p.height / p.width ||
      p.modes < 1 || p.modes > frames || !std::isfinite(p.scale) ||
      (p.group != 0 && p.group != 1 && p.group != 4 && p.group != 8))
    return false;
  // All device index arithmetic uses signed 32-bit element offsets.
  if (p.batch_stride < 0 || p.row_stride < 0 || p.col_stride < 0 ||
      1LL * (p.batches - 1) * p.batch_stride + 1LL * (p.modes - 1) * p.row_stride +
              1LL * (frames - 1) * p.col_stride > INT_MAX)
    return false;
  int device{}, major{}, minor{};
  return cudaGetDevice(&device) == cudaSuccess &&
         cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
         cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
         100 * major + 10 * minor == NUMPY_FFT_SM;
#else
  (void)p;
  return false;
#endif
}

bool supports_project_fft(const ProjectFFT &p) {
  // Only enable compiler selection on devices with validated schedules.
#if defined(NUMPY_FFT_SM) && NUMPY_FFT_SM == 860
  return supported(p);
#else
  (void)p;
  return false;
#endif
}

ProjectFFTLaunch make_project_fft(const ProjectFFT &plan, cudaStream_t stream) {
#ifdef NUMPY_FFT_SM
  if (supported(plan))
    return plan.width == 512 ? select_rows<320, 512>(plan, stream)
                             : select_rows<800, 1024>(plan, stream);
#else
  (void)plan;
  (void)stream;
#endif
  throw std::invalid_argument("Unsupported matrix product and FFT2 plan or device");
}
} // namespace numpy::opt
