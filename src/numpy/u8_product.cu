// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "curaii/cuda.hh"
#include "region.hh"
#include <climits>
#include <mma.h>

namespace numpy::opt {
namespace {
using Shape = std::vector<size_t>;

constexpr int frames = 32, pixels = 320 * 512, modes = 16;
constexpr int tile = 512, parts = pixels / tile, entries = frames * frames;
static_assert(tile * 255 * 255 < INT_MAX);

// Each block stages one pixel tile. Each 16-byte group is contiguous in both
// operands, with two extra rows to avoid bank conflicts during the transpose.
__global__ void gram(const unsigned char *__restrict__ x, int *__restrict__ partial) {
  using namespace nvcuda;
  __shared__ __align__(32) uint4 groups[tile / 16][frames + 2];
  for (int i = threadIdx.x; i < frames * tile / 16; i += blockDim.x) {
    int row = i / (tile / 16), col = i % (tile / 16);
    groups[col][row] =
        *reinterpret_cast<const uint4 *>(x + row * pixels + blockIdx.x * tile + col * 16);
  }
  __syncthreads();
  // Three warps cover the two diagonal tiles and the lower-left tile.
  int warp = threadIdx.x / 32;
  int row = warp == 0 ? 0 : 16, col = warp == 2 ? 16 : 0;
  wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc;
  wmma::fill_fragment(acc, 0);
#pragma unroll
  for (int k = 0; k < tile / 16; ++k) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, unsigned char, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, unsigned char, wmma::col_major> b;
    wmma::load_matrix_sync(a, reinterpret_cast<const unsigned char *>(&groups[k][row]), 16);
    wmma::load_matrix_sync(b, reinterpret_cast<const unsigned char *>(&groups[k][col]), 16);
    wmma::mma_sync(acc, a, b, acc);
  }
  wmma::store_matrix_sync(partial + blockIdx.x * entries + row * frames + col, acc, frames,
                          wmma::mem_row_major);
}

__global__ void finish_gram(const int *__restrict__ partial, float *__restrict__ out) {
  int i   = blockIdx.x * blockDim.x + threadIdx.x;
  int row = i / frames, col = i % frames;
  if (col > row)
    return;
  unsigned long long sum = 0;
#pragma unroll 8
  for (int p = 0; p < parts; ++p)
    sum += static_cast<unsigned>(partial[p * entries + i]);
  // The maximum entry is 10,653,696,000. Round only after the wide sum.
  float v = __ull2float_rn(sum);
  out[i]  = v;
  if (row != col)
    out[col * frames + row] = v;
}

__global__ void project(const float *__restrict__ basis, const unsigned char *__restrict__ x,
                        float *__restrict__ out) {
  __shared__ float coeff[frames][modes];
  for (int i = threadIdx.x; i < frames * modes; i += blockDim.x)
    coeff[i / modes][i % modes] = basis[(i / modes) * frames + i % modes];
  __syncthreads();
  int   pixel      = blockIdx.x * blockDim.x + threadIdx.x;
  float acc[modes] = {};
#pragma unroll 4
  for (int t = 0; t < frames; ++t) {
    float v = x[t * pixels + pixel];
#pragma unroll
    for (int j = 0; j < modes; ++j)
      acc[j] = fmaf(v, coeff[t][j], acc[j]);
  }
#pragma unroll
  for (int j = 0; j < modes; ++j)
    out[j * pixels + pixel] = acc[j];
}

struct U8Product final : hc::ISyncTask, hc::fusion::ExecutionPath {
  cudaStream_t                   stream;
  curaii::unique_device_ptr<int> partial;
  U8Product(cudaStream_t s, bool is_gram) : stream(s) {
    if (is_gram)
      partial = curaii::make_unique_device_ptr<int>(entries * parts, s);
  }
  template <class Ctx> void run(Ctx &ctx) {
    auto x = reinterpret_cast<const unsigned char *>(ctx.inputs[0].data());
    auto y = reinterpret_cast<float *>(ctx.outputs.front().data());
    if (partial) {
      gram<<<parts, 96, 0, stream>>>(x, partial.get());
      CUDA_CHECK(cudaGetLastError());
      finish_gram<<<entries / 64, 64, 0, stream>>>(partial.get(), y);
    } else {
      auto v = reinterpret_cast<const float *>(ctx.inputs[1].data());
      project<<<pixels / 128, 128, 0, stream>>>(v, x, y);
    }
    CUDA_CHECK(cudaGetLastError());
  }
  hc::OpResult execute(hc::SyncCtx &ctx) override {
    run(ctx);
    return hc::OpResult::Ok;
  }
  bool             supports_cuda_graph() const noexcept override { return true; }
  void             record_cuda_graph(hc::CudaGraphCtx &ctx) override { run(ctx); }
  std::string_view execution_path() const override {
    return partial ? "cuda-u8-gram" : "cuda-u8-projection";
  }
};
} // namespace

Cost u8_product_cost(Inputs in) {
  using D       = hc::DType;
  const auto &x = in.front();
  if (x.dtype != D::U8 || x.mem_loc != hc::MemLoc::Device || x.shape != Shape{frames, pixels} ||
      x.strides != hc::TDesc::Strides{std::ptrdiff_t(pixels), 1} || x.offset % 16)
    throw std::invalid_argument("Expected aligned contiguous U8 samples");
  // Count only additional traffic and launches beyond the product itself.
  if (in.size() == 1)
    return {2 * entries * parts * sizeof(int), 1};
  const auto &v = in[1];
  if (v.dtype != D::F32 || v.mem_loc != hc::MemLoc::Device || v.shape != Shape{modes, frames} ||
      v.offset % sizeof(float) ||
      v.strides != hc::TDesc::Strides{sizeof(float), std::ptrdiff_t(frames * sizeof(float))})
    throw std::invalid_argument("Expected transposed FP32 coefficient slice");
  return {};
}

TaskPtr make_u8_product(Inputs in, const hc::SyncCreateCtx &ctx) {
  return std::make_unique<U8Product>(ctx.stream, in.size() == 1);
}
} // namespace numpy::opt
