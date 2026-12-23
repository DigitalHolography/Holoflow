// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "curaii/cuda.hh"
#include "numpy/detail/u8_product.hh"
#include "region.hh"
#include <climits>
#include <mma.h>

namespace numpy::opt {
namespace {
// Each batch is independent. A Gram block covers a 32-row panel of
// the sample matrix, a projection block covers 16 rows of the result.
constexpr int panel = detail::gram_rows, modes = 16, lanes = 128;
constexpr int tile = detail::gram_tile, entries = panel * panel;
struct Layout {
  int batches, rows, columns, parts;
  int outputs;
  size_t batch_stride, row_stride, col_stride; // Coefficient strides in floats.
};
static_assert(tile * 255 * 255 < INT_MAX);

// Each block stages one pixel tile. Each 16-byte group is contiguous in both
// operands, with two extra rows to avoid bank conflicts during the transpose.
__global__ void gram(const unsigned char *__restrict__ x, int *__restrict__ partial, Layout l) {
  using namespace nvcuda;
  __shared__ __align__(32) uint4 groups[tile / 16][panel + 2];
  x += size_t(blockIdx.y) * l.rows * l.columns;
  partial += (size_t(blockIdx.y) * l.parts + blockIdx.x) * entries;
  // A compact prefix may come from a queue whose slot pitch is odd. Check
  // the bound address in the captured kernel, not just the view's offset.
  for (int i = threadIdx.x; i < panel * tile / 16; i += blockDim.x) {
    int row = i / (tile / 16), col = i % (tile / 16);
    int column = int(blockIdx.x) * tile + col * 16;
    uint4 value{};
    if (row < l.rows && column < l.columns) {
      auto *src = x + size_t(row) * l.columns + column;
      if (reinterpret_cast<uintptr_t>(src) % alignof(uint4) == 0 && l.columns - column >= 16)
        value = *reinterpret_cast<const uint4 *>(src);
      else {
#pragma unroll
        for (int j = 0; j < 16; ++j)
          if (j < l.columns - column)
            reinterpret_cast<unsigned char *>(&value)[j] = src[j];
      }
    }
    groups[col][row] = value;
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
  wmma::store_matrix_sync(partial + row * panel + col, acc, panel, wmma::mem_row_major);
}

__global__ void finish_gram(const int *__restrict__ partial, float *__restrict__ out, Layout l) {
  int i   = blockIdx.x * blockDim.x + threadIdx.x;
  int row = i / panel, col = i % panel;
  if (col > row || row >= l.rows)
    return;
  partial += size_t(blockIdx.y) * l.parts * entries;
  out += size_t(blockIdx.y) * l.rows * l.rows;
  unsigned long long sum = 0;
#pragma unroll 8
  for (int p = 0; p < l.parts; ++p)
    sum += static_cast<unsigned>(partial[size_t(p) * entries + i]);
  // INT_MAX byte products fit in 47 bits. Round only after the wide sum.
  float v = __ull2float_rn(sum);
  out[row * l.rows + col] = v;
  if (row != col)
    out[col * l.rows + row] = v;
}

__global__ void project(const float *__restrict__ basis, const unsigned char *__restrict__ x,
                        float *__restrict__ out, Layout l) {
  __shared__ float coeff[panel][modes];
  int first = int(blockIdx.z) * modes;
  basis += size_t(blockIdx.y) * l.batch_stride;
  x += size_t(blockIdx.y) * l.rows * l.columns;
  out += size_t(blockIdx.y) * l.outputs * l.columns;
  for (int i = threadIdx.x; i < panel * modes; i += blockDim.x) {
    int t = i / modes, row = first + i % modes;
    coeff[t][i % modes] = t < l.rows && row < l.outputs
                              ? basis[row * l.row_stride + t * l.col_stride]
                              : 0.f;
  }
  __syncthreads();
  int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= l.columns)
    return;
  float acc[modes] = {};
#pragma unroll 4
  for (int t = 0; t < l.rows; ++t) {
    float v = x[size_t(t) * l.columns + column];
#pragma unroll
    for (int j = 0; j < modes; ++j)
      acc[j] = fmaf(v, coeff[t][j], acc[j]);
  }
#pragma unroll
  for (int j = 0; j < modes && first + j < l.outputs; ++j)
    out[size_t(first + j) * l.columns + column] = acc[j];
}

Layout layout(const hc::TDesc &x, const hc::TDesc *basis) {
  using D = hc::DType;
  constexpr int grid_limit = 65535; // CUDA grid y and z dimensions.
  if (x.dtype != D::U8 || x.mem_loc != hc::MemLoc::Device ||
      (x.rank() != 2 && x.rank() != 3) || !x.num_elements() ||
      x.strides != hc::TDesc(x.shape, x.dtype, x.mem_loc).strides ||
      x.shape[x.rank() - 2] > panel || x.shape.back() > INT_MAX ||
      (x.rank() == 3 && x.shape[0] > grid_limit))
    throw std::invalid_argument("Expected dense U8 matrices with at most 32 rows");
  Layout l{};
  l.batches = x.rank() == 3 ? int(x.shape[0]) : 1;
  l.rows = int(x.shape[x.rank() - 2]);
  l.columns = int(x.shape.back());
  l.parts = 1 + (l.columns - 1) / tile;
  if (basis) {
    const auto &v = *basis;
    if (v.dtype != D::F32 || v.mem_loc != hc::MemLoc::Device || v.rank() != x.rank() ||
        !v.num_elements() || v.shape.back() != x.shape[x.rank() - 2] ||
        (v.rank() == 3 && v.shape[0] != x.shape[0]) || v.shape[v.rank() - 2] > grid_limit * modes ||
        v.offset % sizeof(float) || v.has_negative_strides())
      throw std::invalid_argument("Expected compatible F32 coefficient matrices");
    for (auto stride : v.strides)
      if (stride % sizeof(float))
        throw std::invalid_argument("Unaligned F32 coefficient stride");
    l.outputs = int(v.shape[v.rank() - 2]);
    l.batch_stride = v.rank() == 3 ? v.strides[0] / sizeof(float) : 0;
    l.row_stride = v.strides[v.rank() - 2] / sizeof(float);
    l.col_stride = v.strides.back() / sizeof(float);
  }
  return l;
}

struct U8Product final : hc::ISyncTask, hc::fusion::ExecutionPath {
  cudaStream_t                   stream;
  std::array<int, 2>             ports;
  curaii::unique_device_ptr<int> partial;
  Layout l;
  U8Product(Inputs in, std::array<int, 2> operands, cudaStream_t s)
      : stream(s), ports(operands),
        l(layout(in[ports[1]], ports[0] == ports[1] ? nullptr : &in[ports[0]])) {
    if (ports[0] == ports[1])
      partial = curaii::make_unique_device_ptr<int>(size_t(l.batches) * l.parts * entries, s);
  }
  template <class Ctx> void run(Ctx &ctx) {
    auto x = reinterpret_cast<const unsigned char *>(ctx.inputs[ports[1]].data());
    auto y = reinterpret_cast<float *>(ctx.outputs.front().data());
    if (partial) {
      gram<<<dim3(l.parts, l.batches), 96, 0, stream>>>(x, partial.get(), l);
      CUDA_CHECK(cudaGetLastError());
      finish_gram<<<dim3(entries / 64, l.batches), 64, 0, stream>>>(partial.get(), y, l);
    } else {
      auto v = reinterpret_cast<const float *>(ctx.inputs[ports[0]].data());
      dim3 grid(1 + (l.columns - 1) / lanes, l.batches, 1 + (l.outputs - 1) / modes);
      project<<<grid, lanes, 0, stream>>>(v, x, y, l);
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

Cost u8_product_cost(const hc::TDesc &x, const hc::TDesc *basis) {
  auto l = layout(x, basis);
  // Only the Gram product needs temporary storage for partial sums.
  if (!basis)
    return {2 * size_t(l.batches) * l.parts * entries * sizeof(int), 1};
  return {};
}

TaskPtr make_u8_product(Inputs in, std::array<int, 2> ports, const hc::SyncCreateCtx &ctx) {
  return std::make_unique<U8Product>(in, ports, ctx.stream);
}
} // namespace numpy::opt
