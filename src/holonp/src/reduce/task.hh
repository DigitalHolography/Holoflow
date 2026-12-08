// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "curaii/cuda.hh"
#include "holoflow/core/tasks.hh"
#include "reduce/plan.hh"
#include <climits>
#include <cub/block/block_reduce.cuh>
#include <cub/warp/warp_reduce.cuh>

namespace holonp::reduce {
// Most image descriptors collapse to one or two dimensions. Larger ranks use device metadata.
struct Index {
  Dimension         local[3]{};
  const Dimension  *extra{};
  size_t            rank{};
  __device__ size_t operator()(size_t i) const {
    if (!rank)
      return 0;
    if (rank == 1)
      return i * local[0].stride;
    const auto *dims   = extra ? extra : local;
    size_t      offset = 0;
    for (size_t d = 0; d + 1 < rank; ++d) {
      offset += (i % dims[d].extent) * dims[d].stride;
      i /= dims[d].extent;
    }
    return offset + i * dims[rank - 1].stride;
  }
};

struct Geometry {
  Index  kept, reduced;
  size_t outputs, length;
};

constexpr unsigned threads = 256;
constexpr size_t   tile    = 4096;
inline size_t      ceil_div(size_t n, size_t d) { return n / d + (n % d != 0); }
inline unsigned    blocks(size_t n) { return static_cast<unsigned>(std::min(n, size_t{65535})); }

template <class P> __device__ P row_policy(P op, const typename P::Input *row) {
  if constexpr (requires { op.set_origin(*row); })
    op.set_origin(*row);
  return op;
}

template <class P>
__global__ void adjacent(P op, Geometry g, const typename P::Input *in, typename P::Output *out) {
  for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < g.outputs;
       i += size_t(gridDim.x) * threads) {
    auto row    = in + g.kept(i);
    auto sample = row_policy(op, row);
    auto state  = sample.lift(row[0], 0);
    if (g.reduced.rank == 1) {
      const auto stride = g.reduced.local[0].stride;
#pragma unroll 4
      for (size_t j = 1; j < g.length; ++j)
        state = op.combine(state, sample.lift(row[j * stride], j));
    } else {
      for (size_t j = 1; j < g.length; ++j)
        state = op.combine(state, sample.lift(row[g.reduced(j)], j));
    }
    out[i] = op.finish(state, g.length);
  }
}

template <class P> struct Merge {
  P                            op;
  __device__ typename P::State operator()(typename P::State a, typename P::State b) const {
    return op.combine(a, b);
  }
};

// Each warp reads one short packed row, including its inactive tail lanes in the reduction.
template <class P>
__global__ void short_rows(P op, Geometry g, const typename P::Input *in, typename P::Output *out) {
  constexpr unsigned width = 32, warps = threads / width;
  using Warp = cub::WarpReduce<typename P::State, width>;
  __shared__ typename Warp::TempStorage storage[warps];
  const unsigned                        lane = threadIdx.x % width, warp = threadIdx.x / width;
  for (size_t i = size_t(blockIdx.x) * warps + warp; i < g.outputs;
       i += size_t(gridDim.x) * warps) {
    const auto *row    = in + i * g.length;
    auto        sample = row_policy(op, row);
    auto        state  = lane < g.length ? sample.lift(row[lane], lane) : op.identity();
    state              = Warp(storage[warp]).Reduce(state, Merge<P>{op});
    if (lane == 0)
      out[i] = op.finish(state, g.length);
    __syncwarp();
  }
}

// Each block owns a whole output, a tile of an output, or a row of partial states.
template <class P, bool FinishPartials>
__global__ void block_reduce(P op, Geometry g, const typename P::Input *in, typename P::Output *out,
                             typename P::State *partial, size_t tiles) {
  using Block = cub::BlockReduce<typename P::State, threads>;
  __shared__ typename Block::TempStorage storage;
  const size_t                           jobs = FinishPartials ? g.outputs : g.outputs * tiles;
  for (size_t job = blockIdx.x; job < jobs; job += gridDim.x) {
    const size_t i     = FinishPartials ? job : job / tiles;
    const size_t first = FinishPartials ? 0 : (job % tiles) * tile;
    const size_t count =
        FinishPartials ? tiles : (tiles == 1 ? g.length : min(size_t(tile), g.length - first));
    auto state = op.identity();
    if constexpr (FinishPartials) {
      for (size_t k = threadIdx.x; k < count; k += threads)
        state = op.combine(state, partial[i * tiles + k]);
    } else {
      auto row    = in + g.kept(i);
      auto sample = row_policy(op, row);
      for (size_t k = threadIdx.x; k < count; k += threads)
        state = op.combine(state, sample.lift(row[g.reduced(first + k)], first + k));
    }
    state = Block(storage).Reduce(state, Merge<P>{op});
    if (!threadIdx.x) {
      if (FinishPartials || tiles == 1)
        out[i] = op.finish(state, g.length);
      else
        partial[job] = state;
    }
    __syncthreads();
  }
}

enum class Schedule { adjacent, warp, block, split, device, segmented };
class TaskBase : public core::ISyncTask {
public:
  TaskBase(core::TDesc desc, nlohmann::json key, cudaStream_t stream)
      : desc_(std::move(desc)), key_(std::move(key)), stream_(stream) {}
  bool reuse(const core::TDesc &desc, const nlohmann::json &key, cudaStream_t stream) {
    if (key_ != key || !utils::same_desc(desc, desc_))
      return false;
    if (stream != stream_)
      CUDA_CHECK(cudaStreamSynchronize(stream_));
    stream_ = stream;
    return true;
  }
  bool           supports_cuda_graph() const noexcept override { return true; }
  core::OpResult execute(core::SyncCtx &ctx) final { return enqueue(ctx, stream_); }
  void           record_cuda_graph(core::CudaGraphCtx &ctx) override {
    core::SyncCtx call{ctx.inputs, ctx.outputs, nullptr, nullptr, nullptr};
    enqueue(call, ctx.stream);
  }

protected:
  virtual core::OpResult enqueue(core::SyncCtx &, cudaStream_t) = 0;
  core::TDesc            desc_;
  nlohmann::json         key_;
  cudaStream_t           stream_;
};

template <class Policy> class ReduceTask final : public TaskBase {
public:
  ReduceTask(Policy op, const Plan &p, const core::TDesc &d, const nlohmann::json &key,
             cudaStream_t stream)
      : TaskBase(d, key, stream), op_(op), g_{{}, {}, p.outputs, p.length} {
    auto bind = [&](Index &index, const auto &dims, auto &storage) {
      index.rank = dims.size();
      if (dims.size() <= 3)
        std::copy(dims.begin(), dims.end(), index.local);
      else {
        storage = curaii::make_unique_device_ptr<Dimension>(dims.size());
        CUDA_CHECK(cudaMemcpyAsync(storage.get(), dims.data(), dims.size() * sizeof(Dimension),
                                   cudaMemcpyHostToDevice, stream));
        index.extra = storage.get();
      }
    };
    bind(g_.kept, p.kept, kept_);
    bind(g_.reduced, p.reduced, reduced_);
    if (kept_ || reduced_)
      CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!p.length || !p.outputs)
      return;
    if constexpr (requires { op_.set_length(p.length); })
      op_.set_length(p.length);
    const bool consecutive =
        p.reduced.empty() || (p.reduced.size() == 1 && p.reduced[0].stride == 1);
    const bool packed = consecutive && p.kept.size() == 1 && p.kept[0].stride == p.length;
    if constexpr (Policy::native) {
      if (p.outputs == 1 && p.dense && p.length >= Policy::global_threshold)
        schedule_ = Schedule::device;
      else if (packed && p.length > 1 && p.outputs > 1 && p.length <= INT_MAX)
        schedule_ = Schedule::segmented;
      if (schedule_ == Schedule::device || schedule_ == Schedule::segmented) {
        op_.cub(schedule_, nullptr, bytes_, nullptr, nullptr, g_, stream);
        scratch_ = curaii::make_unique_device_ptr<std::byte>(std::max<size_t>(1, bytes_));
        return;
      }
    }
    // Long rows with few outputs leave most lanes idle in the adjacent-output kernel.
    const bool enough_lanes = p.outputs >= threads || p.length <= 32;
    if (packed && p.outputs >= threads && p.length > 8 && p.length <= 32)
      schedule_ = Schedule::warp;
    else if (p.outputs > 1 && (p.length <= 8 || (enough_lanes && !consecutive && !p.kept.empty() &&
                                                 p.kept[0].stride == 1 && p.length <= 1024)))
      schedule_ = Schedule::adjacent;
    else if (p.length > tile && p.outputs < 4096) {
      schedule_   = Schedule::split;
      tiles_      = ceil_div(p.length, tile);
      auto states = multiply(p.outputs, tiles_);
      multiply(states, sizeof(typename Policy::State));
      partial_ = curaii::make_unique_device_ptr<typename Policy::State>(states);
    }
  }
  core::OpResult enqueue(core::SyncCtx &ctx, cudaStream_t stream) override {
    if (!g_.outputs || !g_.length)
      return core::OpResult::Ok;
    const auto *in  = reinterpret_cast<const typename Policy::Input *>(ctx.inputs[0].data());
    auto       *out = reinterpret_cast<typename Policy::Output *>(ctx.outputs[0].data());
    if constexpr (Policy::native) {
      if (schedule_ == Schedule::device || schedule_ == Schedule::segmented) {
        auto bytes = bytes_;
        op_.cub(schedule_, scratch_.get(), bytes, in, out, g_, stream);
        return core::OpResult::Ok;
      }
    }
    if (schedule_ == Schedule::adjacent)
      adjacent<<<blocks(ceil_div(g_.outputs, threads)), threads, 0, stream>>>(op_, g_, in, out);
    else if (schedule_ == Schedule::warp)
      short_rows<<<blocks(ceil_div(g_.outputs, threads / 32)), threads, 0, stream>>>(op_, g_, in,
                                                                                     out);
    else {
      block_reduce<Policy, false><<<blocks(g_.outputs * tiles_), threads, 0, stream>>>(
          op_, g_, in, out, partial_.get(), tiles_);
      if (tiles_ > 1) {
        CUDA_CHECK(cudaGetLastError());
        block_reduce<Policy, true>
            <<<blocks(g_.outputs), threads, 0, stream>>>(op_, g_, in, out, partial_.get(), tiles_);
      }
    }
    CUDA_CHECK(cudaGetLastError());
    return core::OpResult::Ok;
  }

private:
  Policy                                            op_;
  Geometry                                          g_;
  Schedule                                          schedule_{Schedule::block};
  size_t                                            tiles_{1}, bytes_{};
  curaii::unique_device_ptr<Dimension>              kept_, reduced_;
  curaii::unique_device_ptr<typename Policy::State> partial_;
  curaii::unique_device_ptr<std::byte>              scratch_;
};

template <class Settings, class Factory>
auto update(const Factory &factory, std::unique_ptr<core::ISyncTask> old,
            std::span<const core::TDesc> inputs, const nlohmann::json &json,
            const core::SyncCreateCtx &ctx, const char *name) {
  (void)factory.infer(inputs, json);
  auto key = nlohmann::json::array({name, nlohmann::json(json.get<Settings>())});
  if (auto *task = dynamic_cast<TaskBase *>(old.get());
      task && task->reuse(inputs[0], key, ctx.stream))
    return old;
  return factory.create(inputs, json, ctx);
}
template <class Policy, class Settings>
std::unique_ptr<core::ISyncTask> make(Policy op, const char *name, const core::TDesc &desc,
                                      const Settings &s, cudaStream_t stream) {
  return std::make_unique<ReduceTask<Policy>>(op, plan(desc, s.axis, s.keepdims), desc,
                                              nlohmann::json::array({name, nlohmann::json(s)}),
                                              stream);
}
} // namespace holonp::reduce
