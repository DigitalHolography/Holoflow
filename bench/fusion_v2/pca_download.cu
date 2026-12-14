// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "../../src/numpy/autoscale.cuh"
#include "holoflow/core/registry.hh"
#include <cstdint>
#include <unordered_map>

namespace download_study {
namespace hc    = holoflow::core;
namespace scale = numpy::autoscale;
using Json      = nlohmann::json;

template <class T> __global__ void store_host(const T *src, T *dst, size_t count) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    dst[i] = src[i];
}

// Match the ordinary prequeued Memcpy task. The scheduler records a completion
// event after execute and commits the host queue only once the stream is done.
class Download final : public hc::ISyncTask {
  cudaStream_t                       stream_;
  unsigned                           blocks_;
  curaii::unique_device_ptr<float2>  partial_;
  std::unordered_map<void *, void *> mappings_;

public:
  Download(cudaStream_t s, unsigned blocks, size_t planes) : stream_(s), blocks_(blocks) {
    if (planes)
      partial_ = curaii::make_unique_device_ptr<float2>(scale::tiles * planes, s);
  }

  bool         supports_prequeued_execution() const noexcept override { return true; }
  hc::OpResult execute(hc::SyncCtx &ctx) override {
    auto &in   = ctx.inputs[0];
    auto &out  = ctx.outputs[0];
    void *host = out.data();
    auto &dst  = mappings_[host];
    if (!dst) {
      cudaPointerAttributes a{};
      CUDA_CHECK(cudaPointerGetAttributes(&a, host));
      if (a.type != cudaMemoryTypeHost || !a.devicePointer)
        throw std::runtime_error("SM download requires mapped pinned host memory");
      dst = a.devicePointer;
    }
    const size_t bytes = out.desc.num_bytes();
    if (partial_) {
      const auto    count  = static_cast<unsigned>(in.desc.shape[1]);
      const size_t  pixels = bytes / count;
      scale::Planes planes;
      for (unsigned p = 0; p < count; ++p)
        planes.data[p] = reinterpret_cast<const float *>(in.data()) + p * pixels;
      scale::launch(planes, count, pixels, partial_.get(), static_cast<uint8_t *>(dst), stream_,
                    blocks_);
    } else {
      auto *src = in.data();
      if (((uintptr_t(src) | uintptr_t(dst) | bytes) & 15) == 0)
        store_host<<<blocks_, 256, 0, stream_>>>(reinterpret_cast<const uint4 *>(src),
                                                 static_cast<uint4 *>(dst), bytes / 16);
      else
        store_host<<<blocks_, 256, 0, stream_>>>(reinterpret_cast<const uint8_t *>(src),
                                                 static_cast<uint8_t *>(dst), bytes);
      CUDA_CHECK(cudaGetLastError());
    }
    return hc::OpResult::Ok;
  }
};

struct Factory final : hc::ISyncTaskFactory {
  hc::InferResult infer(std::span<const hc::TDesc> inputs, const Json &j) const override {
    const auto blocks = j.at("blocks").get<int>();
    const bool pack   = j.at("pack").get<bool>();
    if (inputs.size() != 1 || blocks <= 0 || blocks > 1024)
      throw std::invalid_argument("Expected one download and 1 to 1024 blocks");
    const auto &a = inputs[0];
    if (a.mem_loc != hc::MemLoc::Device || a.rank() != 4 || a.shape[0] != 1 ||
        a.shape[1] > scale::capacity || !a.num_elements() ||
        a.strides != hc::TDesc(a.shape, a.dtype, a.mem_loc).strides ||
        (a.dtype != hc::DType::F32 && (pack || a.dtype != hc::DType::U8)))
      throw std::invalid_argument("Expected contiguous [1, planes, height, width] device images");
    hc::TDesc out(a.shape, pack ? hc::DType::U8 : a.dtype, hc::MemLoc::Host);
    return {.input_descs   = {a},
            .output_descs  = {out},
            .owned_inputs  = {false},
            .owned_outputs = {false},
            .kind          = hc::TaskKind::Sync};
  }
  std::unique_ptr<hc::ISyncTask> create(std::span<const hc::TDesc> inputs, const Json &j,
                                        const hc::SyncCreateCtx &ctx) const override {
    (void)infer(inputs, j);
    return std::make_unique<Download>(ctx.stream, j.at("blocks").get<unsigned>(),
                                      j.at("pack").get<bool>() ? inputs[0].shape[1] : 0);
  }
};

void register_tasks(hc::Registry &r) {
  r.register_sync("study.SmDownload", std::make_unique<Factory>());
}
} // namespace download_study
