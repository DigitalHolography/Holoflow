// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included by the resident benchmark after the CUDA module and tensor helpers.
class GraphTimer {
  static constexpr size_t marks = 3;
  Buffer                  data_;
  std::shared_ptr<Module> stamp_;

public:
  static constexpr size_t batch = 16;
  using Ticks                   = std::array<unsigned long long, marks>;
  std::array<Ticks, batch> host{};
  GraphTimer()
      : data_(allocate({batch, marks, 2}, "U32")), stamp_(compile_map(R"(
extern "C" __global__ void map_kernel(unsigned long long *out) {
  unsigned long long tick;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tick) :: "memory");
  *out = tick;
})")) {}
  void record(cudaStream_t stream, size_t slot, size_t mark) {
    auto  ptr    = static_cast<unsigned long long *>(data_->data()) + slot * marks + mark;
    void *args[] = {&ptr};
    driver(cuLaunchKernel(stamp_->kernel, 1, 1, 1, 1, 1, 1, 0, stream, args, nullptr));
  }
  void collect(cudaStream_t stream) {
    CUDA_CHECK(
        cudaMemcpyAsync(host.data(), data_->data(), sizeof(host), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
};

// Slot zero is the ordinary buffer. Other slots have identical descriptors and
// aligned, disjoint addresses. Inputs alternate two seeded fixtures.
class Ring {
  Buffer first_, bank_;
  size_t pitch_;

public:
  const size_t count;
  Ring(Buffer first, size_t slots, Buffer alternate = {})
      : first_(first), pitch_((first->desc().num_bytes() + 255) / 256 * 256), count(slots) {
    if (slots < 2)
      throw std::invalid_argument("Ring needs at least two slots");
    if (alternate && alternate->desc().num_bytes() != first->desc().num_bytes())
      throw std::invalid_argument("Alternate input size mismatch");
    bank_ = allocate({slots - 1, pitch_}, "U8");
    if (alternate) {
      size_t bytes = first->desc().num_bytes();
      CUDA_CHECK(cudaMemcpy(address(1), alternate->data(), bytes, cudaMemcpyDeviceToDevice));
      if (slots > 2)
        CUDA_CHECK(cudaMemcpy(address(2), first->data(), bytes, cudaMemcpyDeviceToDevice));
      for (size_t initialized = 2; initialized < slots - 1; initialized *= 2)
        CUDA_CHECK(cudaMemcpy(address(1 + initialized), address(1),
                              std::min(initialized, slots - 1 - initialized) * pitch_,
                              cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaDeviceSynchronize());
    }
  }
  std::byte *address(size_t slot) const {
    if (slot >= count)
      throw std::out_of_range("Invalid ring slot");
    return slot ? static_cast<std::byte *>(bank_->data()) + (slot - 1) * pitch_
                : static_cast<std::byte *>(first_->data());
  }
  Buffer    first() const { return first_; }
  py::bytes download(size_t slot) const {
    return download_bytes(address(slot), first_->desc().num_bytes());
  }
};

class CacheSweep {
  Buffer                  data_, sink_;
  std::shared_ptr<Module> module_;
  unsigned                words_, blocks_;

public:
  explicit CacheSweep(size_t bytes) {
    words_ = static_cast<unsigned>(bytes / 16);
    if (!words_ || size_t(words_) * 16 != bytes)
      throw std::invalid_argument("Sweep size must be a positive multiple of 16");
    blocks_ = (words_ + 255) / 256;
    data_   = allocate({words_, 4}, "U32");
    sink_   = allocate({blocks_, 8}, "U32");
    module_ = compile_map(R"(
extern "C" __global__ void map_kernel(uint4 *data, unsigned *sink, unsigned n, bool init) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (init) {
    if (i >= n) return;
    unsigned v = (i ^ (i >> 16)) * 0x85ebca6bu;
    v = (v ^ (v >> 13)) * 0xc2b2ae35u;
    data[i] = make_uint4(v, v ^ i, ~v, i * 0x9e3779b9u);
  } else {
    uint4 v = {};
    if (i < n)
      asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
          : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(data+i));
    unsigned sum = v.x ^ v.y ^ v.z ^ v.w;
    for (int step = 16; step; step /= 2)
      sum += __shfl_down_sync(0xffffffff, sum, step);
    if ((threadIdx.x & 31) == 0) sink[i / 32] = sum;
  }
})");
    launch(nullptr, true);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  void launch(cudaStream_t stream, bool init = false) {
    void *data = data_->data(), *sink = sink_->data();
    void *args[] = {&data, &sink, &words_, &init};
    driver(cuLaunchKernel(module_->kernel, blocks_, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
  }
};
