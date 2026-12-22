// Copyright 2026 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "holotask/asyncs/slide_avg.hh"

#include <cstdint>
#include <cub/cub.cuh>
#include <math_constants.h>
#include <optional>
#include <span>
#include <vector>

#include "bug.hh"
#include "curaii/cuda.hh"
#include "holoflow/core/tasks.hh"
#include "holoflow/core/tensor.hh"
#include "logger.hh"
#include "reservation_queue.hh"

#ifndef CACHE_LINE_SIZE
#define CACHE_LINE_SIZE 64
#endif

namespace holotask::asyncs {

template <typename T> using DevPtr = curaii::unique_device_ptr<T>;

void to_json(nlohmann::json &j, const SlidingAverageSettings &s) {
  j = nlohmann::json{{"target_capacity", s.target_capacity},
                     {"window_size", s.window_size},
                     {"discard_first", s.discard_first}};
}

void from_json(const nlohmann::json &j, SlidingAverageSettings &s) {
  j.at("target_capacity").get_to(s.target_capacity);
  j.at("window_size").get_to(s.window_size);
  s.discard_first = j.value("discard_first", size_t{0});
}

namespace {

class SlidingAverage : public holoflow::core::IAsyncTask {
public:
  SlidingAverage(SlidingAverageSettings settings, holoflow::core::TDesc idesc,
                 holoflow::core::TDesc odesc, cudaStream_t producer_stream,
                 cudaStream_t consumer_stream, size_t nb_slots, size_t element_size,
                 DevPtr<std::byte> &&d_buffer, DevPtr<float> &&d_running_avg, bool has_validity)
      : settings_(std::move(settings)), idesc_(std::move(idesc)), odesc_(std::move(odesc)),
        producer_stream_(producer_stream), consumer_stream_(consumer_stream), nb_slots_(nb_slots),
        element_size_(element_size), d_buffer_(std::move(d_buffer)),
        d_running_avg_(std::move(d_running_avg)), avg_idx_(nb_slots - settings_.window_size),
        write_idx_(0), read_idx_(nb_slots - 1), has_validity_(has_validity) {}

  ~SlidingAverage() override = default;

  holoflow::core::OpResult             try_push(holoflow::core::AsyncPushCtx &ctx) override;
  holoflow::core::OpResult             try_pop(holoflow::core::AsyncPopCtx &ctx) override;
  std::optional<holoflow::core::TView> acquire_input(int index) override;
  void                                 release_output(int index) override;
  holoflow::core::OpResult             reserve_push(holoflow::core::AsyncPushCtx &,
                                                    holoflow::core::AsyncTicket &) override;
  void                                 enqueue_push(holoflow::core::AsyncTicket ticket) override;
  void                                 commit_push(holoflow::core::AsyncTicket ticket) override;
  void                                 cancel_push(holoflow::core::AsyncTicket ticket) override;
  holoflow::core::OpResult             reserve_pop(holoflow::core::AsyncPopCtx &,
                                                   holoflow::core::AsyncTicket &) override;
  void                                 release_pop(holoflow::core::AsyncTicket ticket) override;
  void cancel_pop(holoflow::core::AsyncTicket ticket) override { pending_reads_.cancel(ticket); }

  std::optional<std::vector<std::byte *>> owned_input_pointers(size_t index) const override {
    if (index != 0)
      throw std::out_of_range("SlidingAverage input port");
    std::vector<std::byte *> pointers;
    for (size_t i = 0; i < nb_slots_; ++i)
      pointers.push_back(d_buffer_.get() + i * element_size_);
    return pointers;
  }

  std::optional<std::vector<std::byte *>> owned_output_pointers(size_t index) const override {
    if (index != 0)
      throw std::out_of_range("SlidingAverage output port");
    return owned_input_pointers(0);
  }

  void close_input() override { closed_.store(true, std::memory_order_release); }

  void update_streams(cudaStream_t producer_stream, cudaStream_t consumer_stream) {
    producer_stream_ = producer_stream;
    consumer_stream_ = consumer_stream;
  }
  void update_validity(bool has_validity) { has_validity_ = has_validity; }
  void reset() {
    closed_.store(false, std::memory_order_relaxed);
    // Recompilation starts a new history while retaining graph-captured allocations.
    CUDA_CHECK(cudaMemsetAsync(d_buffer_.get(), 0, nb_slots_ * element_size_, producer_stream_));
    CUDA_CHECK(cudaMemsetAsync(d_running_avg_.get(), 0, element_size_, producer_stream_));
    CUDA_CHECK(cudaStreamSynchronize(producer_stream_));
    avg_idx_.store(nb_slots_ - settings_.window_size, std::memory_order_relaxed);
    write_idx_.store(0, std::memory_order_relaxed);
    read_idx_.store(nb_slots_ - 1, std::memory_order_relaxed);
    discarded_      = 0;
    pending_writes_ = {};
    pending_reads_  = {};
  }
  std::optional<holoflow::core::PointerSequence>
  owned_input_pointer_sequence(size_t index) const override {
    if (index != 0)
      throw std::out_of_range("SlidingAverage input port");
    if (has_validity_)
      return std::nullopt; // Input validity can suppress advancement independently of iteration.
    const size_t phase  = write_idx_.load(std::memory_order_relaxed);
    auto         result = sequence(phase);
    if (discarded_ < settings_.discard_first)
      result.prefix.assign(settings_.discard_first - discarded_, phase);
    return result;
  }
  std::optional<holoflow::core::PointerSequence>
  owned_output_pointer_sequence(size_t index) const override {
    if (index != 0)
      throw std::out_of_range("SlidingAverage output port");
    return sequence(read_idx_.load(std::memory_order_relaxed));
  }
  const SlidingAverageSettings &settings() const { return settings_; }
  const holoflow::core::TDesc  &idesc() const { return idesc_; }

private:
  holoflow::core::PointerSequence sequence(size_t phase) const {
    holoflow::core::PointerSequence result;
    for (size_t i = 0; i < nb_slots_; ++i)
      result.cycle.push_back((phase + i) % nb_slots_);
    return result;
  }
  size_t            writer_size() const;
  std::atomic<bool> closed_{false};
  size_t            reader_size() const;

  SlidingAverageSettings settings_;
  holoflow::core::TDesc  idesc_;
  holoflow::core::TDesc  odesc_;
  cudaStream_t           producer_stream_;
  cudaStream_t           consumer_stream_;
  size_t                 nb_slots_;
  size_t                 element_size_;
  DevPtr<std::byte>      d_buffer_;
  DevPtr<float>          d_running_avg_;
  size_t                 discarded_ = 0;
  alignas(CACHE_LINE_SIZE) std::atomic<size_t> avg_idx_;
  alignas(CACHE_LINE_SIZE) std::atomic<size_t> write_idx_;
  alignas(CACHE_LINE_SIZE) std::atomic<size_t> read_idx_;
  bool has_validity_;
  struct PendingWrite {
    size_t write, avg, next_write, next_avg, discarded;
    bool   skip, submitted = false;
  };
  alignas(CACHE_LINE_SIZE) detail::ReservationQueue<PendingWrite> pending_writes_;
  alignas(CACHE_LINE_SIZE) detail::ReservationQueue<size_t> pending_reads_;
};

bool is_contiguous(const holoflow::core::TDesc &desc) {
  holoflow::core::TDesc contiguous(desc.shape, desc.dtype, desc.mem_loc, desc.offset);
  return desc.strides == contiguous.strides;
}

__global__ void f32_update_avg_kernel(const float *write_data, float *avg_data, float *running_avg,
                                      int nx, int ny, int avg_size) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= nx || y >= ny) {
    return;
  }

  int idx = y * nx + x;
  // A one-sample window is also used to discard a stream prefix. Running-sum
  // cancellation would corrupt small samples after a large one.
  if (avg_size == 1) {
    avg_data[idx] = write_data[idx];
    return;
  }
  float updated_avg = running_avg[idx];
  updated_avg += write_data[idx] / avg_size;
  updated_avg -= avg_data[idx] / avg_size;
  running_avg[idx] = updated_avg;
  avg_data[idx]    = updated_avg;
}

} // namespace

holoflow::core::OpResult SlidingAverage::reserve_push(holoflow::core::AsyncPushCtx &ctx,
                                                      holoflow::core::AsyncTicket  &ticket) {
  using holoflow::core::OpResult;
  if (has_validity_)
    throw std::logic_error("SlidingAverage validity input requires serial pushes");
  if (ctx.cancelled && ctx.cancelled->load())
    return OpResult::Cancelled;
  if (pending_writes_.full())
    return OpResult::NotReady;
  const size_t write     = pending_writes_.empty() ? write_idx_.load(std::memory_order_relaxed)
                                                   : pending_writes_.back().next_write;
  const size_t avg       = pending_writes_.empty() ? avg_idx_.load(std::memory_order_relaxed)
                                                   : pending_writes_.back().next_avg;
  const size_t discarded = pending_writes_.empty() ? discarded_ : pending_writes_.back().discarded;
  const size_t read      = read_idx_.load(std::memory_order_acquire);
  if (nb_slots_ - (write + nb_slots_ - read) % nb_slots_ <= 1)
    return OpResult::NotReady;
  const bool skip                             = discarded < settings_.discard_first;
  storage_access().owned_input_storage(0).ptr = d_buffer_.get() + write * element_size_;
  ticket = pending_writes_.push({write, avg, skip ? write : (write + 1) % nb_slots_,
                                 skip ? avg : (avg + 1) % nb_slots_,
                                 discarded + static_cast<size_t>(skip), skip});
  return OpResult::Ok;
}

void SlidingAverage::enqueue_push(holoflow::core::AsyncTicket ticket) {
  auto &pending = pending_writes_.get(ticket);
  if (pending.submitted)
    throw std::logic_error("SlidingAverage reservation already submitted");
  if (!pending.skip) {
    const auto ny = static_cast<unsigned int>(idesc_.shape.at(1));
    const auto nx = static_cast<unsigned int>(idesc_.shape.at(2));
    const dim3 block(16, 16);
    const dim3 grid((nx + block.x - 1) / block.x, (ny + block.y - 1) / block.y);
    f32_update_avg_kernel<<<grid, block, 0, producer_stream_>>>(
        reinterpret_cast<float *>(d_buffer_.get() + pending.write * element_size_),
        reinterpret_cast<float *>(d_buffer_.get() + pending.avg * element_size_),
        d_running_avg_.get(), static_cast<int>(nx), static_cast<int>(ny),
        static_cast<int>(settings_.window_size));
    CUDA_CHECK(cudaGetLastError());
  }
  pending.submitted = true;
}

void SlidingAverage::commit_push(holoflow::core::AsyncTicket ticket) {
  if (!pending_writes_.get(ticket).submitted)
    throw std::logic_error("SlidingAverage reservation not submitted");
  const auto pending = pending_writes_.pop(ticket);
  discarded_         = pending.discarded;
  avg_idx_.store(pending.next_avg, std::memory_order_release);
  write_idx_.store(pending.next_write, std::memory_order_release);
}

void SlidingAverage::cancel_push(holoflow::core::AsyncTicket ticket) {
  if (pending_writes_.get(ticket).submitted)
    throw std::logic_error("Cannot cancel submitted SlidingAverage reservation");
  pending_writes_.cancel(ticket);
}

holoflow::core::OpResult SlidingAverage::reserve_pop(holoflow::core::AsyncPopCtx &ctx,
                                                     holoflow::core::AsyncTicket &ticket) {
  using holoflow::core::OpResult;
  if (ctx.cancelled && ctx.cancelled->load())
    return OpResult::Cancelled;
  if (pending_reads_.full())
    return OpResult::NotReady;
  const size_t read =
      pending_reads_.empty() ? read_idx_.load(std::memory_order_relaxed) : pending_reads_.back();
  const size_t write = write_idx_.load(std::memory_order_acquire);
  if ((write + nb_slots_ - read) % nb_slots_ <= settings_.window_size)
    return OpResult::NotReady;
  auto &storage  = storage_access().owned_output_storage(0);
  storage.ptr    = d_buffer_.get() + read * element_size_;
  ctx.outputs[0] = {odesc_, &storage};
  ticket         = pending_reads_.push((read + 1) % nb_slots_);
  return OpResult::Ok;
}

void SlidingAverage::release_pop(holoflow::core::AsyncTicket ticket) {
  read_idx_.store(pending_reads_.pop(ticket), std::memory_order_release);
}

size_t SlidingAverage::writer_size() const {
  size_t write_idx = write_idx_.load(std::memory_order_relaxed);
  size_t read_idx  = read_idx_.load(std::memory_order_acquire);
  size_t diff      = write_idx - read_idx;
  if (write_idx < read_idx) {
    diff += nb_slots_;
  }
  return diff;
}

size_t SlidingAverage::reader_size() const {
  size_t write_idx = write_idx_.load(std::memory_order_acquire);
  size_t read_idx  = read_idx_.load(std::memory_order_relaxed);
  size_t diff      = write_idx - read_idx;
  if (write_idx < read_idx) {
    diff += nb_slots_;
  }
  return diff;
}

std::optional<holoflow::core::TView> SlidingAverage::acquire_input(int index) {
  if (index != 0) {
    throw std::out_of_range("SlidingAverage::acquire_input: invalid index");
  }

  if (nb_slots_ - writer_size() <= 1) {
    return std::nullopt;
  }

  size_t     write_idx = write_idx_.load(std::memory_order_relaxed);
  std::byte *data      = d_buffer_.get() + write_idx * element_size_;
  auto      &storage   = storage_access().owned_input_storage(0);
  storage.ptr          = data;

  return holoflow::core::TView{
      .desc    = idesc_,
      .storage = &storage,
  };
}

void SlidingAverage::release_output(int index) {
  if (index != 0) {
    throw std::out_of_range("SlidingAverage::release_output: invalid index");
  }

  size_t read_idx      = read_idx_.load(std::memory_order_relaxed);
  size_t next_read_idx = read_idx + 1;
  if (next_read_idx == nb_slots_) {
    next_read_idx = 0;
  }

  auto &storage = storage_access().owned_output_storage(0);
  storage.ptr   = nullptr;
  read_idx_.store(next_read_idx, std::memory_order_release);
}

holoflow::core::OpResult SlidingAverage::try_push(holoflow::core::AsyncPushCtx &ctx) {
  const bool invalid = ctx.inputs.size() == 2 && *reinterpret_cast<const std::uint8_t *>(
                                                     ctx.inputs[1].data()) == std::uint8_t{0};
  if (invalid || discarded_ < settings_.discard_first) {
    if (!invalid) {
      ++discarded_;
    }
    storage_access().owned_input_storage(0).ptr = nullptr;
    // This task advertises that every successful producer submission supplies the section's CUDA
    // barrier, including submissions that intentionally skip the averaging kernel.
    CUDA_CHECK(cudaStreamSynchronize(producer_stream_));
    return holoflow::core::OpResult::Ok;
  }

  // Compute offsets
  size_t   write_idx  = write_idx_.load(std::memory_order_relaxed);
  uint8_t *write_data = reinterpret_cast<uint8_t *>(d_buffer_.get()) + write_idx * element_size_;
  size_t   avg_idx    = avg_idx_.load(std::memory_order_relaxed);
  uint8_t *avg_data   = reinterpret_cast<uint8_t *>(d_buffer_.get()) + avg_idx * element_size_;
  logger()->trace("[SlidingAverage::try_push] write_idx={} avg_idx={}", write_idx, avg_idx);

  auto ny = static_cast<unsigned int>(idesc_.shape.at(1));
  auto nx = static_cast<unsigned int>(idesc_.shape.at(2));

  // Cuda workload
  dim3 block_size(16, 16);
  dim3 grid_size((nx + block_size.x - 1) / block_size.x, (ny + block_size.y - 1) / block_size.y);

  f32_update_avg_kernel<<<grid_size, block_size, 0, producer_stream_>>>(
      reinterpret_cast<float *>(write_data), reinterpret_cast<float *>(avg_data),
      d_running_avg_.get(), static_cast<int>(nx), static_cast<int>(ny),
      static_cast<int>(settings_.window_size));

  CUDA_CHECK(cudaStreamSynchronize(producer_stream_));

  // Update indices
  size_t next_avg_idx = avg_idx + 1;
  if (next_avg_idx == nb_slots_)
    next_avg_idx = 0;

  avg_idx_.store(next_avg_idx, std::memory_order_release);

  size_t next_write_idx = write_idx + 1;
  if (next_write_idx == nb_slots_)
    next_write_idx = 0;

  auto &storage = storage_access().owned_input_storage(0);
  storage.ptr   = nullptr;
  write_idx_.store(next_write_idx, std::memory_order_release);

  // Success
  return holoflow::core::OpResult::Ok;
}

holoflow::core::OpResult SlidingAverage::try_pop(holoflow::core::AsyncPopCtx &ctx) {
  const bool closed = closed_.load(std::memory_order_acquire);
  if (reader_size() <= settings_.window_size) {
    if (closed)
      return holoflow::core::OpResult::Eof;
    return holoflow::core::OpResult::NotReady;
  }

  size_t     read_idx = read_idx_.load(std::memory_order_relaxed);
  std::byte *data     = d_buffer_.get() + read_idx * element_size_;
  auto      &storage  = storage_access().owned_output_storage(0);
  storage.ptr         = data;

  ctx.outputs[0] = holoflow::core::TView{
      .desc    = odesc_,
      .storage = &storage,
  };
  logger()->trace("[SlidingAverage::try_pop] read_idx={}", read_idx);
  return holoflow::core::OpResult::Ok;
}

holoflow::core::InferResult
SlidingAverageFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                             const nlohmann::json                  &jsettings) const {
  const auto check = [&](bool cond, std::string_view what) {
    if (!cond) {
      throw std::logic_error(std::string(what));
    }
  };

  auto settings = jsettings.get<SlidingAverageSettings>();

  // validate
  check(input_descs.size() == 1 || input_descs.size() == 2,
        "expected one input and optional valid");
  auto idesc = input_descs[0];
  check(idesc.dtype == holoflow::core::DType::F32, "input must be float32");
  check(idesc.rank() == 3, "input must be 3D");
  check(idesc.shape[0] == 1, "input batch size must be 1");
  check(idesc.mem_loc == holoflow::core::MemLoc::Device, "input must be in device memory");
  check(is_contiguous(idesc), "input must be contiguous");
  check(settings.target_capacity > 0, "target_capacity must be greater or equal than zero");
  check(settings.window_size > 0, "window_size must be greater or equal than zero");
  if (input_descs.size() == 2) {
    const auto &valid = input_descs[1];
    check(valid.dtype == holoflow::core::DType::U8, "valid input must be uint8");
    check(valid.mem_loc == holoflow::core::MemLoc::Host, "valid input must be in host memory");
    check(valid.shape == std::vector<size_t>{1}, "valid input must have shape [1]");
  }

  auto odesc        = input_descs[0];
  odesc.shape.at(0) = 1;

  // Success
  return holoflow::core::InferResult{
      .input_descs  = {input_descs.begin(), input_descs.end()},
      .output_descs = {odesc},
      .in_place     = {},
      .owned_inputs =
          input_descs.size() == 1 ? std::vector<bool>{true} : std::vector<bool>{true, false},
      .owned_outputs                = {true},
      .kind                         = holoflow::core::TaskKind::Async,
      .synchronizes_producer_stream = true,
      .owned_input_pointer_counts =
          input_descs.size() == 1
              ? std::vector<std::optional<size_t>>{settings.target_capacity + settings.window_size}
              : std::vector<std::optional<size_t>>{settings.target_capacity + settings.window_size,
                                                   std::nullopt},
      .owned_output_pointer_counts = {settings.target_capacity + settings.window_size},
      .supports_prequeued_push     = input_descs.size() == 1,
      .supports_prequeued_pop      = true,
      .retains_history             = settings.window_size > 1,
  };
}

std::unique_ptr<holoflow::core::IAsyncTask>
SlidingAverageFactory::create(std::span<const holoflow::core::TDesc> input_descs,
                              const nlohmann::json                  &jsettings,
                              const holoflow::core::AsyncCreateCtx  &ctx) const {
  using curaii::make_unique_device_ptr;

  auto        result   = infer(input_descs, jsettings);
  auto        settings = jsettings.get<SlidingAverageSettings>();
  const auto &idesc    = input_descs[0];

  size_t nb_slots     = settings.target_capacity + settings.window_size;
  size_t element_size = idesc.num_bytes();
  size_t buffer_size  = nb_slots * element_size;

  auto d_buffer      = make_unique_device_ptr<std::byte>(buffer_size);
  auto d_running_avg = make_unique_device_ptr<float>(element_size / sizeof(float));
  CUDA_CHECK(cudaMemsetAsync(d_running_avg.get(), 0, element_size, ctx.producer_stream));
  CUDA_CHECK(cudaMemsetAsync(d_buffer.get(), 0, buffer_size, ctx.producer_stream));
  CUDA_CHECK(cudaStreamSynchronize(ctx.producer_stream));

  // Success
  return std::make_unique<SlidingAverage>(
      settings, idesc, result.output_descs[0], ctx.producer_stream, ctx.consumer_stream, nb_slots,
      element_size, std::move(d_buffer), std::move(d_running_avg), input_descs.size() == 2);
}

std::unique_ptr<holoflow::core::IAsyncTask>
SlidingAverageFactory::update(std::unique_ptr<holoflow::core::IAsyncTask> old_task,
                              std::span<const holoflow::core::TDesc>      input_descs,
                              const nlohmann::json                       &jsettings,
                              const holoflow::core::AsyncCreateCtx       &ctx) const {
  holoflow::core::ExecutionUpdateGuard update_guard(ctx.execution_invalidation);
  (void)infer(input_descs, jsettings);

  auto *old_slide_avg = dynamic_cast<SlidingAverage *>(old_task.get());
  if (old_slide_avg == nullptr) {
    ctx.invalidate_execution();
    return create(input_descs, jsettings, ctx);
  }

  const auto  settings = jsettings.get<SlidingAverageSettings>();
  const auto &idesc    = input_descs[0];
  if (settings == old_slide_avg->settings() && idesc.shape == old_slide_avg->idesc().shape &&
      idesc.strides == old_slide_avg->idesc().strides &&
      idesc.dtype == old_slide_avg->idesc().dtype &&
      idesc.mem_loc == old_slide_avg->idesc().mem_loc &&
      idesc.offset == old_slide_avg->idesc().offset) {
    old_slide_avg->update_streams(ctx.producer_stream, ctx.consumer_stream);
    old_slide_avg->update_validity(input_descs.size() == 2);
    old_slide_avg->reset();
    return old_task;
  }

  ctx.invalidate_execution();

  return create(input_descs, jsettings, ctx);
}

} // namespace holotask::asyncs
