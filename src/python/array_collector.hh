// Copyright 2026 Digital Holography Foundation
// Licensed under the Apache License, Version 2.0.

#pragma once

#include "curaii/cuda.hh"
#include "holoflow/core/tasks.hh"
#include "holoflow/core/tensor_transport.hh"
#include "holotask/sinks/npyfile.hh"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace holoflow::python {

inline size_t checked_product(size_t a, size_t b) {
  if (b && a > std::numeric_limits<size_t>::max() / b)
    throw std::overflow_error("Array collection size overflow");
  return a * b;
}

class ArrayCollector final : public core::ISyncTask {
public:
  ArrayCollector(core::TDesc input, const nlohmann::json &settings, cudaStream_t stream)
      : input_(std::move(input)), axis_(settings.at("axis").get<size_t>()),
        length_(settings.at("length").get<size_t>()), direct_(settings.value("direct", false)),
        stream_(stream) {
    auto shape   = input_.shape;
    shape[axis_] = length_;
    result_      = core::TDesc(shape, input_.dtype, core::MemLoc::Host);
    size_t bytes = core::TDesc({1}, input_.dtype, core::MemLoc::Host).num_bytes();
    for (auto dim : shape)
      bytes = checked_product(bytes, dim);
    buffer_ = std::make_shared<std::vector<std::byte>>(std::max(size_t{1}, bytes));
    scratch_.resize(input_.num_bytes());
  }

  std::optional<core::TView> acquire_input(int index) override {
    if (!direct_ || index != 0)
      throw std::out_of_range("ArrayCollector input");
    auto &storage = storage_access().owned_input_storage(0);
    // A final acquisition may precede discovering upstream EOF. Never write beyond the result.
    storage.ptr = received_ + input_.shape[axis_] <= length_
                      ? buffer_->data() + received_ * result_.strides[axis_]
                      : scratch_.data();
    return core::TView{input_, &storage};
  }

  core::OpResult execute(core::SyncCtx &ctx) override {
    const auto count = input_.shape[axis_];
    if (count > length_ - received_)
      throw std::runtime_error("NumPy collector length overflow");
    if (!direct_) {
      auto             *src  = ctx.inputs[0].data();
      auto             *dst  = buffer_->data();
      const size_t      item = core::TDesc({1}, input_.dtype, core::MemLoc::Host).num_bytes();
      const core::TDesc packed(input_.shape, input_.dtype, input_.mem_loc);
      const auto        copy = [&](std::byte *out, const std::byte *in, size_t bytes) {
        if (input_.mem_loc == core::MemLoc::Host)
          std::memcpy(out, in, bytes);
        else
          CUDA_CHECK(cudaMemcpyAsync(out, in, bytes, cudaMemcpyDeviceToHost, stream_));
      };
      if (input_.strides == packed.strides) {
        size_t outer = 1, inner = item;
        for (size_t d = 0; d < axis_; ++d)
          outer *= input_.shape[d];
        for (size_t d = axis_ + 1; d < input_.rank(); ++d)
          inner *= input_.shape[d];
        for (size_t i = 0; i < outer; ++i)
          copy(dst + (i * length_ + received_) * inner, src + i * count * inner, count * inner);
      } else {
        for (size_t i = 0; i < input_.num_elements(); ++i) {
          size_t rest = i, in_offset = 0, out_offset = received_ * result_.strides[axis_];
          for (size_t d = input_.rank(); d-- > 0;) {
            const auto coordinate = rest % input_.shape[d];
            rest /= input_.shape[d];
            in_offset += coordinate * input_.strides[d];
            out_offset += coordinate * result_.strides[d];
          }
          copy(dst + out_offset, src + in_offset, item);
        }
      }
    }
    received_ += count;
    return core::OpResult::Ok;
  }

  void end_of_stream(core::SyncCtx &) override {
    if (received_ != length_)
      throw std::runtime_error("NumPy collector length underflow at EOF");
    ready_ = true;
  }

  pybind11::array array() const {
    if (!ready_)
      throw std::runtime_error("Array collector has not received EOF");
    namespace py = pybind11;
    py::dtype dtype;
    switch (input_.dtype) {
    case core::DType::U8:
      dtype = py::dtype("uint8");
      break;
    case core::DType::U16:
      dtype = py::dtype("uint16");
      break;
    case core::DType::U32:
      dtype = py::dtype("uint32");
      break;
    case core::DType::F32:
      dtype = py::dtype("float32");
      break;
    case core::DType::CF32:
      dtype = py::dtype("complex64");
      break;
    default:
      throw std::runtime_error("Unsupported NumPy dtype");
    }
    auto       *owner = new std::shared_ptr<std::vector<std::byte>>(buffer_);
    py::capsule capsule(
        owner, [](void *p) { delete static_cast<std::shared_ptr<std::vector<std::byte>> *>(p); });
    return py::array(dtype, result_.shape, result_.strides, buffer_->data(), capsule);
  }

private:
  core::TDesc                             input_, result_;
  size_t                                  axis_, length_, received_ = 0;
  bool                                    direct_, ready_ = false;
  cudaStream_t                            stream_;
  std::shared_ptr<std::vector<std::byte>> buffer_;
  std::vector<std::byte>                  scratch_;
};

class ArrayCollectorFactory final : public core::ISyncTaskFactory, public core::TensorTransport {
public:
  core::InferResult infer(std::span<const core::TDesc> inputs,
                          const nlohmann::json        &s) const override {
    if (inputs.size() != 1 || inputs[0].rank() == 0)
      throw std::invalid_argument("NumPy collector requires one nonscalar tensor");
    const auto axis = s.at("axis").get<int>();
    if (axis < 0 || axis >= static_cast<int>(inputs[0].rank()))
      throw std::invalid_argument("Invalid concatenation axis");
    if (s.contains("length") && !s["length"].is_null() &&
        (!s["length"].is_number_unsigned() &&
         (!s["length"].is_number_integer() || s["length"].get<int64_t>() < 0)))
      throw std::invalid_argument("length must be a nonnegative integer");
    const bool direct = s.value("direct", false);
    return {.input_descs   = {inputs[0]},
            .output_descs  = {},
            .in_place      = {},
            .owned_inputs  = {direct},
            .owned_outputs = {},
            .kind          = core::TaskKind::Sync};
  }
  std::unique_ptr<core::ISyncTask> create(std::span<const core::TDesc> inputs,
                                          const nlohmann::json        &s,
                                          const core::SyncCreateCtx   &ctx) const override {
    (void)infer(inputs, s);
    return std::make_unique<ArrayCollector>(inputs[0], s, ctx.stream);
  }
};

inline const char *npy_dtype(core::DType dtype) {
  switch (dtype) {
  case core::DType::U8:
    return "|u1";
  case core::DType::U16:
    return "<u2";
  case core::DType::U32:
    return "<u4";
  case core::DType::F32:
    return "<f4";
  case core::DType::CF32:
    return "<c8";
  default:
    throw std::invalid_argument("Unsupported NPY stream dtype");
  }
}

class NpyStream final : public core::ISyncTask {
public:
  NpyStream(const core::TDesc &input, const nlohmann::json &settings, cudaStream_t stream)
      : path_(settings.at("path").get<std::string>()), length_(settings.at("length").get<size_t>()),
        header_{input.shape, npy_dtype(input.dtype)}, stream_(stream) {
    header_.shape[0] = length_;
  }

  core::OpResult execute(core::SyncCtx &ctx) override {
    auto      &x     = ctx.inputs[0];
    const auto count = x.desc.shape[0];
    if (count > length_ - received_)
      throw std::runtime_error("NPY stream length overflow");
    // The device-to-host copy may be pending until this section's end barrier.
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    open();
    writer_->write_frames(x.data(), count, x.desc.strides[0]);
    received_ += count;
    return core::OpResult::Ok;
  }

  void end_of_stream(core::SyncCtx &) override {
    if (received_ != length_)
      throw std::runtime_error("NPY stream length underflow at EOF");
    open();
    writer_->close();
  }

private:
  void open() {
    if (!writer_)
      writer_.emplace(path_, header_);
  }
  std::string                    path_;
  size_t                         length_, received_ = 0;
  npyfile::Header                header_;
  cudaStream_t                   stream_;
  std::optional<npyfile::Writer> writer_;
};

class NpyStreamFactory final : public core::ISyncTaskFactory, public core::TensorTransport {
public:
  core::InferResult infer(std::span<const core::TDesc> inputs,
                          const nlohmann::json        &settings) const override {
    if (inputs.size() != 1 || inputs[0].rank() == 0 || inputs[0].mem_loc != core::MemLoc::Host)
      throw std::invalid_argument("NPY stream requires a nonscalar host tensor");
    const auto &x = inputs[0];
    (void)npy_dtype(x.dtype);
    if (x.strides != core::TDesc(x.shape, x.dtype, x.mem_loc).strides || !x.shape[0] ||
        !settings.at("length").is_number_unsigned() ||
        settings.at("path").get<std::string>().empty())
      throw std::invalid_argument("NPY stream requires contiguous input, a length, and a path");
    return {{x}, {}, {}, {false}, {}, core::TaskKind::Sync};
  }

  std::unique_ptr<core::ISyncTask> create(std::span<const core::TDesc> inputs,
                                          const nlohmann::json        &settings,
                                          const core::SyncCreateCtx   &ctx) const override {
    (void)infer(inputs, settings);
    return std::make_unique<NpyStream>(inputs[0], settings, ctx.stream);
  }
};

class ArrayStream final : public core::ISyncTask {
public:
  struct Batch {
    std::unique_ptr<std::byte[]> data;
    size_t                       count = 0;
  };

  ArrayStream(const core::TDesc &input, size_t capacity, cudaStream_t stream)
      : input_(input), capacity_(capacity),
        batch_bytes_(checked_product(input.num_bytes(), capacity)),
        product_bytes_(input.num_bytes() / input.shape[1]), stream_(stream) {}

  core::OpResult execute(core::SyncCtx &ctx) override {
    if (!building_)
      building_ =
          std::make_shared<Batch>(Batch{std::make_unique_for_overwrite<std::byte[]>(batch_bytes_)});
    // The host input can still be the destination of a queued device transfer.
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    // Keep each product's frames contiguous so the writer can take a view.
    const auto *source = ctx.inputs[0].data();
    for (size_t product = 0; product < input_.shape[1]; ++product) {
      auto *destination =
          building_->data.get() + (product * capacity_ + building_->count) * product_bytes_;
      std::memcpy(destination, source + product * product_bytes_, product_bytes_);
    }
    if (++building_->count == capacity_ && !publish(ctx))
      return core::OpResult::Cancelled;
    return core::OpResult::Ok;
  }

  void end_of_stream(core::SyncCtx &ctx) override {
    if (building_ && !publish(ctx))
      return;
    std::lock_guard lock(mutex_);
    finished_ = true;
    changed_.notify_all();
  }

  std::pair<bool, std::shared_ptr<Batch>> read() {
    std::unique_lock lock(mutex_);
    changed_.wait_for(lock, std::chrono::milliseconds(20), [this] { return ready_ || finished_; });
    auto batch = std::move(ready_);
    changed_.notify_all();
    return {finished_, std::move(batch)};
  }

  pybind11::array array(std::shared_ptr<Batch> batch) const {
    const auto *data        = batch->data.get();
    auto        shape       = input_.shape;
    auto        strides     = input_.strides;
    shape[0]                = batch->count;
    strides[0]              = product_bytes_;
    strides[1]              = capacity_ * product_bytes_;
    auto             *owner = new std::shared_ptr<Batch>(std::move(batch));
    pybind11::capsule capsule(owner,
                              [](void *p) { delete static_cast<std::shared_ptr<Batch> *>(p); });
    return pybind11::array(pybind11::dtype("float32"), shape, strides, data, capsule);
  }

private:
  bool publish(core::SyncCtx &ctx) {
    std::unique_lock lock(mutex_);
    while (ready_ && !ctx.cancelled->load())
      changed_.wait_for(lock, std::chrono::milliseconds(20));
    if (ctx.cancelled->load())
      return false;
    ready_ = std::move(building_);
    changed_.notify_all();
    return true;
  }

  core::TDesc             input_;
  size_t                  capacity_, batch_bytes_, product_bytes_;
  cudaStream_t            stream_;
  std::mutex              mutex_;
  std::condition_variable changed_;
  std::shared_ptr<Batch>  building_, ready_;
  bool                    finished_ = false;
};

class ArrayStreamFactory final : public core::ISyncTaskFactory, public core::TensorTransport {
public:
  core::InferResult infer(std::span<const core::TDesc> inputs,
                          const nlohmann::json        &settings) const override {
    if (inputs.size() != 1)
      throw std::invalid_argument("Array stream expects one tensor");
    const auto &x = inputs[0];
    if (x.rank() < 2 || x.shape[0] != 1 || x.dtype != core::DType::F32 ||
        x.mem_loc != core::MemLoc::Host || !x.num_bytes() ||
        x.strides != core::TDesc(x.shape, x.dtype, x.mem_loc).strides ||
        !settings.at("batch_size").is_number_unsigned() || !settings.at("batch_size").get<size_t>())
      throw std::invalid_argument(
          "Array stream requires contiguous host float32 groups and a positive batch size");
    return {{x}, {}, {}, {false}, {}, core::TaskKind::Sync};
  }

  std::unique_ptr<core::ISyncTask> create(std::span<const core::TDesc> inputs,
                                          const nlohmann::json        &settings,
                                          const core::SyncCreateCtx   &ctx) const override {
    (void)infer(inputs, settings);
    return std::make_unique<ArrayStream>(inputs[0], settings.at("batch_size").get<size_t>(),
                                         ctx.stream);
  }
};

} // namespace holoflow::python
