// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0

#include "holonp/indexed_ops.hh"
#include "utils/tensor_common.hh"

#include <cmath>
#include <cstring>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_fp16.h>
#include <limits>
#include <variant>

namespace holonp {
namespace {

namespace core  = holoflow::core;
using DType     = core::DType;
using Operation = ArrayOperation;
using Json      = nlohmann::json;

void check(bool condition, const char *message) {
  if (!condition)
    throw std::invalid_argument(message);
}

template <typename T>
__global__ void take(const T *input, const uint32_t *indices, T *out, size_t rows, size_t width,
                     size_t count) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto row = indices[i / width];
    out[i]         = row < rows ? input[row * width + i % width] : T{};
  }
}

__global__ void take_along_axis(const float *input, const uint32_t *indices, float *out,
                                size_t width, size_t selected, size_t count) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto column = indices[i];
    out[i]            = column < width ? input[(i / selected) * width + column] : 0.0f;
  }
}

__global__ void roll(const float *input, float *out, size_t height, size_t width, size_t y_shift,
                     size_t x_shift, size_t count) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto y = (i / width % height + height - y_shift) % height;
    const auto x = (i % width + width - x_shift) % width;
    out[i]       = input[i / (height * width) * height * width + y * width + x];
  }
}

__global__ void add_at(float *output, const uint32_t *indices, const float *values, size_t rows,
                       size_t width, size_t count) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto row = indices[i / width];
    if (row < rows)
      atomicAdd(output + row * width + i % width, values[i]);
  }
}

__global__ void greater_than(const float *input, uint8_t *output, float value, size_t count) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = input[i] > value;
}

__global__ void round_to_u8(const float *input, uint8_t *output, size_t count) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = static_cast<uint8_t>(__fadd_rn(fminf(255.f, fmaxf(0.f, input[i])), 0.5f));
}

template <typename In, typename Out>
__global__ void cast_values(const In *input, Out *output, size_t count) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = static_cast<Out>(static_cast<float>(input[i]));
}

// Small dense solves on the unfused path. The CUDA workspace is private to the task.
__global__ void solve(float *a, float *rhs, float *out, int *info, size_t n, float tolerance) {
  *info = 0;
  for (size_t i = 0; i < n; ++i)
    out[i] = 0.0f;

  for (size_t column = 0; column < n; ++column) {
    size_t pivot = column;
    for (size_t row = column + 1; row < n; ++row)
      if (fabsf(a[row * n + column]) > fabsf(a[pivot * n + column]))
        pivot = row;
    const float value = a[pivot * n + column];
    if (value == 0.0f || fabsf(value) < tolerance) {
      *info = 1;
      return;
    }

    if (pivot != column) {
      for (size_t j = column; j < n; ++j) {
        const auto swap   = a[column * n + j];
        a[column * n + j] = a[pivot * n + j];
        a[pivot * n + j]  = swap;
      }
      const auto swap = rhs[column];
      rhs[column]     = rhs[pivot];
      rhs[pivot]      = swap;
    }
    for (size_t j = column; j < n; ++j)
      a[column * n + j] /= value;
    rhs[column] /= value;

    for (size_t row = column + 1; row < n; ++row) {
      const auto factor = a[row * n + column];
      for (size_t j = column; j < n; ++j)
        a[row * n + j] -= factor * a[column * n + j];
      rhs[row] -= factor * rhs[column];
    }
  }

  for (size_t row = n; row-- > 0;) {
    auto value = rhs[row];
    for (size_t j = row + 1; j < n; ++j)
      value -= a[row * n + j] * out[j];
    out[row] = value;
  }
}

using Literal = std::variant<std::vector<float>, std::vector<uint32_t>, std::vector<uint8_t>>;

class ArrayTask final : public core::ISyncTask {
public:
  ArrayTask(Operation operation, const Json &settings, const core::TDesc &output,
            cudaStream_t stream)
      : operation_(operation), stream_(stream), count_(output.num_elements()) {
    if (operation_ == Operation::Literal) {
      const auto &values = settings.at("values");
      if (output.dtype == DType::F32)
        literal_ = values.get<std::vector<float>>();
      else if (output.dtype == DType::U32)
        literal_ = values.get<std::vector<uint32_t>>();
      else
        literal_ = values.get<std::vector<uint8_t>>();
    } else if (operation_ == Operation::Take) {
      flatten_ = settings.contains("axis") && settings.at("axis").is_null();
    } else if (operation_ == Operation::SortFlattened && count_) {
      CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
          nullptr, sort_bytes_, static_cast<const float *>(nullptr), static_cast<float *>(nullptr),
          static_cast<int>(count_), 0, 32, stream_));
      scratch_ = curaii::make_unique_device_ptr<uint8_t>(std::max<size_t>(1, sort_bytes_), stream_);
    } else if (operation_ == Operation::Roll) {
      const auto normalize = [](int64_t amount, size_t size) {
        const auto modulus   = static_cast<int64_t>(size);
        const auto remainder = amount % modulus;
        return static_cast<size_t>(remainder < 0 ? remainder + modulus : remainder);
      };
      shift_y_ = normalize(settings.at("shift_y").get<int64_t>(), output.shape[1]);
      shift_x_ = normalize(settings.at("shift_x").get<int64_t>(), output.shape[2]);
    } else if (operation_ == Operation::Greater) {
      scalar_ = settings.at("value").get<float>();
    } else if (operation_ == Operation::Solve) {
      zero_on_singular_ = settings.value("zero_on_singular", false);
      scalar_           = settings.value("pivot_tolerance", 0.0f);
      matrix_           = curaii::make_unique_device_ptr<float>(count_ * count_, stream_);
      rhs_              = curaii::make_unique_device_ptr<float>(count_, stream_);
      info_             = curaii::make_unique_device_ptr<int>(1, stream_);
    }
  }

  bool supports_cuda_graph() const noexcept override {
    return operation_ != Operation::Literal &&
           (operation_ != Operation::Solve || zero_on_singular_);
  }

  void record_cuda_graph(core::CudaGraphCtx &ctx) override {
    std::atomic<bool> cancelled{false};
    core::SyncCtx     execution{ctx.inputs, ctx.outputs, &cancelled, nullptr, nullptr};
    (void)execute(execution);
  }

  core::OpResult execute(core::SyncCtx &ctx) override {
    if (count_ == 0)
      return core::OpResult::Ok;
    auto                  *output = ctx.outputs[0].data();
    const auto             input  = [&](size_t i) { return ctx.inputs[i].data(); };
    const auto            &shape  = ctx.outputs[0].desc.shape;
    constexpr unsigned int block  = 256;
    const auto             grid   = [](size_t count) {
      return static_cast<unsigned int>((count + block - 1) / block);
    };
    switch (operation_) {
    case Operation::Literal:
      std::visit(
          [&](const auto &values) {
            CUDA_CHECK(cudaMemcpyAsync(output, values.data(), values.size() * sizeof(values[0]),
                                       cudaMemcpyHostToDevice, stream_));
          },
          literal_);
      break;
    case Operation::Take: {
      const auto &desc    = ctx.inputs[0].desc;
      const auto  rows    = flatten_ ? desc.num_elements() : desc.shape[0];
      const auto  width   = desc.num_elements() / rows;
      const auto *indices = reinterpret_cast<const uint32_t *>(input(1));
      if (desc.dtype == DType::CF32)
        take<<<grid(count_), block, 0, stream_>>>(reinterpret_cast<const float2 *>(input(0)),
                                                  indices, reinterpret_cast<float2 *>(output), rows,
                                                  width, count_);
      else
        take<<<grid(count_), block, 0, stream_>>>(reinterpret_cast<const float *>(input(0)),
                                                  indices, reinterpret_cast<float *>(output), rows,
                                                  width, count_);
      break;
    }
    case Operation::TakeAlongAxis:
      take_along_axis<<<grid(count_), block, 0, stream_>>>(
          reinterpret_cast<const float *>(input(0)), reinterpret_cast<const uint32_t *>(input(1)),
          reinterpret_cast<float *>(output), ctx.inputs[0].desc.shape[1], shape[1], count_);
      break;
    case Operation::Roll:
      roll<<<grid(count_), block, 0, stream_>>>(reinterpret_cast<const float *>(input(0)),
                                                reinterpret_cast<float *>(output), shape[1],
                                                shape[2], shift_y_, shift_x_, count_);
      break;
    case Operation::AddAt: {
      const auto updates = ctx.inputs[2].desc.num_elements();
      CUDA_CHECK(cudaMemcpyAsync(output, input(0), count_ * sizeof(float), cudaMemcpyDeviceToDevice,
                                 stream_));
      if (updates)
        add_at<<<grid(updates), block, 0, stream_>>>(
            reinterpret_cast<float *>(output), reinterpret_cast<const uint32_t *>(input(1)),
            reinterpret_cast<const float *>(input(2)), shape[0], shape[1], updates);
      break;
    }
    case Operation::Greater:
      greater_than<<<grid(count_), block, 0, stream_>>>(reinterpret_cast<const float *>(input(0)),
                                                        reinterpret_cast<uint8_t *>(output),
                                                        scalar_, count_);
      break;
    case Operation::SortFlattened:
      CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
          scratch_.get(), sort_bytes_, reinterpret_cast<const float *>(input(0)),
          reinterpret_cast<float *>(output), static_cast<int>(count_), 0, 32, stream_));
      break;
    case Operation::RoundToU8:
      round_to_u8<<<grid(count_), block, 0, stream_>>>(reinterpret_cast<const float *>(input(0)),
                                                       reinterpret_cast<uint8_t *>(output), count_);
      break;
    case Operation::Cast:
      if (ctx.outputs[0].desc.dtype == DType::F32)
        cast_values<<<grid(count_), block, 0, stream_>>>(
            reinterpret_cast<const uint8_t *>(input(0)), reinterpret_cast<float *>(output), count_);
      else if (ctx.inputs[0].desc.dtype == DType::U8)
        cast_values<<<grid(count_), block, 0, stream_>>>(
            reinterpret_cast<const uint8_t *>(input(0)), reinterpret_cast<__half *>(output),
            count_);
      else
        cast_values<<<grid(count_), block, 0, stream_>>>(
            reinterpret_cast<const float *>(input(0)), reinterpret_cast<__half *>(output), count_);
      break;
    case Operation::Solve: {
      CUDA_CHECK(cudaMemcpyAsync(matrix_.get(), input(0), count_ * count_ * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(rhs_.get(), input(1), count_ * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream_));
      solve<<<1, 1, 0, stream_>>>(matrix_.get(), rhs_.get(), reinterpret_cast<float *>(output),
                                  info_.get(), count_, scalar_);
      if (!zero_on_singular_) {
        int status = 0;
        CUDA_CHECK(
            cudaMemcpyAsync(&status, info_.get(), sizeof(status), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (status)
          throw std::runtime_error("Solve: singular matrix");
      }
      break;
    }
    }
    CUDA_CHECK(cudaGetLastError());
    return core::OpResult::Ok;
  }

private:
  Operation                          operation_;
  cudaStream_t                       stream_;
  size_t                             count_, shift_y_ = 0, shift_x_ = 0;
  Literal                            literal_;
  bool                               flatten_    = false;
  size_t                             sort_bytes_ = 0;
  curaii::unique_device_ptr<uint8_t> scratch_;
  float                              scalar_           = 0.0f;
  bool                               zero_on_singular_ = false;
  curaii::unique_device_ptr<float>   matrix_, rhs_;
  curaii::unique_device_ptr<int>     info_;
};

} // namespace

core::InferResult ArrayOperationFactory::infer(std::span<const core::TDesc> inputs,
                                               const Json                  &settings) const {
  for (const auto &input : inputs)
    check(input.mem_loc == core::MemLoc::Device && utils::is_c_contiguous(input),
          "Array operation requires C-contiguous device inputs");
  const auto require = [&](size_t count) {
    check(inputs.size() == count, "Array operation has invalid input count");
  };
  auto shape = std::vector<size_t>{};
  auto dtype = DType::F32;
  switch (operation_) {
  case Operation::Literal: {
    require(0);
    shape = settings.at("shape").get<std::vector<size_t>>();
    dtype = settings.at("dtype").get<DType>();
    check(dtype == DType::F32 || dtype == DType::U8 || dtype == DType::U32,
          "ArrayLiteral: expected F32, U8 or U32");
    const auto &values = settings.at("values");
    check(values.is_array() &&
              values.size() == core::TDesc(shape, dtype, core::MemLoc::Device).num_elements(),
          "ArrayLiteral: value count does not match shape");
    break;
  }
  case Operation::Take:
    require(2);
    dtype = inputs[0].dtype;
    check((dtype == DType::F32 || dtype == DType::CF32) && inputs[0].rank() > 0 &&
              inputs[0].shape[0] > 0 && inputs[1].dtype == DType::U32,
          "Take: expected F32 or CF32 array and U32 indices");
    shape = inputs[1].shape;
    if (!settings.contains("axis") || !settings.at("axis").is_null())
      shape.insert(shape.end(), inputs[0].shape.begin() + 1, inputs[0].shape.end());
    else
      check(inputs[0].num_elements() > 0, "Take: cannot select from an empty flat array");
    break;
  case Operation::TakeAlongAxis:
    require(2);
    check(inputs[0].rank() == 2 && inputs[0].dtype == DType::F32 && inputs[1].rank() == 2 &&
              inputs[1].dtype == DType::U32 && inputs[0].shape[0] == inputs[1].shape[0],
          "TakeAlongAxis: expected F32 and U32 matrices with equal row counts");
    shape = inputs[1].shape;
    break;
  case Operation::Roll:
    require(1);
    check(inputs[0].rank() == 3 && inputs[0].dtype == DType::F32 && inputs[0].shape[1] > 0 &&
              inputs[0].shape[2] > 0,
          "Roll: expected an F32 stack of nonempty planes");
    (void)settings.at("shift_y").get<int64_t>();
    (void)settings.at("shift_x").get<int64_t>();
    shape = inputs[0].shape;
    break;
  case Operation::AddAt:
    require(3);
    check(inputs[0].rank() == 2 && inputs[0].dtype == DType::F32 && inputs[1].rank() == 1 &&
              inputs[1].dtype == DType::U32 && inputs[2].rank() == 2 &&
              inputs[2].dtype == DType::F32 && inputs[2].shape[0] == inputs[1].shape[0] &&
              inputs[2].shape[1] == inputs[0].shape[1],
          "AddAt: expected F32 matrices and one U32 row index per update");
    shape = inputs[0].shape;
    break;
  case Operation::Greater:
    require(1);
    check(inputs[0].dtype == DType::F32 && std::isfinite(settings.at("value").get<float>()),
          "Greater: expected F32 input and finite scalar");
    shape = inputs[0].shape;
    dtype = DType::U8;
    break;
  case Operation::SortFlattened:
    require(1);
    check(inputs[0].dtype == DType::F32 &&
              inputs[0].num_elements() <= std::numeric_limits<int>::max(),
          "SortFlattened: expected a contiguous F32 array with at most INT_MAX elements");
    shape = {inputs[0].num_elements()};
    break;
  case Operation::RoundToU8:
    require(1);
    check(inputs[0].dtype == DType::F32, "RoundToU8: expected F32 input");
    shape = inputs[0].shape;
    dtype = DType::U8;
    break;
  case Operation::Cast:
    require(1);
    dtype = settings.at("target").get<DType>();
    check((inputs[0].dtype == DType::U8 && (dtype == DType::F32 || dtype == DType::F16)) ||
              (inputs[0].dtype == DType::F32 && dtype == DType::F16),
          "Cast: supported conversions are U8 to F32 or F16, and F32 to F16");
    shape = inputs[0].shape;
    break;
  case Operation::Solve:
    require(2);
    check(inputs[0].rank() == 2 && inputs[0].dtype == DType::F32 && inputs[1].rank() == 1 &&
              inputs[1].dtype == DType::F32 && inputs[0].shape[0] == inputs[0].shape[1] &&
              inputs[0].shape[0] == inputs[1].shape[0],
          "Solve: expected a square F32 matrix and a matching F32 vector");
    check(std::isfinite(settings.value("pivot_tolerance", 0.0f)) &&
              settings.value("pivot_tolerance", 0.0f) >= 0.0f,
          "Solve: invalid pivot tolerance");
    shape = inputs[1].shape;
    break;
  }
  return {.input_descs   = {inputs.begin(), inputs.end()},
          .output_descs  = {core::TDesc(std::move(shape), dtype, core::MemLoc::Device)},
          .owned_inputs  = std::vector<bool>(inputs.size(), false),
          .owned_outputs = {false},
          .kind          = core::TaskKind::Sync,
          .constness     = operation_ == Operation::Literal ? core::ConstInferenceState::Constant
                                                            : core::ConstInferenceState::Undefined};
}

std::unique_ptr<core::ISyncTask>
ArrayOperationFactory::create(std::span<const core::TDesc> inputs, const Json &settings,
                              const core::SyncCreateCtx &ctx) const {
  const auto inferred = infer(inputs, settings);
  return std::make_unique<ArrayTask>(operation_, settings, inferred.output_descs[0], ctx.stream);
}

} // namespace holonp
