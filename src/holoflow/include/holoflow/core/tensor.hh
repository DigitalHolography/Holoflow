// Copyright 2025 Digital Holography Foundation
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

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <string_view>
#include <vector>

#include "curaii/cuda.hh"

namespace holoflow::core {

/// Supported tensor element types.
enum class DType : uint8_t {
  U8,   ///< Unsigned 8-bit integer
  U16,  ///< Unsigned 16-bit integer
  F32,  ///< 32-bit float
  CF32, ///< 32-bit complex float
  F16,  ///< IEEE binary16 float
  CF16, ///< Interleaved IEEE binary16 real and imaginary components
  U32,  ///< Unsigned 32-bit integer
};

/// Returns the size in bytes of a given DType.
[[nodiscard]] size_t size_of(DType dtype) noexcept;

/// Returns a human-readable name for the DType.
[[nodiscard]] std::string_view to_string(DType dtype) noexcept;

void to_json(nlohmann::json &j, DType dtype);
void from_json(const nlohmann::json &j, DType &dtype);

/// Where memory lives: host (CPU) or device (GPU).
enum class MemLoc : uint8_t {
  Host,   ///< CPU-accessible memory
  Device, ///< GPU device memory
};

/// Returns a human-readable name for the MemLoc.
[[nodiscard]] std::string_view to_string(MemLoc loc) noexcept;

void to_json(nlohmann::json &j, MemLoc loc);
void from_json(const nlohmann::json &j, MemLoc &loc);

struct Storage {
  MemLoc     mem_loc; ///< Memory location
  size_t     bytes;   ///< Size in bytes
  std::byte *ptr;     ///< Pointer to memory
};

/// Describes a multi-dimensional array (tensor).
struct TDesc {
  using Strides = std::vector<std::ptrdiff_t>;
  std::vector<size_t> shape;      ///< The shape of the tensor (dimensions)
  DType               dtype;      ///< The data type of the tensor elements
  MemLoc              mem_loc;    ///< The memory location of the tensor
  Strides             strides;    ///< Signed byte displacement per axis
  size_t              offset = 0; ///< First logical element relative to the storage base

  TDesc() = default;
  TDesc(std::vector<size_t> shape, DType dtype, MemLoc mem_loc);
  TDesc(std::vector<size_t> shape, DType dtype, MemLoc mem_loc, Strides strides);
  TDesc(std::vector<size_t> shape, DType dtype, MemLoc mem_loc, size_t offset);
  TDesc(std::vector<size_t> shape, DType dtype, MemLoc mem_loc, Strides strides,
        size_t offset);

  /// Returns the rank (number of dimensions) of the tensor.
  size_t rank() const noexcept;

  /// Returns the total number of elements in the tensor.
  size_t num_elements() const;

  bool has_negative_strides() const noexcept;

  /// Bytes occupied by the logical elements, excluding padding.
  size_t logical_bytes() const;

  /// Checked exclusive upper bound from storage base. Rejects underflow.
  size_t storage_end() const;

  /// Legacy padded byte count for forward layouts, logical count for reversed views.
  size_t num_bytes() const;
};

void to_json(nlohmann::json &j, const TDesc &desc);
void from_json(const nlohmann::json &j, TDesc &desc);

/// A non-owning view into tensor data.
struct TView {
  TDesc    desc    = {};      ///< Description of the tensor
  Storage *storage = nullptr; ///< Reference to the underlying storage

  std::byte *data();
  bool       is_nullptr();
};

/// A multi-dimensional array (tensor) holding data in either host or device
/// memory.
class Tensor {
public:
  /// Constructs a Tensor with the given descriptor. Allocates memory
  /// according to the descriptor's memory location.
  explicit Tensor(const TDesc &desc);

  /// Returns a mutable pointer to the tensor data.
  [[nodiscard]] void *data() noexcept;

  /// Returns a constant pointer to the tensor data.
  [[nodiscard]] const void *data() const noexcept;

  /// Returns the tensor descriptor.
  [[nodiscard]] const TDesc &desc() const noexcept;

  /// Returns a non-owning mutable view into the tensor data.
  [[nodiscard]] TView view() noexcept;

private:
  using HData = curaii::unique_host_ptr<std::byte>;
  using DData = curaii::unique_device_ptr<std::byte>;

  TDesc                    desc_;    /// Descriptor of the tensor
  HData                    h_data_;  ///< Host memory (if applicable)
  DData                    d_data_;  ///< Device memory (if applicable)
  std::byte               *data_;    ///< Raw pointer to the tensor data
  std::unique_ptr<Storage> storage_; ///< Underlying storage information
};

} // namespace holoflow::core
