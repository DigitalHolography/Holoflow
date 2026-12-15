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

#include "holoflow/core/tensor.hh"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

#include "bug.hh"

namespace holoflow::core {

size_t size_of(DType dtype) noexcept {
  switch (dtype) {
  case DType::U8:
    return 1;
  case DType::U16:
    return 2;
  case DType::U32:
    return 4;
  case DType::F32:
    return 4;
  case DType::CF32:
    return 8;
  case DType::F16:
    return 2;
  case DType::CF16:
    return 4;
  }

  HOLOFLOW_UNREACHABLE();
}

std::string_view to_string(DType dtype) noexcept {
  switch (dtype) {
  case DType::U8:
    return "U8";
  case DType::U16:
    return "U16";
  case DType::U32:
    return "U32";
  case DType::F32:
    return "F32";
  case DType::CF32:
    return "CF32";
  case DType::F16:
    return "F16";
  case DType::CF16:
    return "CF16";
  }

  HOLOFLOW_UNREACHABLE();
}

void to_json(nlohmann::json &j, DType dtype) { j = to_string(dtype); }

void from_json(const nlohmann::json &j, DType &dtype) {
  std::string_view s = j.get<std::string_view>();
  if (s == "U8") {
    dtype = DType::U8;
  } else if (s == "U16") {
    dtype = DType::U16;
  } else if (s == "U32") {
    dtype = DType::U32;
  } else if (s == "F32") {
    dtype = DType::F32;
  } else if (s == "CF32") {
    dtype = DType::CF32;
  } else if (s == "F16") {
    dtype = DType::F16;
  } else if (s == "CF16") {
    dtype = DType::CF16;
  } else {
    throw std::invalid_argument("invalid DType string");
  }
}

std::string_view to_string(MemLoc loc) noexcept {
  switch (loc) {
  case MemLoc::Host:
    return "Host";
  case MemLoc::Device:
    return "Device";
  }

  HOLOFLOW_UNREACHABLE();
}

void to_json(nlohmann::json &j, MemLoc loc) { j = to_string(loc); }

void from_json(const nlohmann::json &j, MemLoc &loc) {
  std::string_view s = j.get<std::string_view>();
  if (s == "Host") {
    loc = MemLoc::Host;
  } else if (s == "Device") {
    loc = MemLoc::Device;
  } else {
    throw std::invalid_argument("invalid MemLoc string");
  }
}

void to_json(nlohmann::json &j, const TDesc &desc) {
  j = nlohmann::json{
      {"shape", desc.shape},     {"dtype", desc.dtype},   {"mem_loc", desc.mem_loc},
      {"strides", desc.strides}, {"offset", desc.offset},
  };
}

void from_json(const nlohmann::json &j, TDesc &desc) {
  j.at("shape").get_to(desc.shape);
  j.at("dtype").get_to(desc.dtype);
  j.at("mem_loc").get_to(desc.mem_loc);
  for (const auto &s : j.at("strides"))
    if (!s.is_number_integer() || (s.is_number_unsigned() && s.get<uint64_t>() > PTRDIFF_MAX) ||
        (!s.is_number_unsigned() && !std::in_range<std::ptrdiff_t>(s.get<int64_t>())))
      throw std::invalid_argument("invalid byte stride");
  j.at("strides").get_to(desc.strides);
  if (j.contains("offset") && (!j.at("offset").is_number_integer() || j.at("offset") < 0))
    throw std::invalid_argument("invalid tensor offset");
  desc.offset = j.value("offset", size_t{0});
}

namespace {
TDesc::Strides make_default_strides(const std::vector<std::size_t> &shape, DType dtype) {
  TDesc::Strides strides(shape.size());

  std::size_t stride = size_of(dtype);
  for (std::size_t i = shape.size(); i-- > 0;) {
    strides[i] = static_cast<std::ptrdiff_t>(stride);
    if (i > 0) {
      if (stride && shape[i] > PTRDIFF_MAX / stride)
        throw std::overflow_error("default stride overflow");
      stride *= shape[i];
    }
  }

  return strides;
}
} // namespace

TDesc::TDesc(std::vector<size_t> shape, DType dtype, MemLoc mem_loc)
    : shape(std::move(shape)), dtype(dtype), mem_loc(mem_loc),
      strides(make_default_strides(this->shape, this->dtype)), offset(0) {}

TDesc::TDesc(std::vector<size_t> shape, DType dtype, MemLoc mem_loc, Strides strides)
    : shape(std::move(shape)), dtype(dtype), mem_loc(mem_loc), strides(std::move(strides)),
      offset(0) {}

TDesc::TDesc(std::vector<size_t> shape, DType dtype, MemLoc mem_loc, size_t offset)
    : shape(std::move(shape)), dtype(dtype), mem_loc(mem_loc),
      strides(make_default_strides(this->shape, this->dtype)), offset(offset) {}

TDesc::TDesc(std::vector<size_t> shape, DType dtype, MemLoc mem_loc, Strides strides, size_t offset)
    : shape(std::move(shape)), dtype(dtype), mem_loc(mem_loc), strides(std::move(strides)),
      offset(offset) {}

size_t TDesc::rank() const noexcept { return shape.size(); }

size_t TDesc::num_elements() const {
  constexpr size_t max = std::numeric_limits<size_t>::max();
  size_t           n   = 1;
  for (auto d : shape) {
    if (d == 0)
      return 0;
    if (n > max / d) {
      throw std::overflow_error("num_elements overflow");
    }
    n *= d;
  }
  return n;
}

bool TDesc::has_negative_strides() const noexcept {
  return std::any_of(strides.begin(), strides.end(), [](auto s) { return s < 0; });
}

size_t TDesc::logical_bytes() const {
  const size_t count = num_elements(), item = size_of(dtype);
  if (count && item > SIZE_MAX / count)
    throw std::overflow_error("logical byte count overflow");
  return count * item;
}

size_t TDesc::storage_end() const {
  if (shape.empty() && strides.empty())
    return 0;
  if (!shape.empty() && strides.size() != rank())
    throw std::invalid_argument("invalid tensor stride count");
  if (num_elements() == 0)
    return 0;
  size_t lo = offset, hi = offset;
  for (size_t i = 0; i < rank(); ++i) {
    const auto s = strides[i];
    // Unsigned magnitude also represents |PTRDIFF_MIN|.
    const size_t magnitude = s < 0 ? 0 - size_t(s) : size_t(s);
    if (magnitude && shape[i] - 1 > PTRDIFF_MAX / magnitude)
      throw std::overflow_error("tensor displacement overflow");
    const auto delta = (shape[i] - 1) * magnitude;
    if (s < 0) {
      if (delta > lo)
        throw std::invalid_argument("tensor view precedes storage");
      lo -= delta;
    } else {
      if (delta > SIZE_MAX - hi)
        throw std::overflow_error("tensor view overflow");
      hi += delta;
    }
  }
  if (hi > PTRDIFF_MAX - size_of(dtype))
    throw std::overflow_error("tensor byte range overflow");
  return hi + size_of(dtype);
}

size_t TDesc::num_bytes() const {
  if (has_negative_strides())
    return logical_bytes();
  if (shape.empty())
    return strides.empty() ? 0 : size_t(strides[0]);
  const auto stride = size_t(strides.at(0));
  if (stride && shape[0] > SIZE_MAX / stride)
    throw std::overflow_error("padded byte count overflow");
  return stride * shape[0];
}

std::byte *TView::data() {
  HOLOFLOW_CHECK(storage != nullptr, "TView has null storage");
  HOLOFLOW_CHECK(storage->ptr != nullptr, "TView has null data pointer");
  return storage->ptr + desc.offset;
}

bool TView::is_nullptr() { return storage == nullptr || storage->ptr == nullptr; }

Tensor::Tensor(const TDesc &desc) : desc_(desc), data_(nullptr) {
  const auto bytes = std::max(desc_.num_bytes(), desc_.storage_end());
  switch (desc_.mem_loc) {
  case MemLoc::Host:
    h_data_ = curaii::make_unique_host_ptr<std::byte>(bytes);
    data_   = h_data_.get();
    break;
  case MemLoc::Device:
    d_data_ = curaii::make_unique_device_ptr<std::byte>(bytes);
    data_   = d_data_.get();
    break;
  }

  storage_ = std::make_unique<Storage>(Storage{desc_.mem_loc, bytes, data_});
}

void *Tensor::data() noexcept { return data_; }

const void *Tensor::data() const noexcept { return data_; }

const TDesc &Tensor::desc() const noexcept { return desc_; }

TView Tensor::view() noexcept { return {desc_, storage_.get()}; }

} // namespace holoflow::core
