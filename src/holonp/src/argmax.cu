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

#include "holonp/argmax.hh"
#include "reduce/extrema.hh"

namespace holonp {
void to_json(nlohmann::json &j, const ArgmaxSettings &s) {
  j["keepdims"] = s.keepdims;
  if (s.wide_indices)
    j["wide_indices"] = true;
  if (s.axis.empty())
    j["axis"] = nullptr;
  else if (s.axis.size() == 1)
    j["axis"] = s.axis[0];
  else
    j["axis"] = s.axis;
}

void from_json(const nlohmann::json &j, ArgmaxSettings &s) {
  s.axis.clear();
  s.keepdims     = j.value("keepdims", false);
  s.wide_indices = j.value("wide_indices", false);

  const auto parse_axes = [&](const std::string &key) {
    if (!j.contains(key) || j[key].is_null())
      return;
    if (j[key].is_number_integer())
      s.axis = {j[key].get<int>()};
    else if (j[key].is_array())
      j[key].get_to(s.axis);
    else
      throw std::invalid_argument("ArgmaxSettings: axis must be int, array, or null");
  };

  parse_axes("axis");
  if (s.axis.empty())
    parse_axes("axes");
}

namespace {
inline void check(bool cond, const std::string &msg) {
  if (!cond)
    throw std::invalid_argument("Argmax: " + msg);
}
} // namespace
holoflow::core::InferResult ArgmaxFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                                 const nlohmann::json &jsettings) const {
  check(input_descs.size() == 1, "expected exactly 1 input");
  const auto &idesc    = input_descs[0];
  const auto  settings = jsettings.get<ArgmaxSettings>();

  check(idesc.mem_loc == holoflow::core::MemLoc::Device, "input must be on Device");

  const auto       geometry  = reduce::plan(idesc, settings.axis, settings.keepdims);
  const auto      &out_shape = geometry.shape;
  const auto       total_red = geometry.length;
  constexpr size_t max_u16   = static_cast<size_t>(std::numeric_limits<std::uint16_t>::max());
  check(total_red > 0, "reduction has zero elements");
  check(settings.wide_indices ? total_red - 1 <= std::numeric_limits<std::uint32_t>::max()
                              : total_red <= max_u16,
        "reduction size exceeds index range");
  check(out_shape.size() > 0, "output shape cannot be empty");

  // Use constructor to default to compact strides
  const auto dtype =
      settings.wide_indices ? holoflow::core::DType::U32 : holoflow::core::DType::U16;
  const auto odesc = utils::make_contiguous_desc(out_shape, dtype, idesc.mem_loc);

  return {.input_descs   = {idesc},
          .output_descs  = {odesc},
          .in_place      = {},
          .owned_inputs  = {false},
          .owned_outputs = {false},
          .kind          = holoflow::core::TaskKind::Sync};
}

std::unique_ptr<holoflow::core::ISyncTask>
ArgmaxFactory::create(std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                      const holoflow::core::SyncCreateCtx &ctx) const {
  (void)infer(inputs, json);
  const auto  settings = json.get<ArgmaxSettings>();
  const auto &desc     = inputs[0];
  auto        make     = [&]<class T>() -> std::unique_ptr<holoflow::core::ISyncTask> {
    if (settings.wide_indices)
      return reduce::make(reduce::Arg<T, uint32_t, false>{}, "Argmax", desc, settings, ctx.stream);
    return reduce::make(reduce::Arg<T, uint16_t, false>{}, "Argmax", desc, settings, ctx.stream);
  };
  switch (desc.dtype) {
  case holoflow::core::DType::U8:
    return make.template operator()<uint8_t>();
  case holoflow::core::DType::U16:
    return make.template operator()<uint16_t>();
  case holoflow::core::DType::F32:
    return make.template operator()<float>();
  case holoflow::core::DType::CF32:
    return make.template operator()<float2>();
  case holoflow::core::DType::U32:
    return make.template operator()<uint32_t>();
  default:
    throw std::invalid_argument("Argmax: unsupported input dtype");
  }
}

std::unique_ptr<holoflow::core::ISyncTask>
ArgmaxFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old,
                      std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                      const holoflow::core::SyncCreateCtx &ctx) const {
  return reduce::update<ArgmaxSettings>(*this, std::move(old), inputs, json, ctx, "Argmax");
}
} // namespace holonp
