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

#include "holonp/max.hh"
#include "reduce/extrema.hh"

namespace holonp {
void to_json(nlohmann::json &j, const MaxSettings &s) {
  j["keepdims"] = s.keepdims;
  if (s.axis.empty())
    j["axis"] = nullptr;
  else if (s.axis.size() == 1)
    j["axis"] = s.axis[0];
  else
    j["axis"] = s.axis;
}

void from_json(const nlohmann::json &j, MaxSettings &s) {
  s.axis.clear();
  s.keepdims = j.value("keepdims", false);

  const auto parse_axes = [&](const std::string &key) {
    if (!j.contains(key) || j[key].is_null())
      return;
    if (j[key].is_number_integer())
      s.axis = {j[key].get<int>()};
    else if (j[key].is_array())
      j[key].get_to(s.axis);
    else
      throw std::invalid_argument("MaxSettings: axis must be int, array, or null");
  };

  parse_axes("axis");
  if (s.axis.empty())
    parse_axes("axes");
}

namespace {
inline void check(bool cond, const std::string &msg) {
  if (!cond)
    throw std::invalid_argument("Max: " + msg);
}
} // namespace
holoflow::core::InferResult MaxFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                              const nlohmann::json &jsettings) const {
  check(input_descs.size() == 1, "expected exactly 1 input");
  const auto &idesc    = input_descs[0];
  const auto  settings = jsettings.get<MaxSettings>();

  check(idesc.mem_loc == holoflow::core::MemLoc::Device, "input must be on Device");

  const auto  geometry  = reduce::plan(idesc, settings.axis, settings.keepdims);
  const auto &out_shape = geometry.shape;
  const auto  odesc     = utils::make_contiguous_desc(out_shape, idesc.dtype, idesc.mem_loc);

  return {.input_descs   = {idesc},
          .output_descs  = {odesc},
          .in_place      = {},
          .owned_inputs  = {false},
          .owned_outputs = {false},
          .kind          = holoflow::core::TaskKind::Sync};
}

std::unique_ptr<holoflow::core::ISyncTask>
MaxFactory::create(std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                   const holoflow::core::SyncCreateCtx &ctx) const {
  (void)infer(inputs, json);
  const auto  settings = json.get<MaxSettings>();
  const auto &desc     = inputs[0];
  auto        make     = [&]<class T>() -> std::unique_ptr<holoflow::core::ISyncTask> {
    return reduce::make(reduce::Extreme<T, false>{}, "Max", desc, settings, ctx.stream);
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
  default:
    throw std::invalid_argument("Max: unsupported input dtype");
  }
}

std::unique_ptr<holoflow::core::ISyncTask>
MaxFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old,
                   std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                   const holoflow::core::SyncCreateCtx &ctx) const {
  return reduce::update<MaxSettings>(*this, std::move(old), inputs, json, ctx, "Max");
}
} // namespace holonp
