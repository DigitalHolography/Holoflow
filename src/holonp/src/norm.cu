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

#include "holonp/norm.hh"
#include "reduce/statistics.hh"

namespace holonp {
namespace {
void serialize_axes(nlohmann::json &j, const NormSettings &s) {
  if (s.axis.empty())
    j["axis"] = nullptr;
  else if (s.axis.size() == 1)
    j["axis"] = s.axis[0];
  else
    j["axis"] = s.axis;
  j["keepdims"] = s.keepdims;
  if (std::isinf(s.ord))
    j["ord"] = s.ord > 0 ? "inf" : "-inf";
  else
    j["ord"] = s.ord;
}

void parse_settings(const nlohmann::json &j, NormSettings &s) {
  s.axis.clear();
  s.keepdims = j.value("keepdims", false);
  s.ord      = 2.0;
  if (j.contains("ord")) {
    if (j.at("ord").is_string()) {
      const auto ord = j.at("ord").get<std::string>();
      if (ord == "inf" || ord == "+inf")
        s.ord = std::numeric_limits<double>::infinity();
      else if (ord == "-inf")
        s.ord = -std::numeric_limits<double>::infinity();
      else
        throw std::invalid_argument("Norm: unsupported ord");
    } else {
      s.ord = j.at("ord").get<double>();
    }
  }
  if (!j.contains("axis") || j.at("axis").is_null())
    return;
  if (j.at("axis").is_number_integer())
    s.axis = {j.at("axis").get<int>()};
  else if (j.at("axis").is_array())
    j.at("axis").get_to(s.axis);
  else
    throw std::invalid_argument("Norm: axis must be an integer, array, or null");
}

inline void check(bool cond, const std::string &msg) {
  if (!cond)
    throw std::invalid_argument("Norm: " + msg);
}

} // namespace
void to_json(nlohmann::json &j, const NormSettings &s) { serialize_axes(j, s); }
void from_json(const nlohmann::json &j, NormSettings &s) { parse_settings(j, s); }

holoflow::core::InferResult NormFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                               const nlohmann::json &jsettings) const {
  check(input_descs.size() == 1, "expected exactly 1 input");
  const auto &idesc = input_descs[0];
  check(idesc.mem_loc == holoflow::core::MemLoc::Device, "only Device tensors are supported");
  check(idesc.dtype == holoflow::core::DType::F32 || idesc.dtype == holoflow::core::DType::CF32,
        "supported dtypes are F32 and CF32");
  check(idesc.num_elements() > 0, "input tensor has zero elements");
  const auto settings = jsettings.get<NormSettings>();
  check(settings.ord == 0.0 || settings.ord == 1.0 || settings.ord == 2.0 ||
            std::isinf(settings.ord) || settings.ord > 0.0,
        "ord must be nonnegative, positive infinity, or negative infinity");
  const auto plan  = reduce::plan(idesc, settings.axis, settings.keepdims);
  const auto odesc = utils::make_contiguous_desc(plan.shape, holoflow::core::DType::F32,
                                                 holoflow::core::MemLoc::Device);
  return {.input_descs   = {idesc},
          .output_descs  = {odesc},
          .in_place      = {},
          .owned_inputs  = {false},
          .owned_outputs = {false},
          .kind          = holoflow::core::TaskKind::Sync};
}

std::unique_ptr<holoflow::core::ISyncTask>
NormFactory::create(std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                    const holoflow::core::SyncCreateCtx &ctx) const {
  (void)infer(inputs, json);
  const auto  settings = json.get<NormSettings>();
  const auto &desc     = inputs[0];
  auto        make     = [&]<class T>() -> std::unique_ptr<holoflow::core::ISyncTask> {
    return reduce::make(reduce::NormPolicy<T>{settings.ord}, "Norm", desc, settings, ctx.stream);
  };
  switch (desc.dtype) {
  case holoflow::core::DType::F32:
    return make.template operator()<float>();
  case holoflow::core::DType::CF32:
    return make.template operator()<float2>();
  default:
    throw std::invalid_argument("Norm: unsupported input dtype");
  }
}

std::unique_ptr<holoflow::core::ISyncTask>
NormFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old,
                    std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                    const holoflow::core::SyncCreateCtx &ctx) const {
  return reduce::update<NormSettings>(*this, std::move(old), inputs, json, ctx, "Norm");
}
} // namespace holonp
