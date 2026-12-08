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

#include "holonp/mean.hh"
#include "reduce/statistics.hh"

namespace holonp {
void to_json(nlohmann::json &j, const MeanSettings &s) {
  j = nlohmann::json{{"keepdims", s.keepdims}};
  if (s.axis.empty()) {
    j["axis"] = nullptr;
  } else if (s.axis.size() == 1) {
    j["axis"] = s.axis[0];
  } else {
    j["axis"] = s.axis;
  }
}

void from_json(const nlohmann::json &j, MeanSettings &s) {
  s.axis.clear();
  if (j.contains("axis")) {
    const auto &ja = j.at("axis");
    if (ja.is_null()) {
      s.axis.clear();
    } else if (ja.is_number_integer()) {
      s.axis = {ja.get<int>()};
    } else if (ja.is_array()) {
      ja.get_to(s.axis);
    } else {
      throw std::invalid_argument("MeanSettings: axis must be int, array, or null");
    }
  } else if (j.contains("axes")) {
    const auto &ja = j.at("axes");
    if (ja.is_null()) {
      s.axis.clear();
    } else if (ja.is_number_integer()) {
      s.axis = {ja.get<int>()};
    } else if (ja.is_array()) {
      ja.get_to(s.axis);
    } else {
      throw std::invalid_argument("MeanSettings: axes must be int, array, or null");
    }
  }

  if (j.contains("keepdims")) {
    j.at("keepdims").get_to(s.keepdims);
  } else {
    s.keepdims = false;
  }
}

namespace {
inline void check(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::invalid_argument("Mean: " + msg);
  }
}
} // namespace
holoflow::core::InferResult MeanFactory::infer(std::span<const holoflow::core::TDesc> input_descs,
                                               const nlohmann::json &jsettings) const {
  const auto settings = jsettings.get<MeanSettings>();

  check(input_descs.size() == 1, "expected exactly 1 input");
  const auto &idesc = input_descs[0];

  check(idesc.mem_loc == holoflow::core::MemLoc::Device, "only Device tensors are supported");
  check(utils::is_c_contiguous(idesc), "input must be C-contiguous");
  check(idesc.dtype == holoflow::core::DType::U8 || idesc.dtype == holoflow::core::DType::U16 ||
            idesc.dtype == holoflow::core::DType::F32 ||
            idesc.dtype == holoflow::core::DType::CF32 ||
            idesc.dtype == holoflow::core::DType::F16 || idesc.dtype == holoflow::core::DType::CF16,
        "unsupported input dtype");

  check(idesc.rank() <= 16, "input ndim too large");
  const auto plan = reduce::plan(idesc, settings.axis, settings.keepdims);
  check(plan.length && plan.outputs, "input tensor has zero elements");

  auto odtype =
      (idesc.dtype == holoflow::core::DType::CF32 || idesc.dtype == holoflow::core::DType::CF16)
          ? holoflow::core::DType::CF32
          : holoflow::core::DType::F32;
  const auto odesc = utils::make_contiguous_desc(plan.shape, odtype, idesc.mem_loc);

  return holoflow::core::InferResult{
      .input_descs   = {idesc},
      .output_descs  = {odesc},
      .in_place      = {},
      .owned_inputs  = {false},
      .owned_outputs = {false},
      .kind          = holoflow::core::TaskKind::Sync,
  };
}

std::unique_ptr<holoflow::core::ISyncTask>
MeanFactory::create(std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                    const holoflow::core::SyncCreateCtx &ctx) const {
  (void)infer(inputs, json);
  const auto  settings = json.get<MeanSettings>();
  const auto &desc     = inputs[0];
  auto        make     = [&]<class T>() -> std::unique_ptr<holoflow::core::ISyncTask> {
    return reduce::make(reduce::Additive<T, true>{}, "Mean", desc, settings, ctx.stream);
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
  case holoflow::core::DType::F16:
    return make.template operator()<__half>();
  case holoflow::core::DType::CF16:
    return make.template operator()<__half2>();
  default:
    throw std::invalid_argument("Mean: unsupported input dtype");
  }
}

std::unique_ptr<holoflow::core::ISyncTask>
MeanFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old,
                    std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                    const holoflow::core::SyncCreateCtx &ctx) const {
  return reduce::update<MeanSettings>(*this, std::move(old), inputs, json, ctx, "Mean");
}
} // namespace holonp
