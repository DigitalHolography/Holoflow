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

#include "curaii/cuda.hh"
#include "holonp/argmin.hh"
#include "holonp/std.hh"
#include "holonp/sum.hh"
#include "holonp/var.hh"
#include "reduce/extrema.hh"
#include "reduce/statistics.hh"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace holonp {
namespace {

struct ReductionSettings {
  std::vector<int> axis;
  bool             keepdims = false;
};

void serialize_axes(nlohmann::json &j, const ReductionSettings &s) {
  j["keepdims"] = s.keepdims;
  if (s.axis.empty())
    j["axis"] = nullptr;
  else if (s.axis.size() == 1)
    j["axis"] = s.axis[0];
  else
    j["axis"] = s.axis;
}

void parse_axes(const nlohmann::json &j, ReductionSettings &s) {
  s.axis.clear();
  s.keepdims = j.value("keepdims", false);
  if (!j.contains("axis") || j["axis"].is_null())
    return;
  if (j["axis"].is_number_integer())
    s.axis = {j["axis"].get<int>()};
  else if (j["axis"].is_array())
    j.at("axis").get_to(s.axis);
  else
    throw std::invalid_argument("reduction axis must be an integer, array, or null");
}

template <class SettingsType>
holoflow::core::InferResult reduction_infer(std::span<const holoflow::core::TDesc> inputs,
                                            const nlohmann::json                  &json,
                                            holoflow::core::DType                  output_dtype) {
  if (inputs.size() != 1 || inputs[0].dtype != holoflow::core::DType::F32 ||
      inputs[0].mem_loc != holoflow::core::MemLoc::Device || inputs[0].num_elements() == 0)
    throw std::invalid_argument("reduction requires non-empty device F32 input");
  const auto settings = json.get<SettingsType>();
  const auto plan     = reduce::plan(inputs[0], settings.axis, settings.keepdims);
  const auto output_desc =
      utils::make_contiguous_desc(plan.shape, output_dtype, holoflow::core::MemLoc::Device);
  return {{inputs[0]}, {output_desc}, {}, {false}, {false}, holoflow::core::TaskKind::Sync};
}

} // namespace

void to_json(nlohmann::json &j, const SumSettings &s) { serialize_axes(j, {s.axis, s.keepdims}); }
void from_json(const nlohmann::json &j, SumSettings &s) {
  ReductionSettings settings;
  parse_axes(j, settings);
  s.axis     = std::move(settings.axis);
  s.keepdims = settings.keepdims;
}

holoflow::core::InferResult SumFactory::infer(std::span<const holoflow::core::TDesc> inputs,
                                              const nlohmann::json                  &json) const {
  return reduction_infer<SumSettings>(inputs, json, holoflow::core::DType::F32);
}
std::unique_ptr<holoflow::core::ISyncTask>
SumFactory::create(std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                   const holoflow::core::SyncCreateCtx &context) const {
  (void)infer(inputs, json);
  return reduce::make(reduce::Additive<float, false>{}, "Sum", inputs[0], json.get<SumSettings>(),
                      context.stream);
}
std::unique_ptr<holoflow::core::ISyncTask>
SumFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old,
                   std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                   const holoflow::core::SyncCreateCtx &context) const {
  return reduce::update<SumSettings>(*this, std::move(old), inputs, json, context, "Sum");
}

holoflow::core::InferResult StdFactory::infer(std::span<const holoflow::core::TDesc> inputs,
                                              const nlohmann::json                  &json) const {
  return reduction_infer<StdSettings>(inputs, json, holoflow::core::DType::F32);
}
std::unique_ptr<holoflow::core::ISyncTask>
StdFactory::create(std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                   const holoflow::core::SyncCreateCtx &context) const {
  (void)infer(inputs, json);
  return reduce::make(reduce::Moments<true>{}, "Std", inputs[0], json.get<StdSettings>(),
                      context.stream);
}
std::unique_ptr<holoflow::core::ISyncTask>
StdFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old,
                   std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                   const holoflow::core::SyncCreateCtx &context) const {
  return reduce::update<StdSettings>(*this, std::move(old), inputs, json, context, "Std");
}

holoflow::core::InferResult VarFactory::infer(std::span<const holoflow::core::TDesc> inputs,
                                              const nlohmann::json                  &json) const {
  return reduction_infer<VarSettings>(inputs, json, holoflow::core::DType::F32);
}
std::unique_ptr<holoflow::core::ISyncTask>
VarFactory::create(std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                   const holoflow::core::SyncCreateCtx &context) const {
  (void)infer(inputs, json);
  return reduce::make(reduce::Moments<false>{}, "Var", inputs[0], json.get<VarSettings>(),
                      context.stream);
}
std::unique_ptr<holoflow::core::ISyncTask>
VarFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old,
                   std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                   const holoflow::core::SyncCreateCtx &context) const {
  return reduce::update<VarSettings>(*this, std::move(old), inputs, json, context, "Var");
}

holoflow::core::InferResult ArgminFactory::infer(std::span<const holoflow::core::TDesc> inputs,
                                                 const nlohmann::json &json) const {
  return reduction_infer<ArgminSettings>(inputs, json, holoflow::core::DType::U16);
}
std::unique_ptr<holoflow::core::ISyncTask>
ArgminFactory::create(std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                      const holoflow::core::SyncCreateCtx &context) const {
  (void)infer(inputs, json);
  return reduce::make(reduce::Arg<float, uint16_t, true>{}, "Argmin", inputs[0],
                      json.get<ArgminSettings>(), context.stream);
}
std::unique_ptr<holoflow::core::ISyncTask>
ArgminFactory::update(std::unique_ptr<holoflow::core::ISyncTask> old,
                      std::span<const holoflow::core::TDesc> inputs, const nlohmann::json &json,
                      const holoflow::core::SyncCreateCtx &context) const {
  return reduce::update<ArgminSettings>(*this, std::move(old), inputs, json, context, "Argmin");
}

} // namespace holonp
