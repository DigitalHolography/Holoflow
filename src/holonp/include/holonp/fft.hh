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

#pragma once

#include <array>
#include <nlohmann/json.hpp>
#include <span>
#include <vector>

#include "holonp/cooperative.hh"

namespace holonp {

#ifndef HOLONP_FFT_NORM_DECLARED
#define HOLONP_FFT_NORM_DECLARED

enum class FftNorm {
  Backward,
  Forward,
  Ortho,
};

void to_json(nlohmann::json &j, FftNorm norm);
void from_json(const nlohmann::json &j, FftNorm &norm);

#endif

// -------------------------------------------------------------------------------------------------
// Settings
// -------------------------------------------------------------------------------------------------

struct FFTSettings {
  int                                axis    = -1;
  FftNorm                            norm    = FftNorm::Backward;
  bool                               inverse = false;
  bool                               power   = false;
  std::vector<std::array<size_t, 2>> power_bands;

  bool operator==(const FFTSettings &) const = default;
};

void to_json(nlohmann::json &j, const FFTSettings &s);
void from_json(const nlohmann::json &j, FFTSettings &s);

// -------------------------------------------------------------------------------------------------
// Factory
// -------------------------------------------------------------------------------------------------

/// Complex FFT along one axis. The input is CF32, or real F32/U8/U16 samples that a cuFFT load
/// callback reads as complex values (forward transform only).
class FFTFactory : public holoflow::core::ISyncTaskFactory, public fusion::Host {
public:
  Position    position() const override { return Position::First; }
  std::string decline(const fusion::ScalarChain &, const holoflow::core::TDesc &,
                      const nlohmann::json &, std::span<const int>) const override;
  std::unique_ptr<holoflow::core::ISyncTask>
  build(const fusion::ScalarChain &, const nlohmann::json &, std::span<const int>,
        const holoflow::core::SyncCreateCtx &) const override;

  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc> input_descs,
                                    const nlohmann::json &jsettings) const override;

  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
         const holoflow::core::SyncCreateCtx &ctx) const override;

  std::unique_ptr<holoflow::core::ISyncTask>
  update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
         std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
         const holoflow::core::SyncCreateCtx &ctx) const override;
};

class IFFTFactory : public holoflow::core::ISyncTaskFactory {
public:
  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc> input_descs,
                                    const nlohmann::json &jsettings) const override;

  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
         const holoflow::core::SyncCreateCtx &ctx) const override;

  std::unique_ptr<holoflow::core::ISyncTask>
  update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
         std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
         const holoflow::core::SyncCreateCtx &ctx) const override;
};

} // namespace holonp
