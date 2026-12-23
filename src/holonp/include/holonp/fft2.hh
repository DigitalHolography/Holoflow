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

#include <nlohmann/json.hpp>
#include <span>
#include <string>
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

struct FFT2Settings {
  std::vector<int> axes;
  FftNorm          norm    = FftNorm::Backward;
  bool             inverse = false;
  std::string      projection;
  std::string      load;

  bool operator==(const FFT2Settings &) const = default;
};

void to_json(nlohmann::json &j, const FFT2Settings &s);
void from_json(const nlohmann::json &j, FFT2Settings &s);

// -------------------------------------------------------------------------------------------------
// Factory
// -------------------------------------------------------------------------------------------------

class FFT2Factory : public holoflow::core::ISyncTaskFactory, public fusion::Host {
public:
  // The registration supplies the default when the graph omits allow_atomic_sum.
  enum class AtomicSum { OptIn, Automatic };
  FFT2Factory() = default;
  explicit FFT2Factory(AtomicSum policy) : atomic_sum_(policy) {}

  Position    position() const override { return Position::Both; }
  bool supports_reduction_epilogue() const override { return true; }
  std::string decline(const fusion::ScalarChain &, const holoflow::core::TDesc &,
                      const nlohmann::json &, std::span<const int>) const override;
  std::unique_ptr<holoflow::core::ISyncTask>
            build(const fusion::ScalarChain &, const nlohmann::json &, std::span<const int>,
                  const holoflow::core::SyncCreateCtx &) const override;
  FftFusion fft_fusion() const noexcept override { return {FftFusionRole::Transform, ""}; }

  holoflow::core::InferResult infer(std::span<const holoflow::core::TDesc> input_descs,
                                    const nlohmann::json &jsettings) const override;

  std::unique_ptr<holoflow::core::ISyncTask>
  create(std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
         const holoflow::core::SyncCreateCtx &ctx) const override;

  std::unique_ptr<holoflow::core::ISyncTask>
  update(std::unique_ptr<holoflow::core::ISyncTask> old_task,
         std::span<const holoflow::core::TDesc> input_descs, const nlohmann::json &jsettings,
         const holoflow::core::SyncCreateCtx &ctx) const override;

private:
  AtomicSum atomic_sum_ = AtomicSum::OptIn;
};

namespace fusion {
std::unique_ptr<Host> make_array_fft2_host();
}

class IFFT2Factory : public holoflow::core::ISyncTaskFactory {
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
