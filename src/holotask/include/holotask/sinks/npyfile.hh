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

#include <cstddef>
#include <cstdio>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "holoflow/core/tasks.hh"

namespace npyfile {

struct Header {
  std::vector<std::size_t> shape;
  std::string              dtype;
};

class Writer {
public:
  explicit Writer(const std::string &path, const Header &header);
  ~Writer();

  Writer(const Writer &)            = delete;
  Writer &operator=(const Writer &) = delete;

  void write_frames(const void *data, std::size_t frame_count, std::size_t frame_byte_size);
  void close();

private:
  FILE *file_ = nullptr;
};

} // namespace npyfile

namespace holotask::sinks {

struct NpyfileSettings {
  std::string path;
  int         count;
  bool        use_buffer = true;

  bool operator==(const NpyfileSettings &) const = default;
};

void to_json(nlohmann::json &j, const NpyfileSettings &settings);
void from_json(const nlohmann::json &j, NpyfileSettings &settings);

class NpyfileFactory : public holoflow::core::ISyncTaskFactory {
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

} // namespace holotask::sinks
