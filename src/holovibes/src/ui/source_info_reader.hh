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

#include <QString>
#include <filesystem>
#include <optional>

namespace holovibes::ui {

inline constexpr int kDefaultSourceBitsPerPixel = 16;

struct SourceInfo {
  int width;
  int height;
  int frame_count       = 0;
  int camera_batch_size = 1;
  int bits_per_pixel    = kDefaultSourceBitsPerPixel;
};

SourceInfo read_holofile_source_info(const std::filesystem::path &path);
SourceInfo read_camera_source_info(const std::filesystem::path &path, const QString &camera_type);

class SourceInfoCache {
public:
  SourceInfo holofile(const std::filesystem::path &path);
  SourceInfo camera(const std::filesystem::path &path, const QString &camera_type);

private:
  struct Entry {
    std::filesystem::path           path;
    std::filesystem::file_time_type modified;
    QString                         camera_type;
    SourceInfo                      info;
  };

  std::optional<Entry> holofile_;
  std::optional<Entry> camera_;
};

} // namespace holovibes::ui
