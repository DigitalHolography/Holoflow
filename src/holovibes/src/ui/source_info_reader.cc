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

#include "ui/source_info_reader.hh"

#include "holofile/holofile.hh"
#include "pipeline/camera_frame.hh"

#include <cstdint>
#include <format>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace holovibes::ui {
namespace {

constexpr int kMono8BitsPerPixel = 8;

const char *camera_config_key(const QString &type) {
  if (type == QStringLiteral("Ametek S710 Euresys Coaxlink Octo"))
    return "s710";
  if (type == QStringLiteral("Ametek S711 Euresys Coaxlink QSFP+"))
    return "s711";
  if (type == QStringLiteral("Ametek S991 Euresys Coaxlink QSFP+"))
    return "s991";
  throw std::invalid_argument("Unknown camera type: " + type.toStdString());
}

} // namespace

SourceInfo read_holofile_source_info(const std::filesystem::path &path) {
  const auto     header        = holofile::Reader(path.string()).header();
  constexpr auto max_dimension = static_cast<uint32_t>(std::numeric_limits<int>::max());
  if (header.frame_width > max_dimension || header.frame_height > max_dimension ||
      header.frame_count > max_dimension) {
    throw std::runtime_error("Holofile dimensions exceed supported range");
  }
  SourceInfo info{static_cast<int>(header.frame_width), static_cast<int>(header.frame_height),
                  static_cast<int>(header.frame_count)};
  info.bits_per_pixel = header.bits_per_pixel;
  return info;
}

SourceInfo read_camera_source_info(const std::filesystem::path &path, const QString &camera_type) {
  std::ifstream file(path);
  if (!file.is_open())
    throw std::runtime_error(std::format("Could not open camera config file: {}", path.string()));

  const auto  config = nlohmann::json::parse(file);
  const auto &camera = config.at(camera_config_key(camera_type));
  SourceInfo  info{camera.at("Width").get<int>(), pipeline::camera_frame_height(camera)};
  info.camera_batch_size = camera.value("BufferPartCount", 1);
  info.bits_per_pixel    = camera.value("PixelFormat", std::string("Mono8")) == "Mono8"
                               ? kMono8BitsPerPixel
                               : kDefaultSourceBitsPerPixel;
  if (info.width <= 0 || info.height <= 0 || info.camera_batch_size <= 0)
    throw std::runtime_error("Invalid camera config dimensions or buffer count");
  return info;
}

SourceInfo SourceInfoCache::holofile(const std::filesystem::path &path) {
  const auto modified = std::filesystem::last_write_time(path);
  if (!holofile_ || holofile_->path != path || holofile_->modified != modified)
    holofile_ = Entry{path, modified, {}, read_holofile_source_info(path)};
  return holofile_->info;
}

SourceInfo SourceInfoCache::camera(const std::filesystem::path &path, const QString &camera_type) {
  const auto modified = std::filesystem::last_write_time(path);
  if (!camera_ || camera_->path != path || camera_->modified != modified ||
      camera_->camera_type != camera_type)
    camera_ = Entry{path, modified, camera_type, read_camera_source_info(path, camera_type)};
  return camera_->info;
}

} // namespace holovibes::ui
