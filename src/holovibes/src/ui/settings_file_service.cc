// Copyright 2025 Digital Holography Foundation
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

#include "ui/settings_file_service.hh"

#include "settings_loader.hh"

#include <QFile>
#include <QSaveFile>
#include <stdexcept>

namespace holovibes::ui {
namespace {

constexpr int kSettingsFileVersion = 1;

QString optional_text(const nlohmann::json &options, const char *key) {
  if (!options.contains(key))
    return {};
  const auto &value = options.at(key);
  if (!value.is_string())
    throw std::runtime_error(std::string("Invalid ") + key + " in Holoflow settings file");
  return QString::fromStdString(value.get<std::string>());
}

} // namespace

QByteArray serialize_settings_file(const SettingsFileData &data) {
  auto  json    = pipeline::settings_to_old_json(data.processing);
  auto &options = json["holoflow_settings_file"];
  options       = {{"version", kSettingsFileVersion},
                   {"image_mode", data.image_mode.toStdString()},
                   {"view_image_type", data.view_image_type.toStdString()},
                   {"export_image_type", data.export_image_type.toStdString()},
                   {"recording_format", data.processing.recording_format},
                   {"recording_codec", data.processing.recording_codec},
                   {"recording_resize_algorithm", data.processing.recording_resize_algorithm},
                   {"load_method", data.load_method.toStdString()}};
  if (data.mode)
    options["mode"] = mode_file_id(*data.mode).toStdString();
  if (data.ui_settings)
    options["ui_settings"] = serialize_settings_file_ui_state(*data.ui_settings);
  return QByteArray::fromStdString(json.dump(2));
}

SettingsFileData parse_settings_file(const QByteArray         &contents,
                                     const pipeline::Settings &defaults) {
  const auto json = nlohmann::json::parse(contents.toStdString());
  if (!json.is_object() || !json.contains("compute_settings") ||
      !json.at("compute_settings").is_object()) {
    throw std::runtime_error("Invalid Holoflow settings file");
  }
  const auto &options = json.value("holoflow_settings_file", nlohmann::json::object());
  if (!options.is_object() ||
      (options.contains("version") && options.at("version") != kSettingsFileVersion)) {
    throw std::runtime_error("Unsupported Holoflow settings file version");
  }

  SettingsFileData result;
  if (options.contains("mode")) {
    const auto id = optional_text(options, "mode");
    result.mode   = mode_from_file_id(id);
    if (!result.mode)
      throw std::runtime_error("Unknown mode in Holoflow settings file");
  }
  if (options.contains("ui_settings"))
    result.ui_settings = parse_settings_file_ui_state(options.at("ui_settings"));

  result.processing           = pipeline::old_json_to_settings(json, defaults);
  const auto recording_format = optional_text(options, "recording_format");
  const auto recording_codec  = optional_text(options, "recording_codec");
  const auto resize_algorithm = optional_text(options, "recording_resize_algorithm");
  if (!recording_format.isEmpty())
    result.processing.recording_format = recording_format.toStdString();
  if (!recording_codec.isEmpty())
    result.processing.recording_codec = recording_codec.toStdString();
  if (!resize_algorithm.isEmpty())
    result.processing.recording_resize_algorithm = resize_algorithm.toStdString();
  result.image_mode        = optional_text(options, "image_mode");
  result.view_image_type   = optional_text(options, "view_image_type");
  result.export_image_type = optional_text(options, "export_image_type");
  result.load_method       = optional_text(options, "load_method");
  return result;
}

SettingsFileData load_settings_file(const QString &path, const pipeline::Settings &defaults) {
  QFile file(path);
  if (!file.open(QIODevice::ReadOnly))
    throw std::runtime_error(file.errorString().toStdString());
  return parse_settings_file(file.readAll(), defaults);
}

void retain_session_paths(SettingsFileData &data, const pipeline::Settings &current) {
  data.processing.import_source      = current.import_source;
  data.processing.load_path          = current.load_path;
  data.processing.camera_config_path = current.camera_config_path;
  data.processing.recording_path     = current.recording_path;
  if (data.ui_settings) {
    data.ui_settings->remove(QStringLiteral("import/camera_mode"));
    data.ui_settings->remove(QStringLiteral("import/camera_type"));
  }
}

void write_settings_file(const QString &path, const SettingsFileData &data) {
  const QByteArray contents = serialize_settings_file(data);
  QSaveFile        file(path);
  if (!file.open(QIODevice::WriteOnly) || file.write(contents) != contents.size() ||
      !file.commit()) {
    throw std::runtime_error(file.errorString().toStdString());
  }
}

} // namespace holovibes::ui
