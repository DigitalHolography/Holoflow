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

#include "ui/settings_file_ui_state.hh"
#include "ui/settings_constraints.hh"

#include "pipeline/settings.hh"

#include <QSettings>
#include <QVariant>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace holovibes::ui {

namespace {

bool transferable(const QString &key) {
  if (key.startsWith(QStringLiteral("pipeline_queues/")))
    return key == QStringLiteral("pipeline_queues/manual_depths");
  if (key == QStringLiteral("import/start_index") || key == QStringLiteral("import/end_index"))
    return false;
  if (key == QStringLiteral("import/file_path") || key == QStringLiteral("import/camera_config") ||
      key == QStringLiteral("export/file_path")) {
    return false;
  }
  for (const QString &group :
       {QStringLiteral("import/"), QStringLiteral("export/"), QStringLiteral("rendering/"),
        QStringLiteral("view/"), QStringLiteral("autofocus/"),
        QStringLiteral("zernike_history_display/"), QStringLiteral("visualization_workspace/")}) {
    if (key.startsWith(group))
      return true;
  }
  return false;
}

nlohmann::json to_json(const QVariant &value) {
  switch (value.metaType().id()) {
  case QMetaType::Bool:
    return value.toBool();
  case QMetaType::Int:
    return value.toInt();
  case QMetaType::Double:
    return value.toDouble();
  case QMetaType::QVariantList: {
    nlohmann::json array = nlohmann::json::array();
    for (const QVariant &entry : value.toList())
      array.push_back(entry.toInt());
    return array;
  }
  case QMetaType::QByteArray:
    return nullptr;
  default:
    return value.toString().toStdString();
  }
}

nlohmann::json manual_depths_to_json(const QVariant &value) {
  if (value.metaType().id() != QMetaType::QVariantList &&
      value.metaType().id() != QMetaType::QStringList)
    return nullptr;
  nlohmann::json result = nlohmann::json::array();
  for (const QVariant &depth : value.toList()) {
    bool      ok     = false;
    const int number = depth.toInt(&ok);
    if (!ok)
      return nullptr;
    result.push_back(number);
  }
  return result;
}

QVariant from_json(const nlohmann::json &value) {
  if (value.is_boolean())
    return value.get<bool>();
  if (value.is_number_integer()) {
    if (value.is_number_unsigned()) {
      const auto number = value.get<uint64_t>();
      return number <= static_cast<uint64_t>(std::numeric_limits<int>::max())
                 ? QVariant(static_cast<int>(number))
                 : QVariant{};
    }
    const auto number = value.get<int64_t>();
    return number >= std::numeric_limits<int>::min() && number <= std::numeric_limits<int>::max()
               ? QVariant(static_cast<int>(number))
               : QVariant{};
  }
  if (value.is_number_float()) {
    const double number = value.get<double>();
    return std::isfinite(number) ? QVariant(number) : QVariant{};
  }
  if (value.is_string())
    return QString::fromStdString(value.get<std::string>());
  if (value.is_array()) {
    QVariantList list;
    for (const auto &entry : value) {
      const QVariant number = from_json(entry);
      if (number.metaType().id() != QMetaType::Int)
        return {};
      list.append(number);
    }
    return list;
  }
  return {};
}

} // namespace

SettingsFileUiState read_settings_file_ui_state(const QString &group) {
  QSettings settings;
  settings.beginGroup(group);
  SettingsFileUiState result;
  for (const QString &key : settings.allKeys()) {
    if (!transferable(key))
      continue;
    const auto value = settings.value(key);
    const auto json  = key == QStringLiteral("pipeline_queues/manual_depths")
                           ? manual_depths_to_json(value)
                           : to_json(value);
    if (!json.is_null())
      result.insert(key, value);
  }
  return result;
}

nlohmann::json serialize_settings_file_ui_state(const SettingsFileUiState &state) {
  nlohmann::json result = nlohmann::json::object();
  for (auto it = state.cbegin(); it != state.cend(); ++it) {
    if (it.key() == QStringLiteral("import/start_index") ||
        it.key() == QStringLiteral("import/end_index"))
      continue;
    const auto value = it.key() == QStringLiteral("pipeline_queues/manual_depths")
                           ? manual_depths_to_json(it.value())
                           : to_json(it.value());
    if (!value.is_null())
      result[it.key().toStdString()] = value;
  }
  return result;
}

SettingsFileUiState parse_settings_file_ui_state(const nlohmann::json &state) {
  if (!state.is_object())
    throw std::runtime_error("Invalid UI settings in settings file");
  SettingsFileUiState values;
  for (auto it = state.begin(); it != state.end(); ++it) {
    const QString key = QString::fromStdString(it.key());
    if (!transferable(key))
      continue;
    const QVariant value = from_json(it.value());
    if (key == QStringLiteral("pipeline_queues/manual_depths") &&
        value.metaType().id() == QMetaType::QString) {
      // Older exports could stringify a Qt list. Keep the current queue depths.
      continue;
    }
    if (!value.isValid())
      throw std::runtime_error("Invalid UI settings value for " + it.key());
    values.insert(key, value);
  }
  return values;
}

void validate_settings_file_ui_state(const SettingsFileUiState &candidate,
                                     const SettingsFileUiState &known_values) {
  for (auto it = candidate.cbegin(); it != candidate.cend(); ++it) {
    const auto known         = known_values.constFind(it.key());
    const bool manual_depths = it.key() == QStringLiteral("pipeline_queues/manual_depths");
    if ((!manual_depths && known == known_values.cend()) ||
        (!manual_depths && known.value().metaType().id() != it.value().metaType().id()) ||
        (manual_depths && it.value().metaType().id() != QMetaType::QVariantList)) {
      throw std::runtime_error("Unknown or invalid UI setting: " + it.key().toStdString());
    }
    if (manual_depths) {
      const auto depths = it.value().toList();
      if (static_cast<std::size_t>(depths.size()) != pipeline::kManualQueueDepthCount)
        throw std::runtime_error("Invalid manual queue depth count");
      for (const QVariant &depth : depths) {
        if (depth.toInt() < kManualQueueDepthMin || depth.toInt() > kManualQueueDepthMax)
          throw std::runtime_error("Manual queue depth outside supported range");
      }
    } else if (const auto range = integer_setting_range(it.key())) {
      const int value = it.value().toInt();
      if (value < range->first || value > range->second)
        throw std::runtime_error("Integer UI setting outside supported range: " +
                                 it.key().toStdString());
    }
  }
}

void apply_settings_file_ui_state(const QString &group, const SettingsFileUiState &state) {
  QSettings settings;
  settings.beginGroup(group);
  for (auto it = state.cbegin(); it != state.cend(); ++it) {
    settings.setValue(it.key(), it.value());
  }
  settings.sync();
}

} // namespace holovibes::ui
