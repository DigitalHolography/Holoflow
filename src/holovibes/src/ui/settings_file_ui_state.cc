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

#include <QSettings>
#include <QVariant>
#include <stdexcept>

namespace holovibes::ui {

namespace {

bool transferable(const QString &key) {
  if (key == QStringLiteral("import/file_path") || key == QStringLiteral("import/camera_config") ||
      key == QStringLiteral("export/file_path")) {
    return false;
  }
  for (const QString &group :
       {QStringLiteral("import/"), QStringLiteral("export/"), QStringLiteral("rendering/"),
        QStringLiteral("view/"), QStringLiteral("autofocus/"), QStringLiteral("pipeline_queues/"),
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

QVariant from_json(const nlohmann::json &value) {
  if (value.is_boolean())
    return value.get<bool>();
  if (value.is_number_integer())
    return value.get<int>();
  if (value.is_number_float())
    return value.get<double>();
  if (value.is_string())
    return QString::fromStdString(value.get<std::string>());
  if (value.is_array()) {
    QVariantList list;
    for (const auto &entry : value) {
      if (!entry.is_number_integer())
        return {};
      list.append(entry.get<int>());
    }
    return list;
  }
  return {};
}

} // namespace

nlohmann::json export_settings_file_ui_state(const QString &mode) {
  QSettings settings;
  settings.beginGroup(QStringLiteral("modes/%1").arg(mode));
  nlohmann::json result = nlohmann::json::object();
  for (const QString &key : settings.allKeys()) {
    if (!transferable(key))
      continue;
    const auto value = to_json(settings.value(key));
    if (!value.is_null())
      result[key.toStdString()] = value;
  }
  return result;
}

void import_settings_file_ui_state(const QString &mode, const nlohmann::json &state) {
  if (!state.is_object())
    throw std::runtime_error("Invalid UI settings in settings file");
  QSettings settings;
  settings.beginGroup(QStringLiteral("modes/%1").arg(mode));
  for (auto it = state.begin(); it != state.end(); ++it) {
    const QString key = QString::fromStdString(it.key());
    if (!transferable(key))
      continue;
    const QVariant value = from_json(it.value());
    if (value.isValid())
      settings.setValue(key, value);
  }
  settings.sync();
}

} // namespace holovibes::ui
