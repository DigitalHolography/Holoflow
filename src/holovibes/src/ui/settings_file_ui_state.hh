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

#include <QMap>
#include <QString>
#include <QVariant>
#include <nlohmann/json.hpp>

namespace holovibes::ui {

using SettingsFileUiState = QMap<QString, QVariant>;
SettingsFileUiState read_settings_file_ui_state(const QString &group);
nlohmann::json      serialize_settings_file_ui_state(const SettingsFileUiState &state);
SettingsFileUiState parse_settings_file_ui_state(const nlohmann::json &state);
void                validate_settings_file_ui_state(const SettingsFileUiState &candidate,
                                                    const SettingsFileUiState &known_values);
void apply_settings_file_ui_state(const QString &group, const SettingsFileUiState &state);

} // namespace holovibes::ui
