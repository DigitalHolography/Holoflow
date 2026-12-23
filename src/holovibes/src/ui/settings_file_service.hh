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

#pragma once

#include "pipeline/settings.hh"
#include "ui/settings_file_ui_state.hh"

#include <QByteArray>
#include <QSettings>
#include <QString>
#include <optional>

namespace holovibes::ui {

// Retain options outside the main controls when rebuilding the pipeline settings.
struct ArrayProcessingOptions {
  explicit ArrayProcessingOptions(const pipeline::Settings &settings)
      : f16(settings.enable_f16), algebra(settings.algebraic_simplification),
        fusion(settings.cooperative_fusion) {}

  void apply(pipeline::Settings &settings) const {
    settings.enable_f16               = f16;
    settings.algebraic_simplification = algebra;
    settings.cooperative_fusion       = fusion;
  }

  void save(QSettings &settings) const {
    settings.setValue("enable_f16", f16);
    settings.setValue("algebraic_simplification", algebra);
    settings.setValue("cooperative_fusion", fusion);
  }

  void restore(const QSettings &settings) {
    f16     = settings.value("enable_f16", f16).toBool();
    algebra = settings.value("algebraic_simplification", algebra).toBool();
    fusion  = settings.value("cooperative_fusion", fusion).toBool();
  }

  bool f16, algebra, fusion;

  bool operator==(const ArrayProcessingOptions &) const = default;
};

struct SettingsFileData {
  pipeline::Settings                 processing;
  QString                            image_mode;
  QString                            view_image_type;
  QString                            export_image_type;
  QString                            load_method;
  std::optional<SettingsFileUiState> ui_settings;
};

QByteArray       serialize_settings_file(const SettingsFileData &data);
SettingsFileData parse_settings_file(const QByteArray         &contents,
                                     const pipeline::Settings &defaults);
SettingsFileData load_settings_file(const QString &path, const pipeline::Settings &defaults);
void             retain_session_paths(SettingsFileData &data, const pipeline::Settings &current);
void             write_settings_file(const QString &path, const SettingsFileData &data);

} // namespace holovibes::ui
