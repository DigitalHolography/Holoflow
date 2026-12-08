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

#include <QByteArray>
#include <QMap>
#include <QString>
#include <QStringList>

class QApplication;
class QSettings;

namespace holovibes::ui {

enum class Theme { Light, Dark };
using ThemePalette = QMap<QString, QString>;

QStringList  theme_color_keys();
QString      custom_theme_directory();
ThemePalette builtin_theme_palette(Theme theme);
bool         validate_theme_palette(const ThemePalette &palette, QString *error = nullptr);
QStringList  custom_theme_ids();
QString      custom_theme_name(const QString &id);
ThemePalette theme_palette(const QString &id);
QString      save_custom_theme(const QString &id, const QString &name, const ThemePalette &palette,
                               QString *error = nullptr);
bool         delete_custom_theme(QSettings &settings, const QString &id, QString *error = nullptr);
void         migrate_legacy_themes(QSettings &settings);
QByteArray   export_theme_json(const QString &name, const ThemePalette &palette);
bool         import_theme_json(const QByteArray &json, QString &name, ThemePalette &palette,
                               QString *error = nullptr);
QString      saved_theme_id(const QSettings &settings);
void         save_theme_id(QSettings &settings, const QString &id);
void         apply_theme(QApplication &app, const ThemePalette &palette);
void         apply_saved_theme(QApplication &app, const QSettings &settings);

} // namespace holovibes::ui
