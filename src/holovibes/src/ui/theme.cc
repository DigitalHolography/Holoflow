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

#include "ui/theme.hh"

#include <QApplication>
#include <QColor>
#include <QDir>
#include <QFile>
#include <QIODevice>
#include <QJsonDocument>
#include <QJsonObject>
#include <QPalette>
#include <QSaveFile>
#include <QSettings>
#include <QStandardPaths>
#include <QString>
#include <QStyleFactory>
#include <QUuid>
#include <QtLogging>
#include <algorithm>
#include <array>

namespace holovibes::ui {

namespace {

struct ThemeColors {
  QString window           = QStringLiteral("#101215");
  QString panel            = QStringLiteral("#13181E");
  QString panel_dark       = QStringLiteral("#11161B");
  QString surface          = QStringLiteral("#171A1F");
  QString surface_alt      = QStringLiteral("#1F2329");
  QString field            = QStringLiteral("#0F1216");
  QString field_readonly   = QStringLiteral("#15191E");
  QString display          = QStringLiteral("#050608");
  QString border           = QStringLiteral("#2C333A");
  QString border_strong    = QStringLiteral("#3A424B");
  QString border_hover     = QStringLiteral("#4A5561");
  QString button_hover     = QStringLiteral("#252B32");
  QString disabled         = QStringLiteral("#6F7A86");
  QString text             = QStringLiteral("#E6EAF0");
  QString text_muted       = QStringLiteral("#A7B0BA");
  QString text_setting     = QStringLiteral("#A4ACB6");
  QString text_header      = QStringLiteral("#D8DEE6");
  QString accent           = QStringLiteral("#2DA6A1");
  QString accent_hover     = QStringLiteral("#38BDB7");
  QString accent_dark      = QStringLiteral("#1C3B3A");
  QString status_success   = QStringLiteral("#3FB950");
  QString status_warning   = QStringLiteral("#D29922");
  QString danger           = QStringLiteral("#F85149");
  QString danger_border    = QStringLiteral("#DA3633");
  QString danger_bg        = QStringLiteral("#3A1D20");
  QString error_text       = QStringLiteral("#F4D6D2");
  QString error_bg         = QStringLiteral("#241416");
  QString error_focus      = QStringLiteral("#FF7B72");
  QString error_check      = QStringLiteral("#FCA5A5");
  QString link             = QStringLiteral("#58A6FF");
  QString scroll           = QStringLiteral("#30363D");
  QString highlighted_text = QStringLiteral("#050608");
  QString display_text     = QStringLiteral("#A7B0BA");
};

struct ColorField {
  const char *key;
  QString ThemeColors::*value;
};

constexpr std::array color_fields{
    ColorField{"window", &ThemeColors::window},
    ColorField{"panel", &ThemeColors::panel},
    ColorField{"panel_dark", &ThemeColors::panel_dark},
    ColorField{"surface", &ThemeColors::surface},
    ColorField{"surface_alt", &ThemeColors::surface_alt},
    ColorField{"field", &ThemeColors::field},
    ColorField{"field_readonly", &ThemeColors::field_readonly},
    ColorField{"display", &ThemeColors::display},
    ColorField{"border", &ThemeColors::border},
    ColorField{"border_strong", &ThemeColors::border_strong},
    ColorField{"border_hover", &ThemeColors::border_hover},
    ColorField{"button_hover", &ThemeColors::button_hover},
    ColorField{"disabled", &ThemeColors::disabled},
    ColorField{"text", &ThemeColors::text},
    ColorField{"text_muted", &ThemeColors::text_muted},
    ColorField{"text_setting", &ThemeColors::text_setting},
    ColorField{"text_header", &ThemeColors::text_header},
    ColorField{"accent", &ThemeColors::accent},
    ColorField{"accent_hover", &ThemeColors::accent_hover},
    ColorField{"accent_dark", &ThemeColors::accent_dark},
    ColorField{"status_success", &ThemeColors::status_success},
    ColorField{"status_warning", &ThemeColors::status_warning},
    ColorField{"danger", &ThemeColors::danger},
    ColorField{"danger_border", &ThemeColors::danger_border},
    ColorField{"danger_bg", &ThemeColors::danger_bg},
    ColorField{"error_text", &ThemeColors::error_text},
    ColorField{"error_bg", &ThemeColors::error_bg},
    ColorField{"error_focus", &ThemeColors::error_focus},
    ColorField{"error_check", &ThemeColors::error_check},
    ColorField{"link", &ThemeColors::link},
    ColorField{"scroll", &ThemeColors::scroll},
    ColorField{"highlighted_text", &ThemeColors::highlighted_text},
    ColorField{"display_text", &ThemeColors::display_text},
};

ThemePalette to_palette(const ThemeColors &colors) {
  ThemePalette palette;
  for (const auto &field : color_fields)
    palette.insert(QString::fromLatin1(field.key), colors.*(field.value));
  return palette;
}

ThemeColors from_palette(const ThemePalette &palette) {
  ThemeColors colors;
  for (const auto &field : color_fields)
    colors.*(field.value) = palette.value(QString::fromLatin1(field.key));
  return colors;
}

constexpr auto kThemeKey            = "preferences/theme";
constexpr char kCustomThemePrefix[] = "custom_";
constexpr char kJsonExtension[]     = ".json";
constexpr int  kMaxThemeNameLength  = 80;
constexpr int  kHexRgbLength        = 7;
constexpr int  kThemeJsonVersion    = 1;

bool is_custom_id(const QString &id) {
  return id.startsWith(QLatin1String(kCustomThemePrefix)) &&
         !QUuid(QStringLiteral("{%1}").arg(id.mid(sizeof(kCustomThemePrefix) - 1))).isNull();
}

QString theme_file_path(const QString &id) {
  return is_custom_id(id)
             ? QDir(custom_theme_directory()).filePath(id + QLatin1String(kJsonExtension))
             : QString{};
}

bool read_theme_file(const QString &id, QString &name, ThemePalette &palette) {
  if (!is_custom_id(id))
    return false;
  QFile file(theme_file_path(id));
  return file.open(QIODevice::ReadOnly) && import_theme_json(file.readAll(), name, palette);
}

ThemeColors light_colors() {
  ThemeColors colors;
  colors.window         = QStringLiteral("#FFFAE3");
  colors.panel          = QStringLiteral("#F2DEBD");
  colors.panel_dark     = QStringLiteral("#F2DEBD");
  colors.surface        = QStringLiteral("#FFFAE3");
  colors.surface_alt    = QStringLiteral("#F2DEBD");
  colors.field          = QStringLiteral("#FFF9F0");
  colors.field_readonly = QStringLiteral("#DEDCD7");
  // Image viewports remain dark so empty areas do not compete with rendered images.
  colors.display          = QStringLiteral("#101215");
  colors.border           = QStringLiteral("#454545");
  colors.border_strong    = QStringLiteral("#333333");
  colors.border_hover     = QStringLiteral("#000000");
  colors.button_hover     = QStringLiteral("#E3EAED");
  colors.disabled         = QStringLiteral("#74818A");
  colors.text             = QStringLiteral("#202B33");
  colors.text_muted       = QStringLiteral("#53636D");
  colors.text_setting     = QStringLiteral("#33434D");
  colors.text_header      = QStringLiteral("#263640");
  colors.accent           = QStringLiteral("#087E79");
  colors.accent_hover     = QStringLiteral("#086C68");
  colors.accent_dark      = QStringLiteral("#DDF1EF");
  colors.status_success   = QStringLiteral("#18753C");
  colors.status_warning   = QStringLiteral("#946200");
  colors.danger           = QStringLiteral("#B3272E");
  colors.danger_border    = QStringLiteral("#B3272E");
  colors.danger_bg        = QStringLiteral("#FCEAEC");
  colors.error_text       = QStringLiteral("#822126");
  colors.error_bg         = QStringLiteral("#FFF0F0");
  colors.error_focus      = QStringLiteral("#9D222A");
  colors.error_check      = QStringLiteral("#9D222A");
  colors.link             = QStringLiteral("#086B9A");
  colors.scroll           = QStringLiteral("#C9D2D8");
  colors.highlighted_text = QStringLiteral("#FFFFFF");
  colors.display_text     = QStringLiteral("#CED7DC");
  return colors;
}

void set_palette_color(QPalette &palette, QPalette::ColorRole role, const QString &color) {
  palette.setColor(role, QColor(color));
}

void set_disabled_palette_color(QPalette &palette, QPalette::ColorRole role, const QString &color) {
  palette.setColor(QPalette::Disabled, role, QColor(color));
}

QPalette build_palette(const ThemeColors &colors) {
  QPalette palette;
  set_palette_color(palette, QPalette::Window, colors.window);
  set_palette_color(palette, QPalette::WindowText, colors.text);
  set_palette_color(palette, QPalette::Base, colors.surface);
  set_palette_color(palette, QPalette::AlternateBase, colors.surface_alt);
  set_palette_color(palette, QPalette::ToolTipBase, colors.surface_alt);
  set_palette_color(palette, QPalette::ToolTipText, colors.text);
  set_palette_color(palette, QPalette::Text, colors.text);
  set_palette_color(palette, QPalette::Button, colors.surface_alt);
  set_palette_color(palette, QPalette::ButtonText, colors.text);
  set_palette_color(palette, QPalette::BrightText, colors.danger);
  set_palette_color(palette, QPalette::Highlight, colors.accent);
  set_palette_color(palette, QPalette::HighlightedText, colors.highlighted_text);
  set_palette_color(palette, QPalette::Link, colors.link);
  set_palette_color(palette, QPalette::PlaceholderText, colors.text_muted);
  set_disabled_palette_color(palette, QPalette::WindowText, colors.disabled);
  set_disabled_palette_color(palette, QPalette::Text, colors.disabled);
  set_disabled_palette_color(palette, QPalette::ButtonText, colors.disabled);
  set_disabled_palette_color(palette, QPalette::Button, colors.scroll);
  set_disabled_palette_color(palette, QPalette::Base, colors.surface);
  return palette;
}

QString load_clinical_qss(const ThemeColors &colors) {
  QFile file(QStringLiteral(":/resources/holovibes/styles/clinical_dark.qss"));
  if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
    qWarning() << "Unable to load clinical theme stylesheet:" << file.errorString();
    return {};
  }

  QString style_sheet = QString::fromUtf8(file.readAll());
  for (const auto &field : color_fields) {
    const QString token = QStringLiteral("@%1@").arg(QString::fromLatin1(field.key).toUpper());
    style_sheet.replace(token, colors.*(field.value));
  }
  return style_sheet;
}

} // namespace

QStringList theme_color_keys() {
  QStringList keys;
  for (const auto &field : color_fields)
    keys.append(QString::fromLatin1(field.key));
  return keys;
}

ThemePalette builtin_theme_palette(Theme theme) {
  return to_palette(theme == Theme::Light ? light_colors() : ThemeColors{});
}

bool validate_theme_palette(const ThemePalette &palette, QString *error) {
  const auto keys = theme_color_keys();
  if (palette.size() != keys.size()) {
    if (error)
      *error = QStringLiteral("The theme must contain all %1 color fields.").arg(keys.size());
    return false;
  }
  for (const auto &key : keys) {
    const QString value = palette.value(key);
    if (!palette.contains(key) || value.size() != kHexRgbLength ||
        !value.startsWith(QLatin1Char('#')) || !QColor(value).isValid()) {
      if (error)
        *error = QStringLiteral("Invalid or missing color for %1; use #RRGGBB.").arg(key);
      return false;
    }
  }
  return true;
}

QString custom_theme_directory() {
#ifdef Q_OS_WIN
  const QString local_app_data = qEnvironmentVariable("LOCALAPPDATA");
  if (!local_app_data.isEmpty())
    return QDir(local_app_data)
        .filePath(QStringLiteral("Digital Holography Foundation/Holovibes/themes"));
#endif
  return QDir(QStandardPaths::writableLocation(QStandardPaths::GenericDataLocation))
      .filePath(QStringLiteral("Digital Holography Foundation/Holovibes/themes"));
}

QStringList custom_theme_ids() {
  QDir        directory(custom_theme_directory());
  QStringList ids;
  for (const auto &file : directory.entryList({QStringLiteral("custom_*.json")}, QDir::Files)) {
    const QString id = file.chopped(sizeof(kJsonExtension) - 1);
    if (is_custom_id(id) && !theme_palette(id).isEmpty())
      ids.append(id);
  }
  std::sort(ids.begin(), ids.end(), [](const QString &left, const QString &right) {
    return custom_theme_name(left).compare(custom_theme_name(right), Qt::CaseInsensitive) < 0;
  });
  return ids;
}

QString custom_theme_name(const QString &id) {
  QString      name;
  ThemePalette palette;
  return read_theme_file(id, name, palette) ? name : QString{};
}

ThemePalette theme_palette(const QString &id) {
  if (id == QLatin1String("light"))
    return builtin_theme_palette(Theme::Light);
  if (id == QLatin1String("dark"))
    return builtin_theme_palette(Theme::Dark);
  QString      name;
  ThemePalette palette;
  return read_theme_file(id, name, palette) ? palette : ThemePalette{};
}

QString save_custom_theme(const QString &id, const QString &name, const ThemePalette &palette,
                          QString *error) {
  const QString trimmed_name = name.trimmed();
  if (trimmed_name.isEmpty() || trimmed_name.size() > kMaxThemeNameLength ||
      trimmed_name.contains(QLatin1Char('/')) ||
      trimmed_name.compare(QLatin1String("light"), Qt::CaseInsensitive) == 0 ||
      trimmed_name.compare(QLatin1String("dark"), Qt::CaseInsensitive) == 0) {
    if (error)
      *error =
          QStringLiteral("Enter a name of 1 to 80 characters, excluding '/', Light, and Dark.");
    return {};
  }
  if (!validate_theme_palette(palette, error))
    return {};
  if (!id.isEmpty() && (!is_custom_id(id) || custom_theme_name(id).isEmpty())) {
    if (error)
      *error = QStringLiteral("The custom theme no longer exists.");
    return {};
  }
  for (const auto &other_id : custom_theme_ids()) {
    if (other_id != id &&
        custom_theme_name(other_id).compare(trimmed_name, Qt::CaseInsensitive) == 0) {
      if (error)
        *error = QStringLiteral("A custom theme with that name already exists.");
      return {};
    }
  }
  const QString saved_id = id.isEmpty() ? QString::fromLatin1(kCustomThemePrefix) +
                                              QUuid::createUuid().toString(QUuid::WithoutBraces)
                                        : id;
  if (!QDir().mkpath(custom_theme_directory())) {
    if (error)
      *error = QStringLiteral("Cannot create the themes directory.");
    return {};
  }
  QSaveFile        file(theme_file_path(saved_id));
  const QByteArray json = export_theme_json(trimmed_name, palette);
  if (!file.open(QIODevice::WriteOnly) || file.write(json) != json.size() || !file.commit()) {
    if (error)
      *error = file.errorString();
    return {};
  }
  return saved_id;
}

bool delete_custom_theme(QSettings &settings, const QString &id, QString *error) {
  if (!is_custom_id(id) || custom_theme_name(id).isEmpty()) {
    if (error)
      *error = QStringLiteral("The custom theme does not exist.");
    return false;
  }
  QFile file(theme_file_path(id));
  if (!file.remove()) {
    if (error)
      *error = file.errorString();
    return false;
  }
  if (settings.value(kThemeKey).toString() == id)
    settings.setValue(kThemeKey, QStringLiteral("light"));
  return true;
}

QByteArray export_theme_json(const QString &name, const ThemePalette &palette) {
  QJsonObject colors;
  for (auto it = palette.cbegin(); it != palette.cend(); ++it)
    colors.insert(it.key(), it.value());
  return QJsonDocument(QJsonObject{{QStringLiteral("version"), kThemeJsonVersion},
                                   {QStringLiteral("name"), name},
                                   {QStringLiteral("colors"), colors}})
      .toJson(QJsonDocument::Indented);
}

bool import_theme_json(const QByteArray &json, QString &name, ThemePalette &palette,
                       QString *error) {
  QJsonParseError     parse_error;
  const QJsonDocument document = QJsonDocument::fromJson(json, &parse_error);
  const QJsonObject   root     = document.object();
  if (parse_error.error != QJsonParseError::NoError || !document.isObject() || root.size() != 3 ||
      root.value(QStringLiteral("version")).toInt(-1) != kThemeJsonVersion ||
      !root.value(QStringLiteral("name")).isString() ||
      !root.value(QStringLiteral("colors")).isObject()) {
    if (error)
      *error = QStringLiteral("Invalid theme JSON or unsupported version.");
    return false;
  }
  const QJsonObject colors = root.value(QStringLiteral("colors")).toObject();
  ThemePalette      parsed;
  for (auto it = colors.begin(); it != colors.end(); ++it) {
    if (!it.value().isString()) {
      if (error)
        *error = QStringLiteral("Theme color values must be strings.");
      return false;
    }
    parsed.insert(it.key(), it.value().toString());
  }
  if (!validate_theme_palette(parsed, error))
    return false;
  const QString parsed_name = root.value(QStringLiteral("name")).toString().trimmed();
  if (parsed_name.isEmpty()) {
    if (error)
      *error = QStringLiteral("Theme name cannot be empty.");
    return false;
  }
  name    = parsed_name;
  palette = parsed;
  return true;
}

void migrate_legacy_themes(QSettings &settings) {
  settings.beginGroup(QStringLiteral("themes/custom"));
  const QStringList ids = settings.childGroups();
  settings.endGroup();
  for (const auto &id : ids) {
    if (!is_custom_id(id))
      continue;
    const QString name = settings.value(QStringLiteral("themes/custom/%1/name").arg(id)).toString();
    ThemePalette  palette;
    for (const auto &key : theme_color_keys())
      palette.insert(
          key,
          settings.value(QStringLiteral("themes/custom/%1/colors/%2").arg(id, key)).toString());
    if (name.isEmpty() || !validate_theme_palette(palette))
      continue;
    const QString path = theme_file_path(id);
    // Keep an existing file intact even if it is invalid; migration must not replace user edits.
    if (QFile::exists(path) && theme_palette(id).isEmpty())
      continue;
    if (!QFile::exists(path)) {
      if (!QDir().mkpath(custom_theme_directory()))
        continue;
      QSaveFile        file(path);
      const QByteArray json = export_theme_json(name, palette);
      if (!file.open(QIODevice::WriteOnly) || file.write(json) != json.size() || !file.commit())
        continue;
    }
    settings.remove(QStringLiteral("themes/custom/%1").arg(id));
  }
}

QString saved_theme_id(const QSettings &settings) {
  const QString id = settings.value(kThemeKey, QStringLiteral("light")).toString();
  return theme_palette(id).isEmpty() ? QStringLiteral("light") : id;
}

void save_theme_id(QSettings &settings, const QString &id) {
  settings.setValue(kThemeKey, theme_palette(id).isEmpty() ? QStringLiteral("light") : id);
}

void apply_theme(QApplication &app, const ThemePalette &palette) {
  if (!validate_theme_palette(palette))
    return;
  const ThemeColors colors = from_palette(palette);
  app.setStyle(QStyleFactory::create(QStringLiteral("Fusion")));
  app.setPalette(build_palette(colors));
  app.setStyleSheet(load_clinical_qss(colors));
}

void apply_saved_theme(QApplication &app, const QSettings &settings) {
  apply_theme(app, theme_palette(saved_theme_id(settings)));
}

} // namespace holovibes::ui
