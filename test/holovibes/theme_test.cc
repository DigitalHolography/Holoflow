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

#include <gtest/gtest.h>

#include <QDir>
#include <QFile>
#include <QSettings>
#include <QTemporaryDir>

#include "ui/theme.hh"

using namespace holovibes::ui;

class ThemeTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_TRUE(directory.isValid());
    had_local_app_data      = qEnvironmentVariableIsSet("LOCALAPPDATA");
    previous_local_app_data = qgetenv("LOCALAPPDATA");
    ASSERT_TRUE(qputenv("LOCALAPPDATA", directory.path().toLocal8Bit()));
  }

  void TearDown() override {
    if (had_local_app_data)
      qputenv("LOCALAPPDATA", previous_local_app_data);
    else
      qunsetenv("LOCALAPPDATA");
  }

  QTemporaryDir directory;
  QByteArray    previous_local_app_data;
  bool          had_local_app_data = false;
};

TEST_F(ThemeTest, CustomThemePersistsAndBuiltinsStayAvailable) {
  const QString path = directory.filePath(QStringLiteral("themes.ini"));
  QString       id;
  {
    QSettings settings(path, QSettings::IniFormat);
    auto      palette                 = builtin_theme_palette(Theme::Light);
    palette[QStringLiteral("window")] = QStringLiteral("#123456");
    QString error;
    id = save_custom_theme({}, QStringLiteral("My theme"), palette, &error);
    ASSERT_FALSE(id.isEmpty()) << error.toStdString();
    palette[QStringLiteral("window")] = QStringLiteral("#654321");
    EXPECT_EQ(save_custom_theme(id, QStringLiteral("My theme"), palette, &error), id);
    EXPECT_TRUE(save_custom_theme({}, QStringLiteral("my THEME"), palette, &error).isEmpty());
    save_theme_id(settings, id);
    settings.sync();
  }
  QSettings restored(path, QSettings::IniFormat);
  EXPECT_EQ(saved_theme_id(restored), id);
  EXPECT_EQ(custom_theme_name(id), QStringLiteral("My theme"));
  EXPECT_TRUE(QFile::exists(QDir(custom_theme_directory()).filePath(id + QStringLiteral(".json"))));
  EXPECT_EQ(theme_palette(id).value(QStringLiteral("window")), QStringLiteral("#654321"));
  EXPECT_EQ(builtin_theme_palette(Theme::Light).value(QStringLiteral("window")),
            QStringLiteral("#FFFFFF"));
  EXPECT_TRUE(delete_custom_theme(restored, id));
  EXPECT_FALSE(delete_custom_theme(restored, QStringLiteral("dark")));
  EXPECT_EQ(saved_theme_id(restored), QStringLiteral("light"));
  EXPECT_FALSE(theme_palette(QStringLiteral("dark")).isEmpty());
}

TEST_F(ThemeTest, MigratesPreviouslySavedRegistryTheme) {
  QSettings     settings(directory.filePath(QStringLiteral("themes.ini")), QSettings::IniFormat);
  const QString id      = QStringLiteral("custom_64e67da9-4134-4a56-a23e-6a6807c15298");
  const auto    palette = builtin_theme_palette(Theme::Dark);
  settings.setValue(QStringLiteral("themes/custom/%1/name").arg(id), QStringLiteral("Legacy"));
  for (auto it = palette.cbegin(); it != palette.cend(); ++it)
    settings.setValue(QStringLiteral("themes/custom/%1/colors/%2").arg(id, it.key()), it.value());
  save_theme_id(settings, QStringLiteral("dark"));
  settings.setValue(QStringLiteral("preferences/theme"), id);
  migrate_legacy_themes(settings);
  EXPECT_EQ(saved_theme_id(settings), id);
  EXPECT_EQ(theme_palette(id), palette);
  EXPECT_FALSE(settings.contains(QStringLiteral("themes/custom/%1/name").arg(id)));
  EXPECT_TRUE(delete_custom_theme(settings, id));
}

TEST_F(ThemeTest, MigrationPreservesAnExistingInvalidFile) {
  QSettings     settings(directory.filePath(QStringLiteral("themes.ini")), QSettings::IniFormat);
  const QString id      = QStringLiteral("custom_60aa964a-216a-4275-80d8-c5eae1e8af91");
  const auto    palette = builtin_theme_palette(Theme::Dark);
  settings.setValue(QStringLiteral("themes/custom/%1/name").arg(id), QStringLiteral("Legacy"));
  for (auto it = palette.cbegin(); it != palette.cend(); ++it)
    settings.setValue(QStringLiteral("themes/custom/%1/colors/%2").arg(id, it.key()), it.value());

  ASSERT_TRUE(QDir().mkpath(custom_theme_directory()));
  QFile            file(QDir(custom_theme_directory()).filePath(id + QStringLiteral(".json")));
  const QByteArray manual_edit("manual edit");
  ASSERT_TRUE(file.open(QIODevice::WriteOnly));
  ASSERT_EQ(file.write(manual_edit), manual_edit.size());
  file.close();

  migrate_legacy_themes(settings);
  ASSERT_TRUE(file.open(QIODevice::ReadOnly));
  EXPECT_EQ(file.readAll(), manual_edit);
  EXPECT_TRUE(settings.contains(QStringLiteral("themes/custom/%1/name").arg(id)));
}

TEST_F(ThemeTest, JsonImportRequiresCompleteValidPalette) {
  const auto   original = builtin_theme_palette(Theme::Dark);
  QString      name;
  ThemePalette palette;
  QString      error;
  EXPECT_TRUE(import_theme_json(export_theme_json(QStringLiteral("Night"), original), name, palette,
                                &error));
  EXPECT_EQ(name, QStringLiteral("Night"));
  EXPECT_EQ(palette, original);

  auto invalid = original;
  invalid.remove(QStringLiteral("accent"));
  EXPECT_FALSE(import_theme_json(export_theme_json(QStringLiteral("Broken"), invalid), name,
                                 palette, &error));
  EXPECT_EQ(palette, original);
  invalid                           = original;
  invalid[QStringLiteral("accent")] = QStringLiteral("red");
  EXPECT_FALSE(validate_theme_palette(invalid, &error));
}
