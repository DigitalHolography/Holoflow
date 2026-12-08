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

#include "ui/startup_preferences.hh"

#include <QSettings>
#include <QTemporaryDir>
#include <gtest/gtest.h>

using holovibes::ui::ApplicationMode;
using holovibes::ui::load_startup_preferences;
using holovibes::ui::save_startup_preferences;
using holovibes::ui::StartupPreferences;

TEST(StartupPreferences, DefaultsToChoosingAndShowingSuggestion) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  const QSettings settings(directory.filePath(QStringLiteral("startup.ini")), QSettings::IniFormat);

  const auto preferences = load_startup_preferences(settings);
  EXPECT_FALSE(preferences.automatic_mode);
  EXPECT_TRUE(preferences.show_suggestion);
}

TEST(StartupPreferences, EveryModeAndPopupChoiceRoundTrips) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  const QString path = directory.filePath(QStringLiteral("startup.ini"));

  for (const auto mode : {ApplicationMode::General, ApplicationMode::Doppler,
                          ApplicationMode::DopplerClinical, ApplicationMode::Lsci}) {
    QSettings settings(path, QSettings::IniFormat);
    save_startup_preferences(settings,
                             StartupPreferences{.automatic_mode = mode, .show_suggestion = false});
    settings.sync();
    ASSERT_EQ(settings.status(), QSettings::NoError);

    const QSettings restored(path, QSettings::IniFormat);
    const auto      preferences = load_startup_preferences(restored);
    EXPECT_EQ(preferences.automatic_mode, mode);
    EXPECT_FALSE(preferences.show_suggestion);
  }

  QSettings settings(path, QSettings::IniFormat);
  save_startup_preferences(
      settings, StartupPreferences{.automatic_mode = std::nullopt, .show_suggestion = true});
  settings.sync();
  const QSettings restored(path, QSettings::IniFormat);
  const auto      preferences = load_startup_preferences(restored);
  EXPECT_FALSE(preferences.automatic_mode);
  EXPECT_TRUE(preferences.show_suggestion);
}

TEST(StartupPreferences, UnknownModeFallsBackToChooser) {
  QTemporaryDir directory;
  ASSERT_TRUE(directory.isValid());
  QSettings settings(directory.filePath(QStringLiteral("startup.ini")), QSettings::IniFormat);
  settings.setValue(QStringLiteral("preferences/startup_mode"), QStringLiteral("unknown"));

  EXPECT_FALSE(load_startup_preferences(settings).automatic_mode);
}
